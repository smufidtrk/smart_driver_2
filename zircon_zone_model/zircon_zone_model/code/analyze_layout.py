"""Full analysis of one prepared recording (see prep_layout.py).
  python analyze_layout.py DIR [--workers 3] [--seeds 3] [--blind-seeds 2] [--quick]
Writes DIR/analysis.json with
  hidden-tag tests (every tag hidden in turn, 16 tag folds)  for: all antennas, set A, set B, inner four, boxes, single antennas; four zones and six zones
  blind tests: train on two runs, test the third (same tags) and train on two runs with 3/4 of the tags, test the third run on the other 1/4 (new run AND new tags); shuffled-zone control
  signal metrics per antenna: heat map, own-zone level, contrast, reads, run-to-run scatter, and per-tag peaks/reads."""
import argparse, json, os, sys
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zircon_v3 as v
from sklearn.model_selection import GroupKFold

Z6 = ['FL', 'NL', 'L', 'R', 'NR', 'FR']


def setup(d):
    cfg = json.load(open(os.path.join(d, 'config.json')))
    z4 = [z for z in Z6 if z in cfg['with_antennas']]
    az = {int(k): z for k, z in cfg['antenna_zone'].items()}
    A, B = cfg['setA']['ports'], cfg['setB']['ports']
    inner = [a for a in range(1, 9) if az[a] in ('L', 'R')]
    conf = {'all8': list(range(1, 9)), 'setA': A, 'setB': B, 'inner4': inner,
            'inner_A': [a for a in A if a in inner], 'inner_B': [a for a in B if a in inner],
            'left_box': [1, 2, 3, 4], 'right_box': [5, 6, 7, 8], **{f'ant{a}': [a] for a in range(1, 9)}}
    return cfg, z4, az, {k: ",".join(map(str, vv)) for k, vv in conf.items()}


def load(d, runs):
    lab6 = v.load_layout(os.path.join(d, 'layout.json'))
    scans = [v.normalise_scan(v.read_scan(os.path.join(d, f't{k}.jsonl'))) for k in range(1, runs + 1)]
    return lab6, scans


def mkcfg(ants, order, scans, labs):
    return v.make_cfg(argparse.Namespace(ants=ants, order=",".join(order), ant_x=None, zone_pos=None, ant_pos=None, robust=len(ants.split(',')) > 2, groups=None, ant_zone=None, nbr=False), scans, set(labs.values()))


def evaluate(args):
    d, name, ants, six, seeds = args
    cfgj, z4, az, conf = setup(d); runs = cfgj['runs']
    lab6, scans = load(d, runs)
    order = Z6 if six else z4
    labs = lab6 if six else {e: z for e, z in lab6.items() if z in z4}
    cfg = mkcfg(ants, order, scans, labs)
    items = v.items_of(scans, labs, cfg); tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); sc = np.array([i[1] for i in items]); tags = sorted(set(tg))
    probs = {t: np.zeros(len(order)) for t in tags}; right = {t: 0 for t in tags}; perrun = np.zeros(runs); prc = np.zeros(runs); accs = []
    nf = min(16, len(tags))
    for s in range(seeds):
        rng = np.random.default_rng(2000 + s); ok = 0
        for tr, te in GroupKFold(n_splits=nf).split(tg, y, groups=tg):
            Xtr, ytr = v.design([items[i] for i in tr], cfg, rng, True); Xte, _ = v.design([items[i] for i in te], cfg); P = v.fit_predict(Xtr, ytr, Xte, len(order))[v.NEW]
            for j, i in enumerate(te):
                perrun[sc[i]] += int(np.argmax(P[j]) == y[i]); prc[sc[i]] += 1
            for t in set(tg[te]):
                m = tg[te] == t; p = P[m].mean(0); probs[t] += p / seeds; hit = int(np.argmax(p) == y[te][m][0]); right[t] += hit; ok += hit
        accs.append(ok)
    ytag = {i[0]: order[i[3]] for i in items}
    pz = {z: [0.0, 0] for z in order}
    for t in tags:
        pz[ytag[t]][0] += right[t] / seeds; pz[ytag[t]][1] += 1
    return dict(name=name, six=six, ants=ants, n=len(tags), acc=float(np.mean(accs)), accs=accs, perzone={z: (a / c if c else None) for z, (a, c) in pz.items()}, perzone_n={z: c for z, (a, c) in pz.items()},
                perrun=list(perrun / np.maximum(prc, 1)), order=order,
                tags={t[-4:]: dict(zone=ytag[t], probs=list(map(float, probs[t])), pred=order[int(np.argmax(probs[t]))], right_of=right[t], seeds=seeds) for t in tags})


def blind(args):
    d, name, six, mode, held, seed, shuffle = args
    cfgj, z4, az, conf = setup(d); runs = cfgj['runs']
    lab6, scans = load(d, runs)
    order = Z6 if six else z4; labs = lab6 if six else {e: z for e, z in lab6.items() if z in z4}
    rng = np.random.default_rng(5000 + seed)
    if shuffle:
        es = sorted(labs); labs = dict(zip(es, rng.permutation([labs[e] for e in es])))
    ants = conf[name]
    cfg = mkcfg(ants, order, scans, labs)
    items = v.items_of(scans, labs, cfg); tags = sorted({i[0] for i in items})
    byzone = {}
    for t in tags: byzone.setdefault(labs[t], []).append(t)
    fold = {}
    for z, ts in byzone.items():
        for i, t in enumerate(list(rng.permutation(ts))): fold[t] = i % 4
    ok = 0; n = 0; wrong = []
    for f in ([None] if mode == 'run' else [0, 1, 2, 3]):
        tr = [i for i in items if i[1] != held and (f is None or fold[i[0]] != f)]; te = [i for i in items if i[1] == held and (f is None or fold[i[0]] == f)]
        if len({i[3] for i in tr}) < len(order) or not te: continue
        Xtr, ytr = v.design(tr, cfg, rng, True); Xte, yte = v.design(te, cfg); p = v.fit_predict(Xtr, ytr, Xte, len(order))[v.NEW].argmax(1)
        for j, i in enumerate(te):
            hit = int(p[j] == yte[j]); ok += hit; n += 1
            if not hit and not shuffle: wrong.append((i[0][-4:], order[yte[j]], order[p[j]]))
    return dict(name=name, six=six, mode=mode, held=held, seed=seed, shuffle=shuffle, ok=ok, n=n, wrong=wrong)


def signal(d):
    cfgj, z4, az, conf = setup(d); runs = cfgj['runs']
    lab6, raw = [v.load_layout(os.path.join(d, 'layout.json')), [v.read_scan(os.path.join(d, f't{k}.jsonl')) for k in range(1, runs + 1)]][0:2]
    A = set(cfgj['setA']['ports']); heat = {}; met = {}; tagdata = {}
    for a in range(1, 9):
        heat[str(a)] = {}
        for z in Z6:
            vals = [sc[e][a]['peak'] for sc in raw for e in lab6 if lab6[e] == z and e in sc and a in sc[e]]
            heat[str(a)][z] = round(float(np.mean(vals)), 1) if vals else None
        own = az[a]; ov = [heat[str(a)][own]] if heat[str(a)][own] is not None else []
        oth = [heat[str(a)][z] for z in Z6 if z != own and heat[str(a)][z] is not None]
        heard = len({e for sc in raw for e in lab6 if e in sc and a in sc[e]})
        reads = [sc[e][a]['seen'] for sc in raw for e in lab6 if e in sc and a in sc[e]]
        sd = []
        for e in lab6:
            pk = [sc[e][a]['peak'] for sc in raw if e in sc and a in sc[e]]
            if len(pk) >= 2: sd.append(np.std(pk, ddof=1))
        o = ov[0] if ov else None; ot = float(np.mean(oth)) if oth else None
        met[str(a)] = dict(type='A' if a in A else 'B', zone=own, own=o, others=ot, contrast=(o - ot) if o is not None and ot is not None else None, heard=heard, reads=float(np.mean(reads)) if reads else 0, scatter=float(np.mean(sd)) if sd else 0)
    for e in lab6:
        pk = [None] * 8; rd = [None] * 8
        for a in range(1, 9):
            p = [sc[e][a]['peak'] for sc in raw if e in sc and a in sc[e]]; r = [sc[e][a]['seen'] for sc in raw if e in sc and a in sc[e]]
            if p: pk[a - 1] = round(float(np.mean(p)), 1); rd[a - 1] = round(float(np.mean(r)))
        tagdata[e[-4:]] = dict(peaks=pk, reads=rd)
    # reads per antenna per run (read-rate sanity)
    return dict(heat=heat, met=met, tagdata=tagdata)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--workers', type=int, default=3); ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--blind-seeds', type=int, default=2); ap.add_argument('--quick', action='store_true', help='skip single antennas and shuffled controls (fast check)')
    a = ap.parse_args(); d = a.dir
    cfg, z4, az, conf = setup(d); runs = cfg['runs']
    out = dict(config=cfg, z4=z4, conf=conf, signal=signal(d), hidden={}, blind=[])
    json.dump(out, open(os.path.join(d, 'analysis.json'), 'w'))
    names = [n for n in conf if not (a.quick and n.startswith('ant'))]
    jobs = [(d, n, conf[n], six, a.seeds) for n in names for six in (False, True)]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(evaluate, j): j for j in jobs}
        for f in cf.as_completed(futs):
            j = futs[f]; r = f.result(); out['hidden'][f"{j[1]}|{'six' if j[3] else 'four'}"] = r
            print(f"hidden-tag {j[1]:12s} {'6 zones' if j[3] else '4 zones'}: {r['acc']:.1f}/{r['n']} = {100 * r['acc'] / r['n']:.0f}%", flush=True)
            json.dump(out, open(os.path.join(d, 'analysis.json'), 'w'))
        bj = []
        for n in ('all8', 'setA', 'setB', 'inner4'):
            for six in (False, True):
                for mode in ('run', 'full'):
                    for h in range(runs):
                        for s in range(a.blind_seeds): bj.append((d, n, six, mode, h, s, False))
        if not a.quick:
            for six in (False, True):
                for mode in ('run', 'full'):
                    for h in range(runs):
                        for s in range(4): bj.append((d, 'all8', six, mode, h, s, True))
        for k, r in enumerate(ex.map(blind, bj)):
            out['blind'].append(r)
            if k % 12 == 0: print(f"blind {k}/{len(bj)}", flush=True); json.dump(out, open(os.path.join(d, 'analysis.json'), 'w'))
    json.dump(out, open(os.path.join(d, 'analysis.json'), 'w')); print('DONE', flush=True)
