"""Train on one or more recordings, test on another (different tag orientation, power, day, layout copy, or car).
  python cross_layout.py --train data_A [data_B ...] --test data_C [--seeds 3] [--out cross.json]
Same antenna ids/zones are assumed in all folders (output of prep_layout.py). Self-calibration per scan is applied as usual.
Two tests, each with a shuffled-zone control:
  same tags : train on every run of the train folders, test on every run of the test folder (tests the changed condition only)
  new tags  : train on 3/4 of the tags of the train folders, test on the other 1/4 of the tags in the test folder, four folds (changed condition AND unseen tags)
Antenna sets: all8, setA, setB (from the first train folder's config.json). Four zones (with antennas) and six zones."""
import argparse, json, os
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zircon_v3 as v

Z6 = ['FL', 'NL', 'L', 'R', 'NR', 'FR']


def load(d):
    cfg = json.load(open(os.path.join(d, 'config.json')))
    lab = v.load_layout(os.path.join(d, 'layout.json'))
    return cfg, lab, [v.normalise_scan(v.read_scan(os.path.join(d, f't{k}.jsonl'))) for k in range(1, cfg['runs'] + 1)]


def run(train_dirs, test_dir, seeds):
    tcfgs = [load(d) for d in train_dirs]; scfg, slab, sscans = load(test_dir)
    cfg0 = tcfgs[0][0]; z4 = [z for z in Z6 if z in cfg0['with_antennas']]
    sets = {'all8': list(range(1, 9)), 'setA': cfg0['setA']['ports'], 'setB': cfg0['setB']['ports']}
    out = {}
    for six in (False, True):
        order = Z6 if six else z4
        flt = lambda lab: lab if six else {e: z for e, z in lab.items() if z in z4}
        for sname, ants in sets.items():
            for shuffle in (False, True):
                res = {'same': [0, 0], 'new': [0, 0]}; pz = {z: [0, 0] for z in order}
                for s in range(seeds if not shuffle else 4):
                    rng = np.random.default_rng(7000 + s)
                    labs = [flt(lab) for _, lab, _ in tcfgs]; tl = flt(slab)
                    if shuffle:   # same random zone for a tag in every folder (a tag keeps one label)
                        es = sorted(set(tl) | {e for lb in labs for e in lb}); zs = [(tl.get(e) or next(lb[e] for lb in labs if e in lb)) for e in es]
                        perm = dict(zip(es, rng.permutation(zs))); labs = [{e: perm[e] for e in lb} for lb in labs]; tl = {e: perm[e] for e in tl}
                    ac = ",".join(map(str, ants))
                    cfg = v.make_cfg(argparse.Namespace(ants=ac, order=",".join(order), ant_x=None, zone_pos=None, ant_pos=None, robust=len(ants) > 2, groups=None, ant_zone=None, nbr=False), sscans + [s_ for _, _, sc in tcfgs for s_ in sc], set(tl.values()))
                    tr_items = [i for (_, _, sc), lb in zip(tcfgs, labs) for i in v.items_of(sc, lb, cfg)]; te_items = v.items_of(sscans, tl, cfg)
                    # same tags
                    Xtr, ytr = v.design(tr_items, cfg, rng, True); Xte, yte = v.design(te_items, cfg); p = v.fit_predict(Xtr, ytr, Xte, len(order))[v.NEW].argmax(1)
                    nseed = seeds if not shuffle else 4
                    res['same'][0] += int((p == yte).sum()) / nseed; res['same'][1] += len(yte) / nseed
                    # new tags: 4 folds
                    tags = sorted({i[0] for i in te_items}); byz = {}
                    for t in tags: byz.setdefault(next(i[3] for i in te_items if i[0] == t), []).append(t)
                    fold = {}
                    for z, ts in byz.items():
                        for k, t in enumerate(list(rng.permutation(ts))): fold[t] = k % 4
                    for f in range(4):
                        tr = [i for i in tr_items if i[0] in fold and fold[i[0]] != f]; te = [i for i in te_items if fold[i[0]] == f]
                        if not te or len({i[3] for i in tr}) < len(order): continue
                        Xtr, ytr = v.design(tr, cfg, rng, True); Xte, yte = v.design(te, cfg); p = v.fit_predict(Xtr, ytr, Xte, len(order))[v.NEW].argmax(1)
                        res['new'][0] += int((p == yte).sum()) / nseed; res['new'][1] += len(yte) / nseed
                        if not shuffle and sname == 'all8':
                            for j, i in enumerate(te):
                                pz[order[yte[j]]][0] += int(p[j] == yte[j]) / nseed; pz[order[yte[j]]][1] += 1 / nseed
                out[f"{sname}|{'six' if six else 'four'}|{'control' if shuffle else 'real'}"] = dict(same=res['same'], new=res['new'], perzone={z: (a / n if n else None) for z, (a, n) in pz.items()})
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--train', nargs='+', required=True); ap.add_argument('--test', required=True); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--out', default=None)
    a = ap.parse_args(); r = run(a.train, a.test, a.seeds)
    print(f"train {a.train} -> test {a.test}")
    print(f"{'antennas':8s} {'zones':5s} | same tags (real / control) | new tags (real / control)")
    for six in (False, True):
        for s in ('all8', 'setA', 'setB'):
            k = f"{s}|{'six' if six else 'four'}"; x = r[k + '|real']; c = r[k + '|control']
            f = lambda d, m: f"{100 * d[m][0] / d[m][1]:.0f}%" if d[m][1] else 'n/a'
            print(f"{s:8s} {'six' if six else 'four':5s} | {f(x, 'same'):>5s} / {f(c, 'same'):>5s}            | {f(x, 'new'):>5s} / {f(c, 'new'):>5s}")
    outname = a.out or ('cross_' + os.path.basename(os.path.normpath(a.test)) + '.json')
    json.dump(dict(train=a.train, test=a.test, res=r), open(outname, 'w'), indent=1)
