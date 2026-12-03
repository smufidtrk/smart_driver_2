"""Does applying more statistics to BOTH the RSSI and the seen count help?
  python extra_stats.py [--seeds 3] [--workers 14]
Base model (260 features): per antenna peak, average, median (last 8 reads), std of RSSI and ONE number for seen count (total reads).
Extended (+88 features, 11 per antenna), computed from the raw reads of each antenna's 30 s turn:
  RSSI    : minimum, 25th and 75th percentile, range, trend (dB change over the window)
  seen    : reads per 5 s slice -> median, std, minimum; coverage (share of slices with a read); longest gap between reads; time to first read
Same model (HistGB + logistic), same random tag folds. Conditions: the full 30 s, and only the first 8 s of each antenna's turn. Hidden tag, four and six zones, per tag."""
import argparse, collections, json, math, os, re
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "1")
import zone_scorer as Z
import zircon_v3 as v
from reads_test import parse, agg, LAY, SRC
from verify_all import scores


def ext_stats(tr):
    ts = np.array([t for t, _ in tr]); xs = np.array([x for _, x in tr]); sl = np.histogram(ts, bins=6, range=(0, 30))[0]
    slope = float(np.polyfit(ts, xs, 1)[0] * 30) if len(xs) >= 3 and np.ptp(ts) > 0 else 0.0
    gap = float(np.max(np.diff(np.sort(ts)))) if len(ts) > 1 else 30.0
    return dict(rmin=float(xs.min()), rp25=float(np.percentile(xs, 25)), rp75=float(np.percentile(xs, 75)), rrange=float(xs.max() - xs.min()), slope=slope, cmed=float(np.median(sl)), cstd=float(sl.std()), cmin=float(sl.min()), cov=float((sl > 0).mean()), gap=gap, t1=float(ts.min()))


def scans_ext(prefix, window):
    runs = []
    for r in (1, 2, 3):
        sc = collections.defaultdict(dict)
        for side, off in (('L', 0), ('R', 4)):
            rows = parse(os.path.join(SRC, f'{prefix}_{side}_R{r}.txt')); t0 = {}
            for t, a, e, x in rows: t0[a] = min(t0.get(a, 1e9), t)
            g = collections.defaultdict(list)
            for t, a, e, x in sorted(rows):
                if window and t - t0[a] > window: continue
                g[(a, e)].append((t - t0[a], x))
            for (a, e), tr in g.items():
                d = agg([x for _, x in tr]); d.update(ext_stats(tr)); sc[e][off + a] = d
        runs.append(dict(sc))
    return runs


LEVEL = ('rmin', 'rp25', 'rp75'); COUNT = ('cmed', 'cstd', 'cmin'); EXT = ['rmin', 'rp25', 'rp75', 'rrange', 'slope', 'cmed', 'cstd', 'cmin', 'cov', 'gap', 't1']; DEF = [-100.0, -100.0, -100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0, 30.0]


def normalise_ext(scan):
    out = {e: {} for e in scan}
    for a in sorted({a for d in scan.values() for a in d}):
        rows = [(e, d[a]) for e, d in scan.items() if a in d and d[a]['seen'] > 0]
        if not rows: continue
        mp = float(np.median([r['peak'] for _, r in rows])); ms = max(float(np.median([r['seen'] for _, r in rows])), 1.0); sh = -40.0 - mp; sc = 50.0 / ms
        for e, r in rows:
            n = dict(seen=r['seen'] * sc, peak=r['peak'] + sh, med=r['med'] + sh, avg=r['avg'] + sh, std=r['std'])
            for k in EXT: n[k] = r[k] + sh if k in LEVEL else r[k] * sc if k in COUNT else r[k]
            out[e][a] = n
    return {e: d for e, d in out.items() if d}


def reads_ext(st, ants, shift=0.0, jit=None):
    rs = []
    for i, a in enumerate(ants):
        d = st.get(a)
        if d and d['seen'] > 0:
            s = shift + (0.0 if jit is None else jit[i]); n = dict(seen=d['seen'], peak=d['peak'] + s, med=d['med'] + s, avg=d['avg'] + s, std=d['std'])
            for k in EXT: n[k] = d[k] + s if k in LEVEL else d[k]
            rs.append(n)
        else: rs.append(None)
    return rs


def feats_ext(reads, cfg):
    base = v.feats(reads, cfg); ex = []
    for r in reads: ex += [r[k] for k in EXT] if r else DEF
    return base + ex


def design(items, cfg, rng, aug, ext):
    X, y = [], []
    for e, k, st, z in items:
        for shift, jit in (v.augs(cfg) if aug else [(0.0, False)]):
            n = len(cfg.ants); j = None; drop = None
            if jit is True and rng is not None: j = rng.normal(0, 1.5, n)
            elif jit == 'spike' and rng is not None: j = np.zeros(n); j[rng.integers(n)] = rng.choice([-1.0, 1.0]) * rng.uniform(4, 9)
            elif jit == 'drop' and rng is not None: drop = int(rng.integers(n))
            rs = reads_ext(st, cfg.ants, shift, j)
            if drop is not None: rs[drop] = None
            X.append(feats_ext(rs, cfg) if ext else v.feats(rs, cfg)); y.append(z)
    return np.array(X, float), np.array(y)


def job(a):
    layout, six, window, seed = a
    d, prefix = LAY[layout]; cj = json.load(open(os.path.join(d, 'config.json'))); z4 = [z for z in Z.Z6 if z in cj['with_antennas']]; order = Z.Z6 if six else z4
    lab6 = v.load_layout(os.path.join(d, 'layout.json')); labs = lab6 if six else {e: z for e, z in lab6.items() if z in z4}
    cfg = v.make_cfg(__import__('argparse').Namespace(ants="1,2,3,4,5,6,7,8", order=",".join(order), ant_x=None, zone_pos=None, ant_pos=None, robust=True, groups=None, ant_zone=None, nbr=False), [], set(labs.values()))
    items = v.items_of([normalise_ext(s) for s in scans_ext(prefix, window)], labs, cfg); K = len(order)
    rng = np.random.default_rng(10 + seed); tags = sorted({i[0] for i in items}); perm = rng.permutation(len(tags)); fold = {tags[j]: k % 16 for k, j in enumerate(perm)}
    out = {'base': np.zeros(4), 'extended': np.zeros(4)}
    for f in range(16):
        te = [i for i in items if fold[i[0]] == f]
        if not te: continue
        tr = [i for i in items if fold[i[0]] != f]; truth = {i[0]: i[3] for i in te}
        for name, ext in (('base', False), ('extended', True)):
            Xtr, ytr = design(tr, cfg, rng, True, ext); Xte, _ = design(te, cfg, None, False, ext); P = np.zeros((len(te), K))
            for mk in v.make_models().values():
                m = mk().fit(Xtr, ytr); p = m.predict_proba(Xte); cl = m.classes_ if hasattr(m, 'classes_') else m[-1].classes_
                for jx, c in enumerate(cl): P[:, int(c)] += p[:, jx] / 2
            out[name] += scores(te, P, truth)
    return dict(layout=layout, six=six, window=window, seed=seed, res={k: x.tolist() for k, x in out.items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--workers', type=int, default=14); a = ap.parse_args()
    jobs = [(l, six, w, s) for l in LAY for six in (False, True) for w in (0, 8) for s in range(a.seeds)]
    res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs)):
            res.append(r)
            if i % 6 == 0: print(f'{i + 1}/{len(jobs)}', flush=True)
    json.dump(res, open('extra_stats.json', 'w')); print('DONE')
