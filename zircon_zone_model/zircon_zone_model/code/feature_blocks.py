"""Which feature groups does the flat model actually use?
  python feature_blocks.py DIR [--workers 3]
For each group: accuracy with that group removed (drop one) and with only that group (keep one), hidden-tag, current model (HistGB + logistic), 8 antennas.
Six zones 2 seeds, four zones 1 seed. Differences of 1-3 points are noise."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zircon_v3 as v
import zone_scorer as Z
from sklearn.model_selection import GroupKFold

BLOCKS = {
    'peak level (pk, rel, top, mean)': lambda n: n.startswith(('pk_', 'rel_', 'top_peak', 'mean_peak')),
    'median and average level': lambda n: n.startswith(('med_', 'avg_')),
    'read counts and heard flags': lambda n: n.startswith(('seen_', 'heard_', 'tot_seen', 'n_heard')),
    'antenna-pair differences (peak, median, avg, reads)': lambda n: n.startswith(('dpk_', 'dmed_', 'davg_', 'dseen_')),
    'rule score (algo) and its pair differences': lambda n: n.startswith(('algo_', 'dalgo_')),
    'WCL shares (power and reads)': lambda n: n.startswith(('wclp_', 'wcls_')),
    'read spread (std) and its differences': lambda n: n.startswith(('std_', 'dstd_')),
    'spike indicator': lambda n: n.startswith('spk_'),
}


def job(a):
    d, six, seeds, mode, block = a
    c = Z.build(d, six); items = c['items']; cfg = c['cfg']; names = cfg.names; K = len(c['order'])
    if block is None: keep = np.ones(len(names), bool)
    else:
        m = np.array([BLOCKS[block](n) for n in names]); keep = ~m if mode == 'drop' else m
    tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); hit = 0; tot = 0
    for sd in range(seeds):
        rng = np.random.default_rng(40 + sd)
        for tr, te in GroupKFold(n_splits=16).split(tg, y, groups=tg):
            Xtr, ytr = v.design([items[i] for i in tr], cfg, rng, True); Xte, yte = v.design([items[i] for i in te], cfg)
            Xtr, Xte = Xtr[:, keep], Xte[:, keep]; P = np.zeros((len(Xte), K))
            for mk in v.make_models().values():
                mm = mk().fit(Xtr, ytr); p = mm.predict_proba(Xte); cl = mm.classes_ if hasattr(mm, 'classes_') else mm[-1].classes_
                for j, cc in enumerate(cl): P[:, int(cc)] += p[:, j] / 2
            for t in set(tg[te]):
                mask = tg[te] == t; hit += int(np.argmax(P[mask].mean(0)) == yte[mask][0]); tot += 1
    return dict(six=six, mode=mode, block=block, hit=hit, tot=tot, nfeat=int(keep.sum()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--workers', type=int, default=3); a = ap.parse_args()
    jobs = []
    for six, seeds in ((True, 2), (False, 1)):
        jobs.append((a.dir, six, seeds, 'drop', None))
        for b in BLOCKS:
            jobs += [(a.dir, six, seeds, 'drop', b), (a.dir, six, seeds, 'keep', b)]
    res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs)): res.append(r); print(f"{i + 1}/{len(jobs)}", flush=True)
    json.dump(res, open(os.path.join(a.dir, 'feature_blocks.json'), 'w'))
    pc = lambda r: f"{100 * r['hit'] / r['tot']:.0f}%"
    g = lambda six, mode, b: next(r for r in res if r['six'] == six and r['mode'] == mode and r['block'] == b)
    print(f"\nall features: 4 zones {pc(g(False, 'drop', None))}, 6 zones {pc(g(True, 'drop', None))}")
    print(f"\n{'group':55s} | drop it: 4z   6z | only it: 4z   6z | features")
    for b in BLOCKS:
        print(f"{b:55s} |       {pc(g(False, 'drop', b)):>4s} {pc(g(True, 'drop', b)):>4s} |       {pc(g(False, 'keep', b)):>4s} {pc(g(True, 'keep', b)):>4s} | {g(True, 'keep', b)['nfeat']}")
    print('DONE')
