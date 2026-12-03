"""Per-tag fully blind results for all 47 tags (six zones) in the four layouts.
  python verify_tags.py [--seeds 5] [--workers 6]
Protocol (same as the fully blind test): hold out one run; train on the other two runs using only 3/4 of the tags; test the held-out run on the other 1/4 of the tags (4 tag folds, random per seed).
Every tag is therefore tested in each of the 3 runs for each seed, never having been seen in training. Writes verify_tags.json: one record per (layout, tag, run, seed) with the zone named."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "1")
import zone_scorer as Z
from verify_all import D


def job(a):
    d, held, seed = a
    c = Z.build(d, True); items = c['items']; K = len(c['order']); rng = np.random.default_rng(500 + seed)
    tags = sorted({i[0] for i in items}); byz = {}
    for t in tags: byz.setdefault(c['labs'][t], []).append(t)
    fold = {}
    for z, ts in byz.items():
        for k, t in enumerate(list(rng.permutation(ts))): fold[t] = k % 4
    recs = []
    for f in range(4):
        tr = [i for i in items if i[1] != held and fold[i[0]] != f]; te = [i for i in items if i[1] == held and fold[i[0]] == f]
        if not te or len({i[3] for i in tr}) < K: continue
        P = Z.Flat(tr, c['cfg'], rng).predict(te)
        for it, p in zip(te, P): recs.append(dict(d=d, tag=it[0][-4:], run=held, seed=seed, true=c['order'][it[3]], pred=c['order'][int(np.argmax(p))], conf=float(np.max(p))))
    return recs


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
    jobs = [(d, h, s) for d in D.values() for h in range(3) for s in range(a.seeds)]; out = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(job, jobs): out += r
    json.dump(out, open('verify_tags.json', 'w')); print('DONE', len(out))
