"""Audited accuracy of each antenna type alone, same protocol and same folds as verify_all.py (hidden tag, random tag folds per seed).
  python verify_sets.py [--seeds 3] [--workers 8]
Sets per layout: named type alone (ports 1,3,5,7: one antenna per zone) and lib alone (ports 2,4,6,8)."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "1")
import zone_scorer as Z
from verify_all import D, scores


def job(a):
    d, six, seed, which = a
    c = Z.build(d, six); items = c['items']; cj = c['cj']; rng = np.random.default_rng(10 + seed)
    ants = cj['setA']['ports'] if which == 'named' else cj['setB']['ports']
    cfg = Z.v.make_cfg(argparse.Namespace(ants=",".join(map(str, ants)), order=",".join(c['order']), ant_x=None, zone_pos=None, ant_pos=None, robust=len(ants) > 2, groups=None, ant_zone=None, nbr=False), [], set(c['labs'].values()))
    tags = sorted({i[0] for i in items}); order = rng.permutation(len(tags)); fold = {tags[j]: k % 16 for k, j in enumerate(order)}; out = np.zeros(4)
    for f in range(16):
        te = [i for i in items if fold[i[0]] == f]
        if not te: continue
        tr = [i for i in items if fold[i[0]] != f]; fl = Z.Flat(tr, cfg, rng); out += scores(te, fl.predict(te), {i[0]: i[3] for i in te})
    return dict(d=d, six=six, seed=seed, which=which, res=out.tolist())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--workers', type=int, default=8); a = ap.parse_args()
    jobs = [(d, six, s, w) for d in D.values() for six in (False, True) for s in range(a.seeds) for w in ('named', 'lib')]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(job, jobs))
    json.dump(res, open('verify_sets.json', 'w')); print('DONE')
