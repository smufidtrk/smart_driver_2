"""Zero-shot test of the layout-adaptive model: train on three layouts, test on the fourth (tags held out too), under several different structures.
  python eval_adaptive.py [--seeds 2] [--workers 16] [--w 1]
Test structures built from the held-out recording: its native 6 zones (far zones have no antenna), only the 4 zones that have antennas, 3 zones, one antenna per zone (named type, lib), and the middle zone dead.
The model never sees the held-out layout's antennas or tags. Compared with the loudest-zone rule on the same structure."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "1")
import zone_scorer as Z
from adaptive_model import AdaptiveModel, Structure, rule_zone
from verify_all import D

NAMES = list(D)


def load(d):
    c = Z.build(d, True); s = c['s']; order = c['order']
    items = [(it[0], it[1], it[2], order[it[3]]) for it in c['items']]
    return dict(items=items, struct=Structure(order, {z: s.zants[z] for z in order}), name=d)


def test_structs(base):
    """list of (label, structure, zone-names-evaluated)"""
    z = base.zones; ant = [x for x in z if base.zants[x]]; out = []
    out.append(('native, all 6 zones (47 tags)', base, z))
    s4 = Structure(ant, {k: base.zants[k] for k in ant}); out.append(('only the 4 zones with antennas (32 tags)', s4, ant))
    s3 = Structure(ant[:3], {k: base.zants[k] for k in ant[:3]}); out.append(('3 zones with antennas (24 tags)', s3, ant[:3]))
    out.append(('one antenna per zone, named type (4 zones)', Structure(ant, {k: base.zants[k][:1] for k in ant}), ant))
    out.append(('one antenna per zone, lib (4 zones)', Structure(ant, {k: base.zants[k][1:2] for k in ant}), ant))
    dead = {k: (vv if k != ant[1] else []) for k, vv in s4.zants.items()}; out.append(('4 zones, the second zone has no antenna', Structure(ant, dead), ant))
    return out


def job(a):
    test_d, seed, W = a
    data = {d: load(d) for d in D.values()}; T = data[test_d]; rng = np.random.default_rng(300 + seed)
    tags = sorted({i[0] for i in T['items']}); byz = {}
    for t in tags: byz.setdefault(next(i[3] for i in T['items'] if i[0] == t), []).append(t)
    fold = {}
    for z, ts in byz.items():
        for k, t in enumerate(list(rng.permutation(ts))): fold[t] = k % 4
    res = {}
    for f in range(4):
        train = [dict(items=[i for i in ds['items'] if fold.get(i[0], -1) != f and i[0] in fold], struct=ds['struct']) for d, ds in data.items() if d != test_d]
        m = AdaptiveModel(W=W).fit(train, rng); te_all = [i for i in T['items'] if fold[i[0]] == f]
        for label, st, zs in test_structs_cached(T['struct']):
            te = [i for i in te_all if i[3] in zs]
            if not te: continue
            idx = {z: i for i, z in enumerate(st.zones)}; y = np.array([idx[i[3]] for i in te]); P = m.predict_proba(te, st)
            rz = np.array([(-1 if (r := rule_zone(i[2], st)) is None else r) for i in te])
            x = res.setdefault(label, np.zeros(4)); x += [int((P.argmax(1) == y).sum()), int((rz == y).sum()), len(te), 0]
    return dict(test=test_d, seed=seed, res={k: x.tolist() for k, x in res.items()})


_cache = {}
def test_structs_cached(base):
    k = id(base)
    if k not in _cache: _cache[k] = test_structs(base)
    return _cache[k]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--workers', type=int, default=16); ap.add_argument('--w', type=int, default=1); a = ap.parse_args()
    jobs = [(d, s, a.w) for d in D.values() for s in range(a.seeds)]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(job, jobs))
    json.dump(res, open(f'eval_adaptive_w{a.w}.json', 'w'))
    labels = list(res[0]['res'])
    print(f"\nZERO-SHOT: trained on the other three layouts, tested on the fourth (new tags), window W={a.w}; per scan; adaptive model | loudest-zone rule")
    print(f"{'structure':44s} | " + ' | '.join(f'{n[:12]:>13s}' for n in D) + ' | AVERAGE')
    for lab in labels:
        cells = []; av = []; rv = []
        for d in D.values():
            rs = [r['res'][lab] for r in res if r['test'] == d and lab in r['res']]; ok = sum(x[0] for x in rs); rl = sum(x[1] for x in rs); n = sum(x[2] for x in rs)
            cells.append(f'{100 * ok / n:4.0f}% | {100 * rl / n:3.0f}%'); av.append(ok / n); rv.append(rl / n)
        print(f"{lab:44s} | " + ' | '.join(f'{c:>13s}' for c in cells) + f' | {100 * np.mean(av):4.0f}% | {100 * np.mean(rv):3.0f}%')
    print('DONE')
