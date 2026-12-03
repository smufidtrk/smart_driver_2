"""Damage test by antenna set: is one antenna per zone enough?
  python damage_sets.py DIR [DIR ...] [--workers 4]
Flat model (HistGB + logistic) on all 8 antennas, on the named type alone (ports 1,3,5,7 = one per zone) and on lib alone (ports 2,4,6,8), hidden-tag, trained clean, tested on clean and damaged copies.
Same damage for every set; for 'one random antenna lost per tag' the lost antenna is chosen among the antennas the set actually uses."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zone_scorer as Z
import zone_scorer_hard as H
import zircon_v3 as v
from sklearn.model_selection import GroupKFold

SC = Z.SCEN + [n for n in H.HARD if n != 'clean']
LOST = 'each tag loses one random antenna'


def lost_raw(raw, ants, seed):
    rng = np.random.default_rng(seed); out = []
    for sc in raw:
        new = {}
        for e, d in sc.items():
            av = sorted(set(d) & set(ants)); drop = int(rng.choice(av)) if av else None
            nd = {a: r for a, r in d.items() if a != drop}
            if nd: new[e] = nd
        out.append(new)
    return out


def job(a):
    d, six = a
    c = Z.build(d, six); items = c['items']; tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); order = c['order']; cj = c['cj']; labs = c['labs']
    sets = {'all 8 antennas': list(range(1, 9)), 'named type alone': cj['setA']['ports'], 'lib alone': cj['setB']['ports']}
    cfgs = {n: v.make_cfg(argparse.Namespace(ants=",".join(map(str, x)), order=",".join(order), ant_x=None, zone_pos=None, ant_pos=None, robust=len(x) > 2, groups=None, ant_zone=None, nbr=False), [], set(labs.values())) for n, x in sets.items()}
    scen = {}
    for k, name in enumerate(SC):
        if name == LOST: continue
        raw = c['raw'] if name == 'clean' else (Z.perturb(c['raw'], name, 300 + k) if name in Z.SCEN else H.hurt(c['raw'], name, 500 + k))
        scen[name] = {(it[0], it[1]): it for it in v.items_of([v.normalise_scan(r) for r in raw], labs, c['cfg'])}
    lost = {n: {(it[0], it[1]): it for it in v.items_of([v.normalise_scan(r) for r in lost_raw(c['raw'], x, 777)], labs, c['cfg'])} for n, x in sets.items()}
    hit = {n: {s: 0 for s in SC} for n in sets}; tot = 0; rng = np.random.default_rng(100)
    for tr, te in GroupKFold(n_splits=16).split(tg, y, groups=tg):
        tri = [items[i] for i in tr]; tags = set(tg[te]); tot += len(tags); truth = {t: next(i[3] for i in items if i[0] == t) for t in tags}
        for n in sets:
            fl = Z.Flat(tri, cfgs[n], rng)
            for s in SC:
                dct = lost[n] if s == LOST else scen[s]; sub = [it for (e, k), it in dct.items() if e in tags]
                if not sub: continue
                P = fl.predict(sub); acc = {}
                for it, p in zip(sub, P): acc.setdefault(it[0], []).append(p)
                hit[n][s] += sum(int(np.argmax(np.mean(acc[t], 0)) == truth[t]) for t in tags if t in acc)
    return dict(d=d, six=six, hit=hit, tot=tot, sets=list(sets))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='+'); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    jobs = [(d, six) for d in a.dirs for six in (False, True)]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(job, jobs))
    json.dump(res, open('damage_sets.json', 'w'))
    pc = lambda x, n: f"{100 * x / n:.0f}%"
    for r in res:
        print(f"\n== {r['d']}, {'six zones' if r['six'] else 'four antenna zones'}, hidden tag ==\nscenario                           | " + " | ".join(f"{n:>16s}" for n in r['sets']))
        for s in SC: print(f"{s:34s} | " + " | ".join(f"{pc(r['hit'][n][s], r['tot']):>16s}" for n in r['sets']))
        dm = [s for s in SC if s != 'clean' and 'dead' not in s]
        print(f"{'average over damage cases*':34s} | " + " | ".join(f"{100 * np.mean([r['hit'][n][s] / r['tot'] for s in dm]):>15.0f}%" for n in r['sets']))
    print("*damage cases excluding the two dead-Zircon cases and clean")
    print('DONE')
