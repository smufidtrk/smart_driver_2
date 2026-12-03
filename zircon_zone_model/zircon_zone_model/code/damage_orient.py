"""Does orientation-style training help? flat vs flat+orient-aug under the same damaged readings, hidden tag.
  python damage_orient.py DIR [DIR ...] [--workers 4]
Note: the orient-aug copies use milder offsets (4 dB per antenna, 3 dB per tag, 15% lost) than the 'rotation' damage (6 dB, 4 dB, 25% lost), but the same kind, so a gain here is an upper bound on the real gain."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zone_scorer as Z, zone_scorer_hard as H, zircon_v3 as v
import cross_orient as CO
from sklearn.model_selection import GroupKFold
SC = Z.SCEN + [n for n in H.HARD if n != 'clean']
MODELS = ['rule', 'flat', 'flat+orient-aug']

def job(a):
    d, six = a
    c = Z.build(d, six); items = c['items']; tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); s = c['s']; scen = {}
    for k, name in enumerate(SC):
        raw = c['raw'] if name == 'clean' else (Z.perturb(c['raw'], name, 300 + k) if name in Z.SCEN else H.hurt(c['raw'], name, 500 + k))
        scen[name] = {(it[0], it[1]): it for it in v.items_of([v.normalise_scan(r) for r in raw], c['labs'], c['cfg'])}
    hit = {m: {n: 0 for n in SC} for m in MODELS}; tot = 0; rng = np.random.default_rng(100)
    for tr, te in GroupKFold(n_splits=16).split(tg, y, groups=tg):
        tri = [items[i] for i in tr]; tags = set(tg[te]); tot += len(tags); truth = {t: next(i[3] for i in items if i[0] == t) for t in tags}
        fits = {'flat': CO.Flat(tri, c['cfg'], rng), 'flat+orient-aug': CO.Flat(tri, c['cfg'], rng, True)}
        for n, dct in scen.items():
            sub = [it for (e, k), it in dct.items() if e in tags]
            if not sub: continue
            P = {m: f.predict(sub) for m, f in fits.items()}; P['rule'] = Z.rule_predict(sub, s)
            for m in MODELS: hit[m][n] += CO.tag_hits(sub, P[m], truth)[0]
    return dict(d=d, six=six, hit=hit, tot=tot)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='+'); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(job, [(d, six) for d in a.dirs for six in (False, True)]))
    json.dump(res, open('damage_orient.json', 'w')); pc = lambda x, n: f"{100 * x / n:.0f}%"
    for r in res:
        print(f"\n== {r['d']}, {'six zones' if r['six'] else 'four antenna zones'} ==\nscenario | rule | flat | flat+orient-aug")
        for n in SC: print(f"{n} | " + " | ".join(pc(r['hit'][m][n], r['tot']) for m in MODELS))
        dm = [n for n in SC if n != 'clean' and 'dead' not in n]
        print("AVERAGE damage cases | " + " | ".join(f"{100 * np.mean([r['hit'][m][n] / r['tot'] for n in dm]):.0f}%" for m in MODELS))
    print('DONE')
