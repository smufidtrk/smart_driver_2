"""Hard-case test: does the model beat the simple rule when reflections and tag rotation are strong?
  python zone_scorer_hard.py DIR [--seeds 1]
Trained on clean data (with the usual light augmentation), tested hidden-tag on damaged copies of the same data:
  reflections  : 40% of tag-antenna readings get a +-6..12 dB reflection error
  rotation     : each tag-antenna reading gets N(0,6) dB, each tag a common N(0,4) dB, 25% of readings lost, reads scale with level
  both         : reflections and rotation together
  strong refl. : 70% of readings get a +-8..15 dB reflection error
Models: rule (loudest zone), flat (current), scorer, scorer+rule."""
import argparse, json, math, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zone_scorer as Z
import zircon_v3 as v
from sklearn.model_selection import GroupKFold

HARD = ['clean', 'reflections', 'rotation', 'reflections + rotation', 'strong reflections']


def hurt(raw, kind, seed):
    rng = np.random.default_rng(seed); out = []
    for sc in raw:
        new = {}
        for e, d in sc.items():
            tag = rng.normal(0, 4); nd = {}
            for a, r in d.items():
                dp, sm = 0.0, 1.0
                if kind in ('reflections', 'reflections + rotation') and rng.random() < 0.4: dp += rng.choice([-1, 1]) * rng.uniform(6, 12)
                if kind == 'strong reflections' and rng.random() < 0.7: dp += rng.choice([-1, 1]) * rng.uniform(8, 15)
                if kind in ('rotation', 'reflections + rotation'):
                    if rng.random() < 0.25: continue
                    dp += rng.normal(0, 6) + tag
                sm = float(np.clip(math.exp(0.1 * dp), 0.3, 2.0)) if dp else 1.0
                nd[a] = dict(seen=max(1.0, round(r['seen'] * sm)), peak=r['peak'] + dp, med=r['med'] + dp, avg=r['avg'] + dp, std=r['std'])
            if nd: new[e] = nd
        out.append(new)
    return out


def job(a):
    d, six, seeds = a
    c = Z.build(d, six); items = c['items']; tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); s = c['s']
    scen = {}
    for k, name in enumerate(HARD):
        raw = c['raw'] if name == 'clean' else hurt(c['raw'], name, 500 + k)
        scen[name] = {(it[0], it[1]): it for it in v.items_of([v.normalise_scan(r) for r in raw], c['labs'], c['cfg'])}
    ms = ('rule', 'flat', 'scorer', 'scorer+rule'); hit = {m: {n: 0 for n in HARD} for m in ms}; tot = 0
    for sd in range(seeds):
        rng = np.random.default_rng(300 + sd)
        for tr, te in GroupKFold(n_splits=16).split(tg, y, groups=tg):
            tri = [items[i] for i in tr]; tags = set(tg[te]); fl = Z.Flat(tri, c['cfg'], rng); sc = Z.Scorer(tri, s, rng); sx = Z.Scorer(tri, s, rng, extra=True); tot += len(tags)
            truth = {t: next(i[3] for i in items if i[0] == t) for t in tags}
            for n, dct in scen.items():
                sub = [it for (e, k), it in dct.items() if e in tags]
                for m, P in (('rule', Z.rule_predict(sub, s)), ('flat', fl.predict(sub)), ('scorer', sc.predict(sub)), ('scorer+rule', sx.predict(sub))):
                    acc = {}
                    for it, p in zip(sub, P): acc.setdefault(it[0], []).append(p)
                    hit[m][n] += sum(int(np.argmax(np.mean(acc[t], 0)) == truth[t]) for t in tags if t in acc)
    return dict(six=six, hit=hit, tot=tot)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--seeds', type=int, default=1); a = ap.parse_args()
    with cf.ProcessPoolExecutor(max_workers=2) as ex: res = list(ex.map(job, [(a.dir, False, a.seeds), (a.dir, True, a.seeds)]))
    json.dump(res, open(os.path.join(a.dir, 'zone_scorer_hard.json'), 'w'))
    pc = lambda x, n: f"{100 * x / n:.0f}%"
    for r in res:
        print(f"\n== {'six zones (47 tags)' if r['six'] else 'four antenna zones (32 tags)'}, hidden tag ==\nscenario                 |  rule   flat  scorer  scorer+rule")
        for n in HARD: print(f"{n:24s} | " + "  ".join(f"{pc(r['hit'][m][n], r['tot']):>6s}" for m in ('rule', 'flat', 'scorer', 'scorer+rule')))
    print('DONE')
