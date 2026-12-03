"""Which feature groups matter when readings are damaged?
  python feature_damage.py DIR [DIR ...] [--workers 3]
Flat model (HistGB + logistic, 8 antennas), hidden tag, trained clean. For every feature group: accuracy with the group removed and with only that group, on clean data and on damaged copies (reflections, rotation, strong reflections, reflections + rotation, orientation-like noise, one antenna lost per tag)."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zone_scorer as Z, zone_scorer_hard as H, zircon_v3 as v
from feature_blocks import BLOCKS
from sklearn.model_selection import GroupKFold

SC = ['clean', 'reflections', 'rotation', 'strong reflections', 'reflections + rotation', 'orientation-like noise', 'each tag loses one random antenna']


def job(a):
    d, six = a
    c = Z.build(d, six); items = c['items']; cfg = c['cfg']; names = cfg.names; K = len(c['order']); tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); scen = {}
    for k, name in enumerate(SC):
        raw = c['raw'] if name == 'clean' else (Z.perturb(c['raw'], name, 300 + k) if name in Z.SCEN else H.hurt(c['raw'], name, 500 + k))
        scen[name] = {(it[0], it[1]): it for it in v.items_of([v.normalise_scan(r) for r in raw], c['labs'], cfg)}
    configs = [('all', None)] + [(m, b) for b in BLOCKS for m in ('drop', 'keep')]
    masks = {}
    for m, b in configs:
        if b is None: masks[(m, b)] = np.ones(len(names), bool)
        else:
            g = np.array([BLOCKS[b](n) for n in names]); masks[(m, b)] = ~g if m == 'drop' else g
    hit = {cb: {n: 0 for n in SC} for cb in configs}; tot = 0; rng = np.random.default_rng(40)
    for tr, te in GroupKFold(n_splits=16).split(tg, y, groups=tg):
        tags = set(tg[te]); tot += len(tags); Xtr, ytr = v.design([items[i] for i in tr], cfg, rng, True); truth = {t: next(i[3] for i in items if i[0] == t) for t in tags}
        Xs = {}
        for n, dct in scen.items():
            sub = [it for (e, k), it in dct.items() if e in tags]
            if sub: Xs[n] = (sub, v.design(sub, cfg)[0])
        for cb in configs:
            keep = masks[cb]; models = [mk().fit(Xtr[:, keep], ytr) for mk in v.make_models().values()]
            for n, (sub, X) in Xs.items():
                P = np.zeros((len(X), K))
                for mm in models:
                    p = mm.predict_proba(X[:, keep]); cl = mm.classes_ if hasattr(mm, 'classes_') else mm[-1].classes_
                    for j, cc in enumerate(cl): P[:, int(cc)] += p[:, j] / 2
                acc = {}
                for it, p in zip(sub, P): acc.setdefault(it[0], []).append(p)
                hit[cb][n] += sum(int(np.argmax(np.mean(acc[t], 0)) == truth[t]) for t in tags if t in acc)
    return dict(d=d, six=six, tot=tot, res={f"{m}|{b}": hit[(m, b)] for m, b in configs})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='+'); ap.add_argument('--workers', type=int, default=3); a = ap.parse_args()
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(job, [(d, six) for d in a.dirs for six in (False, True)]))
    json.dump(res, open('feature_damage.json', 'w'))
    dm = [n for n in SC if n != 'clean']
    for r in res:
        print(f"\n== {r['d']}, {'six zones' if r['six'] else 'four zones'} ==\n{'group':54s} | drop: clean  damage-avg | only: clean  damage-avg")
        f = lambda key: (100 * r['res'][key]['clean'] / r['tot'], 100 * np.mean([r['res'][key][n] / r['tot'] for n in dm]))
        a0 = f('all|None'); print(f"{'ALL FEATURES':54s} |       {a0[0]:4.0f}   {a0[1]:4.0f}")
        for b in BLOCKS:
            d_, k_ = f(f'drop|{b}'), f(f'keep|{b}'); print(f"{b:54s} |       {d_[0]:4.0f}   {d_[1]:4.0f}  |       {k_[0]:4.0f}   {k_[1]:4.0f}")
    print('DONE')
