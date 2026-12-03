"""Damage test: does swapping logistic for a neural network (HistGB + NN) cost robustness?
  python damage_nn.py DIR [DIR ...] [--workers 4]
Flat model on all 8 antennas, hidden-tag, trained on clean data, tested on clean and damaged copies (same damage for every model).
Models: loudest-zone rule, HistGB alone, HistGB + logistic (current), HistGB + NN x3, NN x3 alone. NN = scikit-learn MLP (256-128) stand-in for the main app's network."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zone_scorer as Z
import zone_scorer_hard as H
import zircon_v3 as v
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SC = Z.SCEN + [n for n in H.HARD if n != 'clean']
MODELS = ['rule', 'HistGB', 'HistGB + Logistic (current)', 'HistGB + NN x3', 'NN x3']


def nn(seed):
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-2, max_iter=400, early_stopping=False, random_state=seed))


def fit(X, y):
    m = v.make_models(); return dict(h=m['HistGB']().fit(X, y), l=m['Logistic']().fit(X, y), n=[nn(s).fit(X, y) for s in range(3)])


def proba(m, X, K):
    out = np.zeros((len(X), K)); cl = m.classes_ if hasattr(m, 'classes_') else m[-1].classes_; p = m.predict_proba(X)
    for j, c in enumerate(cl): out[:, int(c)] = p[:, j]
    return out


def predict(F, X, K):
    h, l = proba(F['h'], X, K), proba(F['l'], X, K); n3 = np.mean([proba(m, X, K) for m in F['n']], 0)
    return {'HistGB': h, 'HistGB + Logistic (current)': (h + l) / 2, 'HistGB + NN x3': (h + n3) / 2, 'NN x3': n3}


def job(a):
    d, six = a
    c = Z.build(d, six); items = c['items']; tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); s = c['s']; cfg = c['cfg']; K = len(c['order']); scen = {}
    for k, name in enumerate(SC):
        raw = c['raw'] if name == 'clean' else (Z.perturb(c['raw'], name, 300 + k) if name in Z.SCEN else H.hurt(c['raw'], name, 500 + k))
        scen[name] = {(it[0], it[1]): it for it in v.items_of([v.normalise_scan(r) for r in raw], c['labs'], cfg)}
    hit = {m: {n: 0 for n in SC} for m in MODELS}; tot = 0; rng = np.random.default_rng(100)
    for tr, te in GroupKFold(n_splits=16).split(tg, y, groups=tg):
        tri = [items[i] for i in tr]; tags = set(tg[te]); Xtr, ytr = v.design(tri, cfg, rng, True); F = fit(Xtr, ytr); tot += len(tags)
        truth = {t: next(i[3] for i in items if i[0] == t) for t in tags}
        for n, dct in scen.items():
            sub = [it for (e, k), it in dct.items() if e in tags]
            if not sub: continue
            X, _ = v.design(sub, cfg); P = predict(F, X, K); P['rule'] = Z.rule_predict(sub, s)
            for m in MODELS:
                acc = {}
                for it, p in zip(sub, P[m]): acc.setdefault(it[0], []).append(p)
                hit[m][n] += sum(int(np.argmax(np.mean(acc[t], 0)) == truth[t]) for t in tags if t in acc)
    return dict(d=d, six=six, hit=hit, tot=tot)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='+'); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    jobs = [(d, six) for d in a.dirs for six in (False, True)]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex: res = list(ex.map(job, jobs))
    json.dump(res, open('damage_nn.json', 'w'))
    pc = lambda x, n: f"{100 * x / n:.0f}%"
    for r in res:
        print(f"\n== {r['d']}, {'six zones' if r['six'] else 'four antenna zones'}, hidden tag ==")
        print(f"{'scenario':34s} | " + " | ".join(f"{m[:26]:>26s}" for m in MODELS))
        for n in SC: print(f"{n:34s} | " + " | ".join(f"{pc(r['hit'][m][n], r['tot']):>26s}" for m in MODELS))
        dm = [n for n in SC if n != 'clean' and not n.endswith('dead (ants 1-4)') and not n.endswith('dead (ants 5-8)')]
        print(f"{'average over damage cases*':34s} | " + " | ".join(f"{100 * np.mean([r['hit'][m][n] / r['tot'] for n in dm]):>25.0f}%" for m in MODELS))
    print("*damage cases excluding the two dead-Zircon cases and clean")
    print('DONE')
