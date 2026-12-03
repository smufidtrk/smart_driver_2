"""Which model family? Same data, same folds, every model scored in one pass.
  python compare_models.py DIR [--seeds 2] [--workers 3] [--ants 1,2,3,4,5,6,7,8]
Models: HistGB alone, Logistic alone, NN alone (1 net), NN x3 (mean of 3 nets, different seeds), and combinations (HistGB+Logistic = current POC model, HistGB+NN3, HistGB+Logistic+NN3, NN3+Logistic).
NN = scikit-learn MLP (256-128, standardised input), a stand-in for the main app's TensorFlow MLP; no distillation from HistGB here.
Tests: hidden-tag (every tag hidden in turn, all runs), and fully blind (train two runs with 3/4 of the tags, test the third run on the other 1/4). Four zones with antennas and six zones."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zircon_v3 as v
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Z6 = ['FL', 'NL', 'L', 'R', 'NR', 'FR']
NAMES = ['HistGB', 'Logistic', 'NN (1 net)', 'NN x3', 'HistGB + Logistic (current)', 'HistGB + NN x3', 'HistGB + Logistic + NN x3', 'NN x3 + Logistic']


def nn(seed):
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-2, max_iter=400, early_stopping=False, random_state=seed))


def probs_all(Xtr, ytr, Xte, K):
    base = v.fit_predict(Xtr, ytr, Xte, K); out = {'HistGB': base['HistGB'], 'Logistic': base['Logistic']}; nets = []
    for s in range(3):
        m = nn(s).fit(Xtr, ytr); p = m.predict_proba(Xte); full = np.zeros((len(Xte), K))
        for j, c in enumerate(m.classes_): full[:, int(c)] = p[:, j]
        nets.append(full)
    n3 = np.mean(nets, 0)
    out.update({'NN (1 net)': nets[0], 'NN x3': n3, 'HistGB + Logistic (current)': (out['HistGB'] + out['Logistic']) / 2, 'HistGB + NN x3': (out['HistGB'] + n3) / 2,
                'HistGB + Logistic + NN x3': (out['HistGB'] + out['Logistic'] + n3) / 3, 'NN x3 + Logistic': (n3 + out['Logistic']) / 2})
    return out


def job(a):
    d, ants, six, mode, seed, held = a
    cj = json.load(open(os.path.join(d, 'config.json'))); runs = cj['runs']
    z4 = [z for z in Z6 if z in cj['with_antennas']]; order = Z6 if six else z4
    lab6 = v.load_layout(os.path.join(d, 'layout.json')); labs = lab6 if six else {e: z for e, z in lab6.items() if z in z4}
    scans = [v.normalise_scan(v.read_scan(os.path.join(d, f't{k}.jsonl'))) for k in range(1, runs + 1)]
    cfg = v.make_cfg(argparse.Namespace(ants=ants, order=",".join(order), ant_x=None, zone_pos=None, ant_pos=None, robust=len(ants.split(',')) > 2, groups=None, ant_zone=None, nbr=False), scans, set(labs.values()))
    items = v.items_of(scans, labs, cfg); rng = np.random.default_rng(9000 + seed); K = len(order)
    hit = {n: 0 for n in NAMES}; tot = 0
    if mode == 'hidden':
        tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items])
        for tr, te in GroupKFold(n_splits=min(16, len(set(tg)))).split(tg, y, groups=tg):
            Xtr, ytr = v.design([items[i] for i in tr], cfg, rng, True); Xte, _ = v.design([items[i] for i in te], cfg); P = probs_all(Xtr, ytr, Xte, K)
            for t in set(tg[te]):
                m = tg[te] == t; tot += 1
                for n in NAMES: hit[n] += int(np.argmax(P[n][m].mean(0)) == y[te][m][0])
    else:
        tags = sorted({i[0] for i in items}); byz = {}
        for t in tags: byz.setdefault(labs[t], []).append(t)
        fold = {}
        for z, ts in byz.items():
            for k, t in enumerate(list(rng.permutation(ts))): fold[t] = k % 4
        for f in range(4):
            tr = [i for i in items if i[1] != held and fold[i[0]] != f]; te = [i for i in items if i[1] == held and fold[i[0]] == f]
            if not te or len({i[3] for i in tr}) < K: continue
            Xtr, ytr = v.design(tr, cfg, rng, True); Xte, yte = v.design(te, cfg); P = probs_all(Xtr, ytr, Xte, K)
            for n in NAMES: hit[n] += int((P[n].argmax(1) == yte).sum())
            tot += len(te)
    return dict(six=six, mode=mode, seed=seed, held=held, hit=hit, tot=tot)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--workers', type=int, default=3); ap.add_argument('--ants', default='1,2,3,4,5,6,7,8')
    a = ap.parse_args(); runs = json.load(open(os.path.join(a.dir, 'config.json')))['runs']
    jobs = [(a.dir, a.ants, six, 'hidden', s, 0) for six in (False, True) for s in range(a.seeds)] + [(a.dir, a.ants, six, 'blind', s, h) for six in (False, True) for s in range(a.seeds) for h in range(runs)]
    res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, r in enumerate(ex.map(job, jobs)):
            res.append(r); print(f"{k + 1}/{len(jobs)}", flush=True)
    json.dump(res, open(os.path.join(a.dir, 'model_compare.json'), 'w'))
    print(f"\n{'model':32s} | hidden-tag 4 zones | hidden-tag 6 zones | blind 4 zones | blind 6 zones")
    for n in NAMES:
        row = []
        for mode in ('hidden', 'blind'):
            for six in (False, True):
                rs = [r for r in res if r['mode'] == mode and r['six'] == six]; row.append(f"{100 * sum(r['hit'][n] for r in rs) / sum(r['tot'] for r in rs):.1f}%")
        print(f"{n:32s} | {row[0]:>18s} | {row[1]:>18s} | {row[2]:>13s} | {row[3]:>13s}")
    print('DONE')
