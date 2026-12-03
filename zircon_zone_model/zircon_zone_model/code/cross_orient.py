"""Tag-orientation (or any changed-condition) test mode.
  python cross_orient.py flat=data_x_flat upright=data_x_upright rot90=data_x_rot90 [--seeds 1] [--out cross_orient.json]
Each NAME=DIR is a recording of the same tags and layout in one condition (made with prep_layout.py). Tests, for four and six zones:
  A -> B           train on every run of one condition, test on every run of another (same tags, changed orientation)
  A -> B, new tags train on 3/4 of the tags, test on the other 1/4 in the other condition (changed orientation AND unseen tags)
  leave one out    train on all other conditions, test on the one left out (needs 3+ conditions)
  pooled           hidden-tag test with every condition in training (does mixing orientations help?)
Models: rule (loudest zone), flat (HistGB + logistic, current), flat+orient-aug (same, trained with extra orientation-like copies: per-antenna offsets, a per-tag shift, 15% lost antennas)."""
import argparse, itertools, json, math, os
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zone_scorer as Z
import zircon_v3 as v
from sklearn.model_selection import GroupKFold

MODELS = ['rule', 'flat', 'flat+orient-aug']


def orient_design(items, cfg, rng, copies=3, sig_a=4.0, sig_t=3.0, p_lost=0.15):
    X, y = [], []
    for e, k, st, z in items:
        for _ in range(copies):
            n = len(cfg.ants); off = rng.normal(0, sig_a, n); common = rng.normal(0, sig_t); rs = v.reads_of(st, cfg.ants, common, off)
            for i, r in enumerate(rs):
                if r is None: continue
                if rng.random() < p_lost: rs[i] = None; continue
                r['seen'] = max(1.0, r['seen'] * float(np.clip(math.exp(0.1 * (common + off[i])), 0.3, 2.0)))
            X.append(v.feats(rs, cfg)); y.append(z)
    return np.array(X, float), np.array(y)


class Flat:
    def __init__(self, items, cfg, rng, orient=False):
        self.cfg = cfg; self.K = cfg.nz; X, y = v.design(items, cfg, rng, True)
        if orient:
            Xo, yo = orient_design(items, cfg, rng); X = np.vstack([X, Xo]); y = np.concatenate([y, yo])
        self.m = [mk().fit(X, y) for mk in v.make_models().values()]

    def predict(self, items):
        X, _ = v.design(items, self.cfg); out = np.zeros((len(items), self.K))
        for m in self.m:
            p = m.predict_proba(X); cl = m.classes_ if hasattr(m, 'classes_') else m[-1].classes_
            for j, c in enumerate(cl): out[:, int(c)] += p[:, j] / len(self.m)
        return out


def tag_hits(sub, P, truth):
    acc = {}
    for it, p in zip(sub, P): acc.setdefault(it[0], []).append(p)
    return sum(int(np.argmax(np.mean(acc[t], 0)) == truth[t]) for t in truth if t in acc), len(truth)


def evaluate(train, test, c0, s, seeds, newtags):
    """train: list of item lists (one per condition); test: item list. Returns {model: (hits, total)} over tags."""
    out = {m: [0, 0] for m in MODELS}; truth = {i[0]: i[3] for i in test}
    for sd in range(seeds):
        rng = np.random.default_rng(1000 + sd)
        if not newtags:
            tri = [i for t in train for i in t]; fits = {'flat': Flat(tri, c0['cfg'], rng), 'flat+orient-aug': Flat(tri, c0['cfg'], rng, True)}
            P = {m: f.predict(test) for m, f in fits.items()}; P['rule'] = Z.rule_predict(test, s)
            for m in MODELS: h, n = tag_hits(test, P[m], truth); out[m][0] += h / seeds; out[m][1] += n / seeds
        else:
            tags = sorted(truth); byz = {}
            for t in tags: byz.setdefault(truth[t], []).append(t)
            fold = {}
            for z, ts in byz.items():
                for k, t in enumerate(list(rng.permutation(ts))): fold[t] = k % 4
            for f in range(4):
                tri = [i for t in train for i in t if i[0] in fold and fold[i[0]] != f]; te = [i for i in test if fold[i[0]] == f]
                if not te or len({i[3] for i in tri}) < c0['cfg'].nz: continue
                tt = {i[0]: i[3] for i in te}; fits = {'flat': Flat(tri, c0['cfg'], rng), 'flat+orient-aug': Flat(tri, c0['cfg'], rng, True)}
                P = {m: fl.predict(te) for m, fl in fits.items()}; P['rule'] = Z.rule_predict(te, s)
                for m in MODELS: h, n = tag_hits(te, P[m], tt); out[m][0] += h / seeds; out[m][1] += n / seeds
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('conds', nargs='+', help='NAME=DIR'); ap.add_argument('--seeds', type=int, default=1); ap.add_argument('--out', default='cross_orient.json'); ap.add_argument('--four-only', action='store_true'); a = ap.parse_args()
    conds = dict(x.split('=', 1) for x in a.conds); names = list(conds); res = []
    for six in ((False,) if a.four_only else (False, True)):
        built = {n: Z.build(d, six) for n, d in conds.items()}; c0 = built[names[0]]; s = c0['s']
        rows = []
        for t in names:
            others = [n for n in names if n != t]
            for tr in [[o] for o in others] + ([others] if len(others) > 1 else []):
                for newtags in (False, True):
                    r = evaluate([built[o]['items'] for o in tr], built[t]['items'], c0, s, a.seeds, newtags)
                    rows.append(dict(six=six, train='+'.join(tr), test=t, newtags=newtags, res=r)); print(f"{'6z' if six else '4z'} train {'+'.join(tr):28s} -> test {t:10s} {'new tags' if newtags else 'same tags'}: " + " | ".join(f"{m} {100 * r[m][0] / max(r[m][1], 1):.0f}%" for m in MODELS), flush=True)
        allt = [built[n]['items'] for n in names]; items = [i for t in allt for i in t]; tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); hit = {m: 0 for m in MODELS}; tot = 0; rng = np.random.default_rng(5)
        for tr, te in GroupKFold(n_splits=16).split(tg, y, groups=tg):
            tri = [items[i] for i in tr]; tags = set(tg[te]); truth = {t: next(i[3] for i in items if i[0] == t) for t in tags}; sub = [items[i] for i in te]; tot += len(tags)
            P = {'flat': Flat(tri, c0['cfg'], rng).predict(sub), 'flat+orient-aug': Flat(tri, c0['cfg'], rng, True).predict(sub), 'rule': Z.rule_predict(sub, s)}
            for m in MODELS: hit[m] += tag_hits(sub, P[m], truth)[0]
        print(f"{'6z' if six else '4z'} pooled (all conditions in training), hidden tag: " + " | ".join(f"{m} {100 * hit[m] / tot:.0f}%" for m in MODELS), flush=True)
        rows.append(dict(six=six, train='pooled', test='hidden tag', newtags=True, res={m: [hit[m], tot] for m in MODELS})); res += rows
    json.dump(res, open(a.out, 'w'), indent=1); print('DONE')


if __name__ == '__main__':
    main()
