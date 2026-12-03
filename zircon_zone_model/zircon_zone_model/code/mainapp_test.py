"""Do the main app's feature ideas help the POC model?  (read-only look at rfid-v11 trkfeatures.py; nothing there is changed)
  python mainapp_test.py [--seeds 2] [--workers 16]
Groups added to the 260-feature POC model, hidden tag, random tag folds, four and six zones, all four layouts:
  wcl   : WCL coordinate = signal-weighted centroid of the antennas' zone positions along the car (exponents 30, 20, 10) + a read-weighted one
  share : per-zone share of the tag's reads, average power and peak power (linear power, summed over the zone's antennas) + margin of the best zone
  rank  : each antenna's rank among the antennas that heard the tag, gaps top1-top3 and top1-top5, number heard
  sig   : zone signature table learned from the TRAINING tags of each fold only: per zone and antenna the mean/spread of (peak - loudest peak) and of the read share;
          each tag is scored against every zone's table (capped Gaussian log-likelihood) -> match minus best, rank, share per zone (as in the main app's local features)
Variants: base, +wcl, +share, +rank, +sig, +all four."""
import argparse, json, math, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "1")
import zone_scorer as Z
import zircon_v3 as v
from verify_all import D, scores

SIG_UNHEARD = -40.0; SIG_CAP = 9.0; SIG_FLOOR = (3.0, 0.03); SIG_PRIOR = ((-40.0, 10.0), (0.0, 0.1)); SIG_MIN = 3
GROUPS = ['wcl', 'share', 'rank', 'sig']


def reads_vec(rs):
    """per antenna: (peak or None, avg, seen)"""
    return rs


def base_extras(rs, azone, K):
    """wcl, share, rank blocks (no training needed). rs: list over 8 antennas of dict/None; azone: zone index of each antenna (-1 none)"""
    heard = [(i, r) for i, r in enumerate(rs) if r and azone[i] >= 0]
    out = {}
    pos = np.array([azone[i] for i, _ in heard], float) if heard else np.zeros(0)
    pk = np.array([r['peak'] for _, r in heard]) if heard else np.zeros(0)
    sn = np.array([r['seen'] for _, r in heard]) if heard else np.zeros(0)
    wc = []
    for e in (30.0, 20.0, 10.0):
        if len(pk): w = 10 ** (pk / e); wc.append(float((w * pos).sum() / w.sum()))
        else: wc.append((K - 1) / 2.0)
    wc.append(float((sn * pos).sum() / sn.sum()) if len(pk) and sn.sum() > 0 else (K - 1) / 2.0)
    out['wcl'] = wc
    sr = np.zeros(K); sa = np.zeros(K); sp = np.zeros(K)
    for i, r in heard:
        z = azone[i]; sr[z] += r['seen']; sp[z] += 10 ** (r['peak'] / 10.0); sa[z] += 10 ** (r['avg'] / 10.0)
    for a in (sr, sa, sp):
        t = a.sum()
        if t > 0: a /= t
    am = np.sort(sr + sa + sp)[::-1]
    out['share'] = list(sr) + list(sa) + list(sp) + [float(am[0] - am[1]) if K > 1 else 0.0]
    order = sorted(range(len(pk)), key=lambda j: -pk[j]); rank = {heard[j][0]: k for k, j in enumerate(order)}
    ps = sorted(pk, reverse=True)
    t1 = ps[0] if len(ps) else -100.0
    out['rank'] = [float(rank.get(i, 99)) for i in range(len(rs))] + [float(t1 - ps[2]) if len(ps) >= 3 else 0.0, float(t1 - ps[4]) if len(ps) >= 5 else 0.0, float(len(ps))]
    return out


def sig_vector(rs):
    heard = [r for r in rs if r]
    top = max([r['peak'] for r in heard], default=None); tot = float(sum(r['seen'] for r in heard))
    if top is None: return None
    return np.array([(r['peak'] - top) if r else SIG_UNHEARD for r in rs] + [(r['seen'] / tot) if r else 0.0 for r in rs], float)


def sig_table(items_clean, cfg_ants, K):
    """per zone: mean and spread of the signature vector over the training tags of the zone"""
    a2 = 2 * len(cfg_ants); S = np.zeros((K, a2)); Q = np.zeros((K, a2)); N = np.zeros(K)
    for e, k, st, z in items_clean:
        s = sig_vector(v.reads_of(st, cfg_ants))
        if s is None: continue
        S[z] += s; Q[z] += s * s; N[z] += 1
    a = len(cfg_ants); pm = np.r_[np.full(a, SIG_PRIOR[0][0]), np.full(a, SIG_PRIOR[1][0])]; ps = np.r_[np.full(a, SIG_PRIOR[0][1]), np.full(a, SIG_PRIOR[1][1])]
    fl = np.r_[np.full(a, SIG_FLOOR[0]), np.full(a, SIG_FLOOR[1])]; mu = np.zeros((K, a2)); sd = np.zeros((K, a2)); known = N >= SIG_MIN
    for z in range(K):
        if known[z]: mu[z] = S[z] / N[z]; sd[z] = np.sqrt(np.maximum(Q[z] / N[z] - mu[z] ** 2, fl ** 2))
        else: mu[z] = pm; sd[z] = ps
    return mu, sd, known


def sig_feats(rs, tab, K):
    mu, sd, known = tab; s = sig_vector(rs)
    if s is None or known.sum() < 0.75 * K: return [0.0] * K + [0.0] * K + [1.0 / K] * K
    m = -0.5 * np.minimum(((s[None] - mu) / sd) ** 2, SIG_CAP).sum(1)
    m = np.where(known, m, np.median(m[known])); best = m.max(); rank = (-m).argsort(kind='stable').argsort().astype(float); p = np.exp((m - best) / 20.0); p /= p.sum()
    return list(m - best) + list(rank) + list(p)


def build_rows(items, cfg, azone, K, rng, aug, tab):
    """returns X_base, dict group -> matrix, y"""
    Xb, Y = [], []; ex = {g: [] for g in GROUPS}
    for e, k, st, z in items:
        for shift, jit in (v.augs(cfg) if aug else [(0.0, False)]):
            n = len(cfg.ants); j = None; drop = None
            if jit is True and rng is not None: j = rng.normal(0, 1.5, n)
            elif jit == 'spike' and rng is not None: j = np.zeros(n); j[rng.integers(n)] = rng.choice([-1.0, 1.0]) * rng.uniform(4, 9)
            elif jit == 'drop' and rng is not None: drop = int(rng.integers(n))
            rs = v.reads_of(st, cfg.ants, shift, j)
            if drop is not None: rs[drop] = None
            b = base_extras(rs, azone, K); Xb.append(v.feats(rs, cfg)); Y.append(z)
            ex['wcl'].append(b['wcl']); ex['share'].append(b['share']); ex['rank'].append(b['rank']); ex['sig'].append(sig_feats(rs, tab, K))
    return np.array(Xb, float), {g: np.array(x, float) for g, x in ex.items()}, np.array(Y)


VARIANTS = [('base', []), ('+wcl', ['wcl']), ('+share', ['share']), ('+rank', ['rank']), ('+sig', ['sig']), ('+all four', GROUPS)]


def job(a):
    d, six, seed = a
    c = Z.build(d, six); items = c['items']; cfg = c['cfg']; s = c['s']; order = c['order']; K = len(order)
    azone = [-1] * len(cfg.ants)
    for i, an in enumerate(cfg.ants):
        for zi, z in enumerate(order):
            if an in s.zants[z]: azone[i] = zi
    rng = np.random.default_rng(10 + seed); tags = sorted({i[0] for i in items}); perm = rng.permutation(len(tags)); fold = {tags[j]: k % 16 for k, j in enumerate(perm)}
    out = {name: np.zeros(4) for name, _ in VARIANTS}
    for f in range(16):
        te = [i for i in items if fold[i[0]] == f]
        if not te: continue
        tr = [i for i in items if fold[i[0]] != f]; truth = {i[0]: i[3] for i in te}; tab = sig_table(tr, cfg.ants, K)
        Xb, Xe, y = build_rows(tr, cfg, azone, K, rng, True, tab); Tb, Te, _ = build_rows(te, cfg, azone, K, None, False, tab)
        for name, gs in VARIANTS:
            Xtr = np.hstack([Xb] + [Xe[g] for g in gs]); Xte = np.hstack([Tb] + [Te[g] for g in gs]); P = np.zeros((len(Xte), K))
            for mk in v.make_models().values():
                m = mk().fit(Xtr, y); p = m.predict_proba(Xte); cl = m.classes_ if hasattr(m, 'classes_') else m[-1].classes_
                for jx, cc in enumerate(cl): P[:, int(cc)] += p[:, jx] / 2
            out[name] += scores(te, P, truth)
    return dict(d=d, six=six, seed=seed, res={k: x.tolist() for k, x in out.items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--workers', type=int, default=16); a = ap.parse_args()
    jobs = [(d, six, s) for d in D.values() for six in (False, True) for s in range(a.seeds)]
    res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs)): res.append(r); print(f'{i + 1}/{len(jobs)}', flush=True)
    json.dump(res, open('mainapp_test.json', 'w')); print('DONE')
