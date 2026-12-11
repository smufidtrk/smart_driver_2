"""Zone-by-zone scorer (built to scale to many zones/antennas) against the current flat model.
  python zone_scorer.py DIR [--seeds 2] [--workers 3]
Scorer: for each tag, only zones near the loudest zone are candidates (cost does not grow with the car); each candidate is described by the same ~37 numbers
(its own two antennas, its left/right neighbour zones' antennas, differences, scan-wide level, rank) and ONE shared model (HistGB + logistic) says how likely that zone is. Zone number is not a feature.
Flat = the current model (every antenna and antenna pair is its own feature). Rule = the zone whose antennas hear the tag loudest.
Tests: hidden tag, fully blind (new run + new tags), unseen zone (train without that zone's tags, flat cannot do this), and robustness (trained on clean data, tested under damage)."""
import argparse, json, math, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zircon_v3 as v
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier as HGC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FLOOR = -100.0
Z6 = ['FL', 'NL', 'L', 'R', 'NR', 'FR']
SCEN = ['clean', 'power -6 dB, half the reads', 'power +5 dB, more reads', 'each antenna +-3 dB gain error', 'left Zircon dead (ants 1-4)', 'right Zircon dead (ants 5-8)',
        'each tag loses one random antenna', 'half the reads', 'orientation-like noise']


class S: pass


def struct(cj, order):
    s = S(); s.zones = order; az = {int(k): z for k, z in cj['antenna_zone'].items()}; A = set(cj['setA']['ports'])
    s.ants = sorted(az); s.zants = {z: [a for a in s.ants if az[a] == z] for z in order}
    s.slot = {z: {t: next((a for a in s.zants[z] if (a in A) == (t == 'A')), None) for t in 'AB'} for z in order}
    s.has = [bool(s.zants[z]) for z in order]; return s


def zone_rows(rs, s, extra=False):
    n = len(s.zones); pk = [r['peak'] if r else FLOOR for r in rs]; sn = [math.log2(r['seen'] + 1) if r else 0.0 for r in rs]; hd = [1.0 if r else 0.0 for r in rs]
    if extra:       # rule inputs: zone power sum (linear units, less sensitive to tag orientation), the rule's margin, and whether a zone's two antennas agree
        zp = [10 * math.log10(sum(10 ** (pk[a - 1] / 10.0) for a in s.zants[z] if rs[a - 1])) if any(rs[a - 1] for a in s.zants[z]) else FLOOR for z in s.zones]
        bestp = int(np.argmax(zp)) if max(zp) > FLOOR else None
        srt = sorted([max([pk[a - 1] for a in s.zants[z]] + [FLOOR]) for z in s.zones], reverse=True); margin = min((srt[0] - srt[1]) if (len(srt) > 1 and srt[1] > FLOOR) else (40.0 if srt[0] > FLOOR else 0.0), 40.0)
    sd = [r['std'] if r else 0.0 for r in rs]; sp = [(r['peak'] - r['med']) if r else 0.0 for r in rs]
    gmax = max(pk); zmax = [max([pk[a - 1] for a in s.zants[z]] + [FLOOR]) for z in s.zones]; zsn = [max([sn[a - 1] for a in s.zants[z]] + [0.0]) for z in s.zones]
    best = int(np.argmax(zmax)) if max(zmax) > FLOOR else None; cands = [i for i in range(n) if best is None or abs(i - best) <= 2]; tot = sum(sn); nh = sum(hd); rows = []
    for i in cands:
        f = []
        for t in 'AB':
            a = s.slot[s.zones[i]][t]
            f += [pk[a - 1], pk[a - 1] - gmax, sn[a - 1], 1.0, sd[a - 1], sp[a - 1]] if (a is not None and rs[a - 1]) else [FLOOR, -60.0, 0.0, 0.0, 0.0, 0.0]
        f += [zmax[i], (zmax[i] - gmax) if zmax[i] > FLOOR else -60.0, zsn[i]]
        for nb in (i - 1, i + 1):
            f += [1.0, zmax[nb], (zmax[nb] - gmax) if zmax[nb] > FLOOR else -60.0, zsn[nb], 1.0 if s.has[nb] else 0.0] if 0 <= nb < n else [0.0, FLOOR, -60.0, 0.0, 0.0]
        for nb in (i - 1, i + 1):
            f += [(zmax[i] - zmax[nb]) if (0 <= nb < n and zmax[i] > FLOOR and zmax[nb] > FLOOR) else 0.0]
        rank = 1 + sum(zmax[j] > zmax[i] for j in range(n))
        f += [gmax, nh, tot, float(rank), (zmax[i] - max(zmax)) if zmax[i] > FLOOR else -60.0, float(abs(i - best)) if best is not None else 0.0, 1.0 if i == best else 0.0, 1.0 if s.has[i] else 0.0, float(sum(0 <= j < n for j in (i - 1, i + 1)))]
        if extra:
            own = [a for a in s.zants[s.zones[i]] if rs[a - 1]]; sl = [s.slot[s.zones[i]][t] for t in 'AB']; both = all(a is not None and rs[a - 1] for a in sl)
            f += [zp[i], (zp[i] - max(zp)) if zp[i] > FLOOR else -60.0, float(1 + sum(zp[j] > zp[i] for j in range(n))), 1.0 if i == bestp else 0.0, 1.0 if best == bestp else 0.0, margin,
                  float(sum(pk[a - 1] >= gmax - 3.0 for a in own)), abs(pk[sl[0] - 1] - pk[sl[1] - 1]) if both else 0.0, 1.0 if both else 0.0]
            f += [(zp[nb] - zp[i]) if (0 <= nb < n and zp[i] > FLOOR and zp[nb] > FLOOR) else 0.0 for nb in (i - 1, i + 1)]
        rows.append(f)
    return cands, rows, best


def train_rows(items, s, rng, skip=None, extra=False):
    X, Y = [], []
    for e, k, st, z in items:
        for shift, jit in v.AUG + [(0.0, 'spike'), (0.0, 'spike'), (0.0, 'drop')]:
            n = len(s.ants); j = None; drop = None
            if jit is True: j = rng.normal(0, 1.5, n)
            elif jit == 'spike': j = np.zeros(n); j[rng.integers(n)] = rng.choice([-1.0, 1.0]) * rng.uniform(4, 9)
            elif jit == 'drop': drop = int(rng.integers(n))
            rs = v.reads_of(st, s.ants, shift, j)
            if drop is not None: rs[drop] = None
            cands, rows, _ = zone_rows(rs, s, extra)
            for c, f in zip(cands, rows):
                if skip is not None and c == skip: continue
                X.append(f); Y.append(int(c == z))
    return np.array(X, float), np.array(Y)


class Scorer:
    def __init__(self, items, s, rng, skip=None, extra=False):
        self.s = s; self.extra = extra; X, Y = train_rows(items, s, rng, skip, extra)
        self.h = HGC(max_iter=150, max_depth=3, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0, early_stopping=False, random_state=0).fit(X, Y)
        self.l = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(X, Y)

    def predict(self, items):
        K = len(self.s.zones); out = []
        for e, k, st, z in items:
            cands, rows, _ = zone_rows(v.reads_of(st, self.s.ants), self.s, self.extra); p = np.zeros(K)
            if cands:
                X = np.array(rows, float); pr = (self.h.predict_proba(X)[:, 1] + self.l.predict_proba(X)[:, 1]) / 2
                for c, q in zip(cands, pr): p[c] = q
            t = p.sum(); out.append(p / t if t > 0 else np.ones(K) / K)
        return np.array(out)


class Flat:
    def __init__(self, items, cfg, rng):
        self.cfg = cfg; self.K = cfg.nz; X, y = v.design(items, cfg, rng, True); self.m = [mk().fit(X, y) for mk in v.make_models().values()]

    def predict(self, items):
        X, _ = v.design(items, self.cfg); out = np.zeros((len(items), self.K))
        for m in self.m:
            p = m.predict_proba(X); cl = m.classes_ if hasattr(m, 'classes_') else m[-1].classes_
            for j, c in enumerate(cl): out[:, int(c)] += p[:, j] / len(self.m)
        return out


def rule_predict(items, s):
    K = len(s.zones); out = []
    for e, k, st, z in items:
        _, _, best = zone_rows(v.reads_of(st, s.ants), s); p = np.zeros(K)
        if best is None: p += 1.0 / K
        else: p[best] = 1.0
        out.append(p)
    return np.array(out)


def perturb(raw, kind, seed):
    rng = np.random.default_rng(seed); gain = {a: rng.uniform(-3, 3) for a in range(1, 9)}; out = []
    for sc in raw:
        new = {}
        for e, d in sc.items():
            tagoff = rng.normal(0, 3); lost = int(rng.integers(1, 9)); nd = {}
            for a, r in d.items():
                dp, sm = 0.0, 1.0
                if kind == 'power -6 dB, half the reads': dp, sm = -6.0, 0.5
                elif kind == 'power +5 dB, more reads': dp, sm = 5.0, 1.3
                elif kind == 'each antenna +-3 dB gain error': dp = gain[a]
                elif kind == 'left Zircon dead (ants 1-4)' and a <= 4: continue
                elif kind == 'right Zircon dead (ants 5-8)' and a >= 5: continue
                elif kind == 'each tag loses one random antenna' and a == lost: continue
                elif kind == 'half the reads': sm = 0.5
                elif kind == 'orientation-like noise':
                    if rng.random() < 0.15: continue
                    dp = rng.normal(0, 4) + tagoff; sm = float(np.clip(math.exp(0.1 * dp), 0.3, 2.0))
                nd[a] = dict(seen=max(1.0, round(r['seen'] * sm)), peak=r['peak'] + dp, med=r['med'] + dp, avg=r['avg'] + dp, std=r['std'])
            if nd: new[e] = nd
        out.append(new)
    return out


def build(d, six):
    cj = json.load(open(os.path.join(d, 'config.json'))); runs = cj['runs']; z4 = [z for z in Z6 if z in cj['with_antennas']]; order = Z6 if six else z4
    lab6 = v.load_layout(os.path.join(d, 'layout.json')); labs = lab6 if six else {e: z for e, z in lab6.items() if z in z4}
    raw = [v.read_scan(os.path.join(d, f't{k}.jsonl')) for k in range(1, runs + 1)]; scans = [v.normalise_scan(r) for r in raw]
    ants = ",".join(map(str, sorted(int(k) for k in cj['antenna_zone'])))
    cfg = v.make_cfg(argparse.Namespace(ants=ants, order=",".join(order), ant_x=None, zone_pos=None, ant_pos=None, robust=True, groups=None, ant_zone=None, nbr=False), scans, set(labs.values()))
    return dict(cj=cj, runs=runs, order=order, labs=labs, raw=raw, items=v.items_of(scans, labs, cfg), cfg=cfg, s=struct(cj, order))


def hidden(d, six, seeds):
    c = build(d, six); items = c['items']; tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); s = c['s']
    scen = {}
    for k, name in enumerate(SCEN):
        raw = c['raw'] if name == 'clean' else perturb(c['raw'], name, 300 + k)
        scen[name] = {(it[0], it[1]): it for it in v.items_of([v.normalise_scan(r) for r in raw], c['labs'], c['cfg'])}
    hit = {m: {n: 0 for n in SCEN} for m in ('flat', 'scorer', 'scorer+rule', 'rule')}; tot = 0; excl = 0
    for sd in range(seeds):
        rng = np.random.default_rng(100 + sd)
        for tr, te in GroupKFold(n_splits=16).split(tg, y, groups=tg):
            tri = [items[i] for i in tr]; tags = set(tg[te]); fl = Flat(tri, c['cfg'], rng); sc = Scorer(tri, s, rng); sx = Scorer(tri, s, rng, extra=True); tot += len(tags)
            truth = {t: next(i[3] for i in items if i[0] == t) for t in tags}
            for n, dct in scen.items():
                sub = [it for (e, k), it in dct.items() if e in tags]
                for m, P in (('flat', fl.predict(sub)), ('scorer', sc.predict(sub)), ('scorer+rule', sx.predict(sub)), ('rule', rule_predict(sub, s))):
                    acc = {}
                    for it, p in zip(sub, P): acc.setdefault(it[0], []).append(p)
                    hit[m][n] += sum(int(np.argmax(np.mean(acc[t], 0)) == truth[t]) for t in tags if t in acc)
    return dict(kind='hidden', six=six, hit=hit, tot=tot)


def blind(d, six, held, seed):
    c = build(d, six); items = c['items']; s = c['s']; rng = np.random.default_rng(900 + seed); K = len(c['order'])
    tags = sorted({i[0] for i in items}); byz = {}
    for t in tags: byz.setdefault(c['labs'][t], []).append(t)
    fold = {}
    for z, ts in byz.items():
        for k, t in enumerate(list(rng.permutation(ts))): fold[t] = k % 4
    hit = {m: 0 for m in ('flat', 'scorer', 'scorer+rule', 'rule')}; tot = 0
    for f in range(4):
        tr = [i for i in items if i[1] != held and fold[i[0]] != f]; te = [i for i in items if i[1] == held and fold[i[0]] == f]
        if not te or len({i[3] for i in tr}) < K: continue
        y = np.array([i[3] for i in te]); fl = Flat(tr, c['cfg'], rng); sc = Scorer(tr, s, rng); sx = Scorer(tr, s, rng, extra=True)
        for m, P in (('flat', fl.predict(te)), ('scorer', sc.predict(te)), ('scorer+rule', sx.predict(te)), ('rule', rule_predict(te, s))): hit[m] += int((P.argmax(1) == y).sum())
        tot += len(te)
    return dict(kind='blind', six=six, held=held, seed=seed, hit=hit, tot=tot)


def lozo(d, six, zone, seed):
    c = build(d, six); items = c['items']; s = c['s']; zi = c['order'].index(zone); rng = np.random.default_rng(700 + seed)
    tr = [i for i in items if i[3] != zi]; te = [i for i in items if i[3] == zi]
    sc = Scorer(tr, s, rng, skip=zi); sx = Scorer(tr, s, rng, skip=zi, extra=True); res = {}
    for m, P in (('scorer', sc.predict(te)), ('scorer+rule', sx.predict(te)), ('rule', rule_predict(te, s))):
        acc = {}
        for it, p in zip(te, P): acc.setdefault(it[0], []).append(p)
        res[m] = sum(int(np.argmax(np.mean(v_, 0)) == zi) for v_ in acc.values()); n = len(acc)
    return dict(kind='lozo', six=six, zone=zone, seed=seed, hit=res, tot=n)


def run(a):
    k = a[0]
    return hidden(*a[1:]) if k == 'hidden' else blind(*a[1:]) if k == 'blind' else lozo(*a[1:])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--workers', type=int, default=3); a = ap.parse_args(); d = a.dir
    cj = json.load(open(os.path.join(d, 'config.json'))); runs = cj['runs']; z4 = [z for z in Z6 if z in cj['with_antennas']]
    jobs = [('hidden', d, six, a.seeds) for six in (False, True)] + [('blind', d, six, h, s) for six in (False, True) for h in range(runs) for s in range(a.seeds)] + [('lozo', d, True, z, s) for z in z4 for s in range(a.seeds)]
    res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(run, jobs)): res.append(r); print(f"{i + 1}/{len(jobs)}", flush=True)
    json.dump(res, open(os.path.join(d, 'zone_scorer.json'), 'w'))
    pc = lambda x, n: f"{100 * x / n:.0f}%" if n else 'n/a'
    print("\n== hidden tag / fully blind ==\nmodel       | hidden 4 zones | hidden 6 zones | blind 4 zones | blind 6 zones")
    for m in ('rule', 'flat', 'scorer', 'scorer+rule'):
        row = []
        for kind in ('hidden', 'blind'):
            for six in (False, True):
                rs = [r for r in res if r['kind'] == kind and r['six'] == six]
                row.append(pc(sum(r['hit'][m]['clean'] if kind == 'hidden' else r['hit'][m] for r in rs), sum(r['tot'] for r in rs)))
        print(f"{m:11s} | {row[0]:>14s} | {row[1]:>14s} | {row[2]:>13s} | {row[3]:>13s}")
    print("\n== robustness (trained clean, tested damaged; hidden tag) ==\nscenario                              | 4 zones: flat scorer s+rule | 6 zones: flat scorer s+rule | rule")
    for n in SCEN:
        row = []
        for six in (False, True):
            r = [x for x in res if x['kind'] == 'hidden' and x['six'] == six][0]
            row += [pc(r['hit'][m][n], r['tot']) for m in ('flat', 'scorer', 'scorer+rule')]
            if six: row.append(pc(r['hit']['rule'][n], r['tot']))
        print(f"{n:37s} | {row[0]:>6s} {row[1]:>6s} {row[2]:>6s}      | {row[3]:>6s} {row[4]:>6s} {row[5]:>6s}      | {row[6]:>4s}")
    print("\n== unseen zone (trained without that zone's tags; six zones) ==\nzone | scorer | scorer+rule | rule (loudest zone)")
    for z in z4:
        rs = [r for r in res if r['kind'] == 'lozo' and r['zone'] == z]; n = sum(r['tot'] for r in rs)
        print(f"{z:4s} | {pc(sum(r['hit']['scorer'] for r in rs), n):>6s} | {pc(sum(r['hit']['scorer+rule'] for r in rs), n):>11s} | {pc(sum(r['hit']['rule'] for r in rs), n):>6s}")
    print('DONE')
