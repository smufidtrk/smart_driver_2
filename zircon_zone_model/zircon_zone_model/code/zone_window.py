"""Sliding-window model: find the loudest zone, then run the flat model (every antenna and antenna pair) on only that zone and W zones either side (W=2 -> 5 zones, 10 antennas).
  python zone_window.py DIR [DIR ...] [--workers 4] [--seeds 1] [--w 2]
The model answers "which zone relative to the loudest one" (offset -W..+W), so one trained model works anywhere in the car and the cost per tag does not grow with the car size.
Tested against the loudest-zone rule and the current flat model: hidden tag under clean / damaged readings, fully blind, and unseen zone."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "2")
import zone_scorer as Z
import zone_scorer_hard as H
import zircon_v3 as v
from sklearn.model_selection import GroupKFold

FLOOR = Z.FLOOR
SC = Z.SCEN + [n for n in H.HARD if n != 'clean']


class WCfg:
    robust = True; antx = None; nbr = False


def window(rs, s, W):
    n = len(s.zones); zmax = [max([rs[a - 1]['peak'] for a in s.zants[z] if rs[a - 1]] + [FLOOR]) for z in s.zones]
    if max(zmax) <= FLOOR: return None
    b = int(np.argmax(zmax)); slots = []; ex = []
    for off in range(-W, W + 1):
        z = b + off; ok = 0 <= z < n; ex.append(1.0 if ok else 0.0)
        for t in 'AB':
            a = s.slot[s.zones[z]][t] if ok else None
            slots.append(rs[a - 1] if a else None)
    return b, slots, ex


def row(rs, s, W):
    w = window(rs, s, W)
    if w is None: return None
    b, slots, ex = w; return b, np.array(v.feats(slots, WCfg) + ex, float)


class Win:
    def __init__(self, items, s, rng, W, skip=None):
        self.s, self.W = s, W; X, Y = [], []
        for e, k, st, z in items:
            if skip is not None and z == skip: continue
            for shift, jit in v.AUG + [(0.0, 'spike'), (0.0, 'spike'), (0.0, 'drop')]:
                n = len(s.ants); j = None; drop = None
                if jit is True: j = rng.normal(0, 1.5, n)
                elif jit == 'spike': j = np.zeros(n); j[rng.integers(n)] = rng.choice([-1.0, 1.0]) * rng.uniform(4, 9)
                elif jit == 'drop': drop = int(rng.integers(n))
                rs = v.reads_of(st, s.ants, shift, j)
                if drop is not None: rs[drop] = None
                r = row(rs, s, W)
                if r is None or abs(z - r[0]) > W: continue
                X.append(r[1]); Y.append(z - r[0] + W)
        self.m = [mk().fit(np.array(X), np.array(Y)) for mk in v.make_models().values()]

    def predict(self, items):
        K = len(self.s.zones); out = []
        for e, k, st, z in items:
            r = row(v.reads_of(st, self.s.ants), self.s, self.W); p = np.zeros(K)
            if r is not None:
                b, x = r; q = np.zeros(2 * self.W + 1)
                for m in self.m:
                    pr = m.predict_proba(x[None])[0]; cl = m.classes_ if hasattr(m, 'classes_') else m[-1].classes_
                    for c, pp in zip(cl, pr): q[int(c)] += pp / len(self.m)
                for o in range(-self.W, self.W + 1):
                    if 0 <= b + o < K: p[b + o] += q[o + self.W]
            t = p.sum(); out.append(p / t if t > 0 else np.ones(K) / K)
        return np.array(out)


def tagacc(sub, P, truth):
    acc = {}
    for it, p in zip(sub, P): acc.setdefault(it[0], []).append(p)
    return sum(int(np.argmax(np.mean(acc[t], 0)) == truth[t]) for t in truth if t in acc)


def hidden(d, six, seeds, W):
    c = Z.build(d, six); items = c['items']; tg = np.array([i[0] for i in items]); y = np.array([i[3] for i in items]); s = c['s']; scen = {}
    for k, name in enumerate(SC):
        raw = c['raw'] if name == 'clean' else (Z.perturb(c['raw'], name, 300 + k) if name in Z.SCEN else H.hurt(c['raw'], name, 500 + k))
        scen[name] = {(it[0], it[1]): it for it in v.items_of([v.normalise_scan(r) for r in raw], c['labs'], c['cfg'])}
    ms = ('rule', 'flat', 'window'); hit = {m: {n: 0 for n in scen} for m in ms}; tot = 0
    for sd in range(seeds):
        rng = np.random.default_rng(100 + sd)
        for tr, te in GroupKFold(n_splits=16).split(tg, y, groups=tg):
            tri = [items[i] for i in tr]; tags = set(tg[te]); fl = Z.Flat(tri, c['cfg'], rng); wi = Win(tri, s, rng, W); tot += len(tags)
            truth = {t: next(i[3] for i in items if i[0] == t) for t in tags}
            for n, dct in scen.items():
                sub = [it for (e, k), it in dct.items() if e in tags]
                for m, P in (('rule', Z.rule_predict(sub, s)), ('flat', fl.predict(sub)), ('window', wi.predict(sub))): hit[m][n] += tagacc(sub, P, truth)
    return dict(kind='hidden', d=d, six=six, hit=hit, tot=tot)


def blind(d, six, held, seed, W):
    c = Z.build(d, six); items = c['items']; s = c['s']; rng = np.random.default_rng(900 + seed); K = len(c['order'])
    tags = sorted({i[0] for i in items}); byz = {}
    for t in tags: byz.setdefault(c['labs'][t], []).append(t)
    fold = {}
    for z, ts in byz.items():
        for k, t in enumerate(list(rng.permutation(ts))): fold[t] = k % 4
    hit = {m: 0 for m in ('rule', 'flat', 'window')}; tot = 0
    for f in range(4):
        tr = [i for i in items if i[1] != held and fold[i[0]] != f]; te = [i for i in items if i[1] == held and fold[i[0]] == f]
        if not te or len({i[3] for i in tr}) < K: continue
        y = np.array([i[3] for i in te]); fl = Z.Flat(tr, c['cfg'], rng); wi = Win(tr, s, rng, W)
        for m, P in (('rule', Z.rule_predict(te, s)), ('flat', fl.predict(te)), ('window', wi.predict(te))): hit[m] += int((P.argmax(1) == y).sum())
        tot += len(te)
    return dict(kind='blind', d=d, six=six, hit=hit, tot=tot)


def lozo(d, zone, seed, W):
    c = Z.build(d, True); items = c['items']; s = c['s']; zi = c['order'].index(zone); rng = np.random.default_rng(700 + seed)
    tr = [i for i in items if i[3] != zi]; te = [i for i in items if i[3] == zi]; wi = Win(tr, s, rng, W, skip=zi); res = {}
    for m, P in (('window', wi.predict(te)), ('rule', Z.rule_predict(te, s))):
        res[m] = tagacc(te, P, {i[0]: zi for i in te}); n = len({i[0] for i in te})
    return dict(kind='lozo', d=d, zone=zone, hit=res, tot=n)


def run(a):
    k = a[0]; return hidden(*a[1:]) if k == 'hidden' else blind(*a[1:]) if k == 'blind' else lozo(*a[1:])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dirs', nargs='+'); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--seeds', type=int, default=1); ap.add_argument('--w', type=int, default=2); a = ap.parse_args()
    jobs = []
    for d in a.dirs:
        cj = json.load(open(os.path.join(d, 'config.json'))); runs = cj['runs']; z4 = [z for z in Z.Z6 if z in cj['with_antennas']]
        jobs += [('hidden', d, six, a.seeds, a.w) for six in (False, True)] + [('blind', d, six, h, s, a.w) for six in (False, True) for h in range(runs) for s in range(2)] + [('lozo', d, z, 0, a.w) for z in z4]
    res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(run, jobs)): res.append(r); print(f"{i + 1}/{len(jobs)}", flush=True)
    json.dump(res, open('zone_window.json', 'w'))
    pc = lambda x, n: f"{100 * x / n:.0f}%" if n else 'n/a'
    for d in a.dirs:
        print(f"\n######## {d} ########")
        for six in (False, True):
            r = next(x for x in res if x['kind'] == 'hidden' and x['d'] == d and x['six'] == six)
            print(f"\n== {'six zones' if six else 'four antenna zones'}, hidden tag ==\nscenario                          |  rule   flat  window")
            for n in SC: print(f"{n:33s} | " + "  ".join(f"{pc(r['hit'][m][n], r['tot']):>5s}" for m in ('rule', 'flat', 'window')))
            b = [x for x in res if x['kind'] == 'blind' and x['d'] == d and x['six'] == six]
            print("fully blind (new run + new tags)  | " + "  ".join(f"{pc(sum(x['hit'][m] for x in b), sum(x['tot'] for x in b)):>5s}" for m in ('rule', 'flat', 'window')))
        print("\n== unseen zone (window trained without that zone; six zones) ==\nzone | window | rule")
        for x in [x for x in res if x['kind'] == 'lozo' and x['d'] == d]: print(f"{x['zone']:4s} | {pc(x['hit']['window'], x['tot']):>6s} | {pc(x['hit']['rule'], x['tot']):>5s}")
    print('DONE')
