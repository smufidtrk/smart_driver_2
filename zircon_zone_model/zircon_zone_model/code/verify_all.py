"""One consolidated, audited accuracy evaluation of the four 8-antenna recordings. Fixed protocol, random fold splits per seed, error bars.
  python verify_all.py [--seeds 5] [--workers 12]
For each layout, four zones (tags in the four antenna zones only) and six zones (all 47 tags), all 8 antennas, current model (HistGB + logistic, 260 features, per-scan self-calibration):
  hidden tag : 16 random tag folds per seed; a tag is never in its own training set. Scored two ways:
               per tag  = the tag's probabilities averaged over its 3 runs, then argmax  (one answer per tag)
               per scan = every single run's own answer scored on its own          (one 120 s sweep)
  fully blind: train on two runs with 3/4 of the tags, test the third run on the other 1/4 of the tags (4 tag folds), per scan.
Baselines: rule on calibrated readings (zone of the loudest antenna after calibration), rule on raw dBm, both with no training."""
import argparse, json, os
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "1")
import zone_scorer as Z
import zircon_v3 as v

D = {'Aisle corner + lib': 'data_dry_car4', 'Aisle middle + lib': 'data_aisle_middle_lib', 'Wall middle + lib': 'data_wall_middle_lib', 'Wall corner + lib': 'data_wall_corner_lib'}


def scores(items, P, truth):
    """returns (per-tag hits, n tags, per-scan hits, n scans)"""
    acc = {}; ps = 0
    for it, p in zip(items, P):
        acc.setdefault(it[0], []).append(p); ps += int(np.argmax(p) == it[3])
    pt = sum(int(np.argmax(np.mean(acc[t], 0)) == truth[t]) for t in acc)
    return pt, len(acc), ps, len(items)


def hidden(d, six, seed):
    c = Z.build(d, six); items = c['items']; s = c['s']; rng = np.random.default_rng(10 + seed)
    tags = sorted({i[0] for i in items}); order = rng.permutation(len(tags)); fold = {tags[j]: k % 16 for k, j in enumerate(order)}
    raw_items = v.items_of(c['raw'], c['labs'], c['cfg'])           # uncalibrated readings for the raw rule
    out = {m: np.zeros(4) for m in ('model', 'rule', 'rule raw')}
    for f in range(16):
        te = [i for i in items if fold[i[0]] == f]
        if not te: continue
        tr = [i for i in items if fold[i[0]] != f]; truth = {i[0]: i[3] for i in te}; fl = Z.Flat(tr, c['cfg'], rng)
        out['model'] += scores(te, fl.predict(te), truth); out['rule'] += scores(te, Z.rule_predict(te, s), truth)
        te_raw = [i for i in raw_items if fold[i[0]] == f]; out['rule raw'] += scores(te_raw, Z.rule_predict(te_raw, s), truth)
    return dict(kind='hidden', d=d, six=six, seed=seed, res={m: x.tolist() for m, x in out.items()})


def blind(d, six, held, seed):
    c = Z.build(d, six); items = c['items']; s = c['s']; K = len(c['order']); rng = np.random.default_rng(500 + seed)
    tags = sorted({i[0] for i in items}); byz = {}
    for t in tags: byz.setdefault(c['labs'][t], []).append(t)
    fold = {}
    for z, ts in byz.items():
        for k, t in enumerate(list(rng.permutation(ts))): fold[t] = k % 4
    raw_items = v.items_of(c['raw'], c['labs'], c['cfg']); out = {m: np.zeros(4) for m in ('model', 'rule', 'rule raw')}
    for f in range(4):
        tr = [i for i in items if i[1] != held and fold[i[0]] != f]; te = [i for i in items if i[1] == held and fold[i[0]] == f]
        if not te or len({i[3] for i in tr}) < K: continue
        truth = {i[0]: i[3] for i in te}; fl = Z.Flat(tr, c['cfg'], rng)
        out['model'] += scores(te, fl.predict(te), truth); out['rule'] += scores(te, Z.rule_predict(te, s), truth)
        te_raw = [i for i in raw_items if i[1] == held and fold[i[0]] == f]; out['rule raw'] += scores(te_raw, Z.rule_predict(te_raw, s), truth)
    return dict(kind='blind', d=d, six=six, seed=seed, held=held, res={m: x.tolist() for m, x in out.items()})


def run(a):
    return hidden(*a[1:]) if a[0] == 'hidden' else blind(*a[1:])


def wilson(p, n, z=1.96):
    if n == 0: return (float('nan'), float('nan'))
    den = 1 + z * z / n; ctr = (p + z * z / (2 * n)) / den; half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den; return ctr - half, ctr + half


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--workers', type=int, default=12); a = ap.parse_args()
    jobs = [('hidden', d, six, s) for d in D.values() for six in (False, True) for s in range(a.seeds)] + [('blind', d, six, h, s) for d in D.values() for six in (False, True) for h in range(3) for s in range(a.seeds)]
    res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(run, jobs)):
            res.append(r)
            if i % 10 == 0: print(f"{i + 1}/{len(jobs)}", flush=True)
    json.dump(res, open('verify_all.json', 'w'))
    print('\nAUDITED RESULTS (mean over %d random fold splits; +- = spread between splits; [..] = 95%% interval from the number of tags)' % a.seeds)
    for six in (False, True):
        print(f"\n===== {'ALL SIX ZONES (47 tags)' if six else 'FOUR ANTENNA ZONES (32 tags)'} =====")
        print(f"{'layout':20s} | hidden tag, per tag      | hidden tag, per scan | fully blind, per scan | rule calibrated (per tag / per scan) | rule raw (per tag / per scan)")
        for name, d in D.items():
            H = [r for r in res if r['kind'] == 'hidden' and r['d'] == d and r['six'] == six]; B = [r for r in res if r['kind'] == 'blind' and r['d'] == d and r['six'] == six]
            pt = [r['res']['model'][0] / r['res']['model'][1] for r in H]; ps = [r['res']['model'][2] / r['res']['model'][3] for r in H]; n = H[0]['res']['model'][1]
            lo, hi = wilson(float(np.mean(pt)), n)
            bl = [sum(r['res']['model'][2] for r in B if r['seed'] == s) / sum(r['res']['model'][3] for r in B if r['seed'] == s) for s in range(a.seeds)]
            rc = lambda k: (np.mean([r['res'][k][0] / r['res'][k][1] for r in H]), np.mean([r['res'][k][2] / r['res'][k][3] for r in H]))
            print(f"{name:20s} | {100 * np.mean(pt):4.0f}% +-{100 * np.std(pt):.0f} [{100 * lo:.0f}-{100 * hi:.0f}] | {100 * np.mean(ps):4.0f}% +-{100 * np.std(ps):.0f}         | {100 * np.mean(bl):4.0f}% +-{100 * np.std(bl):.0f}         | {100 * rc('rule')[0]:4.0f}% / {100 * rc('rule')[1]:4.0f}%          | {100 * rc('rule raw')[0]:4.0f}% / {100 * rc('rule raw')[1]:4.0f}%")
    print('DONE')
