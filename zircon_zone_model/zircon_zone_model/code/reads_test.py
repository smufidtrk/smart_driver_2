"""Real fewer-reads test: degrade the RAW logs, re-aggregate every antenna's readings, re-run the model.
  python reads_test.py [--seeds 2] [--workers 14]
Conditions (per antenna per run, original window 30 s):
  window W  : keep only reads in the first W seconds of that antenna's turn (shorter dwell), W = 15, 8, 4
  thin p    : keep each read with probability p (a slower reader), p = 0.5, 0.2
Two modes, hidden tag, random tag folds, four and six zones, all 8 antennas, current model:
  same      : train and test on the degraded data (the system was set up and trained at that window)
  mismatch  : train on the full 30 s data, test on the degraded data (trained long, used short)
Peaks, medians, averages, spreads and counts are recomputed from the kept reads; the usual per-scan calibration is then applied."""
import argparse, collections, json, os, re
import numpy as np
import concurrent.futures as cf
os.environ.setdefault("OMP_NUM_THREADS", "1")
import zone_scorer as Z
import zircon_v3 as v
from verify_all import scores

SRC = "raw_logs"
LAY = {'Aisle corner + lib': ('data_dry_car4', 'lib_aislecorner'), 'Aisle middle + lib': ('data_aisle_middle_lib', 'lib_aislecenter'), 'Wall middle + lib': ('data_wall_middle_lib', 'lib_wallcenter'), 'Wall corner + lib': ('data_wall_corner_lib', 'lib_wallcorner')}
PFX = "1A112233445566778899"
RX = re.compile(r"\[\s*([\d.]+) s\]\s+ANT(\d)\s+EPC\s+([0-9A-F]+)\s+RSSI\s+(-?\d+)")
CONDS = [('full', 0), ('win', 15), ('win', 8), ('win', 4), ('thin', 0.5), ('thin', 0.2)]


def parse(path):
    t = open(path, encoding='utf-8', errors='replace').read(); seen = set(); out = []
    for m in RX.finditer(t):
        k = (m.group(1), m.group(3), m.group(4))
        if k in seen or not m.group(3).startswith(PFX): continue
        seen.add(k); out.append((float(m.group(1)), int(m.group(2)), m.group(3), float(m.group(4))))
    return out


def agg(rs):
    rs = np.array(rs, float)      # median over ALL reads
    return dict(seen=float(len(rs)), avg=round(float(rs.mean()), 1), peak=float(rs.max()), med=float(np.median(rs)), std=round(float(rs.std(ddof=1)) if len(rs) > 1 else 0.0, 2))


def scans_for(prefix, cond, seed):
    rng = np.random.default_rng(900 + seed); kind, par = cond; runs = []; nreads = []
    for r in (1, 2, 3):
        sc = collections.defaultdict(dict)
        for side, off in (('L', 0), ('R', 4)):
            rows = parse(os.path.join(SRC, f'{prefix}_{side}_R{r}.txt')); t0 = {}
            for t, a, e, x in rows: t0[a] = min(t0.get(a, 1e9), t)
            g = collections.defaultdict(list)
            for t, a, e, x in rows:
                if kind == 'win' and t - t0[a] > par: continue
                if kind == 'thin' and rng.random() > par: continue
                g[(a, e)].append(x)
            for (a, e), rs in g.items(): sc[e][off + a] = agg(rs); nreads.append(len(rs))
        runs.append(dict(sc))
    return runs, float(np.mean(nreads))


def build(layout, six, scans_raw):
    d = LAY[layout][0]; cj = json.load(open(os.path.join(d, 'config.json'))); z4 = [z for z in Z.Z6 if z in cj['with_antennas']]; order = Z.Z6 if six else z4
    lab6 = v.load_layout(os.path.join(d, 'layout.json')); labs = lab6 if six else {e: z for e, z in lab6.items() if z in z4}
    cfg = v.make_cfg(__import__('argparse').Namespace(ants="1,2,3,4,5,6,7,8", order=",".join(order), ant_x=None, zone_pos=None, ant_pos=None, robust=True, groups=None, ant_zone=None, nbr=False), [], set(labs.values()))
    return cfg, v.items_of([v.normalise_scan(s) for s in scans_raw], labs, cfg)


def job(a):
    layout, six, cond, mode, seed = a
    prefix = LAY[layout][1]; deg, nr = scans_for(prefix, cond, seed); full, nfull = scans_for(prefix, ('full', 0), seed)
    cfg, te_items = build(layout, six, deg); _, tr_items = build(layout, six, full if mode == 'mismatch' else deg)
    rng = np.random.default_rng(10 + seed); tags = sorted({i[0] for i in te_items}); order = rng.permutation(len(tags)); fold = {tags[j]: k % 16 for k, j in enumerate(order)}; out = np.zeros(4)
    for f in range(16):
        te = [i for i in te_items if fold[i[0]] == f]
        if not te: continue
        tr = [i for i in tr_items if fold.get(i[0], -1) != f]; fl = Z.Flat(tr, cfg, rng); out += scores(te, fl.predict(te), {i[0]: i[3] for i in te})
    return dict(layout=layout, six=six, cond=list(cond), mode=mode, seed=seed, res=out.tolist(), reads=nr)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', type=int, default=2); ap.add_argument('--workers', type=int, default=14); a = ap.parse_args()
    jobs = []
    for lay in LAY:
        for six in (False, True):
            for s in range(a.seeds):
                for c in CONDS:
                    jobs.append((lay, six, c, 'same', s))
                    if c[0] != 'full': jobs.append((lay, six, c, 'mismatch', s))
    res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs)):
            res.append(r)
            if i % 10 == 0: print(f'{i + 1}/{len(jobs)}', flush=True)
    json.dump(res, open('reads_test.json', 'w'))
    print('DONE')
