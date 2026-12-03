"""Layout-driven tools for any car: any number of Zircons, zones and antennas per zone.
  python car_tools.py prep    --layout car.json --runs runs.json --src LOGDIR --out DIR
  python car_tools.py train   [--exclude data_wall_middle_lib] --out adaptive_model.pkl
  python car_tools.py predict --data DIR --model adaptive_model.pkl [--truth truth.csv] [--tags tags.txt] --out predictions.csv
car.json   : {"zones": ["Z1","Z2",...]  (in physical order along the car),
              "type_order": ["wall_middle","lib"]  (named type first, lib last; optional),
              "zircons": {"A": {"1": {"zone":"Z1","type":"wall_middle"}, "2": {"zone":"Z1","type":"lib"}, "3": {...}, "4": {...}}, "B": {...}, ...}}
             A port may be left out if nothing is connected to it.
runs.json  : [{"A": "run1_A.txt", "B": "run1_B.txt", ...}, {"A": "run2_A.txt", ...}]   (one entry per run, one log file per Zircon)
truth.csv  : tag,zone   (tag = last 4 characters of the EPC, or the full EPC)"""
import argparse, collections, csv, json, os, pickle, re, sys
import numpy as np
import zircon_v3 as v
from adaptive_model import AdaptiveModel, Structure

PFX = "1A112233445566778899"
RX = re.compile(r"\[\s*([\d.]+) s\]\s+ANT(\d)\s+EPC\s+([0-9A-F]+)\s+RSSI\s+(-?\d+)")


def agg(rs):
    rs = np.array(rs, float)
    return dict(seen_cnt=len(rs), avg_rssi=round(float(rs.mean()), 1), peak_rssi=float(rs.max()), median_rssi=float(np.median(rs)), rssi_stddev=round(float(rs.std(ddof=1)) if len(rs) > 1 else 0.0, 2))


def parse(path, prefix):
    t = open(path, encoding='utf-8', errors='replace').read(); seen = set(); g = collections.defaultdict(list)
    for m in RX.finditer(t):
        k = (m.group(1), m.group(3), m.group(4))
        if k in seen or not m.group(3).startswith(prefix): continue
        seen.add(k); g[(int(m.group(2)), m.group(3))].append(float(m.group(4)))
    return g


def structure_of(layout):
    """returns (Structure, antenna map {global id: (zircon, port, zone, type)})"""
    zones = layout['zones']; torder = layout.get('type_order', ['wall_middle', 'lib'])
    rank = lambda t: (torder.index(t) if t in torder else (len(torder) if t != 'lib' else 999), t)
    amap = {}; zants = {z: [] for z in zones}
    for zi, (zname, ports) in enumerate(layout['zircons'].items()):
        for port, spec in ports.items():
            aid = 4 * zi + int(port); amap[aid] = (zname, int(port), spec['zone'], spec['type'])
            if spec['zone'] not in zants: raise SystemExit(f"zone {spec['zone']} (Zircon {zname} port {port}) is not in the zone list")
    for z in zones: zants[z] = [a for a, (_, _, zz, tt) in sorted(amap.items(), key=lambda kv: (rank(kv[1][3]), kv[0])) if zz == z]
    return Structure(zones, zants), amap


def prep(a):
    layout = json.load(open(a.layout)); runs = json.load(open(a.runs)); struct, amap = structure_of(layout); os.makedirs(a.out, exist_ok=True)
    zidx = {z: i for i, z in enumerate(layout['zircons'])}
    for k, run in enumerate(runs, 1):
        d = collections.defaultdict(list)
        for zname, fname in run.items():
            for (port, e), rs in parse(os.path.join(a.src, fname), a.prefix).items():
                aid = 4 * zidx[zname] + port
                if aid in amap: d[e].append(dict(agg(rs), ant_id=aid))
        with open(os.path.join(a.out, f't{k}.jsonl'), 'w') as fh:
            for e, zd in d.items(): fh.write(json.dumps({'epc': e, 'zircon_data': zd}) + '\n')
        print(f'run {k}: {len(d)} tags from {len(run)} Zircon logs')
    json.dump(dict(layout=layout, runs=len(runs), zants=struct.zants, zones=struct.zones, amap={str(k): list(v_) for k, v_ in amap.items()}), open(os.path.join(a.out, 'struct.json'), 'w'), indent=1)
    # which zone is each antenna loudest on is unknown without labels; show how many tags each antenna heard instead
    S = [v.read_scan(os.path.join(a.out, f't{k}.jsonl')) for k in range(1, len(runs) + 1)]
    print('antenna | Zircon port | zone | type | tags heard per run')
    for aid, (zn, port, zone, typ) in sorted(amap.items()): print(f'  {aid:3d} | {zn}:{port} | {zone} | {typ} | ' + ', '.join(str(sum(1 for e in sc if aid in sc[e])) for sc in S))


def load_struct(d):
    s = json.load(open(os.path.join(d, 'struct.json'))); return Structure(s['zones'], {z: [int(x) for x in vv] for z, vv in s['zants'].items()}), s


def train(a):
    import zone_scorer as Z
    from verify_all import D
    rng = np.random.default_rng(0); data = []
    for d in D.values():
        if a.exclude and d in a.exclude: continue
        c = Z.build(d, True); s = c['s']; order = c['order']
        data.append(dict(items=[(i[0], i[1], i[2], order[i[3]]) for i in c['items']], struct=Structure(order, {z: s.zants[z] for z in order})))
    m = AdaptiveModel(W=a.w).fit(data, rng); pickle.dump(m, open(a.out, 'wb')); print(f'trained on {len(data)} recordings, {m.n_rows} training rows -> {a.out}')


def wilson(p, n, z=1.96):
    den = 1 + z * z / n; ctr = (p + z * z / (2 * n)) / den; half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den; return ctr - half, ctr + half


def predict(a):
    struct, meta = load_struct(a.data); m = pickle.load(open(a.model, 'rb')); runs = meta['runs']
    scans = [v.normalise_scan(v.read_scan(os.path.join(a.data, f't{k}.jsonl'))) for k in range(1, runs + 1)]
    keep = None
    if a.tags: keep = {x.strip() for x in open(a.tags) if x.strip()}
    items = [(e, k, sc[e], None) for k, sc in enumerate(scans) for e in sorted(sc) if keep is None or e[-4:] in keep or e in keep]
    P = m.predict_proba(items, struct); by = collections.defaultdict(list)
    for it, p in zip(items, P): by[it[0]].append(p)
    rows = []
    for e, ps in sorted(by.items()):
        mp = np.mean(ps, 0); z = struct.zones[int(np.argmax(mp))]; agree = float(np.mean([np.argmax(p) == np.argmax(mp) for p in ps]))
        rows.append(dict(tag=e[-4:], epc=e, zone=z, confidence=round(float(mp.max()), 3), runs_agree=round(agree, 2), unsure='yes' if mp.max() < 0.7 else '', **{f'p_{zn}': round(float(x), 3) for zn, x in zip(struct.zones, mp)}))
    with open(a.out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'{len(rows)} tags written to {a.out}; unsure (<70% confidence): {sum(1 for r in rows if r["unsure"])}')
    if a.truth:
        truth = {}
        for r in csv.DictReader(open(a.truth, encoding='utf-8')): truth[r['tag'][-4:]] = r['zone']
        sc = [(r['tag'], truth[r['tag']], r['zone'], r['confidence']) for r in rows if r['tag'] in truth]; n = len(sc); ok = sum(1 for _, t, p, _ in sc if t == p)
        lo, hi = wilson(ok / n, n); print(f'\nSCORED against the truth sheet: {ok} of {n} tags right = {100 * ok / n:.0f}% (95% range {100 * lo:.0f}% to {100 * hi:.0f}%)')
        for z in struct.zones:
            zs = [x for x in sc if x[1] == z]
            if zs: print(f'  {z}: {sum(1 for x in zs if x[2] == z)} of {len(zs)} right')
        conf = [x for x in sc if x[3] >= 0.9]; print(f'  confidence >= 90%: {len(conf)} tags, {sum(1 for x in conf if x[1] == x[2])} right')
        print('  wrong tags:', [(t, f'true {tz}', f'said {pz}') for t, tz, pz, _ in sc if tz != pz])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep'); p.add_argument('--layout', required=True); p.add_argument('--runs', required=True); p.add_argument('--src', required=True); p.add_argument('--out', required=True); p.add_argument('--prefix', default=PFX)
    p = sub.add_parser('train'); p.add_argument('--exclude', nargs='*', default=[]); p.add_argument('--out', default='adaptive_model.pkl'); p.add_argument('--w', type=int, default=1)
    p = sub.add_parser('predict'); p.add_argument('--data', required=True); p.add_argument('--model', default='adaptive_model.pkl'); p.add_argument('--truth'); p.add_argument('--tags'); p.add_argument('--out', default='predictions.csv')
    a = ap.parse_args(); {'prep': prep, 'train': train, 'predict': predict}[a.cmd](a)
