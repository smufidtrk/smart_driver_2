"""Raw-data quality of each recording: coverage, reads, run-to-run noise, spread within a tag, reflection-like spikes, missing pairs, duplicated reads in the raw log.
  python raw_quality.py [--src raw_logs] [--out raw_quality.json]   (run from the working folder; needs data_* and the raw logs)"""
import argparse, json, re, numpy as np, zircon_v3 as v
LAY = {'aisle corner + lib': ('data_dry_car4', 'lib_aislecorner'), 'aisle middle + lib': ('data_aisle_middle_lib', 'lib_aislecenter'), 'wall middle + lib': ('data_wall_middle_lib', 'lib_wallcenter'), 'wall corner + lib': ('data_wall_corner_lib', 'lib_wallcorner'), 'wall corner + lib, boxes turned to the top': ('data_wall_corner_boxtop', 'lib_wallcorner_boxtop')}
RX = re.compile(r"\[\s*([\d.]+) s\]\s+ANT(\d)\s+EPC\s+([0-9A-F]+)\s+RSSI\s+(-?\d+)")
ap = argparse.ArgumentParser(); ap.add_argument('--src', default='raw_logs'); ap.add_argument('--out', default='raw_quality.json'); a = ap.parse_args(); out = {}
for name, (d, pre) in LAY.items():
    try: cj = json.load(open(d + '/config.json'))
    except FileNotFoundError: continue
    lab = v.load_layout(d + '/layout.json'); scans = [v.read_scan(f'{d}/t{k}.jsonl') for k in range(1, cj['runs'] + 1)]; tot = uniq = 0
    for side in 'LR':
        for r in range(1, cj['runs'] + 1):
            t = open(f'{a.src}/{pre}_{side}_R{r}.txt', encoding='utf-8', errors='replace').read(); ms = [(m.group(1), m.group(3), m.group(4)) for m in RX.finditer(t) if m.group(3).startswith('1A112233445566778899')]
            tot += len(ms); uniq += len(set(ms))
    reads = []; sd = []; spread = []; spike = 0; n = 0; missing = 0
    for sc in scans:
        for e in lab:
            for ant in range(1, 9):
                if e in sc and ant in sc[e]: x = sc[e][ant]; reads.append(x['seen']); spread.append(x['std']); n += 1; spike += int(x['peak'] - x['med'] > 6)
                else: missing += 1
    for ant in range(1, 9):
        for e in lab:
            pk = [sc[e][ant]['peak'] for sc in scans if e in sc and ant in sc[e]]
            if len(pk) >= 2: sd.append(np.std(pk, ddof=1))
    out[name] = dict(dup=1 - uniq / tot, cov=n / (len(lab) * 8 * len(scans)), reads=float(np.mean(reads)), scat=float(np.mean(sd)), spread=float(np.mean(spread)), spike=spike / n, missing=missing, tags=len(lab), pairs=len(lab) * 8 * len(scans))
    r = out[name]; print(f"{name:45s} coverage {100 * r['cov']:.0f}% reads {r['reads']:.0f} noise {r['scat']:.2f} spread {r['spread']:.2f} spikes {100 * r['spike']:.1f}% missing {r['missing']} of {r['pairs']} dup {100 * r['dup']:.1f}%")
json.dump(out, open(a.out, 'w'), indent=1)
