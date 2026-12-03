"""Signal quality of the hand-built antenna (new_antenna/ runs: one antenna per board, one board at a time, 60 s, 25 dBm, 3 trials) against the standard antennas on the same zones.
  python analyze_new_antenna.py [--src new_antenna] [--labels labels/layout6_sheet.json] [--std antenna_analysis.json] [--out new_antenna_results.json]
Which zone an antenna faced is read from the data (the zone whose tags it hears loudest). Measures: level on its own zone, margin over the neighbouring zones, separation (AUC) of its own zone's tags from all others and from the neighbouring zone's tags,
share of its own zone's tags heard, reads per tag per 30 s (60 s runs are halved so they compare with the standard 30 s turns)."""
import argparse, collections, json, os, re
import numpy as np

RX = re.compile(r"\[\s*([\d.]+) s\]\s+ANT(\d)\s+EPC\s+([0-9A-F]+)\s+RSSI\s+(-?\d+)"); PFX = '1A112233445566778899'; ZO = ['FL', 'NL', 'L', 'R', 'NR', 'FR']
CFG = {'Aisle middle, left board port 4': 'aisle_middle_L_R{k}.txt', 'Aisle middle, right board port 3': 'aisle_middle_R_R{k}.txt', 'Aisle middle, right board port 3 (rerun)': 'aisle_middle_rerun_R_R{k}.txt',
       'Aisle middle, left board port 4 (port-4 setup)': 'aisle_middle_port4_L_R{k}.txt', 'Aisle middle, right board port 4 (port-4 setup)': 'aisle_middle_port4_R_R{k}.txt',
       'Wall middle, left board port 3': 'wall_middle_L_R{k}.txt', 'Wall middle, right board port 4': 'wall_middle_R_R{k}.txt'}


def trial(f):
    t = open(f, encoding='utf-8', errors='replace').read(); seen = set(); g = collections.defaultdict(list)
    for m in RX.finditer(t):
        k = (m.group(1), m.group(3), m.group(4))
        if k in seen or not m.group(3).startswith(PFX): continue
        seen.add(k); g[m.group(3)].append(float(m.group(4)))
    return g


def auc(pos, neg):
    if not len(pos) or not len(neg): return float('nan')
    p = np.array(pos); n = np.array(neg); return float(((p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()) / (len(p) * len(n)))


def stats(files, lab):
    rows = []
    for f in files:
        g = trial(f)
        for e, z in lab.items(): rows.append((z, max(g[e]) if e in g else -100.0, len(g[e]) if e in g else 0, e in g))
    zm = {z: np.mean([r[1] for r in rows if r[0] == z and r[3]]) for z in ZO if any(r[0] == z and r[3] for r in rows)}
    face = max(zm, key=zm.get); zi = ZO.index(face); adj = [ZO[j] for j in (zi - 1, zi + 1) if 0 <= j < 6]
    own = [r for r in rows if r[0] == face]; oth = [r for r in rows if r[0] != face]; ad = [r for r in rows if r[0] in adj]; ownh = [r[1] for r in own if r[3]]; adjh = [zm[z] for z in adj if z in zm]
    return dict(face=face, own=float(np.mean(ownh)), margin=float(np.mean(ownh) - np.mean(adjh)), auc_all=auc([r[1] for r in own], [r[1] for r in oth]), auc_adj=auc([r[1] for r in own], [r[1] for r in ad]),
                heard=float(np.mean([r[3] for r in own])), reads=float(np.mean([r[2] for r in own if r[3]]) / 2.0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--src', default='new_antenna'); ap.add_argument('--labels', default='labels/layout6_sheet.json'); ap.add_argument('--std', default='antenna_analysis.json'); ap.add_argument('--out', default='new_antenna_results.json'); a = ap.parse_args()
    lab = json.load(open(a.labels))['tags']; out = {'hand_built': {}, 'standard': {}}
    for name, pat in CFG.items():
        out['hand_built'][name] = stats([os.path.join(a.src, pat.format(k=k)) for k in (1, 2, 3)], lab); s = out['hand_built'][name]
        print(f"{name:50s} faces {s['face']:3s} | {s['own']:6.1f} dBm | margin {s['margin']:5.1f} dB | AUC {s['auc_all']:.2f} / {s['auc_adj']:.2f} | heard {100 * s['heard']:3.0f}% | {s['reads']:5.1f} reads per 30 s")
    if os.path.exists(a.std):
        A = json.load(open(a.std))
        for lay in ('aisle middle + lib', 'wall middle + lib'):
            for ant, m in A[lay].items():
                if m['zone'] in ('L', 'R'): out['standard'][f'{lay}: antenna {ant} ({m["type"]}, {m["zone"]})'] = dict(own=m['own'], margin=m['own'] - m['adj'], auc_all=m['auc_all'], auc_adj=m['auc_adj'], heard=m['heard'], reads=m['reads'])
    json.dump(out, open(a.out, 'w'), indent=1); print('written', a.out)
