"""Per-antenna summary of a prepared dataset with any zone map (lab or truck).
  cd zircon_zone_model/zircon_zone_model/run && python ../../../analysis/truck_ants.py data_x [--tags 171,172]
Per antenna: reads per run, mean peak RSSI per zone (boxes heard / boxes in zone), margin = own zone minus the
loudest neighbouring zone that has antennas. --tags prints, for the listed boxes, each antenna's mean peak.
Also lists heard EPCs that are not on the ground-truth sheet."""
import collections, json, os, sys
import numpy as np

Z6 = ["FL", "NL", "L", "R", "NR", "FR"]
d = sys.argv[1]
cfg = json.load(open(os.path.join(d, "config.json"))); lab = json.load(open(os.path.join(d, "layout.json")))
tags, rows = lab["tags"], {int(k): v for k, v in lab.get("rows", {}).items()}
az = {int(k): z for k, z in cfg["antenna_zone"].items()}; wa = cfg["with_antennas"]; A = set(cfg["setA"]["ports"])
runs = [[json.loads(l) for l in open(os.path.join(d, f"t{k}.jsonl"))] for k in range(1, cfg["runs"] + 1)]
tot = collections.Counter(tags.values())
print(f"{cfg['title']}: {len(runs)} runs")
for a in sorted(az):
    own = az[a]; zp = collections.defaultdict(list); heard = collections.defaultdict(set); reads = []
    for R in runs:
        n = 0
        for r in R:
            for z in r["zircon_data"]:
                if z["ant_id"] != a:
                    continue
                n += z["seen_cnt"]
                if r["epc"] in tags:
                    zz = tags[r["epc"]]; zp[zz].append(z["peak_rssi"]); heard[zz].add(r["epc"])
        reads.append(n)
    zm = {z: np.mean(v) for z, v in zp.items()}
    i = Z6.index(own); nb = [Z6[j] for j in (i - 1, i + 1) if 0 <= j < 6 and Z6[j] in wa and Z6[j] in zm]
    m = zm[own] - max(zm[z] for z in nb) if own in zm and nb else float("nan")
    kind = cfg["setA"]["name"] if a in A else cfg["setB"]["name"]
    print(f" A{a} {kind:>12} zone {Z6.index(own) + 1} ({own}) | reads/run {np.mean(reads):6.0f} | margin {m:+5.1f} dB | "
          + " ".join(f"z{Z6.index(z) + 1}:{zm[z]:6.1f}({len(heard[z])}/{tot[z]})" if z in zm else f"z{Z6.index(z) + 1}:   -  (0/{tot[z]})" for z in Z6))
if "--tags" in sys.argv:
    want = sys.argv[sys.argv.index("--tags") + 1].split(",")
    for b in want:
        pk = collections.defaultdict(list)
        for R in runs:
            for r in R:
                if r["epc"].endswith(b.zfill(3)) and len(r["epc"]) == 24:
                    for z in r["zircon_data"]:
                        pk[z["ant_id"]].append(z["peak_rssi"])
        print(f" box {b}: " + (", ".join(f"A{a}({az[a]}) {np.mean(v):.1f} x{len(v)}" for a, v in sorted(pk.items(), key=lambda kv: -np.mean(kv[1]))) or "never heard"))
extra = collections.Counter(); best = {}
for R in runs:
    for r in R:
        if r["epc"] not in tags:
            extra[r["epc"]] += 1
            z = max(r["zircon_data"], key=lambda q: q["peak_rssi"]); best.setdefault(r["epc"], []).append((z["peak_rssi"], z["ant_id"]))
print(f" EPCs heard but not on the sheet: {len(extra)}")
for e, c in sorted(extra.items(), key=lambda kv: -max(p for p, _ in best[kv[0]]))[:25]:
    p, a = max(best[e]); print(f"   {e} runs {c} loudest A{a}({az[a]}) {p:.0f}")
