"""Turn the raw logs of one recording into a dataset folder the analysis can use.
  python prep_layout.py --out data_aisle_middle_lib --title "Aisle middle + lib" \
      --left lib_L_R1.txt lib_L_R2.txt lib_L_R3.txt --right lib_R_R1.txt lib_R_R2.txt lib_R_R3.txt \
      --seta-name "aisle middle" --seta-ports 1,3,5,7 --setb-name lib --setb-ports 2,4,6,8 [--labels labels/layout6_sheet.json]
Files are listed in run order (run 1, run 2, run 3). Left Zircon ports 1-4 become antennas 1-4; right Zircon ports 1-4 become antennas 5-8.
Reads are de-duplicated (the log viewer sometimes repeats screen chunks). Only known tag EPCs are kept. Writes t1.jsonl.., layout.json, config.json."""
import argparse, collections, json, os, re, shutil
import numpy as np

PFX = "1A112233445566778899"
RX = re.compile(r"\[\s*([\d.]+) s\]\s+ANT(\d)\s+EPC\s+([0-9A-F]+)\s+RSSI\s+(-?\d+)")


def agg(rs):
    rs = np.array(rs, float)      # median over ALL reads of the antenna's turn (not the device's last-8 ring buffer)
    return dict(seen_cnt=len(rs), avg_rssi=round(float(rs.mean()), 1), peak_rssi=float(rs.max()), median_rssi=float(np.median(rs)), rssi_stddev=round(float(rs.std(ddof=1)) if len(rs) > 1 else 0, 2))


def parse(path):
    t = open(path, encoding="utf-8", errors="replace").read(); seen = set(); g = collections.defaultdict(list)
    for m in RX.finditer(t):
        k = (m.group(1), m.group(3), m.group(4))
        if k in seen or not m.group(3).startswith(PFX):
            continue
        seen.add(k); g[(int(m.group(2)), m.group(3))].append(float(m.group(4)))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--title", required=True)
    ap.add_argument("--left", nargs="+", required=True); ap.add_argument("--right", nargs="+", required=True)
    ap.add_argument("--third", nargs="+", default=[], help="optional third Zircon's files (ports 1-4 become antennas 9-12), one per run")
    ap.add_argument("--labels", default="labels/layout6_sheet.json", help="JSON {\"tags\": {EPC: zone}} with zones FL,NL,L,R,NR,FR")
    ap.add_argument("--seta-name", default="set A"); ap.add_argument("--seta-ports", default="1,3,5,7")
    ap.add_argument("--setb-name", default="set B"); ap.add_argument("--setb-ports", default="2,4,6,8")
    ap.add_argument("--ant-zones", default="NL,NL,L,L,R,R,NR,NR", help="zone each antenna 1-8 (or 1-12 with --third) faces (left ports 1-4, right ports 1-4, third ports 1-4)")
    ap.add_argument("--src", default="raw_logs", help="folder holding the logs")
    ap.add_argument("--photos", nargs="*", default=[], help="optional photo files for the page")
    a = ap.parse_args()
    assert len(a.left) == len(a.right), "give the same number of left and right files (one per run)"
    assert not a.third or len(a.third) == len(a.left), "give one third-Zircon file per run"
    nant = 12 if a.third else 8; assert len(a.ant_zones.split(",")) == nant, f"--ant-zones needs {nant} entries"
    os.makedirs(a.out, exist_ok=True)
    for k, (lf, rf) in enumerate(zip(a.left, a.right), 1):
        d = collections.defaultdict(list)
        for side, off, f in (("L", 0, lf), ("R", 4, rf)) + ((("M", 8, a.third[k - 1]),) if a.third else ()):
            for (port, e), rs in parse(os.path.join(a.src, f)).items():
                d[e].append(dict(agg(rs), ant_id=off + port))
        with open(os.path.join(a.out, f"t{k}.jsonl"), "w") as fh:
            for e, zd in d.items():
                fh.write(json.dumps({"epc": e, "zircon_data": zd}) + "\n")
        print(f"run {k}: {len(d)} tags, left file {lf}, right file {rf}")
    shutil.copy(a.labels, os.path.join(a.out, "layout.json"))
    lab = json.load(open(a.labels))["tags"]
    heard = {e for k in range(1, len(a.left) + 1) for e in (json.loads(l)["epc"] for l in open(os.path.join(a.out, f"t{k}.jsonl")))}
    miss = sorted(e[-4:] for e in lab if e not in heard)
    print(f"labelled tags: {len(lab)}; heard in at least one run: {len([e for e in lab if e in heard])}; never heard: {miss}")
    cfg = dict(title=a.title, short=os.path.basename(a.out.rstrip('/\\')), runs=len(a.left),
               setA=dict(name=a.seta_name, ports=[int(x) for x in a.seta_ports.split(",")]), setB=dict(name=a.setb_name, ports=[int(x) for x in a.setb_ports.split(",")]),
               antenna_zone={str(i): z for i, z in zip(range(1, nant + 1), a.ant_zones.split(","))}, zones=["FL", "NL", "L", "R", "NR", "FR"],
               with_antennas=[z for z in ["FL", "NL", "L", "R", "NR", "FR"] if z in a.ant_zones.split(",")] if a.third else ["NL", "L", "R", "NR"], photos=a.photos)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    # which zone is each antenna loudest on? (check against the assumed ports 1,2 = NL ... 7,8 = NR)
    import zircon_v3 as v
    S = [v.read_scan(os.path.join(a.out, f"t{k}.jsonl")) for k in range(1, len(a.left) + 1)]
    ZC = ("FL", "NL", "L", "R", "NR", "FR") if a.third else ("NL", "L", "R", "NR")
    print(f"antenna | loudest zone (mean peak per zone {'/'.join(ZC)}) | assumed")
    for ant in range(1, nant + 1):
        row = []
        for z in ZC:
            vals = [np.mean([sc[e][ant]["peak"] for sc in S if e in sc and ant in sc[e]]) for e in lab if lab[e] == z and any(e in sc and ant in sc[e] for sc in S)]
            row.append(np.mean(vals) if vals else float("nan"))
        best = ZC[int(np.nanargmax(row))]
        print(f"  {ant} | {best} ({' / '.join('%.1f' % x for x in row)}) | {cfg['antenna_zone'][str(ant)]}{'' if best == cfg['antenna_zone'][str(ant)] else '   <-- differs, check the port map'}")
    print("config written:", os.path.join(a.out, "config.json"))


if __name__ == "__main__":
    main()
