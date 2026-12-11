"""Convert gateway raw-live files (raw_live_<ms>_<MAC>.jsonl, one JSON read per line) into the text-log form
prep_layout.py reads ("[ t s] ANTn EPC <epc> RSSI <dBm>"), one file per board per run.
  python analysis/rawlive_to_log.py <name> <L MAC> <R MAC> [--third <MAC>] <run dir or tar.gz> [<run dir or tar.gz> ...]
Each run is a pair of files with the same <ms> stamp; runs are numbered in time order across all sources.
The L board's ports 1-4 become antennas 1-4 and the R board's become 5-8; an optional third board (--third, zones 1-2 in the truck)
is written as side M, for prep_layout.py --third (antennas 9-12). Writes logs/truck/<name>_{L,R[,M]}_R<n>.txt."""
import glob, json, os, re, sys, tarfile, tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def files_in(src, tmp):
    if src.endswith(".tar.gz"):
        with tarfile.open(src) as t:
            members = [m for m in t.getmembers() if m.isfile() and re.search(r"raw_live_\d+_[0-9A-F-]+\.jsonl$", m.name)]
            t.extractall(tmp, members=members, filter="data")
        return glob.glob(os.path.join(tmp, "**", "raw_live_*.jsonl"), recursive=True)
    return glob.glob(os.path.join(src, "raw_live_*.jsonl"))


def main():
    args = sys.argv[1:]; mmac = None
    if "--third" in args:
        i = args.index("--third"); mmac = args[i + 1].replace(":", "-").upper(); del args[i:i + 2]
    name, lmac, rmac, srcs = args[0], args[1].replace(":", "-").upper(), args[2].replace(":", "-").upper(), args[3:]
    boards = [("L", lmac), ("R", rmac)] + ([("M", mmac)] if mmac else [])
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        for k, s in enumerate(srcs):
            for f in files_in(s, os.path.join(tmp, str(k))):
                m = re.search(r"raw_live_(\d+)_([0-9A-F-]+)\.jsonl$", os.path.basename(f))
                runs.setdefault(int(m.group(1)), {})[m.group(2)] = open(f, encoding="utf-8").read().splitlines()
        out = os.path.join(REPO, "logs", "truck"); os.makedirs(out, exist_ok=True)
        n = 0
        for stamp in sorted(runs):
            pair = runs[stamp]
            if any(mac not in pair for _, mac in boards):
                print(f"skip run {stamp}: boards {sorted(pair)}"); continue
            n += 1
            for side, mac in boards:
                rows = [json.loads(l) for l in pair[mac] if l.strip()]
                t0 = min(r["ts_ms"] for r in rows); cnt = [0] * 5
                with open(os.path.join(out, f"{name}_{side}_R{n}.txt"), "w", encoding="utf-8") as fh:
                    fh.write(f"# from raw_live_{stamp}_{mac}.jsonl, board {mac}\n")
                    for r in sorted(rows, key=lambda r: r["ts_ms"]):
                        fh.write(f"[{(r['ts_ms'] - t0) / 1000:10.3f} s] ANT{r['ant']} EPC {r['epc'].upper()} RSSI {int(r['rssi'])}\n"); cnt[r["ant"]] += 1
                print(f"R{n} {side} {mac} stamp {stamp}: A1-A4 = {'/'.join(map(str, cnt[1:]))}")


if __name__ == "__main__":
    main()
