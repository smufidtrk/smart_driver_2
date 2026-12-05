"""
Parse the Zircon placement-test logs (<layout>_<L|R>_<pwr>db_t<trials>.txt) into one read table.

  python analysis/placement_parse.py            -> analysis/out/placement_reads.csv + a run summary

The t123 files are RTT captures with three 60 s runs back to back, and the RTT viewer sometimes re-printed
chunks of the screen. Runs are split where the reader timestamp goes backwards or a new
"Reading (timestamp..." banner appears; inside a run, identical (timestamp, EPC, RSSI) lines are dropped.
"""
import glob, os, re
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
READ = re.compile(r"\[\s*([\d.]+) s\]\s+ANT(\d)\s+EPC\s+([0-9A-F]{24})\s+RSSI\s+(-?\d+) dBm")
NAME = re.compile(r"(\w+?)_(L|R)_(\d+)db_t(\d+)\.txt$")


def parse(path):
    m = NAME.search(os.path.basename(path))
    layout, side, pwr, tr = m.group(1), m.group(2), int(m.group(3)), m.group(4)
    runs, cur, last_ts = [], [], None
    for line in open(path, encoding="utf-8", errors="replace"):
        if "Reading (timestamp" in line:
            if cur: runs.append(cur)
            cur, last_ts = [], None
            continue
        r = READ.search(line)
        if not r: continue
        ts = float(r.group(1))
        if last_ts is not None and ts < last_ts - 5:  # timestamp jumped back: a new run (banner lost)
            runs.append(cur); cur = []
        cur.append((ts, int(r.group(2)), r.group(3), int(r.group(4))))
        last_ts = ts if last_ts is None else max(last_ts, ts)
    if cur: runs.append(cur)
    out = []
    runs = [r for r in runs if len(r) > 50]
    for i, rr in enumerate(runs):
        df = pd.DataFrame(rr, columns=["ts", "ant", "epc", "rssi"]).drop_duplicates()
        df["ts"] -= df.ts.min()
        trial = int(tr) if len(tr) == 1 else i + 1
        out.append(df.assign(layout=layout, side=side, power=pwr, trial=trial, file=os.path.basename(path)))
    return out


if __name__ == "__main__":
    parts = []
    for f in sorted(glob.glob(os.path.join(ROOT, "logs", "single_antenna", "*_[LR]_*db_t*.txt"))):
        parts += parse(f)
    D = pd.concat(parts, ignore_index=True)
    D["tag"] = D.epc.str[-3:]
    os.makedirs(os.path.join(ROOT, "analysis", "out"), exist_ok=True)
    D.to_csv(os.path.join(ROOT, "analysis", "out", "placement_reads.csv"), index=False)
    s = D.groupby(["layout", "side", "power", "trial"]).agg(
        ant=("ant", "first"), reads=("ts", "size"), dur=("ts", "max"), tags=("epc", "nunique"))
    print(s.to_string())
