"""
Collect the Zircon test output straight from J-Link, so nothing has to be copied out of RTT Viewer.

  python analysis/rtt_capture.py [name]          (RTT Viewer, or any J-Link RTT session, must be connected)

Connects to the J-Link RTT telnet server (localhost:19021, opened by RTT Viewer) and listens; RTT Viewer keeps
working as usual and you still type the menu choices there. Every reader run, from "[pwr] reader rails UP" to
"[pwr] reader rails DOWN", is saved as captures/<name>_R<n>.txt (n counts up per name, existing files are never
overwritten), and a one-line summary is printed. Everything received also goes to captures/raw_<date>.txt.

The name is read from captures/NAME.txt when a run ends (so it can be changed between runs without a restart),
else the command-line name, else "run".
"""
import os, re, socket, sys, time
from collections import Counter
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAP = os.path.join(ROOT, "captures")
HOST, PORT = "127.0.0.1", 19021
READ = re.compile(r"ANT(\d)\s+EPC\s+([0-9A-F]{24})\s+RSSI\s+(-?\d+)")
os.makedirs(CAP, exist_ok=True)


def log(msg):
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(os.path.join(CAP, "capture_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_name():
    p = os.path.join(CAP, "NAME.txt")
    if os.path.exists(p):
        n = open(p, encoding="utf-8").read().strip()
        if n: return re.sub(r"[^\w.-]+", "_", n)
    return sys.argv[1] if len(sys.argv) > 1 else "run"


def save(lines):
    name = run_name(); n = 1
    while os.path.exists(os.path.join(CAP, f"{name}_R{n}.txt")): n += 1
    path = os.path.join(CAP, f"{name}_R{n}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    reads = [m.groups() for m in map(READ.search, lines) if m]
    per_ant = Counter(a for a, _, _ in reads)
    tags = {e for _, e, _ in reads}
    cfg = next((l.split("Configured:")[1].strip() for l in lines if "Configured:" in l), "?")
    log(f"saved {os.path.relpath(path, ROOT)}: {len(reads)} reads, {len(tags)} tags, "
        f"per ANT {dict(sorted(per_ant.items()))} | {cfg}")


def main():
    raw = open(os.path.join(CAP, f"raw_{datetime.now():%Y%m%d}.txt"), "a", encoding="utf-8")
    log(f"capture started, name '{run_name()}'")
    while True:
        try:
            s = socket.create_connection((HOST, PORT), timeout=3)
        except OSError:
            log("no J-Link RTT server on 19021 (is RTT Viewer connected?); retrying in 5 s")
            time.sleep(5); continue
        log("connected to J-Link RTT")
        s.settimeout(1.0)
        pending, block, in_run = "", [], False
        try:
            while True:
                try:
                    d = s.recv(65536)
                except socket.timeout:
                    continue
                if not d: raise ConnectionError("closed")
                txt = d.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
                raw.write(txt); raw.flush()
                pending += txt
                *lines, pending = pending.split("\n")
                for line in lines:
                    if line.startswith(("SEGGER J-Link", "Process: ")): continue
                    if "reader rails UP" in line:
                        block, in_run = block + [line], True
                        log("run started")
                    elif in_run:
                        block.append(line)
                        if "reader rails DOWN" in line:
                            save(block); block, in_run = [], False
                    else:
                        block.append(line)  # menu lines before a run are kept for the next run's header
                        block = block[-40:]
        except (ConnectionError, OSError) as e:
            if in_run and block: save(block + ["[capture] connection lost before the run ended"])
            log(f"J-Link RTT connection lost ({e}); reconnecting")
            time.sleep(2)


if __name__ == "__main__":
    main()
