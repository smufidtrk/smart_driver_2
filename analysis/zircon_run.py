"""
Run the Zircon RFID read test on one or more boards through J-Link RTT and save each run's log.

  python analysis/zircon_run.py <name> <rounds> L=19031 R=19032 [--start 1]

Each board needs a J-Link session with an RTT telnet port, e.g. (keeps running in the background):
  JLink.exe -USB <SN> -device nRF54L15_M33 -if SWD -speed 4000 -autoconnect 1 -RTTTelnetPort 19031 -NoGui 1

Every round starts all boards at the same time and waits until all of them finish. The menu answers are the
lib_aislecorner settings: internal PA, 25 dBm, US, hop all channels, dense reader, Q=2, 120 s, RX gain and
RSSI calibration unchanged, no EPC filter, auto-sweep ANT1->ANT4 with the default 30 s dwell.
Logs: <name>_<side>_R<n>.txt in the project root (the board output, with the keys sent marked "  < x").
"""
import os, socket, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTER = "\r"
# (text that must appear after the previous answer, keys to send, needs Enter)
STEPS = [
    ("rails UP", None, False),                  # after the main-menu "1"
    ("TX power SOURCE", "1", False),
    ("QM100 TX power", "5", False),            # 25 dBm
    ("Region", "1", False),                    # America
    ("Frequency", "0", False),                 # hop all channels
    ("Reader sensitivity", "1", False),        # dense reader
    ("Query Q value", "2", True),
    ("Duration choice", "4", True),            # 120 s
    ("Change RX gain", "n", False),
    ("Change RSSI calibration", "n", False),
    ("Filter tags by EPC", "n", False),
    ("RFID read mode", "1", False),            # auto-sweep ANT1..4
    ("Antenna switch time", "", True),         # default 30 s
    ("Press any key to stop early", None, False),
]


class Board:
    def __init__(self, side, port):
        self.side, self.port = side, port
        self.s = socket.create_connection(("127.0.0.1", port), timeout=5); self.s.settimeout(0.2)
        self.text, self.log, self.lock = "", [], threading.Lock()
        self.alive = True
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        while self.alive:
            try:
                d = self.s.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not d: break
            t = d.decode("utf-8", "replace").replace("\x00", "")
            with self.lock:
                self.text += t; self.log.append(t)

    def send(self, keys):
        self.s.sendall(keys.encode())
        with self.lock:
            self.log.append(f"\n  < {keys.strip() or '<Enter>'}\n")

    def wait_for(self, needle, since, timeout):
        """Wait until `needle` shows up in the output received after position `since`; returns its end."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                i = self.text.find(needle, since)
            if i >= 0: return i + len(needle)
            time.sleep(0.05)
        return -1

    def wait_prompt(self, since, timeout=5):
        """After a prompt's title, wait for the line that asks for input (ends with ':' and no newline yet)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                tail = self.text[since:]
            last = tail.split("\n")[-1]
            if last.rstrip().endswith(":") and any(k in last for k in ("Choice", "[Y/n]", "[Enter=", "(0-")):
                time.sleep(0.15); return True
            time.sleep(0.05)
        return False


def run_one(b, name, n, results):
    """Drive one run on board b; save the log; results[side] = (ok, message)."""
    with b.lock:
        b.text, b.log = "", []
    b.send("1")
    pos = 0
    for i, (needle, keys, enter) in enumerate(STEPS):
        timeout = 30 if i <= 1 else 15   # firmware download comes before the TX power question
        p = b.wait_for(needle, pos, timeout)
        if p < 0:
            results[b.side] = (False, f"stuck waiting for '{needle}'"); break
        pos = p
        if keys is None: continue
        if not b.wait_prompt(pos):
            results[b.side] = (False, f"no input prompt after '{needle}'"); break
        if keys: b.send(keys)
        if enter:
            time.sleep(0.3); b.send(ENTER)
        # the next question must appear; if it doesn't, the firmware may want an Enter after the key
        nxt = STEPS[i + 1][0]
        if b.wait_for(nxt, pos, 4) < 0:
            b.send("\n" if enter else ENTER)
    else:
        results[b.side] = (True, "reading")
        p = b.wait_for("rails DOWN", pos, 120 + 60)
        results[b.side] = (p >= 0, "done" if p >= 0 else "no 'rails DOWN' within 180 s")
        time.sleep(0.5)
    with b.lock:
        txt = "".join(b.log)
    path = os.path.join(ROOT, f"{name}_{b.side}_R{n}.txt")
    if os.path.exists(path):
        path = path.replace(".txt", f"_{int(time.time())}.txt")
    open(path, "w", encoding="utf-8").write(txt)
    reads = txt.count(" EPC ")
    summ = [l.strip() for l in txt.split("\n") if "read(s)" in l]
    results[b.side] = (*results[b.side], os.path.basename(path), reads, summ[-1] if summ else "")


def main():
    name, rounds = sys.argv[1], int(sys.argv[2])
    start = int(sys.argv[sys.argv.index("--start") + 1]) if "--start" in sys.argv else 1
    # short diagnostic runs: --dur <menu index, 0=10 s 1=30 s 2=60 s 4=120 s>  --dwell <s per antenna, 5-60>
    for flag, step in (("--dur", "Duration choice"), ("--dwell", "Antenna switch time"),
                       ("--power", "QM100 TX power")):  # --power <menu index, 1=5 dBm ... 5=25 dBm 6=30 dBm>

        if flag in sys.argv:
            v = sys.argv[sys.argv.index(flag) + 1]
            STEPS[:] = [(n, v if n == step else k, e) for n, k, e in STEPS]
    boards = [Board(a.split("=")[0], int(a.split("=")[1])) for a in sys.argv[3:] if "=" in a]
    # J-Link replays RTT output it buffered while no client was connected: wait until every board is quiet for
    # 2 s, so that old output does not end up in (or confuse) the first run's log
    t0 = time.time()
    while time.time() - t0 < 30:
        sizes = [len(b.text) for b in boards]; time.sleep(2)
        if sizes == [len(b.text) for b in boards]: break
    for n in range(start, start + rounds):
        print(f"{time.strftime('%H:%M:%S')} round R{n}: starting {', '.join(b.side for b in boards)}", flush=True)
        results = {}
        th = [threading.Thread(target=run_one, args=(b, name, n, results)) for b in boards]
        for t in th: t.start()
        for t in th: t.join()
        for b in boards:
            r = results[b.side]
            print(f"   {b.side}: {'OK ' if r[0] else 'FAIL'} {r[1]} -> {r[2]}, {r[3]} reads | {r[4]}", flush=True)
        if not all(results[b.side][0] for b in boards):
            print("stopping: a board did not finish cleanly", flush=True); return
        time.sleep(5)
    print(f"{time.strftime('%H:%M:%S')} all rounds done", flush=True)


if __name__ == "__main__":
    main()
