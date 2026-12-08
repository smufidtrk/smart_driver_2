"""
Run the Zircon RFID read test on one or more boards through J-Link RTT and save each run's log.

  python analysis/zircon_run.py <name> <rounds> L=19031:50128329 R=19032:51018004 [--start 1] [--attempts 3]

Each board is <side>=<RTT telnet port>:<J-Link serial>. The script opens its own J-Link Commander session per
board (close RTT Viewer first) and closes them at the end. "<side>=<port>" alone uses an RTT session that is
already running and cannot recover that board.

Every round starts all boards at the same time and waits until all of them finish. The menu answers are the
lib_aislecorner settings: internal PA, 25 dBm, US, hop all channels, dense reader, Q=2, 120 s, RX gain and
RSSI calibration unchanged, no EPC filter, auto-sweep ANT1->ANT4 with the default 30 s dwell.

Recovery: the left board's RTT control block sometimes gets corrupted while the nRF talks to the QM100 (garbage
read pointer, no more output). If any board fails, the boards still reading are stopped early (any key), every
board that is not back at the main menu is reset through J-Link and its RTT session reopened, and the whole round
is repeated (up to --attempts times), so the boards always run together. A reader that runs but reads nothing
on an antenna (the QM100 stall, cleared only by a power cycle) stops the script.

Logs: logs/lib/<name>_<side>_R<n>.txt (the board output, with the keys sent marked "  < x");
failed attempts are kept as logs/lib/failed/<name>_<side>_R<n>_fail<k>.txt.
"""
import os, re, socket, subprocess, sys, tempfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "logs", "lib")
JLINK = r"C:\Program Files\SEGGER\JLink_V994\JLink.exe"
DEVICE = ["-device", "nRF54L15_M33", "-if", "SWD", "-speed", "4000", "-autoconnect", "1", "-NoGui", "1"]
ENTER = "\r"
SUMMARY = re.compile(r"sweep reads A1-A4 = (\d+)/(\d+)/(\d+)/(\d+) \(total (\d+)\)|live ANT(\d), (\d+) read\(s\)")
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


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class Board:
    def __init__(self, side, port, sn=None):
        self.side, self.port, self.sn = side, port, sn
        self.proc, self.s, self.alive = None, None, False
        self.text, self.log, self.lock = "", [], threading.Lock()

    # ---- J-Link session ----
    def open(self):
        if self.sn:
            self.proc = subprocess.Popen([JLINK, "-USB", self.sn, *DEVICE, "-RTTTelnetPort", str(self.port)],
                                         stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.time()
        while True:
            try:
                self.s = socket.create_connection(("127.0.0.1", self.port), timeout=2); break
            except OSError:
                if time.time() - t0 > 25: raise RuntimeError(f"{self.side}: no RTT server on {self.port}")
                time.sleep(0.5)
        self.s.settimeout(0.2); self.alive = True
        threading.Thread(target=self._rx, daemon=True).start()

    def close(self):
        self.alive = False
        try: self.s.close()
        except Exception: pass
        if self.proc:
            self.proc.kill(); self.proc.wait(); self.proc = None
            time.sleep(1)

    def jlink_cmd(self, *cmds):
        f = tempfile.NamedTemporaryFile("w", suffix=".jlink", delete=False)
        f.write("\n".join(["connect", *cmds, "exit"]) + "\n"); f.close()
        out = subprocess.run([JLINK, "-USB", self.sn, *DEVICE, "-CommandFile", f.name],
                             capture_output=True, text=True, timeout=60).stdout
        os.unlink(f.name)
        return out

    def reset(self):
        """Reset the board through J-Link and reopen RTT (a session open across a reset goes stale)."""
        self.close()
        self.jlink_cmd("r", "g")
        time.sleep(1.5)
        self.open()
        self.drain()
        with self.lock:
            ok = "Quit:" in self.text[-300:]
        return ok

    def drain(self, quiet=2.0, limit=30):
        """Wait until no output arrives for `quiet` s (J-Link replays buffered output to a new client)."""
        t0 = time.time()
        while time.time() - t0 < limit:
            n = len(self.text); time.sleep(quiet)
            if n == len(self.text): return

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

    # ---- menu driving ----
    def send(self, keys):
        self.s.sendall(keys.encode())
        with self.lock:
            self.log.append(f"\n  < {keys.strip() or '<Enter>'}\n")

    def wait_for(self, needle, since, timeout, abort=None):
        """Wait until `needle` shows up in the output received after `since`; returns its end, -1 on timeout,
        -2 if `abort` is set first."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                i = self.text.find(needle, since)
            if i >= 0: return i + len(needle)
            if abort is not None and abort.is_set(): return -2
            time.sleep(0.05)
        return -1

    def wait_prompt(self, since, timeout=5):
        """After a prompt's title, wait for the line that asks for input."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                tail = self.text[since:]
            last = tail.split("\n")[-1]
            if last.rstrip().endswith(":") and any(k in last for k in ("Choice", "[Y/n]", "[Enter=", "(0-")):
                time.sleep(0.15); return True
            time.sleep(0.05)
        return False


def run_one(b, abort, res):
    """Drive one run on board b. res[side] = dict(ok, state, msg, text). state: 'menu' when the board ended
    back at the main menu, 'unknown' otherwise."""
    with b.lock:
        b.text, b.log = "", []
    b.send("1")
    pos, r = 0, dict(ok=False, state="unknown", msg="")
    for i, (needle, keys, enter) in enumerate(STEPS):
        p = b.wait_for(needle, pos, 30 if i <= 1 else 15, abort)
        if p < 0:
            r["msg"] = "aborted (other board failed)" if p == -2 else f"stuck waiting for '{needle}'"
            abort.set(); break
        pos = p
        if keys is None: continue
        if not b.wait_prompt(pos):
            r["msg"] = f"no input prompt after '{needle}'"; abort.set(); break
        if keys: b.send(keys)
        if enter:
            time.sleep(0.3); b.send(ENTER)
        if b.wait_for(STEPS[i + 1][0], pos, 4) < 0:
            b.send("\n" if enter else ENTER)
    else:
        # reading: wait for the end; if another board fails meanwhile, stop this one early
        t0, stopped = time.time(), False
        while True:
            p = b.wait_for("rails DOWN", pos, 1)
            if p >= 0: break
            if abort.is_set() and not stopped:
                b.send("x"); stopped = True
            if time.time() - t0 > 180:
                r["msg"] = "no 'rails DOWN' within 180 s"; abort.set(); break
        if p >= 0:
            # after a reboot J-Link streams raw memory, which can contain the "rails DOWN" string itself: only
            # trust the end of the run if the firmware's read summary is there too
            with b.lock:
                r["state"] = "menu" if SUMMARY.search(b.text, pos) else "unknown"
            if stopped:
                r["msg"] = "stopped early (other board failed)"
            else:
                time.sleep(0.5)
                with b.lock:
                    m = SUMMARY.findall(b.text)
                if not m:
                    r["msg"] = "no read summary"; abort.set()
                elif m[-1][5]:  # single antenna: "live ANTn, N read(s)"
                    ant, cnt = int(m[-1][5]), int(m[-1][6])
                    r["counts"] = [cnt]
                    if cnt == 0:
                        r["msg"], r["stall"] = f"reader stall: ANT{ant} 0 reads", True; abort.set()
                    else:
                        r["ok"], r["msg"] = True, f"ANT{ant} {cnt} reads"
                else:
                    a = [int(x) for x in m[-1][:5]]
                    r["counts"] = a
                    with b.lock:
                        n_reads = len(re.findall(r"\] ANT\d\s+EPC", b.text[pos:]))
                    if n_reads < 0.5 * a[4]:
                        # a board that resets mid-run can make J-Link stream old RTT memory, including an earlier
                        # run's summary: only trust a summary backed by this run's read lines
                        r["msg"] = f"summary {a[4]} reads but only {n_reads} read lines (board reset, old memory replayed)"
                        abort.set()
                    elif 0 in a[:4]:
                        r["msg"], r["stall"] = f"reader stall: A1-A4 = {a[0]}/{a[1]}/{a[2]}/{a[3]}", True
                        abort.set()
                    else:
                        r["ok"], r["msg"] = True, f"A1-A4 = {a[0]}/{a[1]}/{a[2]}/{a[3]} (total {a[4]})"
    time.sleep(0.5)
    with b.lock:
        r["text"] = "".join(b.log)
    res[b.side] = r


def trim_replay(text):
    """J-Link can replay the end of an earlier run into a new connection: keep only the run that was configured
    (from the end of the last earlier run, i.e. the last 'rails DOWN' before this run's 'rails UP')."""
    L = text.split("\n")
    cfg = next((i for i, l in enumerate(L) if "Configured:" in l), None)
    if cfg is None: return text
    ups = [i for i in range(cfg) if "rails UP" in L[i]]
    if not ups: return text
    downs = [i for i in range(ups[-1]) if "rails DOWN" in L[i]]
    return "\n".join(L[downs[-1] + 1:]) if downs else text


def save(name, side, n, text, suffix=""):
    if not suffix: text = trim_replay(text)
    d = os.path.join(LOGS, "failed") if suffix else LOGS; os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{name}_{side}_R{n}{suffix}.txt")
    k = 1
    while os.path.exists(path):
        path = os.path.join(d, f"{name}_{side}_R{n}{suffix}_{k}.txt"); k += 1
    open(path, "w", encoding="utf-8").write(text)
    return os.path.basename(path)


def main():
    name, rounds = sys.argv[1], int(sys.argv[2])
    opt = lambda f, d: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
    start, attempts = int(opt("--start", 1)), int(opt("--attempts", 3))
    # short diagnostic runs: --dur <menu index, 0=10 s 1=30 s 2=60 s 4=120 s>  --dwell <s per antenna, 5-60>
    # --power <menu index, 1=5 dBm ... 5=25 dBm 6=30 dBm>
    for flag, step in (("--dur", "Duration choice"), ("--dwell", "Antenna switch time"), ("--power", "QM100 TX power")):
        if flag in sys.argv:
            v = opt(flag, None)
            STEPS[:] = [(n, v if n == step else k, e) for n, k, e in STEPS]
    # --ant <1-4>: "Select ONE antenna" instead of the auto-sweep (no dwell question)
    if "--ant" in sys.argv:
        ant = opt("--ant", "1")
        i = [s[0] for s in STEPS].index("RFID read mode")
        STEPS[i:i + 2] = [("RFID read mode", "2", False), ("Which antenna", ant, True)]
    boards = []
    for a in sys.argv[3:]:
        if "=" not in a or a.startswith("-"): continue
        side, rest = a.split("=")
        port, _, sn = rest.partition(":")
        boards.append(Board(side, int(port), sn or None))
    try:
        for b in boards:
            b.open()
        for b in boards:
            b.drain()
        for n in range(start, start + rounds):
            for k in range(1, attempts + 1):
                log(f"round R{n} attempt {k}: starting {', '.join(b.side for b in boards)}")
                abort, res = threading.Event(), {}
                th = [threading.Thread(target=run_one, args=(b, abort, res)) for b in boards]
                for t in th: t.start()
                for t in th: t.join()
                ok = all(res[b.side]["ok"] for b in boards)
                for b in boards:
                    r = res[b.side]
                    f = save(name, b.side, n, r["text"], "" if ok else f"_fail{k}")
                    log(f"   {b.side}: {'OK  ' if r['ok'] else 'FAIL'} {r['msg']} -> {f}")
                if ok: break
                if any(res[b.side].get("stall") for b in boards):
                    log("stopping: a reader is stalled (0 reads on an antenna); power-cycle that board"); return
                for b in boards:
                    if res[b.side]["state"] != "menu":
                        if not b.sn:
                            log(f"stopping: {b.side} is not at the menu and has no J-Link serial to reset it"); return
                        log(f"   {b.side}: resetting through J-Link")
                        if not b.reset():
                            log(f"stopping: {b.side} did not come back to the main menu"); return
                time.sleep(3)
            else:
                log(f"stopping: round R{n} failed {attempts} times"); return
            time.sleep(5)
        log("all rounds done")
    finally:
        for b in boards:
            b.close()


if __name__ == "__main__":
    main()
