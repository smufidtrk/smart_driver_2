"""Per-antenna signal of 8-antenna runs, in the user's zone numbers (zone 1..6), several runs side by side.
  python analysis/port_compare.py lib_aislecorner lib_aislecorner_plastic lib_aislecorner_plastic_newR

For each run name, reads logs/lib/<name>_{L,R}_R{1,2,3}.txt. Antenna = board port (L 1-4 -> A1-A4, R 1-4 -> A5-A8).
Per antenna: reads per round, tags heard per round, the zone it should face, the zone it hears loudest (mean peak RSSI
over the heard tags of that zone), its level there, and how far the zone it should face is behind the loudest one."""
import json, os, sys
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "zircon_zone_model", "zircon_zone_model", "code"))
import prep_layout as P

_lf = sys.argv[sys.argv.index("--labels") + 1] if "--labels" in sys.argv else "layout6_sheet.json"   # e.g. --labels layout6_newgt.json
LAB = json.load(open(os.path.join(REPO, "zircon_zone_model", "zircon_zone_model", "run", "labels", _lf)))["tags"]
ZN = {"FL": 1, "NL": 2, "L": 3, "R": 4, "NR": 5, "FR": 6}
FACES = {1: 2, 2: 2, 3: 3, 4: 3, 5: 4, 6: 4, 7: 5, 8: 5}   # antenna -> zone it should face
if "--faces" in sys.argv:   # e.g. --faces 2,2,3,3,5,5,4,4 (zone faced by A1..A8)
    FACES = {a: int(z) for a, z in enumerate(sys.argv[sys.argv.index("--faces") + 1].split(","), 1)}


def runs(name):
    out = []
    for k in (1, 2, 3):
        r = {}
        for side, off in (("L", 0), ("R", 4)):
            p = os.path.join(REPO, "logs", "lib", f"{name}_{side}_R{k}.txt")
            if not os.path.exists(p):
                continue
            for (port, e), rs in P.parse(p).items():
                if e in LAB:
                    r.setdefault(int(port) + off, {})[e] = rs
        if r:
            out.append(r)
    return out


def table(name):
    R = runs(name); rows = {}
    for a in range(1, 9):
        per = [r.get(a, {}) for r in R]
        reads = np.mean([sum(len(v) for v in g.values()) for g in per])
        heard = np.mean([len(g) for g in per])
        zp = {}
        for g in per:
            for e, rs in g.items():
                zp.setdefault(ZN[LAB[e]], []).append(max(rs))
        zm = {z: float(np.mean(v)) for z, v in zp.items()}
        loud = max(zm, key=zm.get) if zm else None
        face = FACES[a]
        rows[a] = dict(reads=reads, heard=heard, face=face, loud=loud, lvl=zm.get(loud, np.nan),
                       behind=(zm[loud] - zm[face]) if face in zm and loud else np.nan, own=zm.get(face, np.nan))
    return len(R), rows


if __name__ == "__main__":
    opt = ("--labels", "--faces")
    names = [a for i, a in enumerate(sys.argv[1:], 1) if a not in opt and sys.argv[i - 1] not in opt]
    T = {n: table(n) for n in names}
    for n in names:
        print(f"\n{n}  ({T[n][0]} rounds)")
        print(" ant  faces | reads/rd  tags/rd | loudest zone  level | own zone level  behind loudest")
        for a, r in T[n][1].items():
            print(f"  A{a}  zone {r['face']} | {r['reads']:7.0f}  {r['heard']:7.1f} | zone {r['loud']}  {r['lvl']:7.1f} | {r['own']:7.1f}  {r['behind']:5.1f} dB")
