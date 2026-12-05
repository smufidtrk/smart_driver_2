"""Zone accuracy and signal of the hand-built (new) antenna against the current antenna, both from single-antenna runs.
  cd zircon_zone_model/zircon_zone_model/run && python ../../../analysis/new_antenna_model.py [--seeds 5]

Every set is the same kind of test: one antenna per zone, the left one on the L zone (left board), the right one on the
R zone (right board), one board at a time, about 60 s, 25 dBm (aisle corner: 20 s files). The left antenna becomes
antenna 3 and the right one antenna 5.
  new antenna     : logs/new_antenna/<layout>_bronze_{L,R}_R{k}.txt (bronze type, 1 December)
  current antenna : the November single-antenna logs in logs/single_antenna (<layout>_{L,R}_25db_t123.txt, aisle corner
                    as separate t1..t3 files); runs are paired by trial number, as many as both sides have
Scored with the package's flat model, same calibration, features and hidden-tag protocol as verify_sets.py (16 random
tag folds per seed, per tag = mean over the runs), on 2 zones (L, R: 16 tags) and 4 zones (NL..NR: 32 tags; not for
aisle corner, which had only the 16 L/R boxes). A tag that neither antenna heard in a run is kept as unheard and counts
against the antenna. Signal measures as in the package's analyze_new_antenna.py.
Writes analysis/out/new_antenna_model.json."""
import argparse, json, os, sys
import concurrent.futures as cf
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.getcwd(), "..", "code"))
import zircon_v3 as v
import zone_scorer as Z
import prep_layout as P

REPO = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "analysis"))
import placement_parse as PP
NEW = os.path.join(REPO, "logs", "new_antenna")
CUR = os.path.join(REPO, "logs", "single_antenna")
OUTD = os.path.join(REPO, "analysis", "out", "new_antenna_model")
LABELS = "labels/layout6_sheet.json"
ORDERS = {2: ["L", "R"], 4: ["NL", "L", "R", "NR"]}
ZO = ["FL", "NL", "L", "R", "NR", "FR"]

# name: (antenna, layout, left source, right source, zone sets); a source is ("new", pattern) | ("t123", file) | ("files", pattern)
SETS = {
    "new_aisle_middle":       ("new", "Aisle middle", ("new", "aisle_middle_bronze_L_R{k}.txt"), ("new", "aisle_middle_bronze_R_R{k}.txt"), (2, 4)),
    "new_aisle_middle_rerun": ("new", "Aisle middle, R rerun", ("new", "aisle_middle_bronze_L_R{k}.txt"), ("new", "aisle_middle_bronze_rerun_R_R{k}.txt"), (2, 4)),
    "new_aisle_middle_port4": ("new", "Aisle middle, both port 4", ("new", "aisle_middle_bronze_port4_L_R{k}.txt"), ("new", "aisle_middle_bronze_port4_R_R{k}.txt"), (2, 4)),
    "new_wall_middle":        ("new", "Wall middle (L flagged)", ("new", "wall_middle_bronze_L_R{k}.txt"), ("new", "wall_middle_bronze_R_R{k}.txt"), (2, 4)),
    "cur_aisle_middle":       ("current", "Aisle middle", ("t123", "aisle_middle_L_25db_t123.txt"), ("t123", "aisle_middle_R_25db_t123.txt"), (2, 4)),
    "cur_wall_middle":        ("current", "Wall middle", ("t123", "wall_middle_L_25db_t123.txt"), ("t123", "wall_middle_R_25db_t123.txt"), (2, 4)),
    "cur_lid_middle":         ("current", "Lid middle", ("t123", "lid_middle_L_25db_t123.txt"), ("t123", "lid_middle_R_25db_t123.txt"), (2, 4)),
    "cur_wall_corner":        ("current", "Wall corner", ("t123", "wall_corner_L_25db_t123.txt"), ("t123", "wall_corner_R_25db_t123.txt"), (2, 4)),
    "cur_aisle_corner":       ("current", "Aisle corner", ("files", "aisle_corner_L_25db_t{k}.txt"), ("files", "aisle_corner_R_25db_t{k}.txt"), (2,)),
}


def trials(src):
    """List of runs, each {epc: [rssi, ...]} (duplicate log lines removed, known tag prefix only)."""
    kind, f = src
    if kind == "t123":
        runs = [{e: g.rssi.astype(float).tolist() for e, g in df.groupby("epc")} for df in PP.parse(os.path.join(CUR, f))]
    else:
        base = NEW if kind == "new" else CUR; runs = []
        for k in (1, 2, 3):
            p = os.path.join(base, f.format(k=k))
            if os.path.exists(p):
                g = P.parse(p); runs.append({e: rs for (_port, e), rs in g.items()})
    return [{e: rs for e, rs in r.items() if e.startswith(P.PFX)} for r in runs]


def make(name, lsrc, rsrc):
    """Write a 2-antenna dataset t1..tn.jsonl: left -> antenna 3, right -> antenna 5; runs paired by trial number."""
    L, R = trials(lsrc), trials(rsrc); n = min(len(L), len(R)); d = os.path.join(OUTD, name); os.makedirs(d, exist_ok=True)
    for k in range(n):
        rows = {}
        for ant, run in ((3, L[k]), (5, R[k])):
            for e, rs in run.items():
                rows.setdefault(e, []).append(dict(P.agg(rs), ant_id=ant))
        with open(os.path.join(d, f"t{k + 1}.jsonl"), "w") as fh:
            for e, zd in rows.items():
                fh.write(json.dumps({"epc": e, "zircon_data": zd}) + "\n")
    return d, n, L[:n], R[:n]


def signal(runs, lab):
    """Signal measures of one antenna over its runs (see the package's analyze_new_antenna.py)."""
    rows = []
    for g in runs:
        for e, z in lab.items(): rows.append((z, max(g[e]) if e in g else -100.0, len(g[e]) if e in g else 0, e in g))
    zm = {z: np.mean([r[1] for r in rows if r[0] == z and r[3]]) for z in ZO if any(r[0] == z and r[3] for r in rows)}
    face = max(zm, key=zm.get); zi = ZO.index(face); adj = [ZO[j] for j in (zi - 1, zi + 1) if 0 <= j < 6 and ZO[j] in zm]
    own = [r for r in rows if r[0] == face]; ad = [r for r in rows if r[0] in adj]; ownh = [r[1] for r in own if r[3]]
    auc = lambda p, q: float(((np.array(p)[:, None] > np.array(q)[None, :]).sum() + 0.5 * (np.array(p)[:, None] == np.array(q)[None, :]).sum()) / (len(p) * len(q)))
    secs = 30.0  # reads per 30 s; aisle corner files are 20 s runs of one antenna, the others 60 s
    return dict(face=face, own=float(np.mean(ownh)), margin=float(np.mean(ownh) - np.mean([zm[z] for z in adj])),
                auc_adj=auc([r[1] for r in own], [r[1] for r in ad]), heard=float(np.mean([r[3] for r in own])),
                reads=float(np.mean([r[2] for r in own if r[3]])), zones_heard=sorted(zm, key=ZO.index))


def build(d, n, nz):
    order = ORDERS[nz]; lab6 = v.load_layout(LABELS); labs = {e: z for e, z in lab6.items() if z in order}
    scans = [v.normalise_scan(v.read_scan(os.path.join(d, f"t{k}.jsonl"))) for k in range(1, n + 1)]
    for sc in scans:                                    # keep unheard tags: they count as answers
        for e in labs:
            sc.setdefault(e, {})
    cfg = v.make_cfg(argparse.Namespace(ants="3,5", order=",".join(order), ant_x=None, zone_pos=None, ant_pos=None, robust=False,
                                        groups=None, ant_zone=None, nbr=False), scans, set(labs.values()))
    return dict(items=v.items_of(scans, labs, cfg), cfg=cfg, n=len(labs))


def rule(items, cfg):
    """Zone of the loudest antenna after calibration (antenna 3 -> L, 5 -> R); unheard by both -> uniform."""
    K = cfg.nz; out = []
    for e, k, st, z in items:
        pk = [r["peak"] if r else None for r in v.reads_of(st, [3, 5])]; p = np.zeros(K)
        if all(x is None for x in pk): p += 1.0 / K
        else: p[cfg.zones.index("L" if (pk[1] is None or (pk[0] is not None and pk[0] >= pk[1])) else "R")] = 1.0
        out.append(p)
    return np.array(out)


def job(a):
    from verify_all import scores
    name, d, n, nz, seed = a
    c = build(d, n, nz); items = c["items"]; rng = np.random.default_rng(10 + seed)
    tags = sorted({i[0] for i in items}); order = rng.permutation(len(tags)); fold = {tags[j]: k % 16 for k, j in enumerate(order)}
    out = {"model": np.zeros(4), "rule": np.zeros(4)}
    for f in range(16):
        te = [i for i in items if fold[i[0]] == f]
        if not te: continue
        tr = [i for i in items if fold[i[0]] != f]; truth = {i[0]: i[3] for i in te}
        out["model"] += scores(te, Z.Flat(tr, c["cfg"], rng).predict(te), truth); out["rule"] += scores(te, rule(te, c["cfg"]), truth)
    return dict(name=name, nz=nz, seed=seed, res={m: x.tolist() for m, x in out.items()}, n=c["n"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    lab = json.load(open(LABELS))["tags"]
    meta, jobs = {}, []
    for name, (ant, lay, ls, rs, zsets) in SETS.items():
        d, n, L, R = make(name, ls, rs)
        meta[name] = dict(antenna=ant, layout=lay, runs=n, left=signal(L, lab), right=signal(R, lab),
                          heard=[sum(1 for e in lab if e in L[k] or e in R[k]) for k in range(n)])
        jobs += [(name, d, n, nz, s) for nz in zsets for s in range(a.seeds)]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(job, jobs))
    for name in meta:
        for nz in (2, 4):
            R = [r for r in res if r["name"] == name and r["nz"] == nz]
            if not R: continue
            f = lambda k, i: float(np.mean([r["res"][k][i] / r["res"][k][i + 1] for r in R]))
            meta[name][f"z{nz}"] = dict(per_tag=f("model", 0), per_scan=f("model", 2), rule=f("rule", 0),
                                        sd=float(np.std([r["res"]["model"][0] / r["res"]["model"][1] for r in R])), n=R[0]["n"])
    json.dump(meta, open(os.path.join(REPO, "analysis", "out", "new_antenna_model.json"), "w"), indent=1)
    print(f"{'set':24s} {'layout':26s} runs | 2 zones tag/scan/rule | 4 zones tag/scan/rule | L: face lvl margin sep reads heard | R: same")
    for name, m in meta.items():
        z = lambda nz: (f"{100 * m[f'z{nz}']['per_tag']:5.1f} {100 * m[f'z{nz}']['per_scan']:5.1f} {100 * m[f'z{nz}']['rule']:5.1f}" if f"z{nz}" in m else "   -     -     -  ")
        s = lambda x: f"{x['face']:2s} {x['own']:6.1f} {x['margin']:4.1f} {x['auc_adj']:.2f} {x['reads']:5.1f} {100 * x['heard']:3.0f}%"
        print(f"{name:24s} {m['layout']:26s} {m['runs']}    | {z(2)}     | {z(4)}     | {s(m['left'])} | {s(m['right'])}  zones {m['left']['zones_heard']}")
