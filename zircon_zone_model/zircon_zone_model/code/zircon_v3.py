#!/usr/bin/env python3
"""Zircon signature model v3: the zone is learned from the WHOLE pattern of reads across ALL antennas, not from "antenna j belongs to zone j".
A zone may have no antenna at all (an outer zone is recognised by being weak on every antenna, with a tilt toward the nearer side).

Per tag, per scan, from every antenna: peak, median, average, log2(reads), heard flag, level relative to the loudest antenna,
all pairwise antenna differences (peak, median, average, reads), the overall level (top peak, mean peak, total reads, antennas heard),
the read spread (standard deviation, per antenna and pair difference), the branch rule-algo score (per antenna and pair difference) and WCL shares (each antenna's share of the peak-RSSI weight, exponent 30, and of the read count).
Optional --ant-x (antenna positions along the rack, inches): weighted-centroid positions of the tag (peak weight exponent 30 as the branch, exponent 20 = free-space 1/d range, read-count weight),
a range proxy per antenna from RSSI, and where the tag sits relative to each antenna.
Classes = zones, any number, in rack order (--order NL,L,R,NR) so neighbours are known. Models: multiclass HistGB + multinomial logistic, averaged.
Every scan is self-calibrated by default (--no-scan-norm switches it off). Training copies: common level shift +-3 dB (power / tag gain) and independent per-antenna jitter.

  eval     python zircon_v3.py eval    --layout layout.json --scans a.jsonl b.jsonl --order NL,L,R,NR [--ants 1,2] [--ant-x 18,54]
  train    python zircon_v3.py train   --layout layout.json --scans a.jsonl --order ... --out model.pkl
  predict  python zircon_v3.py predict --model model.pkl --scan new.jsonl --out result.csv
"""
import argparse, copy, csv, itertools, math, os, pickle, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zircon_poc import read_scan, load_layout, wilson
from sklearn.ensemble import HistGradientBoostingClassifier as HGC, HistGradientBoostingRegressor as HGR
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FLOOR = -100.0


def normalise_scan(scan):
    """Self-calibrating scan: per antenna, shift every tag's levels so the median tag sits at -40 dBm and scale read counts so the median tag has 50 reads.
    Reader power, cable loss, antenna gain and a global change in reads cancel; only the pattern between tags and antennas stays."""
    out = {e: {} for e in scan}
    for a in sorted({a for d in scan.values() for a in d}):
        rows = [(e, d[a]) for e, d in scan.items() if a in d and np.isfinite(d[a]["peak"]) and d[a]["seen"] > 0]
        if not rows:
            continue
        mp = float(np.median([r["peak"] for _, r in rows])); ms = max(float(np.median([r["seen"] for _, r in rows])), 1.0)
        for e, r in rows:
            sh = -40.0 - mp
            out[e][a] = dict(seen=r["seen"] / ms * 50.0, peak=r["peak"] + sh, med=(r["med"] + sh) if np.isfinite(r["med"]) else r["med"], avg=(r["avg"] + sh) if np.isfinite(r["avg"]) else r["avg"], std=r["std"])
    return {e: d for e, d in out.items() if d}
WCL_EXP = 30.0
NEW = "V3 final"


class Cfg:
    pass


def make_cfg(args, scans, layout_zones):
    c = Cfg(); ids = sorted({a for sc in scans for d in sc.values() for a in d})
    c.ants = [int(v) for v in args.ants.split(",")] if args.ants else ids
    c.zones = args.order.split(",") if args.order else sorted(set(layout_zones), key=lambda z: (len(z), z))
    missing = set(layout_zones) - set(c.zones)
    assert not missing, f"zones in layout but not in --order: {missing}"
    c.nz = len(c.zones); c.antx = [float(v) for v in args.ant_x.split(",")] if getattr(args, "ant_x", None) else None
    c.robust = bool(getattr(args, "robust", False)); c.groups = [[int(v) for v in g.split(",")] for g in args.groups.split(";")] if getattr(args, "groups", None) else None
    az = getattr(args, "ant_zone", None)
    c.antzone = [c.zones.index(dict(kv.split(":") for kv in az.split(","))[str(a)]) for a in c.ants] if az else None     # zone each antenna belongs to
    c.nbr = bool(getattr(args, "nbr", False)) and c.antzone is not None
    c.names = names_of(len(c.ants), c.antx is not None, c.robust, c)
    zp, ap = getattr(args, "zone_pos", None), getattr(args, "ant_pos", None); c.geo = bool(zp and ap)
    if c.geo:
        z3, a3 = parse_pos(zp), parse_pos(ap)
        c.D = np.array([[float(np.linalg.norm(np.array(z3[z]) - np.array(a3[str(a)]))) for z in c.zones] for a in c.ants])      # distance antenna j -> centre of zone c
    return c


def parse_pos(spec):
    d = {}
    for it in spec.split(","):
        k, v = it.split("="); xyz = [float(u) for u in v.split(":")]; d[k.strip()] = xyz + [0.0] * (3 - len(xyz))
    return d


def names_of(n, wcl, robust=False, cfg=None):
    nm = [f"{k}_{j + 1}" for k in ("pk", "med", "avg", "seen", "heard", "rel") for j in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        nm += [f"d{k}_{i + 1}{j + 1}" for k in ("pk", "med", "avg", "seen")]
    nm += ["top_peak", "mean_peak", "tot_seen", "n_heard"]
    nm += [f"algo_{j + 1}" for j in range(n)] + [f"wclp_{j + 1}" for j in range(n)] + [f"wcls_{j + 1}" for j in range(n)] + [f"dalgo_{i + 1}{j + 1}" for i, j in itertools.combinations(range(n), 2)]
    nm += [f"std_{j + 1}" for j in range(n)] + [f"dstd_{i + 1}{j + 1}" for i, j in itertools.combinations(range(n), 2)]
    if robust:
        nm += [f"spk_{j + 1}" for j in range(n)]
    if cfg is not None and getattr(cfg, "nbr", False):
        zs = sorted(set(cfg.antzone))
        nm += [f"nd_pk_{j + 1}" for j in range(n)] + [f"nd_seen_{j + 1}" for j in range(n)] + [f"fd_pk_{j + 1}" for j in range(n)]
        nm += [f"zpk_{cfg.zones[z]}" for z in zs] + [f"zsn_{cfg.zones[z]}" for z in zs] + [f"zgap_{cfg.zones[a]}_{cfg.zones[b]}" for a in zs for b in zs if b == a + 1]
        nm += ["top_zone", "top2_gap", "top2_adjacent"]
    if wcl:
        nm += ["wcl30_x", "wcl20_x", "wclseen_x"] + [f"range_{j + 1}" for j in range(n)] + [f"off30_{j + 1}" for j in range(n)]
    return nm


def reads_of(st, ants, shift=0.0, jit=None):
    rs = []
    for i, a in enumerate(ants):
        d = st.get(a)
        if d and d["seen"] > 0 and np.isfinite(d["peak"]):
            s = shift + (0.0 if jit is None else jit[i]); pk = d["peak"]
            rs.append(dict(seen=float(d["seen"]), peak=pk + s, med=(d["med"] if np.isfinite(d["med"]) else pk) + s, avg=(d["avg"] if np.isfinite(d["avg"]) else pk) + s, std=float(d["std"]) if np.isfinite(d.get("std", np.nan)) else 0.0))
        else:
            rs.append(None)
    return rs


def feats(reads, cfg):
    n = len(reads); hd = [1.0 if r else 0.0 for r in reads]
    pk = [r["peak"] if r else FLOOR for r in reads]; md = [r["med"] if r else FLOOR for r in reads]; av = [r["avg"] if r else FLOOR for r in reads]
    sn = [math.log2(r["seen"] + 1) if r else 0.0 for r in reads]; top = max(pk)
    f = pk + md + av + sn + hd + [(pk[j] - top) if hd[j] else -60.0 for j in range(n)]
    for i, j in itertools.combinations(range(n), 2):
        both = hd[i] and hd[j]
        f += [pk[i] - pk[j] if both else 0.0, md[i] - md[j] if both else 0.0, av[i] - av[j] if both else 0.0, sn[i] - sn[j] if both else 0.0]
    heard = [p for p in pk if p > FLOOR]
    f += [top, float(np.mean(heard)) if heard else FLOOR, sum(sn), sum(hd)]
    al = [r["avg"] + 0.7 * r["peak"] + 15 * math.log2(r["seen"] + 1) + (-20 if r["seen"] <= 3 else 0) if r else -500.0 for r in reads]      # the branch rule-algo score
    wp = [10 ** (pk[j] / WCL_EXP) if hd[j] else 0.0 for j in range(n)]; rd = [r["seen"] if r else 0.0 for r in reads]
    f += al + [w / sum(wp) if sum(wp) else 1.0 / n for w in wp] + [w / sum(rd) if sum(rd) else 1.0 / n for w in rd]                          # WCL shares: peak weight (exp 30) and read count
    f += [al[i] - al[j] if (hd[i] and hd[j]) else 0.0 for i, j in itertools.combinations(range(n), 2)]
    sd = [r["std"] if r else 0.0 for r in reads]
    f += sd + [sd[i] - sd[j] if (hd[i] and hd[j]) else 0.0 for i, j in itertools.combinations(range(n), 2)]                              # read spread
    if getattr(cfg, "robust", False):
        f += [(r["peak"] - r["med"]) if r else 0.0 for r in reads]                                                                           # spike indicator: a peak far above the median is a reflection or a fade, so the model can distrust that antenna
    if getattr(cfg, "nbr", False):
        az = cfg.antzone; zs = sorted(set(az))
        zp = {z: max([pk[j] for j in range(n) if az[j] == z] + [FLOOR]) for z in zs}; zsn = {z: max([sn[j] for j in range(n) if az[j] == z] + [0.0]) for z in zs}
        ndp, nds, fdp = [], [], []
        for j in range(n):
            nb = [i for i in range(n) if abs(az[i] - az[j]) == 1 and hd[i]]; fr = [i for i in range(n) if abs(az[i] - az[j]) > 1 and hd[i]]
            ndp.append(pk[j] - max(pk[i] for i in nb) if (hd[j] and nb) else 0.0)                     # own antenna against its direct-neighbour antennas only
            nds.append(sn[j] - max(sn[i] for i in nb) if (hd[j] and nb) else 0.0)
            fdp.append(pk[j] - max(pk[i] for i in fr) if (hd[j] and fr) else 0.0)                     # against far antennas, kept apart so the model can trust them less
        f += ndp + nds + fdp + [zp[z] for z in zs] + [zsn[z] for z in zs]
        f += [(zp[a] - zp[b]) if (zp[a] > FLOOR and zp[b] > FLOOR) else 0.0 for a in zs for b in zs if b == a + 1]
        order = sorted(zs, key=lambda z: -zp[z]); top = order[0]; sec = order[1] if len(order) > 1 else None
        f += [float(top), (zp[top] - zp[sec]) if sec is not None else 0.0, 1.0 if (sec is not None and abs(top - sec) == 1) else 0.0]
    if cfg.antx is not None:
        ax = cfg.antx; mid = float(np.mean(ax))
        wc = lambda e: (lambda w: sum(a * x for a, x in zip(w, ax)) / sum(w) if sum(w) else mid)([10 ** (pk[j] / e) if hd[j] else 0.0 for j in range(n)])
        ws = [r["seen"] if r else 0.0 for r in reads]
        w30 = wc(30.0)
        f += [w30, wc(20.0), sum(a * x for a, x in zip(ws, ax)) / sum(ws) if sum(ws) else mid]
        f += [10 ** (-(pk[j] + 46) / 20) if hd[j] else 30.0 for j in range(n)]      # relative range from RSSI, free-space 1/d law
        f += [w30 - ax[j] for j in range(n)]                                         # where the tag sits relative to each antenna
    return f


def items_of(scans, zone, cfg):
    return [(e, k, sc[e], cfg.zones.index(zone[e])) for k, sc in enumerate(scans) for e in sorted(sc) if e in zone]


AUG = [(0.0, False), (-3.0, False), (3.0, False), (0.0, True)]


def augs(cfg):
    return AUG + ([(0.0, "spike"), (0.0, "spike"), (0.0, "drop")] if getattr(cfg, "robust", False) else [])


def design(items, cfg, rng=None, aug=False, sig=1.5):
    X, y = [], []
    for e, k, st, z in items:
        for shift, jit in (augs(cfg) if aug else [(0.0, False)]):
            n = len(cfg.ants); j = None; drop = None
            if jit is True and rng is not None:
                j = rng.normal(0, sig, n)
            elif jit == "spike" and rng is not None:               # fake multipath: one antenna reads 4 to 9 dB too strong or too weak
                j = np.zeros(n); j[rng.integers(n)] = rng.choice([-1.0, 1.0]) * rng.uniform(4, 9)
            elif jit == "drop" and rng is not None:                # fake blocked antenna: one antenna hears nothing
                drop = int(rng.integers(n))
            rs = reads_of(st, cfg.ants, shift, j)
            if drop is not None:
                rs[drop] = None
            X.append(feats(rs, cfg)); y.append(z)
    return np.array(X, float), np.array(y)


def geo_rows(items, cfg, aug=False):
    X = [[] for _ in cfg.ants]; Y = [[] for _ in cfg.ants]
    for e, k, st, z in items:
        for shift in ((0.0, -3.0, 3.0) if aug else (0.0,)):
            for j, r in enumerate(reads_of(st, cfg.ants, shift)):
                if r:
                    X[j].append([r["peak"], r["med"], r["avg"], math.log2(r["seen"] + 1)]); Y[j].append(cfg.D[j][z])
    return X, Y


def fit_geo(items, cfg):
    """One range model per antenna: its own RSSI and read count -> distance to the tag (louder and more reads never mean farther)."""
    X, Y = geo_rows(items, cfg, True); regs, sig = [], []
    for j in range(len(cfg.ants)):
        if len(Y[j]) < 10:
            regs.append(None); sig.append(10.0); continue
        m = HGR(max_iter=100, max_depth=3, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0, monotonic_cst=[-1, -1, -1, -1], early_stopping=False, random_state=0).fit(np.array(X[j]), np.array(Y[j]))
        regs.append(m); sig.append(max(float((np.array(Y[j]) - m.predict(np.array(X[j]))).std()), 2.0))
    return regs, sig


def geo_probs(geo, items, cfg):
    """Each antenna's range estimate must match the distance from that antenna to the candidate zone; all antennas vote together (tag between antennas: ranges add up to the gap, outside: they differ by the gap)."""
    regs, sig = geo; ll = np.zeros((len(items), cfg.nz)); rd = {}
    for i, (e, k, st, z) in enumerate(items):
        for j, r in enumerate(reads_of(st, cfg.ants)):
            if r and regs[j] is not None:
                rd.setdefault(j, []).append((i, [r["peak"], r["med"], r["avg"], math.log2(r["seen"] + 1)]))
    for j, rows in rd.items():
        d = regs[j].predict(np.array([x for _, x in rows]))
        for (i, _), dj in zip(rows, d):
            ll[i] += -((dj - cfg.D[j]) ** 2) / (2 * sig[j] ** 2)
    p = np.exp(ll - ll.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)


def make_models():
    return {"HistGB": lambda: HGC(max_iter=150, max_depth=3, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0, early_stopping=False, random_state=0),
            "Logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))}


def fit_predict(Xtr, ytr, Xte, K):
    out = {}
    for n, mk in make_models().items():
        m = mk().fit(Xtr, ytr); p = m.predict_proba(Xte); full = np.zeros((len(Xte), K)); cl = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
        for j, c in enumerate(cl):
            full[:, int(c)] = p[:, j]
        out[n] = full
    out["Signature"] = (out["HistGB"] + out["Logistic"]) / 2; out[NEW] = out["Signature"]
    return out


def cv_tags(items, cfg, folds, seed=0):
    tags = np.array([it[0] for it in items]); y = np.array([it[3] for it in items]); K = cfg.nz; rec = {}
    folds = int(min(folds, len(np.unique(tags)))); rng = np.random.default_rng(seed)
    for tr, te in GroupKFold(n_splits=folds).split(tags, y, groups=tags):
        Xtr, ytr = design([items[i] for i in tr], cfg, rng, True); Xte, _ = design([items[i] for i in te], cfg)
        P = fit_predict(Xtr, ytr, Xte, K)
        if cfg.groups:
            lp = np.zeros((len(te), K))
            for g in cfg.groups:
                sub = copy.copy(cfg); sub.ants = g; sub.names = names_of(len(g), False, cfg.robust); sub.antx = None; sub.nbr = False
                Xg, yg = design([items[i] for i in tr], sub, rng, True); Xtg, _ = design([items[i] for i in te], sub)
                lp += np.log(fit_predict(Xg, yg, Xtg, K)["Signature"] + 1e-9)
            pe = np.exp((lp - lp.max(1, keepdims=True)) / len(cfg.groups)); P["Experts"] = pe / pe.sum(1, keepdims=True); P[NEW] = (P["Signature"] + P["Experts"]) / 2
        if cfg.geo:
            P["Geometry"] = geo_probs(fit_geo([items[i] for i in tr], cfg), [items[i] for i in te], cfg); P[NEW] = (P["Signature"] + P["Geometry"]) / 2
        for n, p in P.items():
            for t in np.unique(tags[te]):
                m = tags[te] == t; rec.setdefault(n, []).append((int(y[te][m][0]), p[m].mean(0)))
    return rec


def exact(rec):
    return sum(int(np.argmax(p) == t) for t, p in rec), len(rec)


def shuffled(items, rng):
    ut = sorted({i[0] for i in items}); zs = {e: z for e, _, _, z in items}; perm = dict(zip(ut, rng.permutation([zs[t] for t in ut])))
    return [(e, k, st, perm[e]) for e, k, st, z in items]


def setup(args):
    zone = load_layout(args.layout); scans = [read_scan(p) for p in args.scans]
    if getattr(args, "scan_norm", False):
        scans = [normalise_scan(sc) for sc in scans]
    cfg = make_cfg(args, scans, set(zone.values())); cfg.scan_norm = bool(getattr(args, "scan_norm", False))
    return zone, scans, cfg


def run_eval(args):
    zone, scans, cfg = setup(args); K = cfg.nz; items = items_of(scans, zone, cfg); ntag = len({i[0] for i in items})
    print(f"zones in rack order {cfg.zones} | antennas {cfg.ants} | scans {len(scans)} | tags {ntag} | features {len(cfg.names)} | chance {100 / K:.0f}%", flush=True)
    res = cv_tags(items, cfg, args.folds); rng = np.random.default_rng(0); null = {}
    for r in range(args.null):
        for n, rc in cv_tags(shuffled(items, rng), cfg, args.folds, r).items():
            k, m = exact(rc); null.setdefault(n, []).append(k / m)
    print("\nNEW TAGS: each tag left out of training, one answer per tag")
    for n in [NEW, "Signature"] + (["Experts"] if cfg.groups else []) + (["Geometry"] if cfg.geo else []) + ["HistGB", "Logistic"]:
        k, m = exact(res[n]); lo, hi = wilson(k, m); nl = null.get(n, [np.nan])
        print(f"  {n:15s} {100 * k / m:3.0f}%  ({k}/{m}, 95% {100 * lo:.0f}-{100 * hi:.0f})   shuffled zones: mean {100 * np.mean(nl):.0f}%, max {100 * np.max(nl):.0f}%   {'ABOVE the shuffled maximum' if k / m > np.max(nl) else 'not above chance'}", flush=True)
    rec = res[NEW]; m = len(rec); ex = sum(int(np.argmax(p) == t) for t, p in rec); w1 = sum(int(abs(int(np.argmax(p)) - t) <= 1) for t, p in rec)
    print(f"\nEXACT ZONE: {100 * ex / m:.0f}% | exact or next-door zone: {100 * w1 / m:.0f}% (random: exact {100 / K:.0f}%, exact-or-next-door {100 * np.mean([(1 + (z > 0) + (z < K - 1)) / K for z in range(K)]):.0f}%)")
    cm = np.zeros((K, K), int)
    for t, p in rec:
        cm[t, int(np.argmax(p))] += 1
    print("rows = true zone, columns = answered zone")
    print("        " + " ".join(f"{z:>5s}" for z in cfg.zones) + "   recall")
    for i, z in enumerate(cfg.zones):
        print(f"  {z:>5s} " + " ".join(f"{v:5d}" for v in cm[i]) + f"   {cm[i, i]}/{cm[i].sum()}")
    Xa, ya = design(items, cfg); sc = StandardScaler().fit(Xa); lr = LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(Xa), ya)
    imp = np.abs(lr.coef_).mean(0)
    print("\nWHAT THE MODEL USES (mean absolute logistic weight over the zones)")
    for n, w in sorted(zip(cfg.names, imp), key=lambda t: -t[1])[:10]:
        print(f"  {n:12s} {w:.2f}")


def run_train(args):
    zone, scans, cfg = setup(args); items = items_of(scans, zone, cfg); rng = np.random.default_rng(0)
    X, y = design(items, cfg, rng, True); fitted = {n: mk().fit(X, y) for n, mk in make_models().items()}
    pickle.dump(dict(models=fitted, cfg=cfg, geo=fit_geo(items, cfg) if cfg.geo else None), open(args.out, "wb")); print(f"trained on {len(items)} rows x {len(AUG)} copies, zones {cfg.zones}, antennas {cfg.ants}; saved {args.out}")


def run_predict(args):
    M = pickle.load(open(args.model, "rb")); cfg = M["cfg"]; K = cfg.nz; scan = read_scan(args.scan)
    if getattr(cfg, "scan_norm", False):
        scan = normalise_scan(scan)
    epcs = sorted(scan)
    X = np.array([feats(reads_of(scan[e], cfg.ants), cfg) for e in epcs], float); Ps = []
    for m in M["models"].values():
        p = m.predict_proba(X); full = np.zeros((len(X), K)); cl = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
        for j, c in enumerate(cl):
            full[:, int(c)] = p[:, j]
        Ps.append(full)
    P = np.mean(Ps, 0)
    if cfg.geo:
        P = (P + geo_probs(M["geo"], [(e, 0, scan[e], 0) for e in epcs], cfg)) / 2
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["epc", "zone", "confidence", "second_zone"] + [f"p_{z}" for z in cfg.zones])
        for e, p in zip(epcs, P):
            o = np.argsort(-p); w.writerow([e, cfg.zones[o[0]], round(float(p[o[0]]), 3), cfg.zones[o[1]]] + [round(float(v), 3) for v in p])
    print("wrote", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "train", "predict"])
    ap.add_argument("--layout"); ap.add_argument("--scans", nargs="*", default=[]); ap.add_argument("--scan"); ap.add_argument("--model"); ap.add_argument("--out")
    ap.add_argument("--ants", help="ant_id values in order, e.g. 1,2"); ap.add_argument("--order", help="zone labels in rack order, e.g. NL,L,R,NR")
    ap.add_argument("--ant-x", help="antenna positions along the rack in inches, e.g. 18,54 (adds weighted-centroid position)")
    ap.add_argument("--zone-pos", help="zone centre positions in inches, e.g. NL=9:9:18,L=27:9:18 (x:y:z)"); ap.add_argument("--ant-pos", help="antenna positions by ant_id, e.g. 1=18:-2:36,2=54:-2:36")
    ap.add_argument("--robust", action="store_true", help="train with fake multipath (spikes, a dropped antenna) and add a spike indicator per antenna")
    ap.add_argument("--ant-zone", help="zone of each antenna by id, e.g. 1:L,2:R,3:L,4:R"); ap.add_argument("--nbr", action="store_true", help="neighbour-aware features: each antenna against its direct-neighbour zones only, far antennas kept apart, zone-level peaks and the top-two-zone gap")
    ap.add_argument("--scan-norm", action=argparse.BooleanOptionalAction, default=True, help="self-calibrate every scan (median tag at -40 dBm and 50 reads per antenna) so a change of power, cable, gain or read rate cancels. ON by default; use --no-scan-norm to switch off")
    ap.add_argument("--groups", help="antenna groups, each judged by its own expert, then fused, e.g. 1,2;3,4")
    ap.add_argument("--folds", type=int, default=16); ap.add_argument("--null", type=int, default=10)
    a = ap.parse_args()
    {"eval": run_eval, "train": run_train, "predict": run_predict}[a.cmd](a)
