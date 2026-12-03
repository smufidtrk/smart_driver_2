#!/usr/bin/env python3
"""Zircon zone model for the 2-zone antenna experiments. Zircon fields only, built the way the SD branch builds its Zircon model
(trkfeatures.make_features): per antenna peak / median / spread / seen count / seen flag, the rule-algo zone scores, top-K peaks and gaps,
relative RSSI, antenna rank, WCL on peak RSSI (exponent 30). HistGB with the branch parameters plus a neural net, trained with +-3 dB RSSI shift augmentation.

  eval     python zircon_poc.py eval    --layout layout.json --scans a.jsonl b.jsonl [--ant-zone 3,4 --zone-x 18,54]
  compare  python zircon_poc.py compare --layout layout.json --runs L1=a.jsonl,b.jsonl L2=c.jsonl
  train    python zircon_poc.py train   --layout layout.json --scans a.jsonl --out model.pkl
  predict  python zircon_poc.py predict --model model.pkl --scan new.jsonl --out result.csv
  refs     python zircon_poc.py refs    --refs refs.json --scan new.jsonl --out result.csv     (kept tags with known zones in the same scan, no training)

layout.json: {"tags": {"<EPC>": "<zone>", ...}}   (a list value such as ["3", 21, 27] also works: the first item is the zone)
Scan input, one file = one scan of all antennas:
  .jsonl  one object per tag: {"epc": ..., "zircon_data": [{"ant_id": 5, "seen_cnt": 12, "avg_rssi": -48, "peak_rssi": -41, "median_rssi": -47, "rssi_stddev": 3.1}, ...]}
  .csv    aggregates: epc, antenna, seen_cnt, avg_rssi, peak_rssi, median_rssi, stddev      or raw reads: epc, antenna, rssi
--ant-zone: the zone each antenna looks at, in antenna order (default: the sorted zones in order, so antenna 1 -> first zone). --zone-x: zone centre x for WCL (default 18,54 for two zones).
Needs numpy and scikit-learn only.
"""
import argparse, csv, itertools, json, math, pickle, warnings
import numpy as np
warnings.filterwarnings("ignore")
from sklearn.ensemble import ExtraTreesClassifier as ETC, HistGradientBoostingClassifier as HGC
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SHIFTS = (-3.0, 3.0)                 # the branch's RSSI shift augmentation
WCL_EXPONENT = 30.0                  # the branch's WCL exponent (peak RSSI)


# ---------------------------------------------------------------- reading
def load_layout(path):
    d = json.load(open(path))
    tags = d.get("tags", d)
    return {e.upper(): str(v[0] if isinstance(v, (list, tuple)) else v) for e, v in tags.items()}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _agg_from_raw(rs):
    rs = np.asarray(rs, float)
    ring = np.sort(rs[-8:])                                  # the Zircon median: sorted last 8 reads, middle one
    return dict(seen=len(rs), avg=float(rs.mean()), peak=float(rs.max()), med=float(ring[len(ring) // 2]), std=float(rs.std(ddof=1)) if len(rs) > 1 else 0.0)


def read_scan(path):
    """-> {EPC: {ant_id: {seen, avg, peak, med, std}}}"""
    out = {}
    if path.lower().endswith((".jsonl", ".json")):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except ValueError:
                continue
            e = str(o.get("epc", "")).upper()
            zd = o.get("zircon_data") or o.get("zircon_antennas") or []
            if not e or not zd:
                continue
            d = out.setdefault(e, {})
            for a in zd:
                aid = a.get("ant_id")
                if aid is None:
                    continue
                peak = _num(a.get("peak_rssi")); med = _num(a.get("median_rssi")); avg = _num(a.get("avg_rssi", a.get("avg", np.nan)))
                std = _num(a.get("rssi_stddev", a.get("stddev", np.nan)))
                d[int(aid)] = dict(seen=_num(a.get("seen_cnt", 0)), avg=avg if np.isfinite(avg) else med, peak=peak, med=med, std=std if np.isfinite(std) else 0.0)
        return out
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        return out
    cols = {c.lower(): c for c in rows[0]}
    pick = lambda *n: next((cols[x] for x in n if x in cols), None)
    ce, ca = pick("epc"), pick("antenna", "ant", "ant_id")
    if "rssi" in cols or "rssi_dbm" in cols:                 # raw reads
        cr = pick("rssi", "rssi_dbm"); raw = {}
        for r in rows:
            raw.setdefault((r[ce].upper(), int(float(r[ca]))), []).append(_num(r[cr]))
        for (e, a), rs in raw.items():
            out.setdefault(e, {})[a] = _agg_from_raw([v for v in rs if np.isfinite(v)])
    else:                                                    # aggregates
        cs, cv, cp, cm, cd = pick("seen_cnt", "seen"), pick("avg_rssi", "avg"), pick("peak_rssi", "peak"), pick("median_rssi", "median", "med"), pick("stddev", "rssi_stddev", "std")
        for r in rows:
            med = _num(r[cm]) if cm else np.nan
            avg = _num(r[cv]) if cv else np.nan
            std = _num(r[cd]) if cd else 0.0
            out.setdefault(r[ce].upper(), {})[int(float(r[ca]))] = dict(seen=_num(r[cs]) if cs else 0, avg=avg if np.isfinite(avg) else med, peak=_num(r[cp]) if cp else np.nan, med=med, std=std if np.isfinite(std) else 0.0)
    return out


# ---------------------------------------------------------------- features (the branch's Zircon features)
def algo_scores(reads, ant_zone, nz):
    """Per-zone score of the rule algo (trkrulealgo): avg + 0.7 peak + 15 log2(seen + 1), minus 20 for 3 reads or fewer; the best antenna of each zone."""
    s = np.full(nz, -500.0)
    for j, r in enumerate(reads):
        if r is None:
            continue
        v = r["avg"] + 0.7 * r["peak"] + 15 * math.log2(r["seen"] + 1) + (-20 if r["seen"] <= 3 else 0)
        s[ant_zone[j]] = max(s[ant_zone[j]], v)
    return s


def tag_features(scan_tag, ants, ant_zone, zone_x, nz, shift=0.0, extended=False):
    nA = len(ants); reads = []
    for a in ants:
        d = scan_tag.get(a)
        if d and d["seen"] > 0 and np.isfinite(d["peak"]):
            reads.append(dict(seen=float(d["seen"]), avg=(d["avg"] if np.isfinite(d["avg"]) else d["peak"]) + shift, peak=d["peak"] + shift, med=(d["med"] if np.isfinite(d["med"]) else d["peak"]) + shift, std=d["std"]))
        else:
            reads.append(None)
    pk = [r["peak"] if r else -100.0 for r in reads]; med = [r["med"] if r else -100.0 for r in reads]
    std = [r["std"] if r else 0.0 for r in reads]; sc = [r["seen"] if r else 0.0 for r in reads]; seen = [1.0 if r else 0.0 for r in reads]
    srt = sorted([p for p in pk if p > -100], reverse=True)
    top1 = srt[0] if srt else -100.0; top2 = srt[1] if len(srt) >= 2 else -100.0
    top3_mean = sum(srt[:3]) / max(min(len(srt), 3), 1) if srt else -100.0
    gap12 = top1 - top2 if len(srt) >= 2 else 0.0
    rel = [(p - top1) if p > -100 else -100.0 for p in pk]
    order = sorted(range(nA), key=lambda j: -pk[j]); rank = [99.0] * nA
    for i, j in enumerate(order):
        if reads[j]:
            rank[j] = float(i)
    r13 = top1 - srt[2] if len(srt) >= 3 else 0.0; r15 = top1 - srt[4] if len(srt) >= 5 else 0.0; r35 = srt[2] - srt[4] if len(srt) >= 5 else 0.0
    w = [10 ** (pk[j] / WCL_EXPONENT) for j in range(nA) if reads[j]]; xs = [zone_x[ant_zone[j]] for j in range(nA) if reads[j]]     # zone positions: 1-D or 3-D
    nd = len(zone_x[0])
    wcl = [sum(a * b[d] for a, b in zip(w, xs)) / sum(w) if w else float(np.mean([z[d] for z in zone_x])) for d in range(nd)]
    f = pk + med + std + sc + seen + list(algo_scores(reads, ant_zone, nz)) + [top1, top2, top3_mean, gap12, float(len(srt))] + rel + rank + [r13, r15, r35] + wcl
    if extended:
        f += [pk[a] - pk[b] for a, b in itertools.combinations(range(nA), 2)] + [med[a] - med[b] for a, b in itertools.combinations(range(nA), 2)] + [math.log1p(sc[a]) - math.log1p(sc[b]) for a, b in itertools.combinations(range(nA), 2)]
    return f


def feature_names(nA, nz, extended=False, ndim=1):
    n = [f"pk_{j+1}" for j in range(nA)] + [f"med_{j+1}" for j in range(nA)] + [f"std_{j+1}" for j in range(nA)] + [f"sc_{j+1}" for j in range(nA)] + [f"seen_{j+1}" for j in range(nA)]
    n += [f"algo_z{z}" for z in range(nz)] + ["top1", "top2", "top3_mean", "gap12", "n_seen"] + [f"rel_{j+1}" for j in range(nA)] + [f"rank_{j+1}" for j in range(nA)] + ["ratio_1_3", "ratio_1_5", "ratio_3_5"] + [f"wcl_{d}" for d in range(ndim)]
    if extended:
        n += [f"dP_{a+1}{b+1}" for a, b in itertools.combinations(range(nA), 2)] + [f"dM_{a+1}{b+1}" for a, b in itertools.combinations(range(nA), 2)] + [f"dS_{a+1}{b+1}" for a, b in itertools.combinations(range(nA), 2)]
    return n


class Cfg:
    pass


def make_cfg(args, scans, zones):
    c = Cfg(); ids = sorted({a for sc in scans for d in sc.values() for a in d})
    c.ants = [int(v) for v in args.ants.split(",")] if args.ants else ids
    nz = len(zones); c.nz = nz
    az = [v for v in args.ant_zone.split(",")] if getattr(args, "ant_zone", None) else [zones[min(j, nz - 1)] if nz else zones[0] for j in range(len(c.ants))]
    c.ant_zone = [zones.index(z) for z in az]
    zx = getattr(args, "zone_x", None)     # "18,54" for one dimension, or "x:y:z,x:y:z" per zone for 3-D (the whole car)
    c.zone_x = [[float(u) for u in v.split(":")] for v in zx.split(",")] if zx else [[18.0 + 36.0 * i] for i in range(nz)]
    c.extended = bool(getattr(args, "extended", False))
    return c


def build(scans, zone, zones, cfg, shifts=(0.0,)):
    """-> {shift: X}, tags, scan ids. Rows are (tag, scan)."""
    X = {s: [] for s in shifts}; tag, sid = [], []
    for k, scan in enumerate(scans):
        for e in sorted(scan):
            if e not in zone:
                continue
            for s in shifts:
                X[s].append(tag_features(scan[e], cfg.ants, cfg.ant_zone, cfg.zone_x, cfg.nz, s, cfg.extended))
            tag.append(e); sid.append(k)
    return {s: np.array(v, float) for s, v in X.items()}, np.array(tag), np.array(sid)


# ---------------------------------------------------------------- models (the branch's HistGB parameters, a neural net, two sanity baselines)
def models(n):
    imp = lambda: SimpleImputer(strategy="median")
    return {"HistGB": lambda: HGC(max_iter=200, max_leaf_nodes=31, learning_rate=0.06, l2_regularization=1.0, random_state=0, early_stopping=False),
            "NeuralNet": lambda: make_pipeline(imp(), StandardScaler(), MLPClassifier((64, 32), alpha=0.05, max_iter=800, random_state=0)),
            "LogReg": lambda: make_pipeline(imp(), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
            "ExtraTrees": lambda: make_pipeline(imp(), ETC(200, min_samples_leaf=2, random_state=0))}


BRANCH = "BRANCH HistGB+NN"


def fit_probs(xtr, ytr, xte, K):
    out = {}
    for n, mk in models(len(xtr)).items():
        m = mk().fit(xtr, ytr); p = m.predict_proba(xte); full = np.zeros((len(xte), K))
        cl = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
        for j, c in enumerate(cl):
            full[:, int(c)] = p[:, j]
        out[n] = full
    out[BRANCH] = (out["HistGB"] + out["NeuralNet"]) / 2
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def stack_train(XS, idx, y):
    return np.vstack([XS[s][idx] for s in XS]), np.concatenate([y[idx]] * len(XS))


def cv_tags(XS, tag, y, K, folds):
    """new-package cross-validation: all rows of a package stay in one fold; only training rows are shift-augmented; a package's answer is the mean over its scans."""
    uniq = np.unique(tag); folds = int(min(folds, len(uniq))); ok = {}; X0 = XS[0.0]
    for tr, te in GroupKFold(n_splits=folds).split(X0, y, groups=tag):
        if len(set(y[tr])) < K:
            continue
        xtr, ytr = stack_train(XS, tr, y)
        P = fit_probs(xtr, ytr, X0[te], K)
        for n, p in P.items():
            for t in np.unique(tag[te]):
                m = tag[te] == t
                ok.setdefault(n, []).append(int(np.argmax(p[m].mean(0)) == y[te][m][0]))
    return {n: (sum(v), len(v)) for n, v in ok.items()}


# ---------------------------------------------------------------- commands
def setup(args):
    zone = load_layout(args.layout); zones = sorted(set(zone.values()), key=lambda z: (len(z), z))
    scans = [read_scan(p) for p in args.scans]; cfg = make_cfg(args, scans, zones)
    return zone, zones, scans, cfg


def shuffled(tag, zone, zones, rng):
    ut = np.unique(tag); perm = dict(zip(ut, rng.permutation([zone[t] for t in ut])))
    return np.array([zones.index(perm[t]) for t in tag])


def run_eval(args):
    zone, zones, scans, cfg = setup(args); K = len(zones)
    XS, tag, sid = build(scans, zone, zones, cfg, (0.0,) + SHIFTS); y = np.array([zones.index(zone[t]) for t in tag])
    print(f"zones {zones} | antennas {cfg.ants} -> zones {[zones[i] for i in cfg.ant_zone]} | scans {len(scans)} | packages {len(set(tag))} | rows {len(tag)} | features {XS[0.0].shape[1]} | chance {100 / K:.0f}%", flush=True)
    rng = np.random.default_rng(0)
    res = cv_tags(XS, tag, y, K, args.folds); null = {}
    for _ in range(args.null):
        ys = shuffled(tag, zone, zones, rng)
        for n, (k, m) in cv_tags(XS, tag, ys, K, args.folds).items():
            null.setdefault(n, []).append(k / m if m else 0)
    print("\nNEW PACKAGES: packages left out of training, one answer per package", flush=True)
    for n in (BRANCH, "HistGB", "NeuralNet", "LogReg", "ExtraTrees"):
        k, m = res[n]; lo, hi = wilson(k, m); nl = null.get(n, [np.nan])
        print(f"  {n:17s} {100 * k / m:3.0f}%  ({k}/{m}, 95% {100 * lo:.0f}-{100 * hi:.0f})   shuffled zones: mean {100 * np.mean(nl):.0f}%, max {100 * np.max(nl):.0f}%   {'ABOVE the shuffled maximum' if k / m > np.max(nl) else 'not above chance'}", flush=True)
    # rule algo alone, no training
    A0 = XS[0.0][:, 5 * len(cfg.ants): 5 * len(cfg.ants) + K]
    ok = {}
    for t in np.unique(tag):
        m = tag == t; ok[t] = int(np.argmax(A0[m].mean(0)) == y[m][0])
    print(f"  {'rule algo alone':17s} {100 * np.mean(list(ok.values())):3.0f}%  ({sum(ok.values())}/{len(ok)})   no training: strongest zone score", flush=True)
    if len(scans) >= 2:
        print("\nSAME PACKAGES, NEW RECORDING (train on the other scans, test one). The packages are not new, so this is not a test of new positions.", flush=True)
        for s in sorted(set(sid)):
            tr, te = np.where(sid != s)[0], np.where(sid == s)[0]
            if len(set(y[tr])) < K or not len(te):
                continue
            xtr, ytr = stack_train(XS, tr, y); P = fit_probs(xtr, ytr, XS[0.0][te], K)
            print(f"  test scan {s + 1}: " + "  ".join(f"{n} {100 * np.mean(p.argmax(1) == y[te]):.0f}%" for n, p in P.items()), flush=True)


def run_compare(args):
    zone = load_layout(args.layout); zones = sorted(set(zone.values()), key=lambda z: (len(z), z)); K = len(zones); rows = []
    for spec in args.runs:
        name, files = spec.split("=", 1)
        scans = [read_scan(p) for p in files.split(",")]; cfg = make_cfg(args, scans, zones)
        XS, tag, sid = build(scans, zone, zones, cfg, (0.0,) + SHIFTS); y = np.array([zones.index(zone[t]) for t in tag])
        rng = np.random.default_rng(0); res = cv_tags(XS, tag, y, K, args.folds); nulls = []
        for _ in range(args.null):
            nulls.append(cv_tags(XS, tag, shuffled(tag, zone, zones, rng), K, args.folds)[BRANCH])
        k, m = res[BRANCH]; lo, hi = wilson(k, m); nm = [a / b for a, b in nulls]
        rows.append([name, len(set(tag)), f"{100 * k / m:.0f}%", f"{100 * lo:.0f}-{100 * hi:.0f}%", f"{100 * np.mean(nm):.0f}% / {100 * np.max(nm):.0f}%", "yes" if k / m > np.max(nm) else "no"])
    hdr = ["layout", "packages", "branch model", "95% interval", "shuffled mean / max", "above shuffled max"]
    print(" | ".join(hdr)); print("-" * 90)
    for r in rows:
        print(" | ".join(str(v) for v in r))
    with open("compare.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)
    print("\nwrote compare.csv")


def run_train(args):
    zone, zones, scans, cfg = setup(args); K = len(zones)
    XS, tag, sid = build(scans, zone, zones, cfg, (0.0,) + SHIFTS); y = np.array([zones.index(zone[t]) for t in tag])
    xtr, ytr = stack_train(XS, np.arange(len(tag)), y); mk = models(len(xtr))
    fitted = {n: mk[n]().fit(xtr, ytr) for n in ("HistGB", "NeuralNet")}
    pickle.dump(dict(models=fitted, zones=zones, ants=cfg.ants, ant_zone=cfg.ant_zone, zone_x=cfg.zone_x, extended=cfg.extended), open(args.out, "wb"))
    print(f"trained on {len(tag)} rows x {1 + len(SHIFTS)} shifts, {len(set(tag))} packages, zones {zones}, antennas {cfg.ants}; saved {args.out}")


def run_predict(args):
    M = pickle.load(open(args.model, "rb")); scan = read_scan(args.scan); K = len(M["zones"]); epcs = sorted(scan)
    X = np.array([tag_features(scan[e], M["ants"], M["ant_zone"], M["zone_x"], K, 0.0, M["extended"]) for e in epcs], float); P = []
    for m in M["models"].values():
        p = m.predict_proba(X); full = np.zeros((len(X), K)); cl = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
        for j, c in enumerate(cl):
            full[:, int(c)] = p[:, j]
        P.append(full)
    P = np.mean(P, 0)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["epc", "zone", "confidence", "second_zone"])
        for e, p in zip(epcs, P):
            o = np.argsort(-p); w.writerow([e, M["zones"][o[0]], round(float(p[o[0]]), 3), M["zones"][o[1]] if K > 1 else ""])
    print("wrote", args.out)


def run_refs(args):
    """Kept tags with known zones in the same scan classify the other tags by similarity. No training; levels cancel because everything is relative to the references."""
    refs = json.load(open(args.refs)); refs = {e.upper(): str(z) for e, z in refs.get("refs", refs).items()}
    scan = read_scan(args.scan); ants = [int(v) for v in args.ants.split(",")] if args.ants else sorted({a for d in scan.values() for a in d})
    zones = sorted(set(refs.values()), key=lambda z: (len(z), z)); nz = len(zones); epcs = sorted(scan)
    names = feature_names(len(ants), nz, True)
    X = np.array([tag_features(scan[e], ants, [min(j, nz - 1) for j in range(len(ants))], [[float(i)] for i in range(nz)], nz, 0.0, True) for e in epcs], float)
    cols = [i for i, n in enumerate(names) if n.startswith(("rel_", "dP_", "dM_", "dS_"))]; X = X[:, cols]
    isref = np.array([e in refs for e in epcs]); assert isref.any(), "no reference tag was read in this scan"
    zr = np.array([zones.index(refs[e]) for e, r in zip(epcs, isref) if r]); xr = X[isref]; xq = X[~isref]
    sd = np.nanstd(np.vstack([xr, xq]), 0); sd[(sd == 0) | np.isnan(sd)] = 1.0; xr, xq = xr / sd, xq / sd; refe = [e for e, r in zip(epcs, isref) if r]
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["epc", "zone", "confidence", "nearest_reference"])
        for e, x in zip([e for e, r in zip(epcs, isref) if not r], xq):
            diff = (xr - x) ** 2; n = (~np.isnan(diff)).sum(1); d = np.where(n >= 2, np.nansum(diff, 1) / np.maximum(n, 1), np.inf)
            sc = np.array([d[zr == z].min() if (zr == z).any() else np.inf for z in range(nz)]); o = np.argsort(sc)
            conf = 1.0 if (nz > 1 and not np.isfinite(sc[o[1]])) else round(float(abs(sc[o[1]] - sc[o[0]]) / (abs(sc[o[1]]) + abs(sc[o[0]]) + 1e-9)), 3) if nz > 1 else 1.0
            w.writerow([e, zones[o[0]], conf, refe[int(np.argmin(d))]])
    print("wrote", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "compare", "train", "predict", "refs"])
    ap.add_argument("--layout"); ap.add_argument("--scans", nargs="*", default=[]); ap.add_argument("--scan"); ap.add_argument("--model"); ap.add_argument("--out"); ap.add_argument("--refs")
    ap.add_argument("--runs", nargs="*", default=[], help="NAME=file1,file2 per layout")
    ap.add_argument("--ants", help="Zircon ant_id values in antenna order, e.g. 5,6 (default: all found, sorted)")
    ap.add_argument("--ant-zone", help="zone each antenna looks at, in antenna order, e.g. 3,4"); ap.add_argument("--zone-x", help="zone centre x positions for WCL, e.g. 18,54")
    ap.add_argument("--extended", action="store_true", help="add antenna-pair differences to the branch features")
    ap.add_argument("--folds", type=int, default=10); ap.add_argument("--null", type=int, default=10, help="shuffled-zone repeats for the chance baseline")
    ap.add_argument("--shifts", default="-3,3", help="RSSI shift augmentation in dB, as in the branch training (+-3). Use --shifts '' for none.")
    a = ap.parse_args()
    SHIFTS = tuple(float(v) for v in a.shifts.split(",") if v.strip())
    {"eval": run_eval, "compare": run_compare, "train": run_train, "predict": run_predict, "refs": run_refs}[a.cmd](a)
