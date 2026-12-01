"""
Zone accuracy of the Zircon placement tests: zones 3 and 4, one antenna aimed at each zone centre,
one reader running at a time, 60 s per run, 3 trials per antenna.

  python analysis/placement_zones.py      (run analysis/placement_parse.py first)

Ground truth: 16 boxes, 8 per zone. Zone 3 = 199 205 200 206 201 203 202 204, zone 4 = 208 211 207 213 209 214
210 215. The L antenna aims at zone 3, the R antenna at zone 4. A box is called for the zone whose antenna
"scores" it higher; a box that neither antenna reads is counted wrong.
The outer boxes (073.. left of zone 3, 082.. right of zone 4) belong to other zones: they are not classified,
only checked for whether zones 3/4 could tell them apart (section G); they were not on the shelf for the aisle-corner
runs. Stray tags (212, 216, 261, 1A000..) are dropped.
"""
import os, itertools
import numpy as np
import pandas as pd


class LogisticRegression:
    """Small L2 logistic regression (Newton steps), enough for 1-4 features; features are standardised."""
    def __init__(self, C=1.0): self.C = C

    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        w = np.zeros(Z.shape[1]); R = np.eye(Z.shape[1]) / self.C; R[0, 0] = 0
        for _ in range(50):
            p = 1 / (1 + np.exp(-Z @ w))
            g = Z.T @ (p - y) + R @ w
            H = Z.T @ (Z * (p * (1 - p))[:, None]) + R
            step = np.linalg.solve(H + 1e-9 * np.eye(len(w)), g); w -= step
            if np.abs(step).max() < 1e-8: break
        self.w = w; return self

    def decision_function(self, X):
        X = np.asarray(X, float)
        return np.c_[np.ones(len(X)), (X - self.mu) / self.sd] @ self.w

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
PFX = "1A1122334455667788990"
GRID = [["073", "076", "199", "205", "208", "211", "084", "083"],   # front, upper
        ["074", "075", "200", "206", "207", "213", "085", "082"],   # front, lower
        ["081", "080", "201", "203", "209", "214", "086", "087"],   # back, upper
        ["077", "079", "202", "204", "210", "215", "088", "089"]]   # back, lower
TRUTH = {t: 3 if c < 4 else 4 for row in GRID for c, t in enumerate(row) if 2 <= c <= 5}  # zones 3 and 4 only
OUTER = {t: ("left" if c < 2 else "right") for row in GRID for c, t in enumerate(row) if c < 2 or c > 5}
FLOOR_RSSI, FLOOR_RATE = -75.0, 0.02  # stand-ins for "not read" (below the weakest read, ~1 read / 60 s)

ALL = pd.read_csv(os.path.join(OUT, "placement_reads.csv"), dtype={"tag": str})
ALL = ALL[ALL.epc.str.startswith(PFX)]
D = ALL[ALL.tag.isin(TRUTH)]


def per_tag(df, window=None):
    """One row per (layout, power, trial, side, tag): read rate and RSSI stats over the first `window` s."""
    if window: df = df[df.ts < window]
    g = df.groupby(["layout", "power", "trial", "side", "tag"]).rssi
    F = g.agg(n="size", med="median", mx="max", mean="mean").reset_index()
    # runs cut short in the capture (lid middle R t1 27 s, wall corner L t1 31 s, wall middle L t1 45 s): rate per real second
    dur = df.groupby(["layout", "power", "trial", "side"]).ts.max().rename("dur")
    F = F.join(dur, on=["layout", "power", "trial", "side"])
    F["rate"] = F.n / F.dur.clip(lower=1)
    return F


def pooled(F):
    """Pool the 3 trials of each antenna: sum the reads, read-weighted RSSI, max of max."""
    w = F.assign(wmed=F.med * F.n, wmean=F["mean"] * F.n)
    P = w.groupby(["layout", "power", "side", "tag"]).agg(n=("n", "sum"), wmed=("wmed", "sum"), wmean=("wmean", "sum"),
                                                         mx=("mx", "max"), k=("trial", "nunique")).reset_index()
    dur = F.drop_duplicates(["layout", "power", "side", "trial"]).groupby(["layout", "power", "side"]).dur.sum().rename("dur")
    P = P.join(dur, on=["layout", "power", "side"])
    P["med"] = P.wmed / P.n; P["mean"] = P.wmean / P.n; P["rate"] = P.n / P.dur; P["trial"] = 0
    return P.drop(columns=["wmed", "wmean", "k"])


def diffs(F):
    """Per (layout, power, trial, tag): L minus R of each feature; unread sides take the floor values."""
    rows = []
    for (lay, pw, tr), g in F.groupby(["layout", "power", "trial"]):
        if g.side.nunique() < 2: continue  # wall middle L has only 2 runs: its trial 3 has no L run to pair with
        tags = sorted(TRUTH)
        W = {s: g[g.side == s].set_index("tag").reindex(tags) for s in "LR"}
        for s in "LR":
            W[s]["read"] = W[s].n.notna()
            W[s][["med", "mx", "mean"]] = W[s][["med", "mx", "mean"]].fillna(FLOOR_RSSI)
            W[s]["rate"] = W[s].rate.fillna(0)
        X = pd.DataFrame({"layout": lay, "power": pw, "trial": tr, "tag": tags,
                          "dmed": W["L"].med.values - W["R"].med.values,
                          "dmax": W["L"].mx.values - W["R"].mx.values,
                          "dmean": W["L"]["mean"].values - W["R"]["mean"].values,
                          "dlog": np.log2(np.maximum(W["L"].rate.values, FLOOR_RATE) / np.maximum(W["R"].rate.values, FLOOR_RATE)),
                          "any": W["L"].read.values | W["R"].read.values})
        rows.append(X)
    X = pd.concat(rows, ignore_index=True)
    X["truth"] = X.tag.map(TRUTH); X["y"] = (X.truth == 3).astype(int)
    return X


RULES = {  # no training: positive score -> zone 3 (L)
    "read rate": lambda X: X.dlog,
    "median RSSI": lambda X: X.dmed,
    "max RSSI": lambda X: X.dmax,
    "mean RSSI": lambda X: X.dmean,
    "median RSSI + 3 dB per doubling of reads": lambda X: X.dmed + 3 * X.dlog,
}
FEATS = ["dmed", "dmax", "dmean", "dlog"]


def call(X, s):
    """zone call from a score; ties (0) go to neither -> wrong; boxes neither antenna read -> wrong."""
    c = np.where(s > 0, 3, np.where(s < 0, 4, 0))
    return np.where(X["any"].values, c, 0)


def fitted(X, feats, C=1.0):
    """Leave-one-box-out logistic regression (the box's own trials never train its call)."""
    s = np.zeros(len(X))
    for t in X.tag.unique():
        tr, te = (X.tag != t).values, (X.tag == t).values
        m = LogisticRegression(C=C).fit(X.loc[tr, feats], X.y[tr])
        s[te] = m.decision_function(X.loc[te, feats])
    return s


def evaluate(X, label):
    """Accuracy % per method for one block of rows (one layout/power, or a combination)."""
    res = {}
    for name, f in RULES.items():
        res[name] = np.mean(call(X, f(X).values) == X.truth.values) * 100
    res["learned bias on median RSSI"] = np.mean(call(X, fitted(X, ["dmed"])) == X.truth.values) * 100
    res["learned: RSSI + reads"] = np.mean(call(X, fitted(X, ["dmed", "dmax", "dlog"])) == X.truth.values) * 100
    return pd.Series(res, name=label)


LAYS = ["aisle_corner", "aisle_middle", "lid_middle", "wall_corner", "wall_middle"]
KEYS = [("aisle_corner", 20), ("aisle_corner", 25)] + [(l, 25) for l in LAYS[1:]]
NAME = lambda k: f"{k[0].replace('_', ' ')} {k[1]} dBm"
RULE = RULES["mean RSSI"]


def combo(X, lays, feat="dmean"):
    """Several layouts at once (one antenna per zone from each): sum the L-R scores; per trial (or pooled)."""
    g = X[X.layout.isin(lays) & (X.power == 25)]
    S = g.groupby(["trial", "tag"]).agg(s=(feat, "sum"), k=("layout", "nunique"), any=("any", "max"), truth=("truth", "first"))
    S = S[S.k == len(lays)]
    return np.mean(np.where(S["any"], np.where(S.s > 0, 3, 4), 0) == S.truth) * 100, S.index.get_level_values(0).nunique()


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    F = per_tag(D)
    X60 = diffs(F); XP = diffs(pooled(F))
    blk = lambda X, k: X[(X.layout == k[0]) & (X.power == k[1])]

    print("== A. one 60 s run per antenna (accuracy % on the 16 boxes, mean over trials)")
    print(pd.DataFrame([evaluate(blk(X60, k), NAME(k)) for k in KEYS]).round(1).to_string())
    print("\n== B. the 3 trials pooled (180 s per antenna)")
    print(pd.DataFrame([evaluate(blk(XP, k), NAME(k)) for k in KEYS]).round(1).to_string())

    print("\n== C. accuracy % vs read time per antenna (rule: mean RSSI)")
    rows = {}
    for w in (1, 2, 5, 10, 20, 30, 60):
        Xw = diffs(per_tag(D, w))
        rows[f"{w} s"] = {NAME(k): np.mean(call(blk(Xw, k), RULE(blk(Xw, k)).values) == blk(Xw, k).truth.values) * 100 for k in KEYS}
    print(pd.DataFrame(rows).round(1).to_string())

    print("\n== D. layouts combined (one antenna per zone from each layout), 25 dBm, rule: sum of L-R mean RSSI")
    out = []
    for n in (1, 2, 3, 4, 5):
        for c in itertools.combinations(LAYS, n):
            a1, t1 = combo(X60, c); ap, _ = combo(XP, c)
            out.append({"layouts": " + ".join(x.replace("_", " ") for x in c), "antennas/zone": n,
                        "per 60 s run": a1, "pooled": ap, "trials": t1})
    print(pd.DataFrame(out).sort_values(["antennas/zone", "per 60 s run"], ascending=[True, False]).round(1).to_string(index=False))

    print("\n== E. per box: right calls out of the trials (rule: mean RSSI), and L-R mean RSSI (dB, pooled)")
    for k in KEYS:
        g = blk(X60, k).assign(ok=lambda x: call(x, RULE(x).values) == x.truth.values)
        k3 = g.groupby("tag").ok.agg(["sum", "size"])
        d = blk(XP, k).set_index("tag").dmean
        bad = [f"{t}(z{TRUTH[t]}, {d[t]:+.0f} dB, {int(k3.loc[t, 'sum'])}/{int(k3.loc[t, 'size'])})" for t in k3.index if k3.loc[t, "sum"] < k3.loc[t, "size"]]
        print(f"  {NAME(k):22s} always right {int((k3['sum'] == k3['size']).sum())}/16; missed: {', '.join(bad) or 'none'}")

    print("\n== F. confidence: call only when |L-R mean RSSI| >= m dB (one 60 s run)")
    rows = []
    for k in KEYS:
        g = blk(X60, k); ok = call(g, RULE(g).values) == g.truth.values
        r = {"layout": NAME(k)}
        for m in (0, 2, 4, 6, 8):
            sel = g.dmean.abs().values >= m
            r[f">={m} dB called/right"] = f"{sel.mean() * 100:.0f}% / {ok[sel].mean() * 100 if sel.any() else float('nan'):.0f}%"
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n== G. outer boxes (other zones): how strongly do the zone 3/4 antennas see them? (60 s runs)")
    O = per_tag(ALL[ALL.tag.isin(OUTER) | ALL.tag.isin(TRUTH)])
    rows = []
    for k in KEYS:
        o = O[(O.layout == k[0]) & (O.power == k[1])]
        best = o.groupby(["trial", "tag"])["mean"].max().reset_index()  # strongest of the two antennas per box and run
        inz, outz = best[best.tag.isin(TRUTH)], best[best.tag.isin(OUTER)]
        thr = inz["mean"].min()
        nout = len(OUTER) * o.trial.nunique()
        rows.append({"layout": NAME(k), "outer boxes read": "not on shelf" if k[0] == "aisle_corner" else f"{outz.tag.nunique()}/16",
                     "zone 3/4 weakest": thr, "outer strongest": outz["mean"].max() if len(outz) else np.nan,
                     "outer reads above weakest zone box": f"{(outz['mean'] >= thr).sum()}/{nout}"})
    print(pd.DataFrame(rows).round(1).to_string(index=False))

    X60.to_csv(os.path.join(OUT, "placement_diffs_60s.csv"), index=False)
    XP.to_csv(os.path.join(OUT, "placement_diffs_pooled.csv"), index=False)
