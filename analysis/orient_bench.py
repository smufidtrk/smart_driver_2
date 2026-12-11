"""Does knowing the label direction (front vs side) let the model lean on the right antenna set?
  cd zircon_zone_model/zircon_zone_model/run && python ../../../analysis/orient_bench.py [--workers 10] [--seeds 1] [--folds 4]

Leave-one-recording-out over every 8-antenna truck recording (4 zones, zones 3-6): train on all the other recordings, score the held-out one
(per tag = argmax of the probabilities averaged over its runs, as score_tags). The same physical tags sit in every recording, so the tags
are ALSO split into --folds groups: a test tag never appears in training, in any recording (without this the model just recognises the tags
and every variant scores 82-86% instead of about 65%). Labels front vs right is read from the file name, only to score
the detector and for the "oracle" variant; the model never sees it.

Orientation signal, from the RAW scan (the per-antenna normalisation removes it): log2(lib reads / corner reads) and the mean lib-minus-corner
peak over the tags heard by both sets. It needs no labels, only the scan.

Variants:
  flat     current model, no orientation
  ctx      current model + the 2 scan-level orientation features
  oracle   current model trained only on recordings with the same label direction (uses the file name)
  gate     like oracle, but the direction is detected from the scan (logistic regression on the 2 features, trained on the other recordings)
  gate2    detected direction -> average of (model trained on that direction) and (model trained on everything)
"""
import argparse, collections, glob, json, os, re, sys
import concurrent.futures as cf
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.getcwd(), "..", "code"))
import zone_scorer as Z
import zircon_v3 as v
from sklearn.linear_model import LogisticRegression

REPO = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))


def datasets():
    out = []
    for d in sorted(glob.glob("data_truck_aislecorner_current_*")):
        if "_x_" in d or d.endswith("_z36") or not os.path.exists(d + "/config.json"):
            continue
        m = re.search(r"label(front|right|up|back|left)", d)
        c = json.load(open(d + "/config.json"))
        if not m or len(c.get("antenna_zone", {})) != 8 or "setA" not in c:
            continue
        out.append((d, m.group(1)))
    return out


def scan_ctx(raw, corner, lib):
    rc = sum(a["seen"] for t in raw.values() for k, a in t.items() if k in corner and a["seen"] > 0)
    rl = sum(a["seen"] for t in raw.values() for k, a in t.items() if k in lib and a["seen"] > 0)
    gap = []
    for t in raw.values():
        pc = [a["peak"] for k, a in t.items() if k in corner and a["seen"] > 0 and np.isfinite(a["peak"])]
        pl = [a["peak"] for k, a in t.items() if k in lib and a["seen"] > 0 and np.isfinite(a["peak"])]
        if pc and pl:
            gap.append(max(pl) - max(pc))
    return [float(np.log2(max(rl, 1) / max(rc, 1))), float(np.mean(gap)) if gap else 0.0]


def load(d):
    c = Z.build(d, False); cj = c["cj"]; corner = set(cj["setA"]["ports"]); lib = set(cj["setB"]["ports"])
    ctx = [scan_ctx(r, corner, lib) for r in c["raw"]]
    return c, ctx


class Model:
    def __init__(self, items, ctxrows, cfg, rng, use_ctx):
        X, y = v.design(items, cfg, rng, True); self.use_ctx = use_ctx; self.K = cfg.nz; self.cfg = cfg
        if use_ctx:
            X = np.hstack([X, np.repeat(np.array(ctxrows, float), len(v.augs(cfg)), axis=0)])
        self.m = [mk().fit(X, y) for mk in v.make_models().values()]

    def predict(self, items, ctxrows):
        X, _ = v.design(items, self.cfg)
        if self.use_ctx:
            X = np.hstack([X, np.array(ctxrows, float)])
        out = np.zeros((len(items), self.K))
        for m in self.m:
            p = m.predict_proba(X); cl = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
            for j, c in enumerate(cl):
                out[:, int(c)] += p[:, j] / len(self.m)
        return out


def job(a):
    held, seed, fold, nfold, names = a
    D = {d: load(d) for d, _ in names}; ori = dict(names)
    rng = np.random.default_rng(10 + seed)
    ch, ctxh = D[held]; cfg = ch["cfg"]
    tr_sets = [d for d, _ in names if d != held]
    alltags = sorted({it[0] for d in D for it in D[d][0]["items"]}); perm = np.random.default_rng(10 + seed).permutation(len(alltags))
    fold_of = {alltags[j]: k % nfold for k, j in enumerate(perm)}

    def pack(ds):
        items, cr = [], []
        for d in ds:
            c, ctx = D[d]
            for it in c["items"]:
                if fold_of[it[0]] == fold:
                    continue
                items.append(((d, it[0]), it[1], it[2], it[3])); cr.append(ctx[it[1]])
        return items, cr
    tsel = [it for it in ch["items"] if fold_of[it[0]] == fold]
    te_items = [((held, it[0]), it[1], it[2], it[3]) for it in tsel]; te_ctx = [ctxh[it[1]] for it in tsel]
    P = {}
    items, cr = pack(tr_sets)
    P["flat"] = Model(items, cr, cfg, rng, False).predict(te_items, te_ctx)
    P["ctx"] = Model(items, cr, cfg, rng, True).predict(te_items, te_ctx)
    # detector, trained on the other recordings' scans
    Xs = [x for d in tr_sets for x in D[d][1]]; ys = [int(ori[d] != "front") for d in tr_sets for _ in D[d][1]]
    det = LogisticRegression(C=1.0, max_iter=500).fit(np.array(Xs), ys)
    side = float(np.mean(det.predict_proba(np.array(ctxh))[:, 1])) > 0.5
    same = [d for d in tr_sets if (ori[d] != "front") == (ori[held] != "front")]
    ds_same = [d for d in tr_sets if (ori[d] != "front") == side]
    it_o, cr_o = pack(same); P["oracle"] = Model(it_o, cr_o, cfg, rng, False).predict(te_items, te_ctx)
    if ds_same == same:
        P["gate"] = P["oracle"]
    else:
        it_g, cr_g = pack(ds_same); P["gate"] = Model(it_g, cr_g, cfg, rng, False).predict(te_items, te_ctx)
    P["gate2"] = (P["gate"] + P["flat"]) / 2
    truth = {}
    probs = {m: collections.defaultdict(list) for m in P}
    for m in P:
        for it, p in zip(te_items, P[m]):
            probs[m][it[0]].append(p); truth[it[0]] = it[3]
    hit = {m: sum(int(np.argmax(np.mean(probs[m][t], 0)) == z) for t, z in truth.items()) for m in P}
    return dict(data=held, ori=ori[held], seed=seed, fold=fold, n=len(truth), hit=hit, side_detected=bool(side))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--folds", type=int, default=4); ap.add_argument("--out", default="orient_bench.json")
    a = ap.parse_args(); names = datasets()
    print(len(names), "recordings:", collections.Counter(o for _, o in names), flush=True)
    jobs = [(d, s, f, a.folds, names) for d, _ in names for s in range(a.seeds) for f in range(a.folds)]
    res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(job, jobs):
            res.append(r); print(r["data"][-60:], r["fold"], r["ori"], "detected side" if r["side_detected"] else "detected front", {m: round(100 * h / r["n"]) for m, h in r["hit"].items()}, flush=True)
    json.dump(res, open(os.path.join(REPO, "analysis", "out", a.out), "w"), indent=1)
    M = ["flat", "ctx", "oracle", "gate", "gate2"]
    print("\nmean per-tag accuracy, leave-one-recording-out (4 zones)")
    for grp in ("front", "right", "all"):
        R = [r for r in res if grp == "all" or r["ori"] == grp]
        by = {d: {m: 100 * sum(x["hit"][m] for x in R if x["data"] == d) / sum(x["n"] for x in R if x["data"] == d) for m in M} for d in {x["data"] for x in R}}
        print(f"{grp:6s} n={len(by):2d}  " + "  ".join(f"{m} {np.mean([v_[m] for v_ in by.values()]):5.1f}" for m in M))
    ok = np.mean([r["side_detected"] == (r["ori"] != "front") for r in res])
    print(f"direction detected correctly for {100 * ok:.0f}% of held-out recordings")
