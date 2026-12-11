"""Benchmark of candidate zone models against the current flat model, on every 8-antenna dataset, with the score_tags protocol.
  cd zircon_zone_model/zircon_zone_model/run && python ../../../analysis/model_bench.py [--seeds 3] [--workers 11] [--only truck] [--variants a,b]
Per dataset, zone set (4 = zones with antennas, 6 = all) and seed: 16 random tag folds (rng 10 + seed, as score_tags), each model trained on the
other folds; a tag's answer = argmax of its probabilities averaged over its runs. Writes analysis/out/model_bench.json and prints a summary.

Variants (all see the same scan-normalised data as the current model):
  flat      the current model: every antenna and antenna pair as features, HistGB + logistic, level-shift and jitter copies
  scorer    zone-by-zone scorer (zone_scorer.Scorer), with the rule inputs
  compact   relative features only (each antenna against the tag's loudest antenna, read share, zone-level peaks, power sums and
            neighbour gaps): the tag's own gain, which follows its orientation, cancels; HistGB + logistic
  knn       reference-tag fingerprinting (LANDMARC-style): distance-weighted nearest labelled tags on the relative peak and read profile
  et        extra-trees on the flat features (tree bagging, as in the RF dock-door studies)
  pool      flat model, but each tag's runs are merged before deciding (mean level and reads over runs), trained on runs + merged rows
  ens       flat + compact + knn averaged
  ens2      flat + compact averaged
  sc/sf/scf scorer + compact / scorer + flat / all three averaged
"""
import argparse, collections, json, math, os, sys
import concurrent.futures as cf
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.getcwd(), "..", "code"))
import zone_scorer as Z
import zircon_v3 as v
from sklearn.ensemble import HistGradientBoostingClassifier as HGC, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
FLOOR = -100.0
VARIANTS = ["flat", "scorer", "compact", "knn", "et", "pool", "ens", "ens2", "sc", "sf", "scf"]


# ---------- compact relative features ----------
def compact_feats(rs, s):
    n = len(rs); hd = [1.0 if r else 0.0 for r in rs]
    pk = [r["peak"] if r else FLOOR for r in rs]; md = [r["med"] if r else FLOOR for r in rs]
    sn = [math.log2(r["seen"] + 1) if r else 0.0 for r in rs]; top = max(pk); stop = max(sn); tot = sum(r["seen"] for r in rs if r) or 1.0
    f = []
    for j in range(n):
        f += [(pk[j] - top) if hd[j] else -40.0, (md[j] - top) if hd[j] else -40.0, (sn[j] - stop) if hd[j] else -8.0,
              (rs[j]["seen"] / tot) if hd[j] else 0.0, hd[j]]
    zr, zl, zs = [], [], []
    for z in s.zones:
        a = [x - 1 for x in s.zants[z] if rs[x - 1]]
        zr.append(max(pk[j] for j in a) - top if a else -40.0)
        zl.append(10 * math.log10(sum(10 ** ((pk[j] - top) / 10) for j in a)) if a else -40.0)
        zs.append(sum(rs[j]["seen"] for j in a) / tot if a else 0.0)
    zi = [i for i, h in enumerate(s.has) if h]
    f += [zr[i] for i in zi] + [zl[i] for i in zi] + [zs[i] for i in zi]
    f += [zr[a] - zr[b] for a, b in zip(zi, zi[1:])] + [zl[a] - zl[b] for a, b in zip(zi, zi[1:])]
    f += [top, sum(hd), math.log2(tot + 1)]
    return f


def compact_design(items, s, rng=None, aug=False):
    X, y = [], []
    copies = v.AUG + [(0.0, "spike"), (0.0, "spike"), (0.0, "drop"), (0.0, "orient"), (0.0, "orient")] if aug else [(0.0, False)]
    for e, k, st, z in items:
        for shift, jit in copies:
            n = len(s.ants); j = None; drop = None
            if jit is True: j = rng.normal(0, 1.5, n)
            elif jit == "spike": j = np.zeros(n); j[rng.integers(n)] = rng.choice([-1.0, 1.0]) * rng.uniform(4, 9)
            elif jit == "orient": j = rng.normal(0, 3.0, n) + rng.normal(0, 4.0)       # orientation-like: per-antenna pattern change + tag gain
            elif jit == "drop": drop = int(rng.integers(n))
            rs = v.reads_of(st, s.ants, shift, j)
            if drop is not None: rs[drop] = None
            X.append(compact_feats(rs, s)); y.append(z)
    return np.array(X, float), np.array(y)


def hgc_lr():
    return [HGC(max_iter=150, max_depth=3, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0, early_stopping=False, random_state=0),
            make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))]


def proba(models, X, K):
    out = np.zeros((len(X), K))
    for m in models:
        p = m.predict_proba(X); cl = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
        for j, c in enumerate(cl): out[:, int(c)] += p[:, j] / len(models)
    return out


class Compact:
    def __init__(self, items, s, rng, K):
        self.s = s; self.K = K; X, y = compact_design(items, s, rng, True); self.m = [m.fit(X, y) for m in hgc_lr()]

    def predict(self, items):
        return proba(self.m, compact_design(items, self.s)[0], self.K)


def knn_vec(rs):
    pk = [r["peak"] if r else FLOOR for r in rs]; top = max(pk); sn = [math.log2(r["seen"] + 1) if r else 0.0 for r in rs]; stop = max(sn)
    return [(p - top) if r else -30.0 for p, r in zip(pk, rs)] + [2.0 * ((x - stop) if r else -6.0) for x, r in zip(sn, rs)]


class KNN:
    def __init__(self, items, s, K):
        self.s = s; self.K = K; X = np.array([knn_vec(v.reads_of(st, s.ants)) for _, _, st, _ in items]); y = np.array([z for *_, z in items])
        self.m = KNeighborsClassifier(n_neighbors=min(7, len(X)), weights="distance").fit(X, y)

    def predict(self, items):
        X = np.array([knn_vec(v.reads_of(st, self.s.ants)) for _, _, st, _ in items]); return proba([self.m], X, self.K)


class ET:
    def __init__(self, items, cfg, rng, K):
        self.cfg = cfg; self.K = K; X, y = v.design(items, cfg, rng, True)
        self.m = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt", random_state=0, n_jobs=1).fit(X, y)

    def predict(self, items):
        return proba([self.m], v.design(items, self.cfg)[0], self.K)


def pooled(items):
    """Merge each tag's runs into one row: mean levels and spread over the runs that heard it, reads averaged over all runs."""
    by = collections.defaultdict(list)
    for it in items: by[it[0]].append(it)
    out = []
    for e, its in by.items():
        nr = len(its); st = {}
        for a in {a for it in its for a in it[2]}:
            rows = [it[2][a] for it in its if a in it[2]]
            st[a] = dict(seen=sum(r["seen"] for r in rows) / nr, peak=float(np.mean([r["peak"] for r in rows])), med=float(np.mean([r["med"] for r in rows])),
                         avg=float(np.mean([r["avg"] for r in rows])), std=float(np.mean([r["std"] for r in rows])))
        out.append((e, -1, st, its[0][3]))
    return out


def job(a):
    d, six, seed, variants = a
    try:
        c = Z.build(d, six)
    except Exception as ex:
        return dict(data=d, six=six, seed=seed, err=str(ex))
    items = c["items"]; K = len(c["order"]); s = c["s"]; cfg = c["cfg"]; rng = np.random.default_rng(10 + seed)
    tags = sorted({i[0] for i in items}); perm = rng.permutation(len(tags)); fold = {tags[j]: k % 16 for k, j in enumerate(perm)}
    probs = {m: collections.defaultdict(list) for m in variants}
    for f in range(16):
        te = [i for i in items if fold[i[0]] == f]
        if not te: continue
        tr = [i for i in items if fold[i[0]] != f]; P = {}
        need = set(variants)
        if need & {"flat", "ens", "ens2", "sf", "scf"}: P["flat"] = Z.Flat(tr, cfg, rng).predict(te)
        if need & {"scorer", "sc", "sf", "scf"}: P["scorer"] = Z.Scorer(tr, s, rng, extra=True).predict(te)
        if need & {"compact", "ens", "ens2", "sc", "scf"}: P["compact"] = Compact(tr, s, rng, K).predict(te)
        if need & {"knn", "ens"}: P["knn"] = KNN(tr, s, K).predict(te)
        if "et" in need: P["et"] = ET(tr, cfg, rng, K).predict(te)
        if "ens" in need: P["ens"] = (P["flat"] + P["compact"] + P["knn"]) / 3
        if "ens2" in need: P["ens2"] = (P["flat"] + P["compact"]) / 2
        if "sc" in need: P["sc"] = (P["scorer"] + P["compact"]) / 2
        if "sf" in need: P["sf"] = (P["scorer"] + P["flat"]) / 2
        if "scf" in need: P["scf"] = (P["scorer"] + P["compact"] + P["flat"]) / 3
        for m in variants:
            if m == "pool":
                tp = pooled(te); pp = Z.Flat(tr + pooled(tr), cfg, rng).predict(tp)
                for it, p in zip(tp, pp): probs[m][it[0]].append(p)
                continue
            for it, p in zip(te, P[m]): probs[m][it[0]].append(p)
    truth = {i[0]: i[3] for i in items}
    hit = {m: sum(int(np.argmax(np.mean(probs[m][t], 0)) == z) for t, z in truth.items() if probs[m][t]) for m in variants}
    return dict(data=d, six=six, seed=seed, n=len(truth), hit=hit)


def datasets(only):
    out = []
    for d in sorted(os.listdir(".")):
        if not d.startswith("data_") or "_x_" in d or not os.path.isfile(os.path.join(d, "config.json")): continue
        cj = json.load(open(os.path.join(d, "config.json")))
        if not all(k in cj for k in ("setA", "antenna_zone", "with_antennas")) or len(cj["antenna_zone"]) != 8: continue
        if only and only not in d: continue
        out.append(d)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--only", default=""); ap.add_argument("--variants", default=",".join(VARIANTS)); ap.add_argument("--out", default="model_bench.json")
    a = ap.parse_args(); V = a.variants.split(","); D = datasets(a.only)
    jobs = [(d, six, sd, V) for d in D for six in (False, True) for sd in range(a.seeds)]
    print(f"{len(D)} datasets, {len(jobs)} jobs, variants {V}", flush=True); res = []
    with cf.ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs)):
            res.append(r)
            if (i + 1) % 20 == 0: print(f"{i + 1}/{len(jobs)}", flush=True)
    os.makedirs(os.path.join(REPO, "analysis", "out"), exist_ok=True)
    json.dump(res, open(os.path.join(REPO, "analysis", "out", a.out), "w"), indent=1)
    errs = [r for r in res if "err" in r]
    for r in errs[:5]: print("ERR", r["data"], r["err"])
    ok = [r for r in res if "err" not in r]
    for six in (False, True):
        print(f"\n== {'six' if six else 'four'} zones: per-tag accuracy, mean over seeds ==")
        print(f"{'dataset':62s} " + " ".join(f"{m:>7s}" for m in V))
        tab = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in ok:
            if r["six"] == six:
                for m in V: tab[r["data"]][m].append(r["hit"][m] / r["n"])
        for d in sorted(tab): print(f"{d[5:67]:62s} " + " ".join(f"{100 * np.mean(tab[d][m]):7.1f}" for m in V))
        for grp, key in (("ALL", ""), ("truck", "truck"), ("lab", "lab")):
            ds = [d for d in tab if (key == "" or (key == "truck") == ("truck" in d))]
            if ds: print(f"{'MEAN ' + grp + f' ({len(ds)})':62s} " + " ".join(f"{100 * np.mean([np.mean(tab[d][m]) for d in ds]):7.1f}" for m in V))
        base = "flat"
        if base in V:
            for m in V:
                if m == base: continue
                dl = [np.mean(tab[d][m]) - np.mean(tab[d][base]) for d in tab]
                print(f"  {m:8s} vs flat: mean {100 * np.mean(dl):+.1f} pts, better on {sum(x > 0.005 for x in dl)}, worse on {sum(x < -0.005 for x in dl)} of {len(dl)}")
