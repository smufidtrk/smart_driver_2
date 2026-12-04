"""Hidden-tag test of one prepared dataset (same protocol as the package's verify_all.hidden), keeping every tag's answer.
  cd zircon_zone_model/zircon_zone_model/run && python ../../../analysis/score_tags.py data_x [--six] [--seeds 5]
Per seed: 16 random tag folds (rng 10 + seed), flat model trained on the other folds; per tag = probabilities averaged over
the runs, then argmax; per scan = each run on its own. Writes analysis/out/score_tags_<data>_<4|6>.json with, per tag, the
true zone, the share of seeds right and the zone given most often, plus the overall per-tag and per-scan accuracy."""
import collections, json, os, sys
import concurrent.futures as cf
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.getcwd(), "..", "code"))
import zone_scorer as Z

REPO = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))


def job(a):
    d, six, seed = a
    c = Z.build(d, six); items = c["items"]; order = c["order"]; rng = np.random.default_rng(10 + seed)
    tags = sorted({i[0] for i in items}); perm = rng.permutation(len(tags)); fold = {tags[j]: k % 16 for k, j in enumerate(perm)}
    probs = collections.defaultdict(list); scan_hit = scan_n = 0
    for f in range(16):
        te = [i for i in items if fold[i[0]] == f]
        if not te:
            continue
        tr = [i for i in items if fold[i[0]] != f]
        for it, p in zip(te, Z.Flat(tr, c["cfg"], rng).predict(te)):
            probs[it[0]].append(p); scan_hit += int(np.argmax(p) == it[3]); scan_n += 1
    truth = {i[0]: i[3] for i in items}
    ans = {t: int(np.argmax(np.mean(ps, 0))) for t, ps in probs.items()}
    return dict(seed=seed, order=order, truth=truth, ans=ans, scan=scan_hit / scan_n)


if __name__ == "__main__":
    d = sys.argv[1]; six = "--six" in sys.argv
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 5
    with cf.ProcessPoolExecutor(max_workers=seeds) as ex:
        R = list(ex.map(job, [(d, six, s) for s in range(seeds)]))
    order = R[0]["order"]; truth = R[0]["truth"]
    per_tag = {}
    for t, z in truth.items():
        got = [r["ans"][t] for r in R]
        per_tag[t[-4:]] = dict(zone=order[z], right=sum(g == z for g in got) / len(got),
                               given=order[collections.Counter(got).most_common(1)[0][0]])
    pt = [np.mean([r["ans"][t] == truth[t] for t in truth]) for r in R]
    out = dict(data=d, six=six, zones=order, per_tag_acc=float(np.mean(pt)), per_tag_by_seed=[float(x) for x in pt],
               per_scan_acc=float(np.mean([r["scan"] for r in R])), tags=per_tag)
    os.makedirs(os.path.join(REPO, "analysis", "out"), exist_ok=True)
    p = os.path.join(REPO, "analysis", "out", f"score_tags_{d}_{6 if six else 4}.json"); json.dump(out, open(p, "w"), indent=1)
    print(f"{d} {'six' if six else 'four'} zones: per tag {100 * out['per_tag_acc']:.1f}% (seeds {[round(100 * x) for x in pt]}), "
          f"per scan {100 * out['per_scan_acc']:.1f}%, {len(truth)} tags -> {p}")
