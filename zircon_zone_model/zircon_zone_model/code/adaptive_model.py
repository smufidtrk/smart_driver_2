"""Layout-adaptive zone model: works for any number of Zircons, zones and antennas per zone.
A layout is a Structure: zones in physical order along the car, and for each zone its antennas (global antenna ids, in a fixed type order).
Per tag: calibrate (done before), find the loudest zone, take a window of W zones either side (S antenna slots per zone), describe the window with the same
features as the flat model (levels, counts, pair differences, spread) and predict the offset of the true zone from the loudest one (-W..+W).
Training pools any number of recordings and randomly changes their structure (one antenna per zone, shorter chains, a dead zone) so the model does not depend on one layout."""
import math
import numpy as np
import zircon_v3 as v

FLOOR = -100.0


class WCfg:
    robust = True; antx = None; nbr = False


class Structure:
    def __init__(self, zones, zants):
        self.zones = list(zones); self.zants = {z: list(zants.get(z, [])) for z in self.zones}
        self.ants = [a for z in self.zones for a in self.zants[z]]

    def variant(self, kind, rng):
        """returns (structure, list of kept zone names) after a structural change"""
        z = list(self.zones); za = {k: list(vv) for k, vv in self.zants.items()}
        if kind == 'A': za = {k: vv[:1] for k, vv in za.items()}
        elif kind == 'B': za = {k: vv[1:2] for k, vv in za.items()}
        elif kind == 'dead':
            dz = z[int(rng.integers(len(z)))]; za[dz] = []
        elif kind == 'cut':
            n = len(z); L = int(rng.integers(3, n + 1)); s = int(rng.integers(0, n - L + 1)); z = z[s:s + L]; za = {k: za[k] for k in z}
        return Structure(z, za), z


def window_row(st, struct, W, S, shift=0.0, jit=None, drop=None):
    n = len(struct.zones); ants = struct.ants
    rs = v.reads_of(st, ants, shift, jit)
    if drop is not None and ants: rs[drop] = None
    r = dict(zip(ants, rs))
    zmax = [max([r[a]['peak'] for a in struct.zants[z] if r[a]] + [FLOOR]) for z in struct.zones]
    if max(zmax) <= FLOOR: return None
    b = int(np.argmax(zmax)); slots = []; ex = []; has = []
    for off in range(-W, W + 1):
        i = b + off; ok = 0 <= i < n; az = struct.zants[struct.zones[i]] if ok else []
        ex.append(1.0 if ok else 0.0); has.append(1.0 if az else 0.0)
        for s in range(S): slots.append(r[az[s]] if s < len(az) else None)
    return b, np.array(v.feats(slots, WCfg) + ex + has, float)


def rule_zone(st, struct):
    r = dict(zip(struct.ants, v.reads_of(st, struct.ants)))
    zmax = [max([r[a]['peak'] for a in struct.zants[z] if r[a]] + [FLOOR]) for z in struct.zones]
    return None if max(zmax) <= FLOOR else int(np.argmax(zmax))


class AdaptiveModel:
    def __init__(self, W=1, S=2):
        self.W, self.S = W, S; self.models = None

    def fit(self, datasets, rng, variants=('full', 'A', 'B', 'dead', 'cut', 'cut'), progress=None):
        """datasets: list of dict(items=[(tag, run, st, zone_name)], struct=Structure). Zone names of items must be in struct.zones (else the item is skipped in variants that remove it)."""
        X, Y = [], []
        for ds in datasets:
            for kind in variants:
                sv, keep = (ds['struct'], ds['struct'].zones) if kind == 'full' else ds['struct'].variant(kind, rng); idx = {z: i for i, z in enumerate(sv.zones)}
                for tag, run, st, zn in ds['items']:
                    if zn not in idx: continue
                    for shift, jit in v.augs(WCfg):
                        n = len(sv.ants); j = None; drop = None
                        if jit is True: j = rng.normal(0, 1.5, n)
                        elif jit == 'spike' and n: j = np.zeros(n); j[rng.integers(n)] = rng.choice([-1.0, 1.0]) * rng.uniform(4, 9)
                        elif jit == 'drop' and n: drop = int(rng.integers(n))
                        out = window_row(st, sv, self.W, self.S, shift, j, drop)
                        if out is None: continue
                        b, x = out; off = idx[zn] - b
                        if abs(off) > self.W: continue
                        X.append(x); Y.append(off + self.W)
        X = np.array(X); Y = np.array(Y); self.models = [mk().fit(X, Y) for mk in v.make_models().values()]; self.n_rows = len(Y); return self

    def predict_proba(self, items, struct):
        """returns array (n_items, n_zones) of probabilities over the structure's zones"""
        n = len(struct.zones); out = np.zeros((len(items), n))
        for t, (tag, run, st, zn) in enumerate(items):
            r = window_row(st, struct, self.W, self.S)
            if r is None: out[t] = 1.0 / n; continue
            b, x = r; q = np.zeros(2 * self.W + 1)
            for m in self.models:
                p = m.predict_proba(x[None])[0]; cl = m.classes_ if hasattr(m, 'classes_') else m[-1].classes_
                for c, pp in zip(cl, p): q[int(c)] += pp / len(self.models)
            for o in range(-self.W, self.W + 1):
                if 0 <= b + o < n: out[t, b + o] += q[o + self.W]
            s = out[t].sum(); out[t] = out[t] / s if s > 0 else 1.0 / n
        return out
