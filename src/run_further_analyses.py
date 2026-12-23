"""Further analyses. Every part writes its result to results/.

search        CART with the candidate boundaries, levels and group sizes of STreeD          -> same_candidates.csv
logloss       comparison methods tuned by the log loss                                      -> logloss_tuned.csv
mars          MARS for the stability, noise and training set size analyses                  -> mars_generalization.json
values        number of values in every MARS model                                          -> mars_values.csv
sizes         number of rules and values in every tree model with 4 to 24 rules             -> model_sizes.csv
variance      squared bias and variance of the rules in the simulations                     -> bias_variance.json
readmission   four rules for hospital readmission                                           -> readmission.json

usage: python run_further_analyses.py search,logloss,mars,values,sizes,variance,readmission
The part "variance" uses the result of run_generalization.py simulation.
"""
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import comparison_methods as cm
import datasets
from run_comparison import OFFSET as SPLIT_OFFSET, RES, RSCRIPT, TMP, WORKERS, ids, logloss
from run_generalization import NOISE, OFFSET, SIZES, curve, one_rule, standard, tuned_rule

RULES = (4, 8, 16)
CLS, REG = ids("comparison")
JOBS = [(d, s) for d in CLS + REG for s in range(3)]


def one_split(did, seed):
    X, y, Z, yz, _, name = datasets.split(did, seed, 500, SPLIT_OFFSET["comparison"], max_features=10 ** 6)
    y, yz = standard(did in CLS, y, yz)
    return X, y, Z, yz, name


# One rule at a time with the candidate boundaries of STreeD
def search_job(a):
    from optimal_trees import Bins
    did, seed = a
    cls = did in CLS
    X, y, Z, yz, name = one_split(did, seed)
    o = []
    for B in RULES:
        def make(m):
            def g(X_, y_):
                b = Bins(X_, 4, y=y_)
                t = cm._tree(cls, min(B, 15), min_samples_leaf=m, max_depth=4).fit(b(X_), y_.astype(int) if cls else y_)
                return lambda Q: cm.out(t, b(Q), cls)
            return g
        p = cm.tune([make(m) for m in (5, 20)], X, y, Z, cls, seed)
        o.append(dict(did=did, data=name, cls=cls, seed=seed, rules=B, score=cm.auc(yz, p) if cls else cm.r2(yz, p)))
    return o


# Tuning by the log loss
def loglik(y, p):
    return -logloss(y, np.nan_to_num(np.asarray(p, float)))


def loss_job(a):
    did, seed, m = a
    X, y, Z, yz, name = one_split(did, seed)
    keep, cm.auc = cm.auc, loglik          # `tune` looks the criterion up by this name
    try:
        P = {B: cm.LIMITED[m](X, y, Z, B, True, seed) for B in RULES}
    finally:
        cm.auc = keep
    return [dict(did=did, data=name, seed=seed, method=m, rules=B, logloss=-loglik(yz, p), auc=float(cm.auc(yz, p))) for B, p in P.items()]


# R methods
def write_bin(f, X, y, Z, cls, seed):
    with open(f + ".tmp", "wb") as z:
        np.array([len(y), len(Z), X.shape[1], cls], np.int32).tofile(z)
        for v in (np.asfortranarray(X).ravel("F"), y, np.asfortranarray(Z).ravel("F")):
            np.asarray(v, float).tofile(z)
        (np.random.default_rng(seed).permutation(len(y)) % 5).astype(np.int32).tofile(z)
    os.replace(f + ".tmp", f)


def run_r(tag, limits, crit, methods):
    os.makedirs(f"{TMP}/{tag}_pred", exist_ok=True)
    q = [subprocess.Popen([RSCRIPT, f"{HERE}/comparison_methods_extra.R", f"{TMP}/{tag}", f"{TMP}/{tag}_pred", str(w), str(WORKERS), ",".join(map(str, limits)), crit, ",".join(methods)],
                          stdout=open(f"{TMP}/{tag}_{w}.log", "a"), stderr=subprocess.STDOUT) for w in range(WORKERS)]
    print(tag, "R finished with", [p.wait() for p in q], flush=True)


def read_r(tag, method, name, limits):
    a = np.fromfile(f"{TMP}/{tag}_pred/{method}__{name}.bin", float)
    k = 3 * len(limits)
    return a[:k].reshape(len(limits), 3), a[k:].reshape(len(limits), -1)


def values():
    B5 = (4, 6, 8, 12, 16)
    os.makedirs(f"{TMP}/values", exist_ok=True)
    for did, seed in JOBS:
        f = f"{TMP}/values/{did}_{seed}.bin"
        if not os.path.exists(f):
            X, y, Z, _, _ = one_split(did, seed)
            write_bin(f, X, y, Z, did in CLS, seed)
    run_r("values", B5, "metric", ["MARS"])
    R = []
    for did, seed in JOBS:
        cls = did in CLS
        V, P = read_r("values", "MARS", f"{did}_{seed}", B5)
        _, _, _, yz, name = one_split(did, seed)
        for B, v, p in zip(B5, V, P):
            R.append(dict(did=did, data=name, cls=cls, seed=seed, rules=B, terms=v[0], knots=v[1], coefficients=v[2], values=v[1] + v[2], score=float(cm.auc(yz, p) if cls else cm.r2(yz, p))))
    pd.DataFrame(R).to_csv(f"{RES}/mars_values.csv", index=False)


def generalization_splits():
    """The samples of stability_job, size_job and noise_job. Yields name, X, y, Z, target of Z."""
    for did, seed in JOBS:
        cls = did in CLS
        X, y, _, _ = datasets.table(did)
        if len(y) >= 1300:
            p = np.random.default_rng(1000 * seed + OFFSET + 1).permutation(len(y))
            A, Bx, T = p[:500], p[500:1000], p[1000:3000]
            if not (cls and min(y[A].sum(), y[Bx].sum()) < 5):
                mu, sd = (0, 1) if cls else (y.mean(), y.std())
                q = (y - mu) / sd
                for k, i in enumerate((A, Bx)):
                    yield f"stability_{did}_{seed}_{k}", X[i], q[i], X[T], q[T], cls, seed
        if len(y) >= 4000:
            p = np.random.default_rng(1000 * seed + OFFSET + 2).permutation(len(y))
            T = p[2000:5000]
            for n in SIZES:
                i = p[:n]
                if cls and min(y[i].sum(), n - y[i].sum()) < 5:
                    continue
                a, b = standard(cls, y[i], y[T])
                yield f"size_{did}_{seed}_{n}", X[i], a, X[T], b, cls, seed
        X, y, Z, yz, _, _ = datasets.split(did, seed, 500, OFFSET + 3, max_features=10 ** 6)
        y, yz = standard(cls, y, yz)
        rng = np.random.default_rng(seed)
        u, g = rng.random(len(y)), rng.standard_normal(len(y))
        for q in NOISE:
            t = np.where(u < q, 1 - y, y) if cls else y + g * np.sqrt(2 * q / (1 - 2 * q)) if q else y
            yield f"noise_{did}_{seed}_{q}", X, t, Z, yz, cls, seed


def mars():
    os.makedirs(f"{TMP}/mars", exist_ok=True)
    Y = {}
    for f, X, y, Z, yz, cls, seed in generalization_splits():
        Y[f] = (yz, cls)
        if not os.path.exists(f"{TMP}/mars/{f}.bin") and not os.path.exists(f"{TMP}/mars_pred/MARS__{f}.bin"):
            write_bin(f"{TMP}/mars/{f}.bin", X, y, Z, cls, seed)
    print(len(Y), "splits written", flush=True)
    run_r("mars", (8,), "metric", ["MARS"])
    names = {did: datasets.table(did)[3] for did in CLS + REG}
    O = dict(stability=[], size=[], noise=[])
    P = {f: np.nan_to_num(read_r("mars", "MARS", f, (8,))[1][0]) for f in Y}
    for did, seed in JOBS:
        cls = did in CLS
        base = dict(did=did, data=names[did], cls=cls, seed=seed)
        sc = lambda f: float(cm.auc(Y[f][0], P[f]) if cls else cm.r2(Y[f][0], P[f]))
        f = f"stability_{did}_{seed}_0"
        if f in Y:
            a, b = P[f], P[f"stability_{did}_{seed}_1"]
            O["stability"].append(dict(base, res=dict(MARS=dict(gap=float(np.sqrt(((a - b) ** 2).mean()) / Y[f][0].std())))))
        r = {f"MARS|{n}": sc(f"size_{did}_{seed}_{n}") for n in SIZES if f"size_{did}_{seed}_{n}" in Y}
        if r:
            O["size"].append(dict(base, res=r))
        O["noise"].append(dict(base, res={f"MARS|{q}": sc(f"noise_{did}_{seed}_{q}") for q in NOISE}))
    json.dump(O, open(f"{RES}/mars_generalization.json", "w"))


def readmission(did=45022, seed=0, rules=4):
    """Four rules in the compact form: a constant and two contributions for every rule."""
    from redistricting_tree import RedistrictingTree
    X, y, Z, yz, names, name = datasets.split(did, seed, 500, OFFSET, max_features=10 ** 6)
    m = RedistrictingTree(rules=rules, vote="ramp").fit(X, y)
    h = RedistrictingTree(rules=rules, vote="single", score="gain", rho=(0.0,)).fit(X, y)
    G, c, b = m.models[rules]
    S, z = G.S, np.sqrt(G.nl * G.nr * (G.nl + G.nr))
    R = [dict(rule=s + 1, name=names[S["feat"][s]], parent=int(S["par"][s]) + 1, side="right" if S["side"][s] else "left", lower=float(S["lo"][s]), upper=float(S["hi"][s]),
              left=float(b[s] * G.nr[s] / z[s]), right=float(-b[s] * G.nl[s] / z[s])) for s in range(len(b))]
    out = dict(data=name, constant=float(c - b @ G.mean), rules=R, choice=[float(v) for v in m.choice[rules]], auc=float(cm.auc(yz, m.predict(Z))), auc_single=float(cm.auc(yz, h.predict(Z))))
    json.dump(out, open(f"{RES}/readmission.json", "w"), indent=1)
    print(out, flush=True)


# Size of the fitted tree models
def splits_in(m):
    n = type(m).__name__
    if hasattr(m, "get_booster"):
        return int((m.get_booster().trees_to_dataframe().Feature != "Leaf").sum())
    if n.startswith("FIGS"):
        count = lambda t: 0 if t is None or (t.left is None and t.right is None) else 1 + count(t.left) + count(t.right)
        return sum(count(t) for t in m.trees_)
    if n.startswith("HSTree"):
        return splits_in(m.estimator_)
    return int(((m.m if n == "Ternary" else m).tree_.children_left >= 0).sum())


def sizes_job(a):
    from redistricting_tree import RedistrictingTree
    from run_comparison import MORE
    did, seed = a
    cls = did in CLS
    X, y, Z, yz, name = one_split(did, seed)
    keep, log = cm.tune, []

    def tune(fits, *q, **k):             # the selected model is fitted last and is read from the prediction function
        def seen(g):
            def f(X_, y_):
                p = g(X_, y_)
                log.append(p.__self__ if hasattr(p, "__self__") else next(c.cell_contents for c in p.__closure__ if hasattr(c.cell_contents, "predict")))
                return p
            return f
        return keep([seen(g) for g in fits], *q, **k)
    cm.tune, o = tune, []
    try:
        for m in ("XGBoost", "CART", "Hierarchical shrinkage", "Ternary tree", "FIGS"):
            for B in MORE:
                np.random.seed(0); log.clear(); p = cm.LIMITED[m](X, y, Z, B, cls, seed)
                o.append((m, B, splits_in(log[-1]), p))
    finally:
        cm.tune = keep
    r = RedistrictingTree(limits=MORE, seed=seed, vote="ramp").fit(X, y)
    o += [("Compact form", B, len(r.models[B][2]), r.predict(Z, B)) for B in MORE]
    return [dict(did=did, data=name, cls=cls, seed=seed, method=m, rules=B, splits=n, values=(3 if m in ("Compact form", "Ternary tree") else 2) * n + 1,
                 score=float(cm.auc(yz, p) if cls else cm.r2(yz, p))) for m, B, n, p in o]


def variance_job(a):
    """The error of each kind of rule in the simulated datasets, divided into squared bias and variance."""
    w, s, reps, n = a
    rng = np.random.default_rng(int(1e6 * w) + int(1e3 * s) + 7)
    grid = (np.arange(400) + 0.5) / 400
    f, P = curve(grid, w), np.zeros((3, reps, 400))
    for r in range(reps):
        x = rng.random(n)
        y = curve(x, w) + s * rng.standard_normal(n)
        P[0, r] = one_rule(x, y, grid, vote="single", score="gain", rho=0.0)
        P[1, r] = tuned_rule(x, y, grid)[0]
        P[2, r] = tuned_rule(x, y, grid, vote="fixed", rho=(0.0, 0.04, 0.08, 0.16, 0.3))[0]
    return dict(w=w, s=s, bias2=((P.mean(1) - f) ** 2).mean(1).tolist(), var=P.var(1).mean(1).tolist(), error=((P - f) ** 2).mean((1, 2)).tolist())


def variance():
    q = json.load(open(f"{RES}/simulation.json"))
    with get_context("spawn").Pool(WORKERS) as p:
        o = list(p.imap(variance_job, [(w, s, 120, 200) for w in q["w"] for s in q["s"]]))
    json.dump(dict(order=["single boundary", "vote", "fixed width"], rows=o), open(f"{RES}/bias_variance.json", "w"))


def pool(job, jobs):
    with get_context("spawn").Pool(WORKERS) as p:
        return pd.DataFrame([r for q in p.imap_unordered(job, jobs) for r in q])


def tuned_by_logloss():
    f = f"{RES}/logloss_tuned.csv"
    os.makedirs(f"{TMP}/loss", exist_ok=True)
    J = [(d, s) for d in CLS for s in range(3)]
    for did, seed in J:
        X, y, Z, _, _ = one_split(did, seed)
        write_bin(f"{TMP}/loss/{did}_{seed}.bin", X, y, Z, True, seed)
    run_r("loss", RULES, "loss", ["MARS", "Conditional inference tree", "C5.0"])
    R = []
    for did, seed in J:
        _, _, _, yz, name = one_split(did, seed)
        for m in ("MARS", "Conditional inference tree", "C5.0"):
            for B, p in zip(RULES, read_r("loss", m, f"{did}_{seed}", RULES)[1]):
                R.append(dict(did=did, data=name, seed=seed, method=m, rules=B, logloss=-loglik(yz, p), auc=float(cm.auc(yz, p))))
    D = pd.DataFrame(R); D.to_csv(f, index=False)
    for m in ("XGBoost", "CART", "CART, pruned", "Hierarchical shrinkage", "Ternary tree", "BoostedRules", "FIGS", "TAO", "RuleFit"):
        D = pd.concat([D, pool(loss_job, [(d, s, m) for d, s in J])]); D.to_csv(f, index=False)
        print(m, round(D[D.method == m].logloss.mean(), 4), flush=True)


if __name__ == "__main__":
    os.makedirs(TMP, exist_ok=True)
    for part in sys.argv[1].split(","):
        t0 = time.time()
        if part == "search":
            pool(search_job, JOBS).to_csv(f"{RES}/same_candidates.csv", index=False)
        elif part == "sizes":
            pool(sizes_job, JOBS).to_csv(f"{RES}/model_sizes.csv", index=False)
        else:
            dict(values=values, mars=mars, logloss=tuned_by_logloss, readmission=readmission, variance=variance)[part]()
        print(part, "done in", round(time.time() - t0), "s", flush=True)
