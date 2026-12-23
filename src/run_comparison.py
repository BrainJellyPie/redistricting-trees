"""Comparison of redistricting trees, their versions and the comparison methods with up to 4, 8 and 16 rules.

usage: python run_comparison.py [part] [set]
part = python     redistricting trees, versions with one changed part, and the comparison methods in Python
       external   STreeD (Python 3.12), C5.0, conditional inference trees and MARS (R)
       scores     collect all scores in results/<set>_scores.csv
       all        the three parts in this order (default)
set  = comparison (default) or development
Finished files are kept, and a second call continues with the missing ones.
"""
import glob
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import comparison_methods as cm
import datasets
import split_files
from redistricting_tree import RedistrictingTree

RES = os.path.join(HERE, "..", "results")
TMP = os.environ.get("WORK_DIR", os.path.join(HERE, "..", "scratch"))
PY312 = os.environ.get("PY312", "python3.12")
RSCRIPT = os.environ.get("RSCRIPT", "Rscript")
RULES = (4, 8, 16)
MORE = (4, 6, 8, 12, 16, 24)
OFFSET = dict(development=50, comparison=9000)
SEEDS = range(3)
WORKERS = int(os.environ.get("WORKERS", 2))  # parallel processes

FULL = "Redistricting tree"
VERSIONS = {
    FULL: dict(),
    "Compact form": dict(vote="ramp"),
    "Single boundary": dict(vote="single", score="gain", rho=(0.0,)),
    "Fixed width": dict(vote="fixed", rho=(0.0, 0.04, 0.08, 0.16, 0.3)),
    "Ramp over the near-best boundaries": dict(vote="near_best", rho=(0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7)),
    "Features scored by the best gain": dict(score="gain"),
    "Undivided samples": dict(fractional=False),
    "No noise term": dict(tau=0.0, rho=(0.03, 0.05, 0.1, 0.2, 0.4, 0.8)),
    "No shape term": dict(rho=(0.0,)),
    "One tree only": dict(trees=(1,)),
    "Sum of trees only": dict(trees=(99,)),
    "No shrinkage": dict(lam=(0.0,)),
}
FAST = ("CART", "Hierarchical shrinkage", "FIGS", "XGBoost", "BoostedRules", "Ternary tree")


def score(cls, y, p):
    return float(cm.auc(y, p) if cls else cm.r2(y, p))


def logloss(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def one_split(a):
    which, did, seed = a
    f = f"{RES}/{which}_scores/{did}_{seed}.json"
    if os.path.exists(f):
        return
    cls = did in ids(which)[0]
    X, y, Z, yz, names, name = datasets.split(did, seed, 500, OFFSET[which], max_features=10 ** 6)
    if not cls:
        mu, sd = y.mean(), y.std()
        y, yz = (y - mu) / sd, (yz - mu) / sd
    S, L, T, C, E = {}, {}, {}, {}, {}
    for k, kw in VERSIONS.items():
        t0 = time.time()
        m = RedistrictingTree(limits=MORE if k in (FULL, "Compact form") else RULES, seed=seed, **kw).fit(X, y)
        T[k] = time.time() - t0
        for B in m.limits:
            p = m.predict(Z, B)
            S[f"{k}|{B}"] = score(cls, yz, p)
            if cls and k == FULL:
                L[f"{k}|{B}"] = logloss(yz, p)
        C[k] = {str(B): [float(v) for v in c[1:]] for B, c in m.choice.items()}
    P, t, e = cm.run_all(X, y, Z, cls, seed, RULES)
    P2, _, _ = cm.run_all(X, y, Z, cls, seed, [b for b in MORE if b not in RULES], free=False, only=FAST)
    P.update(P2); T.update(t); E.update(e)
    for (k, B), p in P.items():
        S[f"{k}|{B}"] = score(cls, yz, p)
        if cls and np.min(p) >= 0 and np.max(p) <= 1:
            L[f"{k}|{B}"] = logloss(yz, np.nan_to_num(p))
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(dict(did=did, data=name, cls=cls, seed=seed, n=len(y), n_test=len(yz), d=X.shape[1], score=S, logloss=L, seconds=T, choice=C, errors=E), open(f + ".tmp", "w"))
    os.replace(f + ".tmp", f)


def ids(which):
    return (datasets.DEVELOPMENT_CLS, datasets.DEVELOPMENT_REG) if which == "development" else (datasets.COMPARISON_CLS, datasets.COMPARISON_REG)


def optimal_tree(a):
    """STreeD for one split file. If the solver stops on a combination of tuning parameters, the combination is skipped."""
    sp, pr, f = a
    skip = []
    while not os.path.exists(f"{pr}/STreeD__{f}"):
        r = subprocess.run([PY312, f"{HERE}/optimal_trees.py", sp, pr, f, ",".join(map(str, skip))], capture_output=True, text=True)
        done = re.findall(r"combination (\d+)", r.stdout)
        if r.returncode == 0 or not done or len(skip) >= 10:
            break
        skip.append(int(done[-1]))
    return f


def external(which, seeds):
    sp, pr = f"{TMP}/{which}_splits", f"{TMP}/{which}_predictions"
    os.makedirs(pr, exist_ok=True)
    c, r = ids(which)
    split_files.export([(d, s, OFFSET[which]) for s in seeds for d in c + r], sp, set(c))
    q = [subprocess.Popen([RSCRIPT, f"{HERE}/comparison_methods.R", sp, pr, str(w), str(WORKERS)], stdout=subprocess.DEVNULL) for w in range(WORKERS)]
    print("methods in R finished", [p.wait() for p in q], flush=True)
    with ThreadPoolExecutor(WORKERS) as p:
        n = len(list(p.map(optimal_tree, [(sp, pr, f) for f in sorted(os.listdir(sp)) if f.endswith(".bin")])))
    print("STreeD finished,", n, "splits", flush=True)


def scores(which):
    import pandas as pd
    rows = []
    c, _ = ids(which)
    for f in sorted(glob.glob(f"{RES}/{which}_scores/*.json")):
        r = json.load(open(f))
        b = dict(did=r["did"], data=r["data"], cls=r["cls"], seed=r["seed"])
        for k, v in r["score"].items():
            m, B = k.split("|")
            rows.append(dict(b, method=m, rules=int(B), score=v, logloss=r["logloss"].get(k, np.nan), seconds=r["seconds"].get(m, np.nan)))
        _, _, Z, yz, _, _ = datasets.split(r["did"], r["seed"], 500, OFFSET[which], max_features=10 ** 6)
        if not r["cls"]:
            y = datasets.split(r["did"], r["seed"], 500, OFFSET[which], max_features=10 ** 6)[1]
            yz = (yz - y.mean()) / y.std()
        for g in glob.glob(f"{TMP}/{which}_predictions/*__{r['did']}_{r['seed']}.bin"):
            sec, P = split_files.read_predictions(g, RULES)
            for B, p in P.items():
                if np.isfinite(p).any():
                    rows.append(dict(b, method=os.path.basename(g).split("__")[0], rules=B, score=score(r["cls"], yz, p), logloss=logloss(yz, p) if r["cls"] and np.nanmin(p) >= 0 and np.nanmax(p) <= 1 else np.nan, seconds=sec))
    D = pd.DataFrame(rows)
    D.to_csv(f"{RES}/{which}_scores.csv", index=False)
    return D


if __name__ == "__main__":
    part, which = (sys.argv[1:] + ["all", "comparison"][len(sys.argv) - 1:])[:2]
    c, r = ids(which)
    t0 = time.time()
    if part in ("python", "all"):
        with get_context("spawn").Pool(WORKERS, maxtasksperchild=40) as p:
            for i, _ in enumerate(p.imap_unordered(one_split, [(which, d, s) for s in SEEDS for d in c + r])):
                if i % 20 == 19:
                    print(i + 1, "of", len(SEEDS) * len(c + r), "files,", round(time.time() - t0), "s", flush=True)
    if part in ("external", "all"):
        external(which, SEEDS)
    if part in ("scores", "all"):
        print(scores(which).shape)
