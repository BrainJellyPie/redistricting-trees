"""STreeD: trees with the best training fit for a given number of rules and levels (Python 3.12).

usage: python optimal_trees.py <folder of split files> <folder of predictions> <file> <combinations to skip, comma separated>
The output of a final group is the mean training target in the group, so that the predictions can be ranked by the AUC.
"""
import os
import sys
import time
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
RULES = (4, 8, 16)
SKIP = set()
LIMIT = 2.0  # seconds for one search


def auc(y, p):
    r = rankdata(p); a = y == 1
    return (r[a].sum() - a.sum() * (a.sum() + 1) / 2) / (a.sum() * (~a).sum())


def r2(y, p):
    return 1 - ((y - p) ** 2).mean() / y.var()


def read(f):
    with open(f, "rb") as z:
        n, m, d, c = np.fromfile(z, np.int32, 4)
        X = np.fromfile(z, float, n * d).reshape(d, n).T
        y = np.fromfile(z, float, n)
        Z = np.fromfile(z, float, m * d).reshape(d, m).T
        fo = np.fromfile(z, np.int32, n)
    return X, y, Z, fo, c == 1


class Bins:
    """Candidate boundaries at equally spaced quantiles of every feature."""

    def __init__(self, X, k, cap=60, y=None):
        self.c = []
        for j in range(X.shape[1]):
            u = np.unique(X[:, j])
            t = (u[1:] + u[:-1]) / 2 if len(u) <= k + 1 else np.unique(np.quantile(X[:, j], np.linspace(0, 1, k + 2)[1:-1]))
            self.c += [(j, v) for v in t]
        if len(self.c) > cap:  # keep the boundaries with the largest gain
            r = y - y.mean()
            g = []
            for j, v in self.c:
                a = X[:, j] <= v
                g.append(r[a].sum() ** 2 / max(a.sum(), 1) + r[~a].sum() ** 2 / max((~a).sum(), 1))
            self.c = [self.c[i] for i in np.argsort(-np.array(g))[:cap]]

    def __call__(self, X):
        return np.stack([X[:, j] <= v for j, v in self.c], 1).astype(np.int32)


def leaf_scores(apply_tr, y, apply_te):
    m = {}
    for k in np.unique(apply_tr):
        a = apply_tr == k
        m[k] = (y[a].sum() + y.mean()) / (a.sum() + 1)
    return np.array([m.get(k, y.mean()) for k in apply_te])


def paths(node, B, prefix=0):
    """Final group of every sample."""
    o = np.zeros(len(B), int)
    def go(n, ix, code):
        if n.is_leaf_node():
            o[ix] = code; return
        a = B[ix, n.feature] > 0
        go(n.right_child, ix[a], 2 * code + 1); go(n.left_child, ix[~a], 2 * code)
    go(node, np.arange(len(B)), 1)
    return o


class STreeDFit:
    def __init__(self, X, y, cls, s):
        self.f, self.splits = streed(X, y, cls, s), s["nodes"]

    def __call__(self, Z):
        return self.f(Z)


def streed(X, y, cls, s):
    from pystreed import STreeDClassifier, STreeDRegressor
    b = Bins(X, s["k"], y=y)
    Q = b(X)
    nn = s["nodes"]
    dep = int(min(s["depth"], nn))
    if cls:
        m = STreeDClassifier("accuracy", max_depth=dep, max_num_nodes=min(nn, 2 ** dep - 1), min_leaf_node_size=s["msl"], time_limit=LIMIT)
        m.fit(Q, y.astype(int))
    else:
        m = STreeDRegressor("regression", max_depth=dep, max_num_nodes=min(nn, 2 ** dep - 1), min_leaf_node_size=s["msl"], time_limit=LIMIT)
        m.fit(Q, y)
    t = m.get_tree()
    tr = paths(t, Q)
    return lambda Z: leaf_scores(tr, y, paths(t, b(Z)))


def tune(fit, grid, X, y, Z, fo, cls):
    """Five-fold cross-validation. A combination takes part for every limit on the number of rules that its trees respect."""
    sc = auc if cls else r2
    V = np.zeros((len(grid), len(RULES)))
    for i, s in enumerate(grid):
        if i in SKIP:
            V[i] = -np.inf; continue
        print("combination", i, flush=True)
        for k in range(5):
            a = fo != k
            try:
                m = fit(X[a], y[a], cls, s)
                v = sc(y[~a], m(X[~a]))
                V[i] += [v if m.splits <= B else -np.inf for B in RULES]
            except Exception:
                V[i] = -np.inf
            if not np.isfinite(V[i]).any():
                break
    full, P = {}, []
    for b, B in enumerate(RULES):
        p = np.full(len(Z), y.mean())
        for i in np.argsort(-V[:, b], kind="stable"):
            if i not in full:
                try:
                    full[i] = fit(X, y, cls, grid[i])
                except Exception:
                    full[i] = None
            if full[i] is not None and full[i].splits <= B:
                p = np.asarray(full[i](Z), float); break
        P.append(p)
    return P


if __name__ == "__main__":
    IN, OUT, f = sys.argv[1:4]
    SKIP = set(int(i) for i in sys.argv[4].split(",") if i) if len(sys.argv) > 4 else set()
    GRID = [dict(k=4, nodes=n, depth=4, msl=m) for n in (3, 4, 7, 8, 15) for m in (5, 20)]
    X, y, Z, fo, cls = read(f"{IN}/{f}")
    t0 = time.time()
    P = tune(STreeDFit, GRID, X, y, Z, fo, cls)
    o = f"{OUT}/STreeD__{f}"
    with open(o + ".tmp", "wb") as z:
        np.array([time.time() - t0]).tofile(z); np.concatenate(P).tofile(z)
    os.replace(o + ".tmp", o)
