"""Training gain and test error, stability, noise, training set size, simulations, voter turnout and bicycle rentals.

usage: python run_generalization.py growth,stability,size,noise,simulation,turnout,bicycle
Every part writes its result to results/.
"""
import json
import os
import sys
import time
from multiprocessing import get_context

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import comparison_methods as cm
import datasets
from redistricting_tree import Design, RedistrictingTree, fit_effects, grow, side_vote
from run_comparison import FULL, RES, VERSIONS, WORKERS, ids

B = 8
OFFSET = 20000


def standard(cls, y, yz):
    if cls:
        return y, yz
    mu, sd = y.mean(), y.std()
    return (y - mu) / sd, (yz - mu) / sd


def fitted(name, X, y, Z, cls, seed):
    """Predictions of one tuned method with B rules."""
    if name in VERSIONS:
        return RedistrictingTree(rules=B, seed=seed, **VERSIONS[name]).fit(X, y).predict(Z)
    return cm.LIMITED[name](X, y, Z, B, cls, seed)


FAST = (FULL, "Single boundary", "Fixed width", "CART", "Hierarchical shrinkage", "FIGS", "XGBoost", "Ternary tree")


# Gain on training and test samples during growth
def growth_job(a):
    did, seed = a
    cls = did in ids("comparison")[0]
    X, y, Z, yz, _, name = datasets.split(did, seed, 500, OFFSET, max_features=10 ** 6)
    v = y.var()
    out = []
    for kind, kw in (("single", dict(vote="single", score="gain", rho=0.0)), ("fixed", dict(vote="fixed", rho=0.08)), ("vote", dict(rho=0.2))):
        for trees in (1, 99):
            S = grow(X, (y - y.mean()) / np.sqrt(v), B, trees, **kw)
            D = Design(S, X)
            Q = D(Z)
            tr = [v]; te = [((yz - y.mean()) ** 2).mean()]
            for k in range(1, len(S["feat"]) + 1):
                c, b = fit_effects(D.P[:, :k], y, np.full(k, 1e-8), "identity")
                tr.append(((y - c - D.P[:, :k] @ b) ** 2).mean())
                te.append(((yz - c - Q[:, :k] @ b) ** 2).mean())
            cl, de = -np.diff(tr) / v, -np.diff(te) / yz.var()
            for s in range(len(cl)):
                r = dict(kind=kind, trees=trees, rule=s, training=float(cl[s]), test=float(de[s]), inside=float((D.nl + D.nr)[s]))
                if kind == "single":
                    r["neighbor_gain"] = neighbor_gain(S, s, X, y)
                out.append(r)
    return dict(did=did, data=name, cls=cls, seed=seed, rules=out)


def neighbor_gain(S, s, X, y, share=0.05):
    """Mean gain of the boundaries that move at most `share` of the samples to the other side, divided by the best gain."""
    from redistricting_tree import membership
    L, R = membership(S, X, s + 1)
    w = (L[:, s] + R[:, s]) > 0.5
    # residual before the rule is added
    Dp = Design({k: (v[:s] if k != "vote" else v) for k, v in S.items()}, X) if s else None
    r = y - y.mean()
    if s:
        c, b = fit_effects(Dp.P, y, np.full(s, 1e-8), "identity")
        r = y - c - Dp.P @ b
    x, r = X[w, S["feat"][s]], r[w]
    o = np.argsort(x, kind="stable")
    x, r = x[o], r[o]
    n = len(x)
    c = np.cumsum(r)[:-1]
    k = np.arange(1, n)
    g = c ** 2 / k + (r.sum() - c) ** 2 / (n - k) - r.sum() ** 2 / n
    ok = (x[1:] > x[:-1]) & (k >= 5) & (n - k >= 5)
    if ok.sum() < 5:
        return None
    i = np.argmax(np.where(ok, g, -1))
    near = ok & (np.abs(k - k[i]) <= max(1, share * n)) & (k != k[i])
    return float(g[near].mean() / g[i]) if near.any() and g[i] > 0 else None


# Stability, training set size, noise
def stability_job(a):
    did, seed = a
    cls = did in ids("comparison")[0]
    X, y, _, name = datasets.table(did)
    p = np.random.default_rng(1000 * seed + OFFSET + 1).permutation(len(y))
    if len(y) < 1300:
        return None
    A, Bx, T = p[:500], p[500:1000], p[1000:3000]
    if cls and min(y[A].sum(), y[Bx].sum()) < 5:
        return None
    mu, sd = (0, 1) if cls else (y.mean(), y.std())
    y = (y - mu) / sd
    o = {}
    for k in FAST:
        q = [np.nan_to_num(fitted(k, X[i], y[i], X[T], cls, seed)) for i in (A, Bx)]
        o[k] = dict(gap=float(np.sqrt(((q[0] - q[1]) ** 2).mean()) / y[T].std()), corr=float(np.corrcoef(q[0], q[1])[0, 1]) if min(q[0].std(), q[1].std()) > 0 else 0.0)
    return dict(did=did, data=name, cls=cls, seed=seed, res=o)


SIZES = (125, 250, 500, 1000, 2000)


def size_job(a):
    did, seed = a
    cls = did in ids("comparison")[0]
    X, y, _, name = datasets.table(did)
    if len(y) < 4000:
        return None
    p = np.random.default_rng(1000 * seed + OFFSET + 2).permutation(len(y))
    T = p[2000:5000]
    o = {}
    for n in SIZES:
        i = p[:n]
        if cls and min(y[i].sum(), n - y[i].sum()) < 5:
            continue
        a_, b_ = standard(cls, y[i], y[T])
        for k in FAST:
            o[f"{k}|{n}"] = cm.auc(b_, fitted(k, X[i], a_, X[T], cls, seed)) if cls else cm.r2(b_, fitted(k, X[i], a_, X[T], cls, seed))
    return dict(did=did, data=name, cls=cls, seed=seed, res=o)


NOISE = (0.0, 0.1, 0.2, 0.3)


def noise_job(a):
    """Labels: a share q is reversed. Targets: added noise accounts for a share 2q of the variance."""
    did, seed = a
    cls = did in ids("comparison")[0]
    X, y, Z, yz, _, name = datasets.split(did, seed, 500, OFFSET + 3, max_features=10 ** 6)
    y, yz = standard(cls, y, yz)
    rng = np.random.default_rng(seed)
    u, g = rng.random(len(y)), rng.standard_normal(len(y))
    o = {}
    for q in NOISE:
        t = np.where(u < q, 1 - y, y) if cls else y + g * np.sqrt(2 * q / (1 - 2 * q)) if q else y
        for k in FAST:
            p = fitted(k, X, t, Z, cls, seed)
            o[f"{k}|{q}"] = cm.auc(yz, p) if cls else cm.r2(yz, p)
    return dict(did=did, data=name, cls=cls, seed=seed, res=o)


# Simulations
def curve(x, w):
    """True function: a straight rise from 0 to 1 over the width w around 0.5, or a jump for w = 0."""
    return (x > 0.5).astype(float) if w <= 0 else np.clip((x - 0.5) / w + 0.5, 0, 1)


def one_rule(x, y, grid, **kw):
    X = x[:, None]
    S = grow(X, y, 1, 1, **kw)
    if not len(S["feat"]):
        return np.full(len(grid), y.mean())
    D = Design(S, X)
    c, b = fit_effects(D.P, y, np.full(1, 1e-8), "identity")
    return c + D(grid[:, None]) @ b


def tuned_rule(x, y, grid, **kw):
    m = RedistrictingTree(rules=1, trees=(1,), lam=(0.0,), **kw).fit(x[:, None], y)
    S = m.models[1][0].S
    return m.predict(grid[:, None]), (S["hi"][0] - S["lo"][0]) if len(S["feat"]) else np.nan, m.choice[1][1]


def sim_cell(a):
    """Mean squared distance between the true function and one rule with a single boundary, the vote and a fixed width."""
    w, s, reps, n = a
    rng = np.random.default_rng(int(1e6 * w) + int(1e3 * s) + 7)
    grid = (np.arange(400) + 0.5) / 400
    f = curve(grid, w)
    E, W, H = np.zeros((reps, 3)), np.zeros(reps), np.zeros(reps)
    for r in range(reps):
        x = rng.random(n)
        y = curve(x, w) + s * rng.standard_normal(n)
        E[r, 0] = ((one_rule(x, y, grid, vote="single", score="gain", rho=0.0) - f) ** 2).mean()
        p, W[r], H[r] = tuned_rule(x, y, grid)
        E[r, 1] = ((p - f) ** 2).mean()
        E[r, 2] = ((tuned_rule(x, y, grid, vote="fixed", rho=(0.0, 0.04, 0.08, 0.16, 0.3))[0] - f) ** 2).mean()
    return w, s, E.mean(0).tolist(), float(np.nanmean(W)), float(H.mean())


def coverage(a):
    """Rank of the true position of a jump within the vote (noise term only) and within the bootstrap distribution."""
    n, snr, reps = a
    rng = np.random.default_rng(n * 100 + int(10 * snr))
    U = {"vote": [], "bootstrap": []}
    width = []
    for r in range(reps):
        x = np.sort(rng.random(n))
        c = rng.uniform(0.2, 0.8)
        y = snr * (x > c) + rng.standard_normal(n)
        S = grow(x[:, None], y, 1, 1, rho=0.0, tau=1.0)
        if not len(S["feat"]):
            continue
        kx, kc = S["knots"][0]
        p = np.diff(np.r_[0, kc])
        lo, hi = x[np.searchsorted(x, c) - 1], x[min(np.searchsorted(x, c), n - 1)]
        inside = (kx > lo) & (kx < hi)
        U["vote"].append(float(p[kx <= lo].sum() + rng.random() * p[inside].sum()))
        width.append(float(S["hi"][0] - S["lo"][0]))
        T = []
        for _ in range(100):
            i = np.sort(rng.integers(0, n, n))
            G = grow(x[i][:, None], y[i], 1, 1, vote="single", score="gain", rho=0.0)
            if len(G["feat"]):
                T.append(G["thr"][0])
        T = np.array(T)
        U["bootstrap"].append(float((T < lo).mean() + rng.random() * ((T >= lo) & (T <= hi)).mean()))
    return dict(n=n, snr=snr, width=float(np.mean(width)), **U)


# Voter turnout
def turnout_maps():
    import pandas as pd
    f, m = datasets.fetch(45402)
    D = pd.read_parquet(f)
    y = D[m["target"]].to_numpy(float)
    turnout = np.exp(y)
    X = D[["xcoord", "ycoord"]].to_numpy(float)
    X = X / (1e6 if np.abs(X).max() > 1e4 else 1)
    rng = np.random.default_rng(0)
    p = rng.permutation(len(y))
    tr, te = p[:1000], p[1000:]
    v = 100 * turnout
    gx, gy = np.meshgrid(np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 700), np.linspace(X[:, 1].min() - 1, X[:, 1].max() + 1, 420))
    G = np.c_[gx.ravel(), gy.ravel()]
    out = dict(X=X, turnout=v, train=tr, gx=gx[0], gy=gy[:, 0])
    R = {}
    for k, kw in (("single", dict(vote="single", score="gain", rho=(0.0,))), ("vote", {})):
        M = RedistrictingTree(rules=12, trees=(1,), **kw).fit(X[tr], v[tr])
        Dm = M.models[12][0]
        out[f"{k}_grid"] = M.predict(G).reshape(gx.shape)
        R[k] = dict(r2=float(cm.r2(v[te], M.predict(X[te]))), choice=[float(c) for c in M.choice[12]], rules_in_words=M.describe(["longitude", "latitude"]))
        S = Dm.S
        # largest value of w (1 - |2 v - 1|) over the rules
        con = np.zeros(len(G))
        from redistricting_tree import membership
        Lm, Rm = membership(S, G)
        for s in range(len(S["feat"])):
            r = Lm[:, s] + Rm[:, s]
            q = side_vote(S, s, G[:, S["feat"][s]])
            con = np.maximum(con, r * (1 - np.abs(2 * q - 1)))
        out[f"{k}_contested"] = con.reshape(gx.shape)
        out[f"{k}_rules"] = np.c_[S["par"], S["side"], S["feat"], S["thr"], S["lo"], S["hi"]]
        if k == "vote":
            for s in range(len(S["feat"])):
                out[f"knot{s}"] = np.stack(S["knots"][s])
    # 40 random training sets of 1,000 counties
    P = {k: np.zeros((40, len(v))) for k in ("single", "vote", "fixed")}
    Q = {k: np.zeros(40) for k in P}
    for i in range(40):
        q = np.random.default_rng(100 + i).permutation(len(v))
        a_, b_ = q[:1000], q[1000:]
        for k, kw in (("single", dict(vote="single", score="gain", rho=(0.0,))), ("vote", {}), ("fixed", dict(vote="fixed", rho=(0.0, 0.04, 0.08, 0.16, 0.3)))):
            P[k][i] = RedistrictingTree(rules=12, trees=(1,), seed=i, **kw).fit(X[a_], v[a_]).predict(X)
            Q[k][i] = cm.r2(v[b_], P[k][i][b_])
    for k in P:
        out[f"{k}_r2"], out[f"{k}_sd"] = Q[k], P[k].std(0)
        print(k, "mean test R2 %.4f" % Q[k].mean(), "mean s.d. of the prediction %.3f" % P[k].std(0).mean())
    # gain of every boundary of the first rule
    r = v[tr] - v[tr].mean()
    for j, nm in enumerate(("lon", "lat")):
        x = X[tr, j]; o = np.argsort(x, kind="stable"); xs, rs = x[o], r[o]
        n = len(xs); c = np.cumsum(rs)[:-1]; k = np.arange(1, n)
        g = (c ** 2 / k + (rs.sum() - c) ** 2 / (n - k) - rs.sum() ** 2 / n) / (rs ** 2).sum()
        ok = (xs[1:] > xs[:-1]) & (k >= 5) & (n - k >= 5)
        out[f"gain_{nm}"] = np.stack([(xs[1:] + xs[:-1])[ok] / 2, g[ok]])
    np.savez_compressed(f"{RES}/turnout.npz", **out)
    json.dump(R, open(f"{RES}/turnout.json", "w"))
    for k in R:
        print(k, R[k]["r2"], R[k]["choice"]); print(R[k]["rules_in_words"])


# Bicycle rentals
def bicycle(did=44063, seed=0, rules=8):
    """Eight rules for hourly bicycle rentals."""
    X, y, Z, yz, names, name = datasets.split(did, seed, 500, OFFSET, max_features=10 ** 6)
    m = RedistrictingTree(rules=rules).fit(X, y)
    D, c, b = m.models[rules]
    S = D.S
    z = np.sqrt(D.nl * D.nr * (D.nl + D.nr))
    R = []
    for s in range(len(b)):
        x = X[:, S["feat"][s]]
        g = np.linspace(np.quantile(x, .01), np.quantile(x, .99), 400)
        path, k = [], s
        while S["par"][k] >= 0:
            path.append([int(S["par"][k]) + 1, "right" if S["side"][k] else "left"]); k = S["par"][k]
        R.append(dict(rule=s + 1, name=names[S["feat"][s]], grid=g.tolist(), vote=side_vote(S, s, g).tolist(), lo=float(S["lo"][s]), hi=float(S["hi"][s]), tree=int(S["tree"][s]),
                      effect=float(-b[s] * (D.nl[s] + D.nr[s]) / z[s] * m.sd), path=path[::-1], share=float((D.nl[s] + D.nr[s]) / len(y)), levels=int(len(np.unique(x)))))
    single = RedistrictingTree(rules=rules, vote="single", score="gain", rho=(0.0,)).fit(X, y)
    out = dict(data=name, rules=R, r2=float(cm.r2(yz, m.predict(Z))), r2_single=float(cm.r2(yz, single.predict(Z))), choice=[float(v) for v in m.choice[rules]], mean=float(y.mean()))
    json.dump(out, open(f"{RES}/bicycle.json", "w"))
    print(name, "R2", out["r2"], "single boundaries", out["r2_single"], m.choice); print(m.describe(names))


def pooled(job, jobs, name, extra=None):
    t0 = time.time()
    with get_context("spawn").Pool(WORKERS) as p:
        rows = [r for r in p.imap_unordered(job, jobs) if r is not None]
    json.dump(rows if extra is None else dict(rows=rows, **extra), open(f"{RES}/{name}.json", "w"))
    print(name, len(rows), "records", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    c, r = ids("comparison")
    parts = sys.argv[1].split(",")
    J = lambda n: [(d, s) for s in range(n) for d in c + r]
    if "growth" in parts:
        pooled(growth_job, J(5), "growth")
    if "stability" in parts:
        pooled(stability_job, J(3), "stability")
    if "size" in parts:
        pooled(size_job, J(3), "size")
    if "noise" in parts:
        pooled(noise_job, J(3), "noise")
    if "simulation" in parts:
        W, S = np.linspace(0, 1, 16), np.round(np.linspace(0.1, 1.6, 16), 3)
        pooled(sim_cell, [(w, s, 120, 200) for w in W for s in S], "simulation", dict(w=W.tolist(), s=S.tolist()))
        pooled(coverage, [(n, d, 1000) for n in (100, 400) for d in (0.5, 1.0, 2.0)], "coverage")
    if "bicycle" in parts:
        bicycle()
    if "turnout" in parts:
        turnout_maps()
