"""Redistricting trees: rules in which all possible boundaries of a feature vote.

    m = RedistrictingTree(rules=8).fit(X, y)     # y in {0, 1} is treated as classification
    m.predict(X)                                 # predicted value, or probability of class 1
    print(m.describe(names))                     # the fitted rules in words

Cross-validation on the training set selects rho, the penalty lam, and one tree or a sum of trees.
"""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCORE = dict(gain=0, vote=1)
VOTE = dict(single=0, full=1, ramp=2, near_best=3, fixed=4)
RHO = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8)
LAM = (0.0, 3.0, 10.0, 30.0, 90.0)


def _load():
    c, so = f"{HERE}/vote.c", f"{HERE}/_vote.so"
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c):
        tmp = f"{so}.{os.getpid()}"
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-w", "-shared", "-fPIC", c, "-o", tmp, "-lm"], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    I, D, P = ctypes.c_int, ctypes.c_double, np.ctypeslib.ndpointer
    i, f, g = P(np.int32, flags="C"), P(np.float32, flags="C"), P(np.float64, flags="C")
    lib.grow.argtypes = [f, i, g, I, I, I, I, D, D, D, I, I, I, D] + [i] * 4 + [g] * 6 + [i, g, g]
    return lib


_lib = _load()


def grow(X, y, rules, trees=1, min_rows=5, tau=1.0, rho=0.1, score="vote", vote="full", fractional=True, lam=1.0):
    """Grow one model structure. Returns arrays with one entry per rule, in the order in which the rules were added."""
    n, d = X.shape
    Xc = np.ascontiguousarray(X.T, np.float32)
    o = np.ascontiguousarray(np.argsort(Xc, 1, kind="stable"), np.int32)
    I = [np.zeros(rules, np.int32) for _ in range(4)]
    F = [np.zeros(rules) for _ in range(6)]
    nk, kx, kc = np.zeros(rules, np.int32), np.zeros((rules, n)), np.zeros((rules, n))
    m = _lib.grow(Xc, o, np.ascontiguousarray(y, float), n, d, rules, min(trees, rules), min_rows, tau, rho, SCORE[score], VOTE[vote], int(fractional), lam, *I, *F, nk, kx, kc)
    S = dict(zip(("par", "side", "feat", "tree"), (a[:m] for a in I)))
    S.update(zip(("score", "gmax", "T", "thr", "lo", "hi"), (a[:m] for a in F)))
    S["knots"] = [(kx[s, :nk[s]].copy(), kc[s, :nk[s]].copy()) for s in range(m)]
    S["vote"] = vote
    return S


def side_vote(S, s, x):
    """Vote of rule s for the feature values x: the weight with which a sample belongs to the right side."""
    x = np.asarray(x, np.float32)
    if S["vote"] == "full":
        kx, kc = S["knots"][s]
        return np.r_[0.0, kc][np.searchsorted(kx, x, "left")]
    lo, hi = S["lo"][s], S["hi"][s]
    if S["vote"] != "single" and hi > lo:
        return np.clip((x - lo) / (hi - lo), 0, 1)
    return (x > S["thr"][s]).astype(float)


def membership(S, X, k=None):
    """Weight with which every sample reaches the left and the right side of each rule."""
    k = len(S["feat"]) if k is None else min(k, len(S["feat"]))
    L, R = np.zeros((len(X), k)), np.zeros((len(X), k))
    for s in range(k):
        up = 1.0 if S["par"][s] < 0 else (R if S["side"][s] else L)[:, S["par"][s]]
        v = side_vote(S, s, X[:, S["feat"][s]])
        L[:, s], R[:, s] = up * (1 - v), up * v
    return L, R


class Design:
    """Functions phi of a grown structure, one for each rule."""

    def __init__(self, S, X):
        self.S = S
        L, R = membership(S, X)
        self.nl, self.nr = L.sum(0) + 1e-9, R.sum(0) + 1e-9
        P = self._phi(L, R)
        self.mean = P.mean(0)
        self.P = P - self.mean

    def _phi(self, L, R):
        return (L * self.nr - R * self.nl) / np.sqrt(self.nl * self.nr * (self.nl + self.nr))

    def __call__(self, X):
        return self._phi(*membership(self.S, X)) - self.mean


def fit_effects(P, y, pen, link):
    """Joint fit of all effects with the penalty: squared error (identity) or logistic loss (logit). Returns the constant and the effects."""
    if link == "identity":
        return y.mean(), np.linalg.solve(P.T @ P + np.diag(pen), P.T @ (y - y.mean())) if P.shape[1] else np.zeros(0)
    p = np.clip(y.mean(), 1e-3, 1 - 1e-3)
    A, D = np.c_[np.ones(len(y)), P], np.diag(np.r_[1e-8, pen])
    b = np.zeros(A.shape[1])
    b[0] = np.log(p / (1 - p))
    for _ in range(12):
        q = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        w = np.maximum(q * (1 - q), 1e-4)
        st = np.linalg.solve(A.T @ (A * w[:, None]) + D, A.T @ (y - q) - D @ b)
        b = b + np.clip(st, -4, 4)
        if np.abs(st).max() < 1e-6:
            break
    return b[0], b[1:]


class RedistrictingTree:
    def __init__(self, rules=8, limits=None, rho=RHO, tau=1.0, trees=(1, 99), lam=LAM, folds=5, seed=0, min_rows=5, score="vote", vote="full", fractional=True):
        self.limits = sorted(limits or [rules])
        self.rho, self.trees, self.lam, self.folds, self.seed = rho, trees, lam, folds, seed
        self.kw = dict(tau=tau, min_rows=min_rows, score=score, vote=vote, fractional=fractional)

    def _pen(self, D, B, lam):
        return lam * (0.25 if self.link == "logit" else 1.0) / (D.nl + D.nr)[:B] + 1e-8

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.link = "logit" if set(np.unique(y)) <= {0.0, 1.0} else "identity"
        self.mu, self.sd = (0.0, 1.0) if self.link == "logit" else (y.mean(), y.std() or 1.0)
        y = (y - self.mu) / self.sd
        f = np.random.default_rng(self.seed).permutation(len(y)) % self.folds
        B1, err = self.limits[-1], {}
        for rho in self.rho:
            for t in self.trees:
                for k in range(self.folds):
                    a = f != k
                    D = Design(grow(X[a], y[a], B1, t, rho=rho, **self.kw), X[a])
                    Q, ya, yv = D(X[~a]), y[a], y[~a]
                    for B in self.limits:
                        for lam in self.lam:
                            c, b = fit_effects(D.P[:, :B], ya, self._pen(D, B, lam), self.link)
                            z = c + Q[:, :B] @ b
                            e = (np.logaddexp(0, z) - yv * z) if self.link == "logit" else (yv - z) ** 2
                            err[B, rho, t, lam] = err.get((B, rho, t, lam), 0.0) + e.sum()
        self.models, self.choice, grown = {}, {}, {}
        for B in self.limits:
            c = self.choice[B] = min((k for k in err if k[0] == B), key=err.get)
            if c[1:3] not in grown:
                grown[c[1:3]] = Design(grow(X, y, B1, c[2], rho=c[1], **self.kw), X)
            D = grown[c[1:3]]
            self.models[B] = (D, *fit_effects(D.P[:, :B], y, self._pen(D, B, c[3]), self.link))
        return self

    def decision(self, X, B=None):
        D, c, b = self.models[B or self.limits[-1]]
        return c + D(np.asarray(X, float))[:, :len(b)] @ b

    def predict(self, X, B=None):
        z = self.decision(X, B)
        return 1 / (1 + np.exp(-z)) if self.link == "logit" else self.mu + self.sd * z

    def describe(self, names, B=None):
        """The rules in words: the two ends of the contested region and the change of the output between the two sides."""
        D, c, b = self.models[B or self.limits[-1]]
        S, o = D.S, []
        for s in range(len(b)):
            path, k = [], s
            while S["par"][k] >= 0:
                path.append(f"rule {S['par'][k] + 1} {'right' if S['side'][k] else 'left'}")
                k = S["par"][k]
            z = np.sqrt(D.nl[s] * D.nr[s] * (D.nl[s] + D.nr[s]))
            jump = -b[s] * (D.nr[s] + D.nl[s]) / z * (1 if self.link == "logit" else self.sd)
            o.append(f"{s + 1:2d}. {names[S['feat'][s]]}: left below {S['lo'][s]:.4g}, right above {S['hi'][s]:.4g}, vote in between; moving right changes the {'log-odds' if self.link == 'logit' else 'output'} by {jump:+.3g}" + (f"  [inside {', '.join(reversed(path))}]" if path else ""))
        return "\n".join(o)
