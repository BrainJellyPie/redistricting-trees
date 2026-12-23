"""Rule-based comparison methods with an upper limit on the number of rules, tuned by cross-validation on the training set.

Every function returns predictions for the test samples. Each division of a tree and each term of a sum of rules counts as one rule.
STreeD is in optimal_trees.py; C5.0, conditional inference trees and MARS are in comparison_methods.R.
"""
import os
import time
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from scipy.stats import rankdata

warnings.filterwarnings("ignore")


def auc(y, p):
    p = np.nan_to_num(np.asarray(p, float))
    r = rankdata(p)
    a = y == 1
    return (r[a].sum() - a.sum() * (a.sum() + 1) / 2) / (a.sum() * (~a).sum())


def r2(y, p):
    p = np.nan_to_num(np.asarray(p, float))
    return 1 - ((y - p) ** 2).mean() / y.var()


def folds(n, seed, k=5):
    return np.random.default_rng(seed).permutation(n) % k


def out(m, X, cls):
    return np.asarray(m.predict_proba(X)[:, 1] if cls else m.predict(X), float).ravel()


def tune(fits, X, y, Xe, cls, seed, nf=5, use=None):
    """fits: list of functions (X, y) -> function of new features -> predictions. The best one in cross-validation is fitted to all training samples."""
    f = folds(len(y), seed, nf)
    sc = auc if cls else r2
    best, bi = -np.inf, None
    if len(fits) == 1:
        return fits[0](X, y)(Xe)
    for i, g in enumerate(fits):
        s = []
        for k in range(use or nf):
            a = f != k
            if cls and (len(np.unique(y[a])) < 2 or len(np.unique(y[~a])) < 2):
                continue
            try:
                s.append(sc(y[~a], g(X[a], y[a])(X[~a])))
            except Exception:
                s.append(-np.inf)
        s = np.mean(s) if s else -np.inf
        if s > best:
            best, bi = s, i
    return fits[bi if bi is not None else 0](X, y)(Xe)


# Single trees
def _tree(cls, B, **kw):
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    return (DecisionTreeClassifier if cls else DecisionTreeRegressor)(max_leaf_nodes=B + 1, random_state=0, **kw)


def _wrap(make, cls):
    def g(X, y):
        m = make()
        m.fit(X, y.astype(int) if cls else y)
        return lambda Z: out(m, Z, cls)
    return g


MSL = (1, 5, 10, 20, 40)


def cart(X, y, Xe, B, cls, seed):
    return tune([_wrap(lambda s=s: _tree(cls, B, min_samples_leaf=s), cls) for s in MSL], X, y, Xe, cls, seed)


def cart_ccp(X, y, Xe, B, cls, seed):
    v = 1.0 if cls else y.var()
    return tune([_wrap(lambda s=s, c=c: _tree(cls, B, min_samples_leaf=s, ccp_alpha=c * v), cls) for s in (1, 5, 20) for c in (0, 1e-3, 3e-3, 1e-2, 3e-2)], X, y, Xe, cls, seed)


def _shrunk(make, lam, cls):
    """Hierarchical shrinkage of a fitted tree or sum of trees."""
    def g(X, y):
        import imodels as im
        m = make()
        H = im.HSTreeClassifier if cls else im.HSTreeRegressor
        h = H(estimator_=m, reg_param=lam)
        h.fit(X, y.astype(int) if cls else y)
        return lambda Z: out(h, Z, cls)
    return g


def hs(X, y, Xe, B, cls, seed):
    return tune([_shrunk(lambda s=s: _tree(cls, B, min_samples_leaf=s), l, cls) for s in (1, 5) for l in (0, 1, 10, 50, 100, 500)], X, y, Xe, cls, seed)


def tao(X, y, Xe, B, cls, seed):
    import imodels as im
    M = im.TaoTreeClassifier if cls else im.TaoTreeRegressor
    return tune([_wrap(lambda s=s: M(model_type="CART", n_iters=10, model_args={"max_leaf_nodes": B + 1, "min_samples_leaf": s, "random_state": 0}), cls) for s in (5, 20)], X, y, Xe, cls, seed, nf=3)


# Sums of trees and rules
def figs(X, y, Xe, B, cls, seed):
    """FIGS with any number of trees or one tree, with and without hierarchical shrinkage."""
    import imodels as im
    M = im.FIGSClassifier if cls else im.FIGSRegressor
    fits = [_wrap(lambda t=t: M(max_rules=B, max_trees=t), cls) for t in (None, 1)]
    fits += [_shrunk(lambda t=t: M(max_rules=B, max_trees=t), l, cls) for t in (None,) for l in (10, 50, 200)]
    return tune(fits, X, y, Xe, cls, seed)


def boosted_rules(X, y, Xe, B, cls, seed):
    import imodels as im
    M = im.BoostedRulesClassifier if cls else im.BoostedRulesRegressor
    return tune([_wrap(lambda l=l: M(n_estimators=B, learning_rate=l, random_state=0), cls) for l in (0.1, 0.3, 0.5, 1.0)], X, y, Xe, cls, seed)


def xgb(X, y, Xe, B, cls, seed):
    import xgboost as xg
    M = xg.XGBClassifier if cls else xg.XGBRegressor
    fits = []
    for dep in (1, 2, 3):
        T = B // (2 ** dep - 1)
        if T < 1:  # a tree with this number of levels could exceed the limit
            continue
        for lr in (0.1, 0.3, 0.6, 1.0):
            for lam in (1.0, 10.0):
                fits.append(_wrap(lambda T=T, dep=dep, lr=lr, lam=lam: M(n_estimators=T, max_depth=dep, learning_rate=lr, reg_lambda=lam, n_jobs=1, verbosity=0, tree_method="exact"), cls))
    return tune(fits, X, y, Xe, cls, seed)


def rulefit(X, y, Xe, B, cls, seed):
    import imodels as im
    M = im.RuleFitClassifier if cls else im.RuleFitRegressor
    return tune([_wrap(lambda l=l, t=t: M(max_rules=B, include_linear=l, tree_size=t, random_state=0), cls) for l in (True, False) for t in (4,)], X, y, Xe, cls, seed, nf=4, use=1)


def skope(X, y, Xe, limits, seed):
    """SkopeRules keeps its best B rules, and one fit therefore serves every limit."""
    import imodels as im

    def fit(X, y, pm):
        m = im.SkopeRulesClassifier(n_estimators=20, max_depth=3, precision_min=pm, recall_min=0.02, random_state=0)
        m.fit(X, y.astype(int))
        rules = list(m.rules_without_feature_names_)

        def g(Z, B):
            m.rules_without_feature_names_ = rules[:B]
            return np.nan_to_num(m.predict_proba(Z)[:, 1])
        return g
    f, V, P, full = folds(len(y), seed), {}, {}, {}
    for pm in (0.3, 0.5, 0.7):
        for k in range(5):
            a = f != k
            if len(np.unique(y[~a])) < 2 or len(np.unique(y[a])) < 2:
                continue
            try:
                g = fit(X[a], y[a], pm)
                for B in limits:
                    V.setdefault((B, pm), []).append(auc(y[~a], g(X[~a], B)))
            except Exception:
                for B in limits:
                    V.setdefault((B, pm), []).append(-np.inf)
    for B in limits:
        pm = max((0.3, 0.5, 0.7), key=lambda q: np.mean(V[B, q]))
        if pm not in full:
            full[pm] = fit(X, y, pm)
        P[B] = full[pm](Xe, B)
    return P


def rule_list(X, y, Xe, B, cls, seed):
    import imodels as im
    return _wrap(lambda: im.GreedyRuleListClassifier(max_depth=B), True)(X, y)(Xe)


# Ternary trees
class Ternary:
    """Ternary decision trees (Smits 2026, arXiv 2605.22740), programmed from the published description.

    The tree comes from CART. Each rule receives a zone of half-width delta around its boundary, in which a sample is shared between
    both sides in proportion to its distance. The width follows from one of five criteria and is at most 25 % of the feature range.
    """

    def __init__(self, B, cls, kind, msl):
        self.B, self.cls, self.kind, self.msl = B, cls, kind, msl

    def fit(self, X, y):
        self.m = _tree(self.cls, self.B, min_samples_leaf=self.msl).fit(X, y.astype(int) if self.cls else y)
        t = self.t = self.m.tree_
        path = self.m.decision_path(X).toarray().astype(bool)
        self.v = (t.value[:, 0, -1] / t.value[:, 0].sum(1)) if self.cls else t.value[:, 0, 0]
        self.d = np.zeros(t.node_count)
        rng = np.random.default_rng(0)
        for k in range(t.node_count):
            if t.children_left[k] < 0:
                continue
            x, r, th = X[path[:, k], t.feature[k]].astype(float), y[path[:, k]], t.threshold[k]
            self.d[k] = min(self._delta(x, r, th, rng), 0.25 * np.ptp(x))
        return self

    @staticmethod
    def _curve(x, r):
        o = np.argsort(x, kind="stable")
        x, r = x[o], r[o]
        n = len(x)
        c = np.cumsum(r)[:-1]
        k = np.arange(1, n)
        g = c ** 2 / k + (r.sum() - c) ** 2 / (n - k) - r.sum() ** 2 / n
        ok = x[1:] > x[:-1]
        return (x[1:] + x[:-1])[ok] / 2, g[ok]

    def _delta(self, x, r, th, rng):
        kd = self.kind
        if kd == "plateau":
            c, g = self._curve(x, r)
            if not len(c):
                return 0.0
            i = int(np.argmin(np.abs(c - th)))
            a = b = i
            while a > 0 and g[a - 1] >= 0.95 * g[i]:
                a -= 1
            while b < len(c) - 1 and g[b + 1] >= 0.95 * g[i]:
                b += 1
            return (c[b] - c[a]) / 2
        if kd == "bootstrap":
            T = []
            for _ in range(20):
                i = rng.integers(0, len(x), len(x))
                c, g = self._curve(x[i], r[i])
                if len(c):
                    T.append(c[np.argmax(g)])
            return float(np.std(T)) if T else 0.0
        if kd == "overlap":
            a, b = x[r > 0.5], x[r <= 0.5]
            if not len(a) or not len(b):
                return 0.0
            return max(0.0, min(np.quantile(a, .9), np.quantile(b, .9)) - max(np.quantile(a, .1), np.quantile(b, .1))) / 2
        if kd == "gain ratio":
            p = np.mean(x <= th)
            h = lambda q: -sum(v * np.log2(v) for v in (q, 1 - q) if v > 0)
            ig = h(r.mean()) - p * h(r[x <= th].mean()) - (1 - p) * h(r[x > th].mean()) if 0 < p < 1 else 0
            return 0.10 * np.ptp(x) / (1 + ig / max(h(p), 1e-9))
        # margin: distance from the boundary to the nearest sample of the other class on either side
        L, R = x <= th, x > th
        ml, mr = r[L].mean() > 0.5, r[R].mean() > 0.5
        a = th - x[L & ((r > 0.5) != ml)] if (L & ((r > 0.5) != ml)).any() else np.array([np.inf])
        b = x[R & ((r > 0.5) != mr)] - th if (R & ((r > 0.5) != mr)).any() else np.array([np.inf])
        d = min(a.min(), b.min())
        return float(d) if np.isfinite(d) else 0.0

    def score(self, X):
        t = self.t
        w = np.zeros((len(X), t.node_count)); w[:, 0] = 1
        o = np.zeros(len(X))
        for k in range(t.node_count):
            l, r = t.children_left[k], t.children_right[k]
            if l < 0:
                o += w[:, k] * self.v[k]; continue
            x = X[:, t.feature[k]]
            q = np.clip((x - t.threshold[k] + self.d[k]) / (2 * self.d[k]), 0, 1) if self.d[k] > 0 else (x > t.threshold[k]).astype(float)
            w[:, l], w[:, r] = w[:, k] * (1 - q), w[:, k] * q
        return o


def ternary(X, y, Xe, B, cls, seed):
    kinds = ("plateau", "overlap", "gain ratio", "bootstrap", "margin") if cls else ("plateau", "bootstrap")
    return tune([lambda X, y, k=k, s=s: Ternary(B, cls, k, s).fit(X, y).score for k in kinds for s in (1, 5, 20)], X, y, Xe, cls, seed)


# Methods without a limit on the number of rules
def ebm(X, y, Xe, B, cls, seed):
    from interpret.glassbox import ExplainableBoostingClassifier as C, ExplainableBoostingRegressor as R
    m = (C if cls else R)(n_jobs=1, random_state=seed, outer_bags=4)
    m.fit(X, y.astype(int) if cls else y)
    return out(m, Xe, cls)


def lgbm(X, y, Xe, B, cls, seed):
    import lightgbm as lg
    M = lg.LGBMClassifier if cls else lg.LGBMRegressor
    return tune([_wrap(lambda n=n, l=l: M(n_estimators=n, learning_rate=0.05, num_leaves=l, min_child_samples=10, n_jobs=1, verbose=-1, random_state=0), cls) for n in (50, 150, 400) for l in (4, 15)], X, y, Xe, cls, seed)


def forest(X, y, Xe, B, cls, seed):
    from sklearn.ensemble import RandomForestClassifier as C, RandomForestRegressor as R
    return _wrap(lambda: (C if cls else R)(300, min_samples_leaf=2, max_features="sqrt" if cls else 0.5, random_state=0, n_jobs=1), cls)(X, y)(Xe)


LIMITED = {"CART": cart, "CART, pruned": cart_ccp, "Hierarchical shrinkage": hs, "TAO": tao, "FIGS": figs, "BoostedRules": boosted_rules, "XGBoost": xgb,
            "RuleFit": rulefit, "Ternary tree": ternary}
CLS_ONLY = {"Greedy rule list": rule_list}
UNLIMITED = {"EBM (no limit)": ebm, "LightGBM (no limit)": lgbm, "Random forest (no limit)": forest}


def run_all(X, y, Xe, cls, seed, limits, free=True, only=None):
    """Returns predictions {(method, limit): values}, seconds {method: s} and errors {method: type}."""
    P, T, E = {}, {}, {}
    M = dict(LIMITED)
    if cls:
        M.update(CLS_ONLY)
    for k, f in M.items():
        if only and k not in only:
            continue
        t0 = time.time()
        for B in limits:
            try:
                P[k, B] = f(X, y, Xe, B, cls, seed)
            except Exception as e:
                E[k] = type(e).__name__
        T[k] = time.time() - t0
    if cls and (not only or "SkopeRules" in only):
        t0 = time.time()
        try:
            P.update({("SkopeRules", B): p for B, p in skope(X, y, Xe, limits, seed).items()})
        except Exception as e:
            E["SkopeRules"] = type(e).__name__
        T["SkopeRules"] = time.time() - t0
    if free:
        for k, f in UNLIMITED.items():
            if only and k not in only:
                continue
            t0 = time.time()
            try:
                p = f(X, y, Xe, None, cls, seed)
                for B in limits:
                    P[k, B] = p
            except Exception as e:
                E[k] = type(e).__name__
            T[k] = time.time() - t0
    return P, T, E
