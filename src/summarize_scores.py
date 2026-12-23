"""Mean scores, ranks, wins and two-sided Wilcoxon signed-rank tests with Holm correction.

usage: python summarize_scores.py [set]     reads results/<set>_scores.csv, writes results/<set>_summary.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FULL = "Redistricting tree"
VERSIONS = ["Compact form", "Single boundary", "Fixed width", "Ramp over the near-best boundaries", "Features scored by the best gain", "Undivided samples", "No noise term", "No shape term",
       "One tree only", "Sum of trees only", "No shrinkage"]
UNLIMITED = ["EBM (no limit)", "LightGBM (no limit)", "Random forest (no limit)"]
RULES = (4, 8, 16)


def cube(D, cls, methods, limits=RULES, floor=True):
    """datasets x methods x limits, averaged over the random divisions. A missing score becomes the score of a constant prediction."""
    d = D[(D.cls == cls) & D.rules.isin(limits) & D.method.isin(methods)].copy()
    base = 0.5 if cls else 0.0
    d["score"] = d.score.fillna(base)
    if floor and not cls:
        d["score"] = d.score.clip(lower=0)
    T = d.pivot_table(index="data", columns=["method", "rules"], values="score", aggfunc="mean")
    full = pd.MultiIndex.from_product([methods, limits], names=["method", "rules"])
    T = T.reindex(columns=full).fillna(base)
    return T.index.tolist(), T.to_numpy().reshape(len(T), len(methods), len(limits))


def holm(p):
    o = np.argsort(p)
    q, run = np.zeros(len(p)), 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, p[k] * (len(p) - i)))
        q[k] = run
    return q


def compare(D, cls):
    M = [m for m in D[D.cls == cls].method.unique() if m not in VERSIONS + UNLIMITED]
    M = [FULL] + sorted(m for m in M if m != FULL)
    U, T = cube(D, cls, M)
    _, R = cube(D, cls, M, floor=False)
    A, raw = T.mean(2), R.mean(2)
    rk = pd.DataFrame(-raw).rank(axis=1).to_numpy()
    p = [wilcoxon(A[:, 0] - A[:, j]).pvalue if np.any(A[:, 0] != A[:, j]) else 1.0 for j in range(1, len(M))]
    q = holm(np.array(p))
    rows = []
    for j, m in enumerate(M):
        s = D[(D.cls == cls) & (D.method == m)]
        r = dict(method=m, mean=A[:, j].mean(), **{f"B{b}": T[:, j, i].mean() for i, b in enumerate(RULES)}, rank=rk[:, j].mean(), seconds=s.groupby(["data", "seed"]).seconds.first().mean())
        if j:
            r.update(wins=int((A[:, 0] > A[:, j]).sum()), losses=int((A[:, 0] < A[:, j]).sum()), p=p[j - 1], holm=q[j - 1])
        rows.append(r)
    return U, M, A, rk, sorted(rows, key=lambda r: -r["mean"])


def text(rows, title):
    o = [title, f"{'method':28s}{'mean':>8s}{'4':>8s}{'8':>8s}{'16':>8s}{'rank':>7s}{'W/L':>8s}{'p':>10s}{'Holm p':>10s}{'sec':>7s}"]
    for r in rows:
        o.append(f"{r['method']:28s}{r['mean']:8.4f}{r['B4']:8.4f}{r['B8']:8.4f}{r['B16']:8.4f}{r['rank']:7.2f}" +
                 (f"{str(r['wins']) + '/' + str(r['losses']):>8s}{r['p']:10.2g}{r['holm']:10.2g}" if "wins" in r else " " * 28) + f"{r['seconds']:7.1f}")
    return "\n".join(o)


def versions(D, cls):
    M = [FULL] + VERSIONS
    _, T = cube(D, cls, M)
    A = T.mean(2)
    R = [dict(method=m, mean=A[:, j].mean(), wins=int((A[:, 0] > A[:, j]).sum()), losses=int((A[:, 0] < A[:, j]).sum()),
                 p=float(wilcoxon(A[:, 0] - A[:, j]).pvalue) if j else None, per_dataset=(A[:, j] - A[:, 0]).tolist(), **{f"B{b}": T[:, j, i].mean() for i, b in enumerate(RULES)}) for j, m in enumerate(M)]
    for r, q in zip(R[1:], holm(np.array([r["p"] for r in R[1:]]))): r["holm"] = float(q)
    return R


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "comparison"
    D = pd.read_csv(f"{RES}/{which}_scores.csv")
    out = []
    for cls, nm in ((True, "Classification, mean AUC"), (False, "Regression, mean R2 (negative values count as 0)")):
        U, M, A, rk, rows = compare(D, cls)
        out.append(text(rows, f"{nm}, {len(U)} datasets, mean over 4, 8 and 16 rules and {D[D.cls == cls].seed.nunique()} random divisions"))
        _, F = cube(D, cls, UNLIMITED)
        out.append("Without a limit on the number of rules: " + ", ".join(f"{m} {F[:, i].mean():.4f}" for i, m in enumerate(UNLIMITED)))
        out.append("Versions with one changed part:\n" + "\n".join(f"{r['method']:36s}{r['mean']:8.4f}" + (f"   full method better/worse on {r['wins']}/{r['losses']}, P = {r['p']:.2g}, corrected P = {r['holm']:.2g}" if r["p"] is not None else "") for r in versions(D, cls)))
    t = "\n\n".join(out)
    print(t)
    open(f"{RES}/{which}_summary.txt", "w").write(t + "\n")
