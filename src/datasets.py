"""Public datasets from OpenML, stored on disk after the first download.

DEVELOPMENT_*   datasets used to develop the method
COMPARISON_*    datasets of the comparison
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.environ.get("DATA_DIR", os.path.join(HERE, "..", "data"))

DEVELOPMENT_CLS = [31, 37, 1464, 1480, 1494, 1510, 53, 15, 1489, 40701, 1120, 151]
DEVELOPMENT_REG = [44956, 44957, 44959, 44960, 44970, 44971, 44972, 44977, 44978, 44980, 44983, 44989]

# Binary datasets of OpenML-CC18, datasets of OpenML-CTR23 and of the benchmark by Grinsztajn et al. (2022) with at most 60 columns
# and files of up to 100 MB. Each dataset appears once and is not among the development datasets.
COMPARISON_CLS = [3, 29, 38, 44, 50, 1049, 1050, 1053, 1063, 1067, 1068, 1461, 1462, 1590, 4534, 6332, 23381, 23517, 40983, 40994,
            44089, 44122, 44123, 44128, 44129, 44130, 45020, 45021, 45022, 45026, 44121, 45035, 45038, 45039]
COMPARISON_REG = [41021, 44958, 44962, 44963, 44966, 44967, 44969, 44973, 44974, 44975, 44976, 44979, 44981, 44984, 44987, 44990, 44992,
            44993, 44994, 45012, 45402, 44134, 44137, 44063, 44143, 44145, 44146, 45032, 45034, 44055, 44056, 44068, 44069, 45043, 45047]

# sample identifiers and columns that follow from the target
DROP = {1120: ["ID"], 40701: ["phone_number"]}


def fetch(did):
    """Download one dataset with its name and target."""
    os.makedirs(CACHE, exist_ok=True)
    f, j = f"{CACHE}/{did}.parquet", f"{CACHE}/{did}.json"
    if not (os.path.exists(f) and os.path.exists(j)):
        with urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{did}", timeout=60) as r:
            d = json.load(r)["data_set_description"]
        url = d.get("parquet_url") or f"https://data.openml.org/datasets/{int(did) // 10000:04d}/{int(did):04d}/dataset_{did}.pq"
        with urllib.request.urlopen(url.replace("http://", "https://"), timeout=180) as r:
            blob = r.read()
        open(f, "wb").write(blob)
        json.dump({"name": d["name"], "target": d.get("default_target_attribute"), "version": d.get("version"),
                   "ignore": d.get("ignore_attribute"), "row_id": d.get("row_id_attribute"), "bytes": len(blob)}, open(j, "w"))
    return f, json.load(open(j))


def table(did, max_rows=6000, seed=0, onehot_max=12):
    """Features, target (0/1 for two classes), feature names, dataset name."""
    f, m = fetch(did)
    D = pd.read_parquet(f)
    drop = list(DROP.get(int(did), []))
    for k in ("ignore", "row_id"):
        v = m.get(k)
        drop += [v] if isinstance(v, str) else (v or [])
    t = m["target"]
    D = D.drop(columns=[c for c in drop if c in D.columns and c != t]).dropna(subset=[t])
    if max_rows and len(D) > max_rows:
        D = D.sample(max_rows, random_state=seed)
    y, X = D[t], D.drop(columns=[t])
    cols, names = [], []
    for c in X.columns:
        s = X[c]
        if s.dtype.name in ("category", "object", "string", "bool", "str") or not pd.api.types.is_numeric_dtype(s):
            k = s.astype(str)
            num = pd.to_numeric(k, errors="coerce")
            if num.notna().mean() > 0.95 and num.nunique() > 2:
                cols.append(num.fillna(num.median()).to_numpy(float)); names.append(c); continue
            v = k.value_counts()
            if len(v) == 2:
                cols.append((k == v.index[0]).to_numpy(float)); names.append(c)
            elif len(v) <= onehot_max:
                for u in v.index:
                    cols.append((k == u).to_numpy(float)); names.append(f"{c}={u}")
            else:
                cols.append(k.map(v).to_numpy(float)); names.append(f"{c}#freq")
        else:
            a = s.to_numpy(float)
            med = np.nanmedian(a) if np.isfinite(a).any() else 0.0
            cols.append(np.where(np.isfinite(a), a, med)); names.append(c)
    X = np.stack(cols, 1)
    keep = X.std(0) > 0
    X, names = X[:, keep], [a for a, b in zip(names, keep) if b]
    if y.nunique() == 2:
        lev = sorted(y.astype(str).unique())
        y = (y.astype(str) == lev[1]).to_numpy(float)
    else:
        y = pd.to_numeric(y.astype(str), errors="coerce").to_numpy(float)
    return X, y, names, m["name"]


def split(did, seed, n_train=500, offset=0, max_features=60, n_test=3000):
    """One random division into training and test samples."""
    X, y, names, name = table(did)
    X, names = X[:, :max_features], names[:max_features]
    p = np.random.default_rng(100 * seed + offset).permutation(len(y))
    n = min(n_train, int(0.67 * len(y)))
    tr, te = p[:n], p[n:n + n_test]
    return X[tr], y[tr], X[te], y[te], names, name
