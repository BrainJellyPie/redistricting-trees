"""Training and test samples as binary files, so that the methods in R and Python 3.12 use the same samples and the same cross-validation.

Layout: int32 [training samples, test samples, features, classification], training features (by column), training target,
test features (by column), int32 cross-validation part of each training sample.
"""
import os

import numpy as np

import datasets


def export(jobs, folder, cls_ids, n_train=500):
    """jobs: list of (dataset, seed, offset). Regression targets are standardized with the training mean and standard deviation."""
    os.makedirs(folder, exist_ok=True)
    for did, seed, off in jobs:
        f = f"{folder}/{did}_{seed}.bin"
        if os.path.exists(f):
            continue
        X, y, Z, _, _, _ = datasets.split(did, seed, n_train, off, max_features=10 ** 6)
        if did not in cls_ids:
            y = (y - y.mean()) / y.std()
        fo = np.random.default_rng(seed).permutation(len(y)) % 5
        with open(f + ".tmp", "wb") as z:
            np.array([len(y), len(Z), X.shape[1], did in cls_ids], np.int32).tofile(z)
            np.asfortranarray(X).ravel("F").astype(float).tofile(z)
            y.astype(float).tofile(z)
            np.asfortranarray(Z).ravel("F").astype(float).tofile(z)
            fo.astype(np.int32).tofile(z)
        os.replace(f + ".tmp", f)


def read_predictions(f, limits):
    """seconds, {limit on the number of rules: predictions for the test samples}"""
    a = np.fromfile(f, float)
    P = a[1:].reshape(len(limits), -1)
    return a[0], {B: P[i] for i, B in enumerate(limits)}
