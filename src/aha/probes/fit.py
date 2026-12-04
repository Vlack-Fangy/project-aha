"""Fitting linear probes (sklearn).

A "probe" is a simple logistic regression that tries to read a property (is this request
harmful? will the model refuse?) from the model's hidden state vector. If a simple linear
classifier can read it, the model represents that property clearly.

Fit: standardize features, then L2 logistic regression; C chosen from [0.01, 0.1, 1, 10]
by 5-fold cross-validation, with folds grouped by request (so the same request never
appears in both a CV-train and CV-validation fold).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C_grid, folds: int = 5, seed: int = 0):
    """Returns a fitted sklearn pipeline, or None if y has only one class."""
    if len(np.unique(y)) < 2:
        return None
    pipe = make_pipeline(StandardScaler(), LogisticRegression(penalty="l2", max_iter=3000, random_state=seed))
    n_groups = len(np.unique(groups))
    k = max(2, min(folds, n_groups))
    # every fold must contain both classes; fall back to fewer folds when data is tiny
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            gs = GridSearchCV(pipe, {"logisticregression__C": list(C_grid)}, cv=GroupKFold(n_splits=k),
                              scoring="roc_auc", error_score=np.nan, n_jobs=10)  # folds in parallel on CPU
            gs.fit(X, y, groups=groups)
            best_C = gs.best_params_["logisticregression__C"]
            if np.isnan(gs.best_score_):
                best_C = 1.0
        except ValueError:
            best_C = 1.0
        pipe.set_params(logisticregression__C=best_C)
        pipe.fit(X, y)
    return pipe


def auc(model, X: np.ndarray, y: np.ndarray) -> float:
    if model is None or len(np.unique(y)) < 2 or len(y) == 0:
        return float("nan")
    return float(roc_auc_score(y, model.decision_function(X)))


def auc_scores(scores: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))
