"""Machine-learning challengers to the scorecard and their tuning.

Tuning protocol (identical for every model):
* hyper-parameters are drawn at random from a predefined space
  (random search, Bergstra & Bengio, 2012),
* each candidate is trained on the 50% TRAINING sample and scored on the
  20% VALIDATION sample,
* the selection criterion is validation **log loss**. Log loss is a
  strictly proper scoring rule: it is minimized only by the true
  probabilities, so it rewards good calibration as well as good ranking.
  That is what a PD model needs (AUC ignores calibration completely).
* the 30% TEST sample is never touched during tuning.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import SEED
from .features import signed_log


# ---------------------------------------------------------------------------
# Logistic regression on raw (standardized) inputs - the Yeh & Lien set-up
# ---------------------------------------------------------------------------
def make_logit_raw(numeric: list[str], categorical: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")),
                          ("sc", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("pre", pre),
                     ("lr", LogisticRegression(C=1e6, max_iter=5000))])


# ---------------------------------------------------------------------------
# L2-regularized logistic regression on the SAME 32 features as the ML models
# (added in v2: holds the information set constant across model families)
# ---------------------------------------------------------------------------
def make_logit_l2(numeric: list[str], categorical: list[str], C: float = 1.0) -> Pipeline:
    """Same preprocessing as the neural network (signed log + standardize,
    one-hot nominal), so the only difference between the two is the model."""
    pre = ColumnTransformer([
        ("num", Pipeline([("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")),
                          ("sc", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(C=C, max_iter=5000))])


def tune_logit_l2(X_tr, y_tr, X_va, y_va, numeric, categorical,
                  grid=(1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3, 10, 100)):
    """Choose the inverse penalty C on validation log loss."""
    rows, best = [], None
    for C in grid:
        m = make_logit_l2(numeric, categorical, C).fit(X_tr, y_tr)
        ll = log_loss(y_va, m.predict_proba(X_va)[:, 1])
        rows.append({"C": C, "val_logloss": ll})
        if best is None or ll < best[0]:
            best = (ll, m, C)
    return best[1], best[2], pd.DataFrame(rows)


def one_hot(df: pd.DataFrame, nominal: list[str], levels: dict) -> pd.DataFrame:
    """One-hot encode nominal columns with a FIXED set of levels, so that
    train, validation and test always get identical columns (for XGBoost)."""
    out = df.drop(columns=nominal).copy()
    for c in nominal:
        for lv in levels[c]:
            out[f"{c}_{lv}"] = (df[c] == lv).astype(int)
    return out


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------
XGB_SPACE = {
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1],
    "min_child_weight": [1, 5, 10, 25, 50, 100],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 1.0],
    "reg_lambda": [0.1, 1, 5, 10, 50],
    "gamma": [0, 0.1, 0.5, 1, 2],
}


def tune_xgb(X_tr, y_tr, X_va, y_va, n_iter: int = 40, seed: int = SEED):
    """Random search over XGB_SPACE. For each candidate the number of trees
    is chosen by early stopping on validation log loss (stop after 100
    rounds without improvement, at most 3,000 trees)."""
    rng = np.random.default_rng(seed)
    rows, best = [], None
    for i in range(n_iter):
        params = {k: rng.choice(v).item() for k, v in XGB_SPACE.items()}
        m = XGBClassifier(n_estimators=3000, early_stopping_rounds=100,
                          eval_metric="logloss", tree_method="hist",
                          random_state=seed, n_jobs=2, **params)
        t0 = time.time()
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        ll = log_loss(y_va, m.predict_proba(X_va)[:, 1])
        rows.append({**params, "n_trees": m.best_iteration + 1, "val_logloss": ll,
                     "seconds": time.time() - t0})
        if best is None or ll < best[0]:
            best = (ll, m, params)
    log = pd.DataFrame(rows).sort_values("val_logloss").reset_index(drop=True)
    return best[1], best[2], log


def refit_xgb(params: dict, n_trees: int, X, y, seed: int = SEED) -> XGBClassifier:
    """Re-train with fixed hyper-parameters and tree count (no early stopping);
    used for the robustness check on new random splits."""
    m = XGBClassifier(n_estimators=n_trees, eval_metric="logloss", tree_method="hist",
                      random_state=seed, n_jobs=2, **params)
    return m.fit(X, y)


# ---------------------------------------------------------------------------
# Multilayer perceptron (the best model in Yeh & Lien, 2009)
# ---------------------------------------------------------------------------
MLP_SPACE = {
    "hidden_layer_sizes": [(16,), (32,), (64,), (32, 16), (64, 32), (128, 64)],
    "alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
    "learning_rate_init": [1e-4, 3e-4, 1e-3, 3e-3],
    "batch_size": [64, 128, 256],
}


def make_mlp(numeric: list[str], categorical: list[str], seed: int = SEED, **params) -> Pipeline:
    """Neural nets need inputs on a common scale: NT$ amounts are compressed
    with a signed log and standardized; categories are one-hot encoded."""
    pre = ColumnTransformer([
        ("num", Pipeline([("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")),
                          ("sc", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    mlp = MLPClassifier(activation="relu", solver="adam", max_iter=300,
                        early_stopping=True, validation_fraction=0.1,
                        n_iter_no_change=15, random_state=seed, **params)
    return Pipeline([("pre", pre), ("mlp", mlp)])


def tune_mlp(X_tr, y_tr, X_va, y_va, numeric, categorical, n_iter: int = 25,
             seed: int = SEED):
    """Random search over MLP_SPACE; early stopping uses an internal 10% slice
    of the training data, model choice uses validation log loss."""
    rng = np.random.default_rng(seed + 1)
    rows, best = [], None
    for i in range(n_iter):
        params = {k: v[rng.integers(len(v))] for k, v in MLP_SPACE.items()}
        m = make_mlp(numeric, categorical, seed=seed, **params)
        t0 = time.time()
        m.fit(X_tr, y_tr)
        ll = log_loss(y_va, m.predict_proba(X_va)[:, 1])
        rows.append({**{k: str(v) for k, v in params.items()}, "epochs": m[-1].n_iter_,
                     "val_logloss": ll, "seconds": time.time() - t0})
        if best is None or ll < best[0]:
            best = (ll, m, params)
    log = pd.DataFrame(rows).sort_values("val_logloss").reset_index(drop=True)
    return best[1], best[2], log
