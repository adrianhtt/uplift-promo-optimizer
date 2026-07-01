"""Shared base models: propensity, dose-response (S-learner surface), and
per-arm outcome models (T/X/DR-learner inputs).

All four causal learners are built on the same base learners so the comparison is
about the causal estimation *strategy*, not the underlying ML model capacity. Using
XGBoost classifiers throughout gives calibrated probability estimates and handles the
non-linear segment structure in the DGP.

The propensity model is fitted once and shared by the X-learner (for blending) and
the DR-learner (for the doubly-robust pseudo-outcome). Calibration clips propensity
to [0.05, 0.95] to prevent variance explosion in the IPW term.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor

from src.data import COVARIATE_COLS, TIERS, covariate_cols


def feature_cols() -> list[str]:
    """Observed feature columns passed to learners (covariates only)."""
    return covariate_cols()


def _xgb_cls(seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
    )


def _xgb_reg(seed: int) -> XGBRegressor:
    return XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        random_state=seed,
        n_jobs=4,
    )


# ---------------------------------------------------------------------------
# Propensity model
# ---------------------------------------------------------------------------

def fit_propensity(df: pd.DataFrame, seed: int = 0):
    """Fit a calibrated propensity model P(treated | X) on the training set.

    Returns (model, metrics_dict). The model's predict_proba output is clipped
    to [0.05, 0.95] by predict_propensity() to prevent IPW variance explosion.
    """
    X = df[feature_cols()].values
    T = (df["dose"] > 0).astype(int).values
    X_tr, X_va, T_tr, T_va = train_test_split(X, T, test_size=0.25, random_state=seed)

    base = _xgb_cls(seed)
    model = CalibratedClassifierCV(base, cv=3, method="isotonic")
    model.fit(X_tr, T_tr)

    p_va = model.predict_proba(X_va)[:, 1]
    metrics = {
        "auc":    float(roc_auc_score(T_va, p_va)),
        "brier":  float(brier_score_loss(T_va, p_va)),
        "n_train": int(len(T_tr)),
        "n_val":   int(len(T_va)),
    }
    return model, metrics


def predict_propensity(model, X: np.ndarray) -> np.ndarray:
    """Predict propensity scores, clipped to [0.05, 0.95]."""
    return np.clip(model.predict_proba(X)[:, 1], 0.05, 0.95)


# ---------------------------------------------------------------------------
# Dose-response model (S-learner input)
# ---------------------------------------------------------------------------

def fit_dose_outcome(df: pd.DataFrame, seed: int = 0):
    """Fit P(convert | X, dose) with dose as an additional feature.

    Used by the S-learner. Returns (model, metrics_dict).
    """
    X_dose = np.column_stack([df[feature_cols()].values, df["dose"].values])
    y = df["converted"].values
    X_tr, X_va, y_tr, y_va = train_test_split(X_dose, y, test_size=0.25, random_state=seed)

    model = _xgb_cls(seed)
    model.fit(X_tr, y_tr)

    p_va = model.predict_proba(X_va)[:, 1]
    metrics = {
        "auc":    float(roc_auc_score(y_va, p_va)),
        "brier":  float(brier_score_loss(y_va, p_va)),
        "n_train": int(len(y_tr)),
        "n_val":   int(len(y_va)),
    }
    return model, metrics


def predict_dose_outcome(model, X: np.ndarray, dose: float) -> np.ndarray:
    """Predict mu(X, dose) for all rows using the S-learner model."""
    dose_col = np.full(len(X), dose)
    X_dose = np.column_stack([X, dose_col])
    return model.predict_proba(X_dose)[:, 1]


def predict_dose_outcome_matrix(model, X: np.ndarray, tiers=None) -> np.ndarray:
    """Return mu(X, d) for every tier. Output shape: (n, len(tiers))."""
    if tiers is None:
        tiers = TIERS
    return np.column_stack([predict_dose_outcome(model, X, d) for d in tiers])


# ---------------------------------------------------------------------------
# Per-arm outcome models (T/X/DR-learner inputs)
# ---------------------------------------------------------------------------

def fit_arm_outcomes(df: pd.DataFrame, flagship: int = 10, seed: int = 0):
    """Fit separate outcome models for the control (dose=0) and the flagship
    treatment arm (dose=flagship).

    Only rows with dose in {0, flagship} are used. Returns
    (model_ctrl, model_trt, metrics_dict).
    """
    df_bin = df[df["dose"].isin([0, flagship])].copy()
    X = df_bin[feature_cols()].values
    y = df_bin["converted"].values
    T = (df_bin["dose"] > 0).astype(int).values

    ctrl_mask = T == 0
    trt_mask  = T == 1

    model_ctrl = _xgb_cls(seed)
    model_ctrl.fit(X[ctrl_mask], y[ctrl_mask])

    model_trt = _xgb_cls(seed + 1)
    model_trt.fit(X[trt_mask], y[trt_mask])

    # Hold-out evaluation (full binary subset)
    X_tr, X_va, y_tr, y_va, T_tr, T_va = train_test_split(
        X, y, T, test_size=0.25, random_state=seed
    )
    p0 = model_ctrl.predict_proba(X_va[T_va == 0])[:, 1]
    p1 = model_trt.predict_proba(X_va[T_va == 1])[:, 1]
    metrics = {
        "auc_ctrl":  float(roc_auc_score(y_va[T_va == 0], p0)) if len(p0) > 1 else float("nan"),
        "auc_trt":   float(roc_auc_score(y_va[T_va == 1], p1)) if len(p1) > 1 else float("nan"),
        "n_ctrl":    int(ctrl_mask.sum()),
        "n_trt":     int(trt_mask.sum()),
    }
    return model_ctrl, model_trt, metrics


def predict_arm(model, X: np.ndarray) -> np.ndarray:
    """Predict conversion probability from an arm model."""
    return model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Cross-fit helper (used by DR-learner)
# ---------------------------------------------------------------------------

def cross_fit_arm_outcomes(df: pd.DataFrame, flagship: int = 10, n_folds: int = 2, seed: int = 0):
    """Two-fold cross-fitted arm-outcome models.

    Returns four arrays for the binary subset (dose in {0, flagship}):
    (indices, mu0_hat, mu1_hat, e_hat) where each is out-of-fold.
    """
    df_bin = df[df["dose"].isin([0, flagship])].reset_index(drop=True)
    n = len(df_bin)
    X = df_bin[feature_cols()].values
    y = df_bin["converted"].values
    T = (df_bin["dose"] > 0).astype(int).values

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_folds)

    mu0 = np.zeros(n)
    mu1 = np.zeros(n)
    e   = np.zeros(n)

    for fold_i, val_idx in enumerate(folds):
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fold_i])
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, T_tr = y[train_idx], T[train_idx]

        ctrl_tr = T_tr == 0
        trt_tr  = T_tr == 1

        m0 = _xgb_cls(seed + fold_i * 3)
        m0.fit(X_tr[ctrl_tr], y_tr[ctrl_tr])

        m1 = _xgb_cls(seed + fold_i * 3 + 1)
        m1.fit(X_tr[trt_tr], y_tr[trt_tr])

        m_e = CalibratedClassifierCV(_xgb_cls(seed + fold_i * 3 + 2), cv=3, method="isotonic")
        m_e.fit(X_tr, T_tr)

        mu0[val_idx] = m0.predict_proba(X_va)[:, 1]
        mu1[val_idx] = m1.predict_proba(X_va)[:, 1]
        e[val_idx]   = np.clip(m_e.predict_proba(X_va)[:, 1], 0.05, 0.95)

    return df_bin.index.values, mu0, mu1, e, y, T
