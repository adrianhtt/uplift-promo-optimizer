"""Shared helpers for the causal learners.

Cross-fitting and propensity-blending utilities used by the X-learner and
the DR-learner. Kept here so each learner file stays focused on its own
estimation strategy.
"""
from __future__ import annotations

import numpy as np
from xgboost import XGBRegressor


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


def blend_x_learner(
    tau0: np.ndarray,
    tau1: np.ndarray,
    e_hat: np.ndarray,
) -> np.ndarray:
    """Propensity-weighted blend of the two X-learner imputed-effect estimators.

    tau_hat(x) = e(x) * tau0(x) + (1 - e(x)) * tau1(x)

    tau0 is estimated on the control arm (more reliable when many treated exist,
    i.e. e high); tau1 is estimated on the treated arm (more reliable when many
    control exist, i.e. e low). The blend defers to the better-supported arm.
    """
    return e_hat * tau0 + (1.0 - e_hat) * tau1


def fit_tau_regressor(X: np.ndarray, pseudo_outcome: np.ndarray, seed: int) -> XGBRegressor:
    """Fit an XGBRegressor on a pseudo-outcome (CATE imputation or AIPW)."""
    model = _xgb_reg(seed)
    model.fit(X, pseudo_outcome)
    return model
