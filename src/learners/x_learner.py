"""X-learner (Kunzel et al., 2019 -- imputed counterfactuals, propensity blend).

The X-learner is especially powerful when the treatment and control groups are
imbalanced (a common situation in promo campaigns where only a subset of customers
are offered a voucher). It compensates for the imbalance by imputing the
unobserved counterfactual outcome for each customer:

  Step 1: fit arm models mu_hat_0, mu_hat_1 (same as T-learner).
  Step 2: impute pseudo-effects for each group:
          D_1_i = Y_i - mu_hat_0(X_i)   for treated customers
          D_0_i = mu_hat_1(X_i) - Y_i   for control customers
  Step 3: fit two effect estimators:
          tau_hat_1 on (X_treated, D_1)  -- uses the better-imputed control model
          tau_hat_0 on (X_control, D_0)  -- uses the better-imputed treated model
  Step 4: propensity-weighted blend:
          tau_hat(x) = e_hat(x) * tau_hat_0(x) + (1 - e_hat(x)) * tau_hat_1(x)
          where e_hat(x) = P(T=1|x) from the propensity model.

Reference: Kunzel et al., "Metalearners for estimating heterogeneous causal
effects using machine learning", PNAS 2019.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import covariate_cols
from src.learners.base import blend_x_learner, fit_tau_regressor
from src.outcome import (
    fit_arm_outcomes,
    fit_propensity,
    predict_arm,
    predict_propensity,
)


class XLearner:
    """Propensity-blended meta-learner with imputed counterfactuals."""

    def fit(self, df: pd.DataFrame, flagship: int = 10, seed: int = 0):
        """Fit arm models, impute counterfactuals, fit tau regressors, fit propensity."""
        self._flagship = flagship
        X_cols = covariate_cols()

        # -- Step 1: arm models --
        m0, m1, arm_metrics = fit_arm_outcomes(df, flagship=flagship, seed=seed)

        # Binary subset
        df_bin = df[df["dose"].isin([0, flagship])].copy()
        X_all  = df_bin[X_cols].values
        y_all  = df_bin["converted"].values
        T_all  = (df_bin["dose"] > 0).astype(int).values

        ctrl_mask = T_all == 0
        trt_mask  = T_all == 1

        X_ctrl, X_trt = X_all[ctrl_mask], X_all[trt_mask]
        y_ctrl, y_trt = y_all[ctrl_mask], y_all[trt_mask]

        # -- Step 2: impute pseudo-effects --
        D1 = y_trt - predict_arm(m0, X_trt)    # treated: observed - imputed_control
        D0 = predict_arm(m1, X_ctrl) - y_ctrl   # control: imputed_treated - observed

        # -- Step 3: fit tau regressors on pseudo-effects --
        tau1_model = fit_tau_regressor(X_trt, D1, seed=seed + 10)
        tau0_model = fit_tau_regressor(X_ctrl, D0, seed=seed + 11)

        # -- Step 4: propensity model --
        prop_model, prop_metrics = fit_propensity(df, seed=seed + 20)

        self._m0 = m0; self._m1 = m1
        self._tau0_model = tau0_model; self._tau1_model = tau1_model
        self._prop_model = prop_model
        self._metrics = {**arm_metrics, "propensity": prop_metrics}
        return self

    def predict_tau(self, X: np.ndarray, tier: int = 10) -> np.ndarray:
        """Estimate tau(x) via propensity-blended imputed counterfactuals."""
        e_hat  = predict_propensity(self._prop_model, X)
        tau0   = self._tau0_model.predict(X)
        tau1   = self._tau1_model.predict(X)
        return blend_x_learner(tau0, tau1, e_hat)

    def predict_mu(self, X: np.ndarray, dose: float) -> np.ndarray:
        """Return arm-model probabilities (mu_0 or mu_1)."""
        if dose == 0:
            return predict_arm(self._m0, X)
        return predict_arm(self._m1, X)

    @property
    def metrics(self):
        return self._metrics
