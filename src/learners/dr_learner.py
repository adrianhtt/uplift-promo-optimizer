"""DR-learner (doubly-robust AIPW, Kennedy 2020).

The doubly-robust learner constructs an augmented inverse-propensity-weighted
(AIPW) pseudo-outcome for each customer and then regresses it on the covariates.
A crucial property: the final CATE estimator is consistent if *either* the
outcome model *or* the propensity model is correctly specified -- not both.

Pseudo-outcome for each observation:
    psi_i = (T_i - e_hat_i) / (e_hat_i * (1 - e_hat_i)) * (Y_i - mu_hat_{T_i}(X_i))
            + (mu_hat_1(X_i) - mu_hat_0(X_i))

The first term de-biases the direct estimator (mu_1 - mu_0) using the residual
weighted by the IPW term; the second term is a direct-effect correction. Together
they give a low-variance, low-bias estimate with the doubly-robust property.

All outcome models and the propensity model are fitted with 2-fold cross-fitting
to prevent the pseudo-outcome from overfitting to the training set.

Reference: Kennedy, "Optimal doubly robust estimation of heterogeneous causal
effects", arXiv 2020.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import covariate_cols
from src.learners.base import fit_tau_regressor
from src.outcome import cross_fit_arm_outcomes


class DRLearner:
    """Doubly-robust CATE estimator with cross-fitted nuisance models."""

    def fit(self, df: pd.DataFrame, flagship: int = 10, seed: int = 0):
        """Fit using 2-fold cross-fitting on the binary {0, flagship} subset."""
        X_cols = covariate_cols()

        # Cross-fitted nuisance estimates (out-of-fold)
        _, mu0_oof, mu1_oof, e_oof, y_oof, T_oof = cross_fit_arm_outcomes(
            df, flagship=flagship, n_folds=2, seed=seed
        )

        # AIPW pseudo-outcome
        ipw_weight = (T_oof - e_oof) / (e_oof * (1.0 - e_oof))
        residual   = y_oof - np.where(T_oof == 1, mu1_oof, mu0_oof)
        psi        = ipw_weight * residual + (mu1_oof - mu0_oof)

        # Final CATE regressor on pseudo-outcome
        df_bin = df[df["dose"].isin([0, flagship])].reset_index(drop=True)
        X_all  = df_bin[X_cols].values
        self._tau_model = fit_tau_regressor(X_all, psi, seed=seed + 50)
        self._metrics = {
            "n_binary_subset": int(len(y_oof)),
            "mean_pseudo_outcome": float(psi.mean()),
        }
        return self

    def predict_tau(self, X: np.ndarray, tier: int = 10) -> np.ndarray:
        """Estimate tau(x) from the final CATE regressor."""
        return self._tau_model.predict(X)

    def predict_mu(self, X: np.ndarray, dose: float) -> np.ndarray:
        """DR-learner doesn't have a separate mu model; raises NotImplementedError."""
        raise NotImplementedError(
            "DRLearner estimates tau only. Use SLearner for full mu(x, dose) surface."
        )

    @property
    def metrics(self):
        return self._metrics
