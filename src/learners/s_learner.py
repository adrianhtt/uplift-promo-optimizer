"""S-learner (single model, dose-as-feature).

The simplest meta-learner: fit one model on all customers with the voucher
dose as an additional input feature, then estimate treatment effect as
tau_hat(x, t) = mu_hat(x, dose=t) - mu_hat(x, dose=0).

Strengths: uses all available data; naturally extends to multiple tiers (the
dose feature can take any value, so it implicitly learns the dose-response
surface used by the budget optimizer).

Weakness: may underfit heterogeneous treatment effects because the model can
``shrink'' the treatment feature coefficient toward zero, especially when the
treated group is a minority. The X-learner and DR-learner address this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import TIERS, covariate_cols
from src.outcome import (
    fit_dose_outcome,
    predict_dose_outcome,
    predict_dose_outcome_matrix,
)


class SLearner:
    """Single-model uplift estimator with dose treated as a covariate."""

    def fit(self, df: pd.DataFrame, seed: int = 0):
        """Fit on a training DataFrame (must contain 'dose' and 'converted')."""
        self._model, self._metrics = fit_dose_outcome(df, seed=seed)
        return self

    def predict_tau(self, X: np.ndarray, tier: int = 10) -> np.ndarray:
        """Estimate tau(x) = mu(x, tier) - mu(x, 0)."""
        mu_d = predict_dose_outcome(self._model, X, float(tier))
        mu_0 = predict_dose_outcome(self._model, X, 0.0)
        return mu_d - mu_0

    def predict_mu(self, X: np.ndarray, dose: float) -> np.ndarray:
        """Predict mu(x, dose) for arbitrary dose value."""
        return predict_dose_outcome(self._model, X, dose)

    def predict_mu_matrix(self, X: np.ndarray, tiers=None) -> np.ndarray:
        """Return mu(x, d) for every tier. Shape: (n, len(tiers))."""
        return predict_dose_outcome_matrix(self._model, X, tiers or TIERS)

    @property
    def metrics(self):
        return self._metrics
