"""T-learner (two separate models, one per arm).

Fit one outcome model on the control group (dose=0) and another on the
flagship-treatment group (dose=flagship). Estimate the CATE as the difference
of their predictions:

    tau_hat(x) = mu_hat_1(x) - mu_hat_0(x)

Strengths: fully flexible -- each arm model can learn a different function
without being constrained to share structure.

Weakness: when the treatment group is a minority, the treated model may be
poorly fit on a small sample, and the two models are not calibrated to each
other, so their difference can be noisy. The X-learner addresses this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import covariate_cols
from src.outcome import fit_arm_outcomes, predict_arm


class TLearner:
    """Two-model uplift estimator: separate arm models."""

    def fit(self, df: pd.DataFrame, flagship: int = 10, seed: int = 0):
        """Fit on training data (dose in {0, flagship} rows are used)."""
        self._flagship = flagship
        self._m0, self._m1, self._metrics = fit_arm_outcomes(df, flagship=flagship, seed=seed)
        return self

    def predict_tau(self, X: np.ndarray, tier: int = 10) -> np.ndarray:
        """Estimate tau(x) = mu_hat_1(x) - mu_hat_0(x).

        Note: the T-learner doesn't have a natural multi-tier extension; it
        returns the binary $10-vs-$0 contrast regardless of the tier argument.
        """
        return predict_arm(self._m1, X) - predict_arm(self._m0, X)

    def predict_mu(self, X: np.ndarray, dose: float) -> np.ndarray:
        """Return mu_0 for dose=0, mu_1 otherwise."""
        if dose == 0:
            return predict_arm(self._m0, X)
        return predict_arm(self._m1, X)

    @property
    def metrics(self):
        return self._metrics
