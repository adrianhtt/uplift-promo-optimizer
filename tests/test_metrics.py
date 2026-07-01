"""Metrics unit tests.

Verify PEHE, Qini, and ATE metrics on toy inputs where the expected values
are analytically known.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.metrics import (
    ate,
    naive_ate,
    pehe,
    qini_coefficient,
    qini_curve,
    true_ate,
    true_qini_curve,
    uplift_at_k,
)


def test_pehe_zero_when_perfect():
    tau = np.array([0.1, -0.2, 0.3, 0.05])
    assert pehe(tau, tau) == pytest.approx(0.0, abs=1e-12)


def test_pehe_positive():
    tau_hat  = np.array([0.1, 0.2, 0.3])
    tau_true = np.array([0.0, 0.0, 0.0])
    expected = float(np.sqrt((0.01 + 0.04 + 0.09) / 3))
    assert pehe(tau_hat, tau_true) == pytest.approx(expected, rel=1e-6)


def test_qini_perfect_ordering():
    """Perfect ranking: all treated at top => Qini coefficient is positive."""
    n = 100
    tau_hat = np.concatenate([np.ones(50), np.zeros(50)])  # treated first
    y = np.concatenate([np.ones(50), np.zeros(50)])        # treated all convert
    t = np.concatenate([np.ones(50), np.zeros(50)])
    fracs, gains = qini_curve(tau_hat, y, t)
    qc = qini_coefficient(fracs, gains)
    assert qc > 0, f"Qini coeff for perfect ordering should be > 0, got {qc:.4f}"


def test_qini_random_ordering_near_zero():
    """Random ranking produces Qini coefficient near zero."""
    rng = np.random.default_rng(42)
    n = 1000
    tau_hat = rng.uniform(0, 1, n)
    t = (rng.uniform(0, 1, n) < 0.5).astype(float)
    y = (rng.uniform(0, 1, n) < 0.3).astype(float)
    fracs, gains = qini_curve(tau_hat, y, t)
    qc = qini_coefficient(fracs, gains)
    # Random should be close to 0 (allow tolerance for small sample)
    assert abs(qc) < 0.04, f"Qini for random ordering should be ~0, got {qc:.4f}"


def test_true_qini_positive_for_correct_ranking():
    """True Qini > 0 when tau_hat correctly ranks customers by tau_true."""
    n = 200
    tau_true = np.linspace(0.2, -0.2, n)    # high -> low true tau
    tau_hat  = tau_true + np.random.default_rng(0).normal(0, 0.01, n)  # near-perfect estimate
    fracs, gains = true_qini_curve(tau_hat, tau_true)
    qc = qini_coefficient(fracs, gains)
    assert qc > 0


def test_naive_ate_correct():
    """naive_ate should equal mean(Y|T=1) - mean(Y|T=0)."""
    import pandas as pd

    df = pd.DataFrame({"dose": [10, 10, 0, 0], "converted": [1, 0, 0, 0]})
    result = naive_ate(df)
    assert result == pytest.approx(0.5 - 0.0, abs=1e-9)


def test_true_ate_is_mean_tau(tmp_path):
    """true_ate should return the mean of tau_10."""
    import pandas as pd

    df = pd.DataFrame({"tau_10": [0.1, 0.2, 0.3]})
    assert true_ate(df) == pytest.approx(0.2, abs=1e-9)


def test_uplift_at_k_perfect():
    """Top-k customers by tau_hat should have the highest true tau."""
    tau_true = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    tau_hat  = tau_true.copy()   # perfect ranking
    result = uplift_at_k(tau_hat, tau_true, k=0.4)  # top 2
    assert result == pytest.approx((0.5 + 0.4) / 2, abs=1e-9)
