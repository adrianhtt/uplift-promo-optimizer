"""DGP integrity tests.

These tests verify that the synthetic data-generating process has the correct
statistical properties before any learner is applied. If the DGP is wrong, every
downstream result is meaningless.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.data import SEGMENTS, generate


@pytest.fixture(scope="module")
def df():
    return generate(n=20_000, seed=0)


def test_segment_masses(df):
    """Every segment must have at least 5% of customers."""
    counts = df["segment"].value_counts(normalize=True)
    for seg in SEGMENTS:
        assert seg in counts.index, f"segment '{seg}' not found"
        assert counts[seg] >= 0.05, f"segment '{seg}' mass {counts[seg]:.3f} < 5%"


def test_sleeping_dog_negative_tau(df):
    """Sleeping-dogs must have tau_10 < 0 for >90% of their members."""
    dogs = df[df["segment"] == "sleeping_dog"]
    frac_neg = (dogs["tau_10"] < 0).mean()
    assert frac_neg > 0.9, f"sleeping-dog negative-tau fraction: {frac_neg:.3f}"


def test_persuadable_positive_tau(df):
    """Persuadables must have mean tau_10 > 0.10 (promo meaningfully helps them)."""
    pers = df[df["segment"] == "persuadable"]
    mean_tau = pers["tau_10"].mean()
    assert mean_tau > 0.10, f"persuadable mean tau: {mean_tau:.4f}"


def test_propensity_bounds(df):
    """Propensity must stay in [0.05, 0.95] for all customers (positivity)."""
    assert df["true_propensity"].min() >= 0.05
    assert df["true_propensity"].max() <= 0.95


def test_probs_valid(df):
    """All mu values must be valid probabilities in (0, 1)."""
    for col in ["mu_0", "mu_5", "mu_10", "mu_15"]:
        assert df[col].min() > 0, f"{col} has zero or negative"
        assert df[col].max() < 1, f"{col} has value >= 1"


def test_confounding_is_real(df):
    """Propensity must be negatively correlated with mu_0 (treated != random)."""
    corr = df["true_propensity"].corr(df["mu_0"])
    assert corr < -0.1, f"corr(propensity, mu_0) = {corr:.4f} (expected < -0.1)"


def test_naive_ate_biased(df):
    """Naive diff-in-means must be materially different from the true ATE."""
    from src.metrics import naive_ate, true_ate

    bias = abs(naive_ate(df) - true_ate(df))
    assert bias > 0.02, f"|naive_ate - true_ate| = {bias:.4f} (expected > 0.02)"
