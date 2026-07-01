"""Uplift-correct evaluation metrics.

The mistake in a naive promo evaluation is ranking customers by predicted
conversion probability (response-model targeting) instead of predicted
incremental uplift. The metrics here capture what matters: which customers
*change* behaviour because of the voucher.

Two flavors of each curve-based metric are computed:
  * Empirical -- uses observed (Y, T) pairs; production-usable but noisy.
  * True      -- uses the known synthetic tau; only possible with synthetic data.
                 Comparing the two verifies that the empirical metric faithfully
                 tracks the true signal (analogous to cp-sat's exactness check).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# PEHE (precision in estimating heterogeneous treatment effects)
# ---------------------------------------------------------------------------

def pehe(tau_hat: np.ndarray, tau_true: np.ndarray) -> float:
    """Root-mean-squared error of the estimated vs true CATE.

    tau_hat  : shape (n,), estimated per-customer treatment effect
    tau_true : shape (n,), known ground-truth CATE from the DGP
    """
    return float(np.sqrt(np.mean((tau_hat - tau_true) ** 2)))


# ---------------------------------------------------------------------------
# ATE bias
# ---------------------------------------------------------------------------

def naive_ate(df: pd.DataFrame) -> float:
    """Naive (confounded) ATE: mean(Y|T=1) - mean(Y|T=0)."""
    treated = df["dose"] > 0
    return float(df.loc[treated, "converted"].mean() - df.loc[~treated, "converted"].mean())


def ate(tau_hat: np.ndarray) -> float:
    """Average of estimated CATEs."""
    return float(tau_hat.mean())


def true_ate(df: pd.DataFrame) -> float:
    """True ATE from the DGP ground truth."""
    return float(df["tau_10"].mean())


# ---------------------------------------------------------------------------
# Qini curve and coefficient
# ---------------------------------------------------------------------------

def _validate_binary_subset(tau_hat, y, t):
    tau_hat = np.asarray(tau_hat, dtype=float)
    y       = np.asarray(y, dtype=float)
    t       = np.asarray(t, dtype=float)
    assert tau_hat.shape == y.shape == t.shape, "shape mismatch"
    return tau_hat, y, t


def qini_curve(tau_hat: np.ndarray, y: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical Qini curve.

    Customers are ranked by tau_hat (descending). At each depth k (fraction of
    the population), the uplift gain is:
        Q(k) = (sum Y_i among treated in top-k) / N_treated
               - (sum Y_i among control in top-k) / N_control

    Parameters
    ----------
    tau_hat : estimated CATE, shape (n,)
    y       : observed binary outcome, shape (n,)
    t       : binary treatment indicator (1=treated, 0=control), shape (n,)

    Returns
    -------
    fracs   : array of population fractions [0, 1]
    gains   : array of Qini gains at each fraction
    """
    tau_hat, y, t = _validate_binary_subset(tau_hat, y, t)
    n = len(tau_hat)
    order = np.argsort(-tau_hat)
    y_s = y[order]
    t_s = t[order]

    N1 = t.sum()
    N0 = n - N1

    cum_y1 = np.cumsum(y_s * t_s)       / (N1 if N1 > 0 else 1)
    cum_y0 = np.cumsum(y_s * (1 - t_s)) / (N0 if N0 > 0 else 1)

    gains = np.concatenate([[0.0], cum_y1 - cum_y0])
    fracs = np.linspace(0, 1, n + 1)
    return fracs, gains


def true_qini_curve(tau_hat: np.ndarray, tau_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """True Qini curve using known ground-truth CATE.

    Rank by tau_hat; at each depth k the true uplift gain is mean(tau_true[top-k]).
    This is the noise-free version of the empirical curve.
    """
    tau_hat  = np.asarray(tau_hat, dtype=float)
    tau_true = np.asarray(tau_true, dtype=float)
    n = len(tau_hat)
    order = np.argsort(-tau_hat)
    cum_tau = np.cumsum(tau_true[order]) / np.arange(1, n + 1)
    # Scale to match Qini convention: gain at k = mean_tau[top-k] * k/n
    gains = np.concatenate([[0.0], cum_tau * np.arange(1, n + 1) / n])
    fracs = np.linspace(0, 1, n + 1)
    return fracs, gains


def qini_coefficient(fracs: np.ndarray, gains: np.ndarray) -> float:
    """Area between the Qini curve and the random-targeting diagonal.

    The random diagonal connects (0,0) to (1, gains[-1]), so area above it is:
        AUUC - 0.5 * gains[-1]
    where AUUC is the raw area under the curve (trapezoid rule).
    """
    raw_auuc = auuc(fracs, gains)
    random_area = 0.5 * float(gains[-1])
    return raw_auuc - random_area


def auuc(fracs: np.ndarray, gains: np.ndarray) -> float:
    """Raw area under the uplift curve (trapezoid rule)."""
    try:
        return float(np.trapezoid(gains, fracs))   # numpy >= 2.0
    except AttributeError:
        return float(np.trapz(gains, fracs))        # numpy < 2.0


# ---------------------------------------------------------------------------
# Uplift at k (decile analysis)
# ---------------------------------------------------------------------------

def uplift_at_k(tau_hat: np.ndarray, tau_true: np.ndarray, k: float = 0.2) -> float:
    """Mean true tau in the top-k fraction of customers ranked by tau_hat."""
    n = len(tau_hat)
    top_k = int(np.ceil(k * n))
    order = np.argsort(-tau_hat)
    return float(tau_true[order[:top_k]].mean())


def uplift_deciles(tau_hat: np.ndarray, tau_true: np.ndarray) -> pd.DataFrame:
    """Mean true tau and mean estimated tau for each decile of tau_hat ranking."""
    n = len(tau_hat)
    order = np.argsort(-tau_hat)
    decile_size = max(1, n // 10)
    rows = []
    for d in range(10):
        sl = order[d * decile_size : (d + 1) * decile_size]
        rows.append({
            "decile":       d + 1,
            "tau_hat_mean": float(tau_hat[sl].mean()),
            "tau_true_mean": float(tau_true[sl].mean()),
        })
    return pd.DataFrame(rows)
