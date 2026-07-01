"""Incremental-profit and cost matrices for the allocation optimizer.

The profit model is redemption-correct: a voucher only costs money when the
customer redeems it (i.e., converts after receiving the promotion). The expected
cost for customer i at tier d is mu_d(x_i) * d, not just d.

Incremental profit per (customer, tier):
    pi_{i,d} = (mu_d(x_i) - mu_0(x_i)) * margin_i  -  mu_d(x_i) * cost_d

where:
  - (mu_d - mu_0) * margin is the expected incremental revenue from conversions
    the voucher induced (causal gain, not total revenue)
  - mu_d * cost_d is the expected voucher spend (only paid on redemption)
  - cost_d = d (the face value of the voucher in dollars)

For the decline tier (d=0): pi = 0 for all customers (no treatment, no cost).
The MILP can assign any customer to this tier to skip them entirely.

True profit uses the DGP ground-truth mu values; estimated profit uses the
S-learner's predicted mu for each tier. Every policy chooses tiers on estimated
pi, but is *scored* on true pi -- the same held-out evaluation discipline as the
cp-sat-hvac-optimizer benchmark.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import TIERS


def incremental_profit_matrix(mu_matrix: np.ndarray, df: pd.DataFrame, tiers=None) -> np.ndarray:
    """Redemption-correct incremental profit per (customer, tier).

    Parameters
    ----------
    mu_matrix : shape (n, len(tiers)), predicted conversion prob for each tier.
    df        : DataFrame with a 'margin' column (dollars per conversion).
    tiers     : voucher denominations; defaults to TIERS = [0, 5, 10, 15].

    Returns
    -------
    pi : shape (n, len(tiers)), incremental profit. pi[:,0] == 0 by construction.
    """
    if tiers is None:
        tiers = TIERS
    n = len(df)
    assert mu_matrix.shape == (n, len(tiers)), "mu_matrix shape mismatch"

    margin = df["margin"].values[:, None]          # (n, 1)
    costs  = np.array([float(d) for d in tiers])  # (T,)

    mu_0 = mu_matrix[:, 0:1]                       # (n, 1) -- tier d=0 column
    # Incremental revenue  - redemption cost
    pi = (mu_matrix - mu_0) * margin - mu_matrix * costs
    return pi


def cost_matrix(mu_matrix: np.ndarray, tiers=None) -> np.ndarray:
    """Redemption-correct expected spend per (customer, tier).

    cost_{i,d} = mu_d(x_i) * d   (0 for decline tier)

    Parameters
    ----------
    mu_matrix : shape (n, len(tiers))
    tiers     : voucher denominations

    Returns
    -------
    cost : shape (n, len(tiers))
    """
    if tiers is None:
        tiers = TIERS
    costs = np.array([float(d) for d in tiers])
    return mu_matrix * costs


def true_profit_matrix(df: pd.DataFrame, tiers=None) -> np.ndarray:
    """Incremental profit using DGP ground-truth mu values.

    Parameters
    ----------
    df    : DataFrame with 'mu_0', 'mu_5', 'mu_10', 'mu_15', and 'margin'.
    tiers : defaults to TIERS

    Returns
    -------
    pi_true : shape (n, len(tiers))
    """
    if tiers is None:
        tiers = TIERS
    mu_true = np.column_stack([df[f"mu_{d}"].values for d in tiers])
    return incremental_profit_matrix(mu_true, df, tiers)


def true_cost_matrix(df: pd.DataFrame, tiers=None) -> np.ndarray:
    """Expected cost using ground-truth mu values."""
    if tiers is None:
        tiers = TIERS
    mu_true = np.column_stack([df[f"mu_{d}"].values for d in tiers])
    return cost_matrix(mu_true, tiers)
