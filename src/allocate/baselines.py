"""Baseline allocation policies and policy-scoring utilities.

Every policy receives estimated pi_hat and cost_hat matrices (computed from the
S-learner's predicted mu), chooses a tier for each customer, and is then SCORED
on true incremental profit (pi_true from the DGP).

This held-out scoring discipline is the exactness analog from the cp-sat-hvac
repo: we prove claims on the *true* objective, not just the estimated one.

Policies
--------
treat_none          : decline all customers (zero spend, zero profit baseline)
treat_all_flagship  : give every customer the flagship ($10) voucher
random_targeting    : randomly target 50% of customers at the flagship tier
response_model      : target high-predicted-conversion customers (the classic mistake)
greedy              : rank by pi_hat/cost ratio, assign greedily until budget exhausted
                      (ignores segment quotas -- this is exactly what the MILP fixes)
oracle              : solve MILP on true pi_true (upper-bound policy; not usable in production)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.data import TIERS
from src.outcome import predict_dose_outcome


def _flagship_tier_idx(tiers=None) -> int:
    """Index of the $10 (flagship) tier in the tiers list."""
    if tiers is None:
        tiers = TIERS
    return tiers.index(10)


def score_policy(assignment: np.ndarray, pi_true: np.ndarray, cost_true: np.ndarray) -> dict:
    """Evaluate a tier assignment on true (held-out) incremental profit.

    Parameters
    ----------
    assignment : (n,) integer array of tier indices (0=decline, 1=$5, 2=$10, 3=$15)
    pi_true    : (n, T) true incremental profit matrix from DGP
    cost_true  : (n, T) true expected cost matrix from DGP

    Returns
    -------
    dict with total_profit, total_spend, roi, n_targeted, pct_targeted
    """
    n = len(assignment)
    profit = float(sum(pi_true[i, assignment[i]] for i in range(n)))
    spend  = float(sum(cost_true[i, assignment[i]] for i in range(n)))
    n_tgt  = int((assignment > 0).sum())
    return {
        "total_profit":   profit,
        "total_spend":    spend,
        "roi":            float(profit / spend) if spend > 1e-9 else float("nan"),
        "n_targeted":     n_tgt,
        "pct_targeted":   float(n_tgt / n),
    }


def _zeros(n: int) -> np.ndarray:
    return np.zeros(n, dtype=int)


def treat_none(pi_hat: np.ndarray, cost_hat: np.ndarray, budget: float, **_) -> dict:
    """Baseline: decline all customers."""
    t0 = time.time()
    n = len(pi_hat)
    return {
        "method": "Treat-none",
        "assignment": _zeros(n),
        "solve_time": float(time.time() - t0),
    }


def treat_all_flagship(pi_hat: np.ndarray, cost_hat: np.ndarray, budget: float,
                        tiers=None, **_) -> dict:
    """Baseline: give every customer the flagship ($10) voucher, regardless of budget."""
    t0 = time.time()
    n = len(pi_hat)
    d_idx = _flagship_tier_idx(tiers)
    assignment = np.full(n, d_idx, dtype=int)
    return {
        "method": "Treat-all ($10)",
        "assignment": assignment,
        "solve_time": float(time.time() - t0),
    }


def random_targeting(pi_hat: np.ndarray, cost_hat: np.ndarray, budget: float,
                     tiers=None, seed: int = 42, **_) -> dict:
    """Baseline: randomly target ~50% of customers at the flagship tier."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n = len(pi_hat)
    d_idx = _flagship_tier_idx(tiers)
    assignment = np.where(rng.random(n) < 0.5, d_idx, 0).astype(int)
    return {
        "method": "Random targeting",
        "assignment": assignment,
        "solve_time": float(time.time() - t0),
    }


def response_model_targeting(pi_hat: np.ndarray, cost_hat: np.ndarray, budget: float,
                              mu_matrix: np.ndarray, tiers=None, **_) -> dict:
    """Baseline: target high-predicted-CONVERSION customers (the classic mistake).

    This is what teams do before they learn about uplift modeling: rank by
    predicted conversion probability (mu_hat) rather than predicted lift (tau_hat).
    Sleeping-dogs and sure-things score high on mu and consume budget wastefully.
    """
    t0 = time.time()
    if tiers is None:
        tiers = TIERS
    n = len(pi_hat)
    d_idx = _flagship_tier_idx(tiers)

    # Rank by predicted conversion at flagship tier (column d_idx)
    mu_flagship = mu_matrix[:, d_idx]
    order = np.argsort(-mu_flagship)

    # Assign flagship tier to top customers until budget is exhausted
    assignment = _zeros(n)
    spent = 0.0
    for i in order:
        c = cost_hat[i, d_idx]
        if spent + c <= budget:
            assignment[i] = d_idx
            spent += c
    return {
        "method": "Response-model targeting",
        "assignment": assignment,
        "solve_time": float(time.time() - t0),
    }


def greedy(pi_hat: np.ndarray, cost_hat: np.ndarray, budget: float,
           tiers=None, **_) -> dict:
    """Greedy: rank (customer, tier) pairs by pi/cost ratio, assign until budget exhausted.

    Each customer can appear multiple times (once per tier); once a tier is
    assigned the customer is locked. Ignores segment quotas -- this is exactly the
    gap that the MILP exploits.
    """
    t0 = time.time()
    if tiers is None:
        tiers = TIERS
    n, T = pi_hat.shape
    assignment = _zeros(n)
    locked = np.zeros(n, dtype=bool)
    spent  = 0.0

    # Candidate pairs: (customer_idx, tier_idx) for non-zero tiers
    candidates = []
    for i in range(n):
        for d in range(1, T):               # skip decline (d=0)
            c = cost_hat[i, d]
            if c > 1e-9:
                ratio = pi_hat[i, d] / c
            else:
                ratio = pi_hat[i, d]
            candidates.append((ratio, i, d))

    candidates.sort(reverse=True)

    for ratio, i, d in candidates:
        if locked[i]:
            continue
        c = cost_hat[i, d]
        if spent + c <= budget + 1e-9:
            assignment[i] = d
            locked[i] = True
            spent += c

    return {
        "method": "Greedy (uplift-ranked)",
        "assignment": assignment,
        "solve_time": float(time.time() - t0),
    }


def oracle(pi_true: np.ndarray, cost_true: np.ndarray, budget: float,
           segments: np.ndarray | None, tiers=None, quotas=None, **_) -> dict:
    """Oracle: solve MILP on *true* pi to get the theoretical upper bound.

    Not usable in production (requires knowing tau_true). Serves as the ceiling
    against which all other policies are compared (% of oracle captured).
    """
    from src.allocate.milp import optimize as _milp

    result = _milp(
        pi_true, cost_true, segments=segments, budget=budget,
        tiers=tiers, quotas=quotas,
    )
    result["method"] = "Oracle MILP (true pi)"
    return result
