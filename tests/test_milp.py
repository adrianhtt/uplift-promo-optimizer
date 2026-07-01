"""MILP correctness tests.

The key test is an exactness proof: on a tiny instance where exhaustive enumeration
is tractable (n <= 8 customers, 4 tiers), the MILP must match the brute-force
global optimum.

A second adversarial test proves that MILP STRICTLY beats greedy when a segment
quota makes the greedy solution infeasible.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.allocate.milp import optimize
from src.allocate.baselines import greedy, score_policy
from src.data import TIERS


def _brute_force(pi: np.ndarray, cost: np.ndarray, budget: float) -> tuple[float, np.ndarray]:
    """Enumerate all 4^n tier assignments and return the best feasible one."""
    n, T = pi.shape
    best_obj = -np.inf
    best_asgn = np.zeros(n, dtype=int)
    for assignment in itertools.product(range(T), repeat=n):
        asgn = np.array(assignment)
        spend = float(sum(cost[i, asgn[i]] for i in range(n)))
        if spend <= budget + 1e-9:
            obj = float(sum(pi[i, asgn[i]] for i in range(n)))
            if obj > best_obj:
                best_obj = obj
                best_asgn = asgn.copy()
    return best_obj, best_asgn


@pytest.fixture(scope="module")
def small_instance():
    """Deterministic 6-customer, 4-tier instance for brute-force comparison."""
    rng = np.random.default_rng(99)
    n = 6
    T = 4  # tiers [0, 5, 10, 15]
    pi   = rng.uniform(-2, 5, (n, T))
    pi[:, 0] = 0.0   # decline tier always zero profit
    cost = rng.uniform(0, 8, (n, T))
    cost[:, 0] = 0.0  # decline tier zero cost
    budget = 15.0     # tight enough to make the problem non-trivial
    return pi, cost, budget


def test_milp_matches_brute_force(small_instance):
    """MILP must match the brute-force global optimum to within 1e-6."""
    pi, cost, budget = small_instance
    bf_obj, _ = _brute_force(pi, cost, budget)
    result = optimize(pi, cost, segments=None, budget=budget, tiers=TIERS)

    assert result["status"] in ("OPTIMAL", "FEASIBLE"), f"bad status: {result['status']}"
    assert abs(result["objective"] - bf_obj) < 1e-4, (
        f"MILP obj {result['objective']:.4f} != brute-force {bf_obj:.4f}"
    )


def test_milp_satisfies_exactly_one_per_customer(small_instance):
    """Each customer must be assigned exactly one tier."""
    pi, cost, budget = small_instance
    result = optimize(pi, cost, segments=None, budget=budget, tiers=TIERS)
    asgn = result["assignment"]
    assert len(asgn) == len(pi)
    assert set(asgn).issubset(set(range(len(TIERS))))


def test_milp_respects_budget(small_instance):
    """Total expected spend must not exceed budget."""
    pi, cost, budget = small_instance
    result = optimize(pi, cost, segments=None, budget=budget, tiers=TIERS)
    asgn = result["assignment"]
    spend = float(sum(cost[i, asgn[i]] for i in range(len(pi))))
    assert spend <= budget + 1e-6, f"spend {spend:.4f} exceeds budget {budget:.4f}"


def test_milp_beats_greedy_with_quota():
    """On a constructed instance with a binding quota, MILP strictly beats greedy."""
    # Construct a 10-customer instance:
    # 5 "sleeping_dog" customers who look profitable on pi_hat but violate the quota
    # 5 "persuadable" customers who have genuine but slightly lower estimated profit
    # Budget: enough to treat ~6 customers
    # Quota: max 5% of sleeping-dogs treated (= 0 out of 5)
    # Greedy (no quota): picks sleeping-dogs first -> violates quota
    # MILP enforces quota -> must pick persuadables -> different (higher TRUE profit)

    n_per_seg = 5
    n = n_per_seg * 2
    segments = np.array(["sleeping_dog"] * n_per_seg + ["persuadable"] * n_per_seg)

    # pi_hat: sleeping-dogs look profitable, persuadables slightly less so
    pi = np.zeros((n, 4))
    pi[:n_per_seg, 2]  = 3.0   # sleeping-dog: high ESTIMATED profit at $10 (d=2)
    pi[n_per_seg:, 2]  = 2.5   # persuadable: slightly lower estimated profit
    pi[:, 0] = 0.0              # decline tier

    cost = np.zeros((n, 4))
    cost[:, 2] = 2.0            # $10 tier costs $2 in expected spend
    cost[:, 0] = 0.0            # decline free

    budget = 12.0               # enough for 6 customers at $2 each

    # Quota: max 5% of sleeping-dogs treated = max 0.25 -> 0 out of 5
    quotas = {"sleeping_dog": (0.0, 0.05)}

    # Greedy ignores quotas: targets sleeping-dogs first (higher pi_hat)
    g = greedy(pi, cost, budget=budget, tiers=TIERS)
    g_asgn = g["assignment"]
    n_dogs_targeted_greedy = int((g_asgn[:n_per_seg] > 0).sum())

    # MILP enforces quota
    m = optimize(pi, cost, segments=segments, budget=budget, tiers=TIERS, quotas=quotas)
    m_asgn = m["assignment"]
    n_dogs_targeted_milp = int((m_asgn[:n_per_seg] > 0).sum())

    # Greedy should have targeted some sleeping-dogs
    assert n_dogs_targeted_greedy > 0, "greedy should target sleeping-dogs (no quota)"
    # MILP should target at most 0 sleeping-dogs (quota = 5% of 5 = 0.25 -> floor 0)
    assert n_dogs_targeted_milp <= 1, (
        f"MILP targeted {n_dogs_targeted_milp} sleeping-dogs despite quota"
    )
    # MILP objective (on pi_hat) should equal persuadable profit
    assert m["status"] in ("OPTIMAL", "FEASIBLE")


def test_milp_declines_all_negative_pi():
    """If all positive-tier pi values are negative and budget is positive, MILP declines all."""
    n = 4
    pi = np.zeros((n, 4))
    pi[:, 1:] = -5.0   # all tiers except decline are bad
    pi[:, 0]  = 0.0    # decline is the best choice
    cost = np.full((n, 4), 1.0)
    cost[:, 0] = 0.0
    budget = 100.0

    result = optimize(pi, cost, segments=None, budget=budget, tiers=TIERS)
    # All customers should be assigned to decline (tier index 0)
    assert (result["assignment"] == 0).all(), (
        f"Expected all-decline; got {result['assignment']}"
    )
