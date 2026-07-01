"""Budget-constrained voucher allocation via MILP (OR-Tools pywraplp, CBC/SCIP).

Given a per-(customer, tier) incremental-profit matrix and a total budget, choose
exactly one voucher tier for each customer to maximize total expected incremental
profit subject to:
  1. Budget constraint (expected redemption spend <= B).
  2. Per-segment targeting quotas (optional) -- min/max fraction of each segment
     that receives a non-zero voucher. Quotas break the greedy heuristic and
     represent real business rules (e.g. "never target more than 5% of sleeping-
     dogs", "ensure at least 30% of persuadables are included").
  3. Minimum-ROI floor (optional).

This is a multiple-choice knapsack program (MCKP): for each customer there are
T+1 mutually exclusive choices, the "decline" tier (d=0) has zero cost and zero
profit, and the budget couples all choices. Greedy ranking by pi/cost ratio is
near-optimal for a pure fractional knapsack but fails here because the per-segment
quota constraints can force greedy to violate feasibility -- MILP provably handles
this correctly.

OR-Tools pywraplp ships the CBC solver by default (verified: CBC and SCIP both
return OPTIMAL for MCKP instances in ortools >= 9.8). The problem is formulated
with float coefficients so no integer scaling is needed (unlike the CP-SAT
formulation in the sibling repo, which requires SCALE=10^6 for leaf values).
"""
from __future__ import annotations

import time

import numpy as np
from ortools.linear_solver import pywraplp

from src.data import TIERS


def optimize(
    pi: np.ndarray,
    cost: np.ndarray,
    segments: np.ndarray | None,
    budget: float,
    tiers: list[int] | None = None,
    quotas: dict | None = None,
    min_roi: float | None = None,
    solver_name: str = "CBC",
    time_limit_s: int = 60,
) -> dict:
    """Solve the MCKP: maximize incremental profit subject to budget and quotas.

    Parameters
    ----------
    pi       : (n, T) incremental profit per (customer, tier); pi[:,0] should be 0.
    cost     : (n, T) expected spend per (customer, tier); cost[:,0] should be 0.
    segments : (n,) array of segment labels (str). Required if quotas is not None.
    budget   : total expected spend budget ($).
    tiers    : voucher denominations; defaults to TIERS.
    quotas   : dict mapping segment_name -> (min_frac, max_frac) of that segment
               that must receive a non-zero tier. E.g.:
               {"sleeping_dog": (0.0, 0.05), "persuadable": (0.30, 1.0)}
    min_roi  : if set, constrain total_profit >= min_roi * total_spend.
    solver_name : "CBC" (default) or "SCIP".
    time_limit_s : solver time limit in seconds.

    Returns
    -------
    dict with keys: method, assignment (n,), objective, spend, pct_of_budget,
                    status, solve_time.
    """
    t0 = time.time()
    if tiers is None:
        tiers = TIERS
    n, T = pi.shape
    assert T == len(tiers), "pi column count must match number of tiers"
    assert cost.shape == pi.shape, "pi and cost must have same shape"

    solver = pywraplp.Solver.CreateSolver(solver_name)
    if solver is None:
        solver = pywraplp.Solver.CreateSolver("SCIP")   # fallback
    solver.SetTimeLimit(time_limit_s * 1000)             # milliseconds

    # Binary decision variables x[i, d] = 1 iff customer i receives tier d
    x = [[solver.BoolVar(f"x_{i}_{d}") for d in range(T)] for i in range(n)]

    # Constraint 1: exactly one tier per customer (including decline d=0)
    for i in range(n):
        solver.Add(sum(x[i]) == 1)

    # Constraint 2: expected budget
    solver.Add(
        sum(cost[i, d] * x[i][d] for i in range(n) for d in range(T)) <= budget
    )

    # Constraint 3: per-segment quotas
    if quotas and segments is not None:
        seg_arr = np.asarray(segments)
        for seg_name, (lo_frac, hi_frac) in quotas.items():
            seg_idx = np.where(seg_arr == seg_name)[0]
            if len(seg_idx) == 0:
                continue
            n_seg = len(seg_idx)
            # Non-zero-tier assignment indicator for this segment (d > 0)
            seg_treated = [
                sum(x[i][d] for d in range(1, T))
                for i in seg_idx
            ]
            if lo_frac > 0:
                solver.Add(sum(seg_treated) >= lo_frac * n_seg)
            if hi_frac < 1:
                solver.Add(sum(seg_treated) <= hi_frac * n_seg)

    # Constraint 4: minimum ROI (total_profit >= min_roi * total_spend)
    if min_roi is not None:
        total_profit = sum(pi[i, d] * x[i][d] for i in range(n) for d in range(T))
        total_spend  = sum(cost[i, d] * x[i][d] for i in range(n) for d in range(T))
        solver.Add(total_profit >= min_roi * total_spend)

    # Objective: maximize total incremental profit
    solver.Maximize(
        sum(pi[i, d] * x[i][d] for i in range(n) for d in range(T))
    )

    status_code = solver.Solve()
    status_map  = {
        pywraplp.Solver.OPTIMAL:    "OPTIMAL",
        pywraplp.Solver.FEASIBLE:   "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED:  "UNBOUNDED",
        pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
    }
    status = status_map.get(status_code, "UNKNOWN")

    # Extract solution
    assignment = np.zeros(n, dtype=int)
    for i in range(n):
        for d in range(T):
            if x[i][d].solution_value() > 0.5:
                assignment[i] = d
                break

    spend  = float(sum(cost[i, assignment[i]] for i in range(n)))
    obj    = float(sum(pi[i, assignment[i]] for i in range(n)))

    return {
        "method":        "MILP (OR-Tools)",
        "assignment":    assignment,
        "tier_indices":  assignment,
        "objective":     obj,
        "spend":         spend,
        "pct_of_budget": float(spend / budget) if budget > 0 else 0.0,
        "status":        status,
        "solve_time":    float(time.time() - t0),
    }
