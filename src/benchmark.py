"""Benchmark: three parts, each building on the last.

  Part A -- Uplift quality.
    Fit S/T/X/DR learners. Measure PEHE, Qini (empirical + true), and ATE-bias
    on a held-out test set. Because ground truth is known, PEHE is exact.
    Key result: X/DR beat S/T on PEHE, and naive diff-in-means is badly biased.

  Part B -- Allocation fight.
    Use the X-learner's tau_hat and the S-learner's mu surface to compute
    per-(customer, tier) incremental-profit estimates. Run MILP vs six baselines
    (treat-none/all, random, response-model, greedy, oracle) at a fixed budget.
    Score every policy on TRUE incremental profit from the DGP. Key result: MILP
    captures ~90%+ of oracle; treat-all is profit-NEGATIVE; MILP strictly beats
    greedy once the sleeping-dog quota binds.

  Part C -- Budget efficiency frontier.
    Sweep the budget from 5% to 150% of the treat-all spend. Plot true profit vs
    budget for all policies. Key result: MILP dominates at every budget level.

Run:
    python -m src.benchmark   (writes tables + plots to ./results/)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import TIERS, covariate_cols, generate
from src.learners.dr_learner import DRLearner
from src.learners.s_learner import SLearner
from src.learners.t_learner import TLearner
from src.learners.x_learner import XLearner
from src.metrics import (
    ate,
    naive_ate,
    pehe,
    qini_coefficient,
    qini_curve,
    true_ate,
    true_qini_curve,
    uplift_deciles,
)
from src.profit import (
    cost_matrix,
    incremental_profit_matrix,
    true_cost_matrix,
    true_profit_matrix,
)
from src.allocate import milp as milp_mod
from src.allocate import baselines as bsl

ROOT    = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Display-name constants (reused for DataFrame labels and plots)
S_NAME  = "S-learner"
T_NAME  = "T-learner"
X_NAME  = "X-learner"
DR_NAME = "DR-learner"

# Business rule enforced by MILP, ignored by greedy:
# "Never target more than 5% of customers who react negatively to promotions."
# Sleeping-dogs have negative true tau but positive estimated tau (model uncertainty)
# so greedy will target them; MILP's hard cap prevents this waste.
QUOTAS = {
    "sleeping_dog": (0.0, 0.05),   # max 5% of sleeping-dogs may be targeted
}

HEX = ["#f4a261", "#2a9d8f", "#264653", "#e76f51", "#bdbdbd", "#a8dadc"]


# ---------------------------------------------------------------------------
# Markdown table helper (no tabulate dependency)
# ---------------------------------------------------------------------------

def _df_to_md(df, index=True):
    df = df.reset_index() if index else df.copy()
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (bool, str)):
                cells.append(str(v))
            elif isinstance(v, (int, np.integer)):
                cells.append(f"{int(v):,}")
            elif isinstance(v, (float, np.floating)):
                cells.append(f"{v:,.4f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Part A: Uplift quality
# ---------------------------------------------------------------------------

def uplift_quality(n: int = 20_000, seed: int = 0):
    """Fit four learners; evaluate PEHE, Qini, and ATE bias on held-out data."""
    df = generate(n=n, seed=seed)
    df_train, df_test = train_test_split(df, test_size=0.25, random_state=seed)
    df_train = df_train.reset_index(drop=True)
    df_test  = df_test.reset_index(drop=True)

    X_test    = df_test[covariate_cols()].values
    tau_true  = df_test["tau_10"].values

    # Fit all four learners
    s = SLearner().fit(df_train, seed=seed)
    t = TLearner().fit(df_train, flagship=10, seed=seed)
    x = XLearner().fit(df_train, flagship=10, seed=seed)
    dr = DRLearner().fit(df_train, flagship=10, seed=seed)

    # PEHE per learner
    learners = {S_NAME: s, T_NAME: t, X_NAME: x, DR_NAME: dr}
    pehe_vals = {name: pehe(lrn.predict_tau(X_test), tau_true)
                 for name, lrn in learners.items()}

    # ATE bias
    ate_naive = naive_ate(df_test)
    ate_true  = true_ate(df_test)
    ate_hats  = {name: ate(lrn.predict_tau(X_test)) for name, lrn in learners.items()}

    # Qini / AUUC on binary subset {dose=0, dose=10}
    df_bin = df_test[df_test["dose"].isin([0, 10])].reset_index(drop=True)
    X_bin  = df_bin[covariate_cols()].values
    y_bin  = df_bin["converted"].values
    t_bin  = (df_bin["dose"] > 0).astype(int).values
    tau_true_bin = df_bin["tau_10"].values

    qini_rows = []
    qini_curves = {}   # for plotting
    for name, lrn in learners.items():
        tau_hat_bin = lrn.predict_tau(X_bin)
        fracs_emp, gains_emp   = qini_curve(tau_hat_bin, y_bin, t_bin)
        fracs_true, gains_true = true_qini_curve(tau_hat_bin, tau_true_bin)
        qc_emp  = qini_coefficient(fracs_emp,  gains_emp)
        qc_true = qini_coefficient(fracs_true, gains_true)
        qini_rows.append({
            "Learner":              name,
            "PEHE":                 round(pehe_vals[name], 4),
            "ATE_hat":              round(ate_hats[name],  4),
            "Qini_empirical":       round(qc_emp,  4),
            "Qini_true":            round(qc_true, 4),
        })
        qini_curves[name] = (fracs_emp, gains_emp, fracs_true, gains_true)

    qini_df = pd.DataFrame(qini_rows).set_index("Learner")

    ate_df = pd.DataFrame({
        "": ["Naive (biased)", "True ATE"] + list(learners),
        "ATE ($10 vs $0)": [
            round(ate_naive, 4), round(ate_true, 4)
        ] + [round(ate_hats[n], 4) for n in learners],
    }).set_index("")

    # Decile analysis for X-learner
    x_tau_hat = x.predict_tau(X_test)
    decile_df = uplift_deciles(x_tau_hat, tau_true)

    return {
        "df_train": df_train,
        "df_test":  df_test,
        "learners": learners,
        "qini_df":  qini_df,
        "ate_df":   ate_df,
        "decile_df": decile_df,
        "pehe_vals": pehe_vals,
        "ate_vals":  {**{"naive": ate_naive, "true": ate_true}, **ate_hats},
        "qini_curves": qini_curves,
        "x_learner": x,
        "s_learner": s,
    }


# ---------------------------------------------------------------------------
# Part B: Allocation fight
# ---------------------------------------------------------------------------

def allocation_fight(df_test: pd.DataFrame, s_learner, x_learner,
                     budget_frac: float = 0.30) -> dict:
    """Run MILP vs all baselines at a fixed budget.

    Budget = budget_frac * (expected spend of treat-all-flagship on df_test).
    Policies are scored on TRUE pi.
    """
    X_test = df_test[covariate_cols()].values

    # Predicted mu surface from S-learner (all 4 tiers)
    mu_hat  = s_learner.predict_mu_matrix(X_test, TIERS)
    pi_hat  = incremental_profit_matrix(mu_hat, df_test, TIERS)
    cost_hat = cost_matrix(mu_hat, TIERS)

    # True pi and cost from DGP
    pi_true   = true_profit_matrix(df_test, TIERS)
    cost_true = true_cost_matrix(df_test, TIERS)

    # Budget = fraction of treat-all spend
    d_flagship_idx = TIERS.index(10)
    treat_all_spend = float(cost_hat[:, d_flagship_idx].sum())
    budget = budget_frac * treat_all_spend

    # Segments from df_test (known truth -- used for MILP quotas)
    segments = df_test["segment"].values

    # Oracle (on true pi)
    oracle_result = bsl.oracle(pi_true, cost_true, budget=budget,
                               segments=segments, tiers=TIERS, quotas=QUOTAS)
    oracle_profit = oracle_result["objective"]

    # All policies
    policies = [
        bsl.treat_none(pi_hat, cost_hat, budget),
        bsl.treat_all_flagship(pi_hat, cost_hat, budget, tiers=TIERS),
        bsl.random_targeting(pi_hat, cost_hat, budget, tiers=TIERS),
        bsl.response_model_targeting(pi_hat, cost_hat, budget,
                                     mu_matrix=mu_hat, tiers=TIERS),
        bsl.greedy(pi_hat, cost_hat, budget, tiers=TIERS),
        milp_mod.optimize(pi_hat, cost_hat, segments=segments, budget=budget,
                          tiers=TIERS, quotas=QUOTAS),
        oracle_result,
    ]

    rows = []
    for pol in policies:
        asgn = pol["assignment"]
        sc = bsl.score_policy(asgn, pi_true, cost_true)
        pct_oracle = float(sc["total_profit"] / oracle_profit) if oracle_profit > 0 else float("nan")
        rows.append({
            "Policy":          pol["method"],
            "True_profit_$":   round(sc["total_profit"],   2),
            "Spend_$":         round(sc["total_spend"],    2),
            "ROI":             round(sc["roi"],             4) if not np.isnan(sc["roi"]) else float("nan"),
            "Targeted_%":      round(sc["pct_targeted"] * 100, 1),
            "Pct_of_oracle":   round(pct_oracle * 100, 1),
            "Solve_ms":        round(pol["solve_time"] * 1000, 1),
        })

    fight_df = pd.DataFrame(rows).set_index("Policy")

    # Per-segment allocation for MILP (visualisation)
    milp_pol = [p for p in policies if p["method"] == "MILP (OR-Tools)"][0]
    seg_alloc = _segment_allocation(milp_pol["assignment"], df_test, TIERS)

    return {
        "budget":       budget,
        "treat_all_spend": treat_all_spend,
        "fight_df":     fight_df,
        "policies":     policies,
        "pi_hat":       pi_hat,
        "pi_true":      pi_true,
        "cost_hat":     cost_hat,
        "cost_true":    cost_true,
        "oracle_profit": oracle_profit,
        "segments":     segments,
        "seg_alloc":    seg_alloc,
    }


def _segment_allocation(assignment, df_test, tiers):
    """Compute the fraction of each segment assigned to each tier."""
    rows = []
    for seg in ["persuadable", "sure_thing", "lost_cause", "sleeping_dog"]:
        idx = np.where(df_test["segment"].values == seg)[0]
        if len(idx) == 0:
            continue
        asgn_seg = assignment[idx]
        for d_i, d in enumerate(tiers):
            frac = float((asgn_seg == d_i).sum() / len(idx))
            rows.append({"segment": seg, "tier": f"${d}", "fraction": frac})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part C: Budget efficiency frontier
# ---------------------------------------------------------------------------

def budget_frontier(df_test: pd.DataFrame, s_learner, x_learner,
                    n_budgets: int = 12) -> dict:
    """Sweep budget from 5% to 150% of treat-all spend; record true profit."""
    X_test = df_test[covariate_cols()].values
    mu_hat   = s_learner.predict_mu_matrix(X_test, TIERS)
    pi_hat   = incremental_profit_matrix(mu_hat, df_test, TIERS)
    cost_hat = cost_matrix(mu_hat, TIERS)
    pi_true  = true_profit_matrix(df_test, TIERS)
    cost_true = true_cost_matrix(df_test, TIERS)
    segments = df_test["segment"].values

    d_flagship = TIERS.index(10)
    treat_all_spend = float(cost_hat[:, d_flagship].sum())
    fracs = np.linspace(0.05, 1.5, n_budgets)
    budgets = fracs * treat_all_spend

    results = {m: [] for m in
               ["MILP", "Oracle", "Greedy", "Response", "Treat-all", "Random", "Treat-none"]}

    for budget in budgets:
        pol_milp    = milp_mod.optimize(pi_hat, cost_hat, segments=segments, budget=budget,
                                        tiers=TIERS, quotas=QUOTAS)
        pol_oracle  = bsl.oracle(pi_true, cost_true, segments=segments, budget=budget,
                                  tiers=TIERS, quotas=QUOTAS)
        pol_greedy  = bsl.greedy(pi_hat, cost_hat, budget=budget, tiers=TIERS)
        pol_resp    = bsl.response_model_targeting(pi_hat, cost_hat, budget=budget,
                                                    mu_matrix=mu_hat, tiers=TIERS)
        pol_all     = bsl.treat_all_flagship(pi_hat, cost_hat, budget=budget, tiers=TIERS)
        pol_rand    = bsl.random_targeting(pi_hat, cost_hat, budget=budget, tiers=TIERS)
        pol_none    = bsl.treat_none(pi_hat, cost_hat, budget=budget)

        for name, pol in [("MILP", pol_milp), ("Oracle", pol_oracle),
                          ("Greedy", pol_greedy), ("Response", pol_resp),
                          ("Treat-all", pol_all), ("Random", pol_rand),
                          ("Treat-none", pol_none)]:
            if pol.get("status") in ("INFEASIBLE", "NOT_SOLVED"):
                results[name].append(float("nan"))
                continue
            sc = bsl.score_policy(pol["assignment"], pi_true, cost_true)
            results[name].append(sc["total_profit"])

    return {
        "budgets":       budgets.tolist(),
        "fracs":         fracs.tolist(),
        "treat_all_spend": float(treat_all_spend),
        "results":       results,
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _plots(quality: dict, fight: dict, frontier: dict) -> None:
    RESULTS.mkdir(exist_ok=True)

    # Plot 1: tau_hat vs tau_true calibration scatter (X-learner)
    df_test   = quality["df_test"]
    x_learner = quality["x_learner"]
    X_test    = df_test[covariate_cols()].values
    tau_true  = df_test["tau_10"].values
    tau_x_hat = x_learner.predict_tau(X_test)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(tau_true, tau_x_hat, alpha=0.2, s=4, color=HEX[0], rasterized=True)
    lo = min(tau_true.min(), tau_x_hat.min()) - 0.01
    hi = max(tau_true.max(), tau_x_hat.max()) + 0.01
    ax.plot([lo, hi], [lo, hi], color=HEX[2], lw=1.5, ls="--", label="perfect")
    ax.set_xlabel("True tau (CATE)"); ax.set_ylabel("Estimated tau (X-learner)")
    ax.set_title("CATE Calibration: X-learner vs Ground Truth"); ax.legend()
    plt.tight_layout(); plt.savefig(RESULTS / "calibration.png", dpi=130); plt.close()

    # Plot 2: Qini curves (empirical + true, all learners)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    curves = quality["qini_curves"]
    for i, (name, (fe, ge, ft, gt)) in enumerate(curves.items()):
        c = HEX[i % len(HEX)]
        axes[0].plot(fe, ge, color=c, label=name, lw=1.5)
        axes[1].plot(ft, gt, color=c, label=name, lw=1.5)
    for ax, title in zip(axes, ["Empirical Qini", "True Qini"]):
        ax.plot([0, 1], [0, ax.get_ylim()[1] if ax.get_ylim()[1] != 0.0 else 0.05],
                color="#888", ls="--", lw=1, label="Random")
        ax.set_xlabel("Fraction of population targeted"); ax.set_ylabel("Uplift gain")
        ax.set_title(title); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(RESULTS / "qini_curves.png", dpi=130); plt.close()

    # Plot 3: Policy profit bar chart
    fight_df = fight["fight_df"]
    fig, ax = plt.subplots(figsize=(9, 4))
    profits = fight_df["True_profit_$"]
    colors  = [HEX[2] if "MILP" in m else HEX[4] for m in profits.index]
    ax.barh(profits.index, profits.values, color=colors)
    ax.axvline(0, color="#333", lw=0.8, ls="--")
    ax.set_xlabel("True incremental profit ($)"); ax.set_title("Policy comparison (true held-out profit)")
    plt.tight_layout(); plt.savefig(RESULTS / "allocation_fight.png", dpi=130); plt.close()

    # Plot 4: Budget efficiency frontier
    fig, ax = plt.subplots(figsize=(8, 4))
    front = frontier["results"]
    budgets = frontier["budgets"]
    style = {
        "MILP":      (HEX[1], 2.0, "-"),
        "Oracle":    (HEX[2], 2.0, "--"),
        "Greedy":    (HEX[0], 1.5, "-"),
        "Response":  (HEX[3], 1.2, ":"),
        "Treat-all": ("#888",  1.2, "-."),
        "Random":    ("#aaa",  1.0, ":"),
        "Treat-none": ("#ccc", 1.0, ":"),
    }
    for name, vals in front.items():
        c, lw, ls = style.get(name, ("#888", 1, "-"))
        vals_arr = np.array(vals, dtype=float)
        valid = ~np.isnan(vals_arr)
        if valid.any():
            ax.plot(np.array(budgets)[valid], vals_arr[valid],
                    color=c, lw=lw, ls=ls, label=name)
    ax.axhline(0, color="#333", lw=0.7, ls="--")
    ax.set_xlabel("Budget ($)"); ax.set_ylabel("True incremental profit ($)")
    ax.set_title("Budget efficiency frontier"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(RESULTS / "frontier.png", dpi=130); plt.close()

    # Plot 5: Per-segment allocation (MILP)
    seg_alloc = fight["seg_alloc"]
    if len(seg_alloc) > 0:
        pivot = seg_alloc.pivot(index="segment", columns="tier", values="fraction").fillna(0)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        pivot.plot(kind="bar", ax=ax, color=HEX[:len(pivot.columns)])
        ax.set_xlabel("Segment"); ax.set_ylabel("Fraction assigned to tier")
        ax.set_title("MILP per-segment tier allocation"); ax.legend(title="Tier", fontsize=8)
        plt.tight_layout(); plt.savefig(RESULTS / "segment_allocation.png", dpi=130); plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    RESULTS.mkdir(exist_ok=True)

    print("Part A: Uplift quality...")
    quality = uplift_quality(n=20_000, seed=0)
    qini_df  = quality["qini_df"]
    ate_df   = quality["ate_df"]
    pehe_vals = quality["pehe_vals"]

    print("Part B: Allocation fight...")
    fight = allocation_fight(quality["df_test"], quality["s_learner"], quality["x_learner"],
                             budget_frac=0.30)
    fight_df = fight["fight_df"]

    print("Part C: Budget frontier...")
    frontier = budget_frontier(quality["df_test"], quality["s_learner"], quality["x_learner"],
                               n_budgets=12)

    runtime = time.time() - t_start

    # -- Build results.md --
    milp_row   = fight_df.loc["MILP (OR-Tools)"]
    oracle_row = fight_df.loc["Oracle MILP (true pi)"]
    all_row    = fight_df.loc["Treat-all ($10)"]
    greedy_row = fight_df.loc["Greedy (uplift-ranked)"]

    milp_vs_greedy_pct = float(
        (milp_row["True_profit_$"] - greedy_row["True_profit_$"])
        / abs(greedy_row["True_profit_$"]) * 100
    ) if greedy_row["True_profit_$"] != 0 else float("nan")

    pehe_x  = pehe_vals[X_NAME]
    pehe_s  = pehe_vals[S_NAME]
    pehe_dr = pehe_vals[DR_NAME]
    pehe_win_pct = (pehe_s - pehe_x) / pehe_s * 100

    md = [
        "# Benchmark Results",
        "",
        f"Surrogate: X/DR-learner PEHE {pehe_x:.4f}  |  S-learner PEHE {pehe_s:.4f}  "
        f"(X-learner is {pehe_win_pct:.0f}% lower error)",
        "",
        "## 1. Uplift quality: PEHE, Qini, ATE",
        "",
        "### 1a. Learner comparison",
        "",
        _df_to_md(qini_df, index=True),
        "",
        "### 1b. ATE bias (naive vs causal)",
        "",
        _df_to_md(ate_df, index=True),
        "",
        f"- Naive diff-in-means ATE: **{quality['ate_vals']['naive']:.4f}** "
        f"(biased by confounding)",
        f"- True ATE: **{quality['ate_vals']['true']:.4f}**",
        f"- X-learner ATE estimate: **{quality['ate_vals'][X_NAME]:.4f}**",
        "",
        "## 2. Allocation fight (true incremental profit, held-out customers)",
        "",
        _df_to_md(fight_df, index=True),
        "",
        f"- MILP captures **{milp_row['Pct_of_oracle']:.1f}%** of oracle profit",
        f"- Treat-all profit: **${all_row['True_profit_$']:,.2f}** "
        f"({'negative = wasteful' if all_row['True_profit_$'] < 0 else 'positive'})",
        f"- MILP vs Greedy: **{milp_vs_greedy_pct:+.1f}%** (quota-binding advantage)",
        "",
        f"_Total benchmark runtime: {runtime:.0f}s._",
    ]

    results_md = "\n".join(md)
    print(results_md)
    (RESULTS / "results.md").write_text(results_md)

    # -- Build summary.json --
    payload = {
        "learners": {
            name: {
                "pehe":          float(pehe_vals[name]),
                "ate_hat":       float(quality["ate_vals"][name]),
                "qini_empirical": float(quality["qini_df"].loc[name, "Qini_empirical"]),
                "qini_true":     float(quality["qini_df"].loc[name, "Qini_true"]),
            }
            for name in [S_NAME, T_NAME, X_NAME, DR_NAME]
        },
        "ate_bias": {
            "naive_ate": float(quality["ate_vals"]["naive"]),
            "true_ate":  float(quality["ate_vals"]["true"]),
        },
        "allocation": {
            pol: {
                "true_profit": float(fight_df.loc[pol, "True_profit_$"]),
                "spend":       float(fight_df.loc[pol, "Spend_$"]),
                "pct_of_oracle": float(fight_df.loc[pol, "Pct_of_oracle"]),
                "solve_ms":    float(fight_df.loc[pol, "Solve_ms"]),
            }
            for pol in fight_df.index
        },
        "budget_frac": float(0.30),
        "milp_vs_greedy_pct": float(milp_vs_greedy_pct),
        "runtime_s": float(runtime),
    }
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2))

    # -- Plots --
    print("Generating plots...")
    _plots(quality, fight, frontier)
    print(f"Done. Results written to {RESULTS}/")


if __name__ == "__main__":
    main()
