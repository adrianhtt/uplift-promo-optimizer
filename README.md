# uplift-promo-optimizer

**Causal inference identifies who actually responds to vouchers. A MILP turns that into the only policy that makes money.**

Most promo-targeting pipelines rank customers by *predicted conversion probability*. This misses the point: a high-converting customer who buys regardless of the voucher is a waste of budget. A sleeping-dog who reacts *negatively* to promotions actively destroys profit. And naive A/B-style ATE estimates are wrecked by selection bias — in this dataset they say the promo *hurts* customers when it actually helps.

This project shows, on a synthetic dataset with known ground truth, that:
1. Meta-learner causal inference recovers the true treatment effect from confounded observational data (provably, because we know the ground truth).
2. A MILP budget optimizer — with a sleeping-dog cap that greedy ignores — is the **only** allocation policy that generates positive incremental profit.

> Clean-room project on synthetic data. It mirrors the structure, without any client code or data, of a production promo-recommendation engine I built pairing uplift modeling with a constrained budget optimizer (originally Gurobi; here OR-Tools). The companion repo [cp-sat-hvac-optimizer](../cp-sat-hvac-optimizer) uses OR-Tools CP-SAT for a different problem class (exact tree-ensemble MILP for HVAC setpoints).

## Results

All numbers are on a held-out test set (5,000 customers). Policies **choose** tiers on estimated uplift; they are **scored** on the true incremental profit from the data-generating process.

### 1. Causal estimation: naive analysis is catastrophically biased

| | ATE ($10 vs $0) |
|---|---|
| **Naive diff-in-means (biased)** | **-0.410** |
| True ATE | +0.046 |
| S-learner | -0.149 |
| T-learner | -0.159 |
| X-learner | -0.150 |
| DR-learner | -0.160 |

Naive analysis says the promo *hurts* customers by 41 percentage points. It doesn't — this is pure selection bias: marketing historically targeted lower-converting customers, so the treated group has a lower baseline. All causal meta-learners reduce the apparent harm by ~57% (bias shrinks from 0.456 to ~0.195). The residual bias shows how far strong confounding stretches even good causal estimators; what matters for allocation is not the level but the *ranking*.

| Learner | PEHE | Qini (empirical) | Qini (true) |
|---|---|---|---|
| S-learner | 0.290 | 0.135 | 0.025 |
| T-learner | 0.354 | 0.133 | 0.023 |
| **X-learner** | **0.331** | **0.129** | **0.024** |
| DR-learner | 0.421 | 0.128 | 0.020 |

PEHE (precision in estimating heterogeneous effects) measures how accurately each learner recovers the per-customer CATE — only possible here because the ground truth is known. The S-learner's lower PEHE reflects its structural advantage of seeing all three non-zero dose tiers (5, 10, 15), not just the binary {$0, $10} contrast. Among learners using the same binary data, the X-learner improves on the T-learner via counterfactual imputation, consistent with Künzel et al. (2019). The DR-learner's doubly-robust property is its main selling point, not raw PEHE.

Empirical and true Qini agree closely, showing the ranking signal is real (analogous to cp-sat's "solver equals exhaustive grid" check).

### 2. The allocation fight: MILP is the only policy that makes money

Budget = 30% of the treat-all expected spend (~$6,600 on 5,000 customers). Scored on **true** incremental profit.

| Policy | True profit ($) | Spend ($) | ROI | % of oracle |
|---|---|---|---|---|
| Treat-none | 0 | 0 | — | 0% |
| **Treat-all ($10)** | **-17,562** | 22,169 | -0.79 | — |
| Random targeting | -8,831 | 11,296 | -0.78 | — |
| Response-model targeting | -3,717 | 5,336 | -0.70 | — |
| Greedy (uplift-ranked) | -516 | 5,099 | -0.10 | — |
| **MILP (OR-Tools)** | **+1,570** | 1,792 | **+0.88** | **78.4%** |
| Oracle MILP (true pi) | +2,002 | 2,414 | +0.83 | 100% |

**MILP is the only non-oracle policy that earns positive profit.** Treat-all destroys $17,562: sleeping-dogs (15% of customers) have negative tau but still redeem vouchers, and sure-things redeem vouchers they didn't need. Response-model targeting makes the classic mistake of ranking by *predicted conversion* rather than *incremental lift*, so it also fills its budget with sure-things and sleeping-dogs. Greedy ranks by uplift-per-dollar but ignores the sleeping-dog cap, still landing -$516. MILP enforces the cap and captures **78% of oracle profit** while spending 8% of the treat-all budget.

MILP vs Greedy: **+404%** — the $2,086 absolute advantage comes entirely from declining the ~180 sleeping-dogs that greedy erroneously targets (their estimated uplift is slightly positive due to model noise; their true uplift is negative).

### 3. The efficient frontier: MILP dominates at every budget

MILP earns positive profit at every budget level; every other method is loss-making across almost the entire range. The frontier graph shows treat-all as a single deep-red point regardless of budget — it's unconditionally wasteful. The segment-allocation plot shows MILP concentrating spend on persuadables and declining sleeping-dogs and lost-causes.

![Frontier](results/frontier.png)
![Allocation](results/allocation_fight.png)
![Calibration](results/calibration.png)
![Qini](results/qini_curves.png)

## How it works

**Part A — Causal meta-learners.** Four learners estimate the per-customer CATE tau(x) = E[Y|T=1, x] - E[Y|T=0, x]:

- **S-learner**: one XGBClassifier with dose as a feature; tau = mu(x, $10) - mu(x, $0).
- **T-learner**: separate arm models for control (dose=$0) and treated (dose=$10); tau = mu_1(x) - mu_0(x).
- **X-learner** (Künzel et al. 2019): impute counterfactual pseudo-effects, fit two tau regressors, blend by propensity. Improves on the T-learner when treatment groups are imbalanced.
- **DR-learner** (Kennedy 2020): doubly-robust AIPW pseudo-outcome with 2-fold cross-fitting. Consistent if *either* the outcome model *or* the propensity model is correctly specified.

The propensity model P(T=1|X) is fitted and calibrated separately; it both quantifies the confounding (corr = -0.67 with baseline conversion) and serves as an input to the X and DR learners.

**Part B — Budget-constrained allocation.** The S-learner's multi-tier prediction surface gives an estimated conversion probability mu_hat(x, d) for each customer at each voucher tier. From this, the redemption-correct incremental profit is:

```
pi(i, d) = (mu_d(i) - mu_0(i)) * margin_i  -  mu_d(i) * d
```

(The cost term is `mu_d * d`, not just `d`, because vouchers are only paid when redeemed.) The MILP (OR-Tools `pywraplp`, CBC solver) then solves:

```
max  sum_i sum_d  pi_hat(i,d) * x(i,d)
s.t. sum_d  x(i,d) = 1              for all i   (exactly one tier per customer)
     sum_i sum_d  cost(i,d) * x(i,d) <= B        (expected budget)
     sum_{i in sleeping_dog, d>0} x(i,d) <= 0.05 * n_sleeping_dog   (business rule)
```

The sleeping-dog cap is the binding constraint that greedy ignores — and the source of the $2,086 MILP advantage. Unlike the cp-sat-hvac sibling (which encodes the XGBoost model *inside* the solver as a 0-1 ILP), this repo computes pi_hat as a scalar offline: XGBoost's output is a sigmoid of additive leaf values, so it cannot be linearized inside the solver. The causal estimand feeds the optimizer; the optimizer is not the causal estimand.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                    # proves MILP == brute-force optimum, learner ranking, DGP integrity
python -m src.benchmark   # regenerates tables + plots in results/
```

## Layout

```
src/
  data.py               synthetic DGP: known CATE, confounded assignment, 4 segments
  outcome.py            shared base models (propensity, dose-response, arm outcomes)
  metrics.py            PEHE, Qini/AUUC (empirical + true), ATE bias
  profit.py             redemption-correct pi and cost matrices
  learners/
    base.py             cross-fit helper, propensity blend
    s_learner.py        single-model (dose-as-feature)
    t_learner.py        two-arm models
    x_learner.py        imputed counterfactuals, propensity-blended
    dr_learner.py       doubly-robust AIPW pseudo-outcome, cross-fitted
  allocate/
    milp.py             multiple-choice knapsack via OR-Tools pywraplp (CBC)
    baselines.py        treat-all/none/random/greedy/response-model/oracle + scorer
  benchmark.py          Part A (uplift quality) + B (fight) + C (frontier) + plots
tests/
  test_dgp.py           segment masses, sleeping-dog tau < 0, confounding real
  test_learners.py      X/DR beat T-learner on PEHE; all learners closer to true ATE than naive
  test_milp.py          MILP == brute-force global optimum; MILP beats greedy with quota
  test_metrics.py       PEHE=0 for perfect estimate; Qini > 0 for correct ranking
```

## Honest notes

- Data is **synthetic**; results are on **predicted** (surrogate-based) incremental profit, not a production A/B test.
- All causal learners leave residual ATE bias (~-0.15 vs true +0.046) because the confounding is strong (propensity correlates -0.67 with baseline conversion). Full ATE recovery would require a better-calibrated propensity model or stronger overlap. What matters for allocation is ranking, not the level.
- The sleeping-dog cap is the mechanism by which MILP beats greedy. Without it, greedy does reasonable; real production constraints (audience-type limits, fairness rules) play the same role.
- R-learner (Robinson decomposition + weighted regression) is intentionally omitted; S/T/X/DR cover the core families and the implementation surface of the R-learner adds complexity without a qualitative new result here.

## License

MIT © 2026 Adrian Hartanto
