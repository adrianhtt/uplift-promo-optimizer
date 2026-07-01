"""Synthetic e-commerce promo-response dataset with known per-customer treatment
effects (CATE), confounded treatment assignment, and all four uplift segments.

The data-generating process (DGP) mirrors the structure of a production voucher
recommendation engine: customers differ in their baseline conversion probability
and their sensitivity to promotions, and historical treatment assignment is
correlated with covariates (marketing targeted lower-converting customers), so
naive diff-in-means understates the true average treatment effect.

Because the true CATE tau(x) = E[Y|T=1,x] - E[Y|T=0,x] is known for every
customer, we can measure estimation quality exactly (PEHE) and score allocation
policies on true, held-out incremental profit -- the same provability the sibling
repo achieves for the HVAC optimizer via the exhaustive-grid check.

Voucher tiers: $0 (decline), $5, $10, $15. The flagship binary contrast is
$10 vs $0 because it is the most common production tier.

Nothing here is derived from any real customer, transaction, or proprietary dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

TIERS: list[int] = [0, 5, 10, 15]   # voucher denominations ($)
FLAGSHIP: int = 10                    # binary-uplift flagship tier
SEGMENTS: list[str] = ["persuadable", "sure_thing", "lost_cause", "sleeping_dog"]

# Observed feature columns -- the only inputs fed to learners
COVARIATE_COLS: list[str] = [
    "recency", "frequency", "monetary", "tenure",
    "engagement", "discount_affinity", "margin_rate", "basket_value",
]
# Hidden truth columns -- evaluation only, never passed to any learner
TRUTH_COLS: list[str] = [
    "mu_0", "mu_5", "mu_10", "mu_15",
    "tau_10", "segment", "true_propensity", "margin",
]


def covariate_cols() -> list[str]:
    """Observed customer feature columns (the learner input space)."""
    return list(COVARIATE_COLS)


def generate(n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """Generate a synthetic promo-response dataset.

    Returns a DataFrame with observed columns (covariates + dose + converted)
    AND hidden truth columns (mu_*, tau_10, segment, true_propensity, margin).
    Callers must drop TRUTH_COLS before passing data to any learner.

    Parameters
    ----------
    n:
        Number of customers.
    seed:
        Controls sample randomness (covariate draws and observed outcome).
        A second fixed RNG (seed=1234) governs the true response-surface
        coefficients, keeping the response surface constant across seeds.
    """
    rng = np.random.default_rng(seed)
    phys = np.random.default_rng(1234)  # fixed: true response-surface coefficients

    # ------------------------------------------------------------------
    # 1. Segment assignment with explicit target proportions
    #    persuadable=25%, sure_thing=25%, lost_cause=35%, sleeping_dog=15%
    #    Sleeping-dogs are 15% so treat-all is provably wasteful.
    # ------------------------------------------------------------------
    seg_probs = [0.25, 0.25, 0.35, 0.15]
    segment = rng.choice(SEGMENTS, size=n, p=seg_probs)

    is_per  = segment == "persuadable"
    is_sure = segment == "sure_thing"
    is_lost = segment == "lost_cause"
    is_dog  = segment == "sleeping_dog"

    # ------------------------------------------------------------------
    # 2. Customer covariates (segment-aware so learners can discover segments)
    # ------------------------------------------------------------------
    # Engagement: persuadables score high (deal-seeking + active)
    engagement = np.where(is_per, rng.uniform(0.55, 1.0, n),
                 np.where(is_sure, rng.uniform(0.3,  0.9, n),
                 np.where(is_lost, rng.uniform(0.0,  0.45, n),
                          rng.uniform(0.25, 0.75, n))))  # sleeping-dog: moderate

    # Discount affinity: persuadables high, sleeping-dogs moderate, others lower
    discount_affinity = np.where(is_per, rng.uniform(0.6, 1.0, n),
                        np.where(is_sure, rng.uniform(0.1, 0.6, n),
                        np.where(is_lost, rng.uniform(0.0, 0.4, n),
                                 rng.uniform(0.3, 0.7, n))))  # sleeping-dog

    # Remaining covariates: largely segment-agnostic (add noise to identification)
    recency       = rng.uniform(1, 365, n)             # days since last purchase
    frequency     = rng.integers(1, 51, n).astype(float)    # orders in 12 months
    monetary      = rng.uniform(10, 500, n)            # avg order value ($)
    tenure        = rng.uniform(0, 120, n)             # months as customer
    margin_rate   = rng.uniform(0.2, 0.6, n)           # gross-margin fraction
    basket_value  = np.exp(rng.normal(3.8, 0.5, n))   # log-normal avg basket ($)
    margin        = basket_value * margin_rate          # $ gross margin per conversion

    # ------------------------------------------------------------------
    # 3. True response surface (fixed "physics" RNG -- invariant across seeds)
    # ------------------------------------------------------------------
    # Segment-specific intercept shift and treatment-sensitivity coefficient.
    # These are the latent parameters that define the four uplift archetypes:
    #   persuadable  -- low baseline, strong positive response to voucher
    #   sure_thing   -- high baseline, negligible marginal response
    #   lost_cause   -- very low baseline, negligible response
    #   sleeping_dog -- medium baseline, NEGATIVE response (deal-hunting / cannibalization)
    BASE_SHIFT = {"persuadable": -0.9, "sure_thing": 2.0, "lost_cause": -2.6, "sleeping_dog": -0.2}
    LIFT_COEF  = {"persuadable":  1.4, "sure_thing": 0.07, "lost_cause": 0.04, "sleeping_dog": -0.9}

    base_shift  = np.array([BASE_SHIFT[s] for s in segment])
    lift_coef   = np.array([LIFT_COEF[s]  for s in segment])

    # Covariate-driven variation within each segment (allows learners to pick up signals)
    w = {
        "eng": float(phys.uniform(0.3, 0.6)),
        "frq": float(phys.uniform(0.1, 0.3)),
        "ten": float(phys.uniform(0.05, 0.2)),
        "rec": float(phys.uniform(0.05, 0.2)),
    }
    base_logit = (
        w["eng"] * (engagement - 0.5)
        + w["frq"] * (frequency / 50.0 - 0.5)
        + w["ten"] * (tenure / 120.0 - 0.5)
        - w["rec"] * (recency / 365.0 - 0.5)
        + base_shift
    )

    # Per-tier conversion probability: sigmoid of (base + lift * dose_shape)
    # shape(d) = sqrt(d/15): concave, increasing -- diminishing returns from larger vouchers
    def _mu(d: int) -> np.ndarray:
        s = np.sqrt(d / 15.0) if d > 0 else 0.0
        return expit(base_logit + lift_coef * s)

    mu = {d: _mu(d) for d in TIERS}
    tau_10 = mu[10] - mu[0]   # flagship CATE (KNOWN ground truth)

    # ------------------------------------------------------------------
    # 4. Confounded treatment assignment
    #    Low-baseline customers are MORE likely to be treated (marketing targeted
    #    at-risk buyers) -> naive diff-in-means UNDERSTATES the true ATE.
    # ------------------------------------------------------------------
    prop_logit = (
        -1.5 * base_logit             # low baseline -> more likely treated
        + 0.5 * discount_affinity     # deal-seekers targeted more
        + rng.normal(0, 0.4, n)      # noise
        - 0.1                          # intercept (~45% overall treatment rate)
    )
    propensity = np.clip(expit(prop_logit), 0.05, 0.95)
    treated = rng.random(n) < propensity

    # Treated customers receive a randomly-chosen non-zero tier; control -> $0
    dose = np.zeros(n, dtype=float)
    n_treated = int(treated.sum())
    dose[treated] = rng.choice([5, 10, 15], size=n_treated).astype(float)

    # Observed conversion (Bernoulli draw at the assigned tier)
    converted_prob = np.where(dose == 0, mu[0],
                     np.where(dose == 5, mu[5],
                     np.where(dose == 10, mu[10], mu[15])))
    converted = (rng.random(n) < converted_prob).astype(int)

    # ------------------------------------------------------------------
    # 5. Assemble DataFrame: observed columns first, then hidden truth
    # ------------------------------------------------------------------
    return pd.DataFrame({
        # Observed covariates (learner inputs)
        "recency":          recency,
        "frequency":        frequency,
        "monetary":         monetary,
        "tenure":           tenure,
        "engagement":       engagement,
        "discount_affinity": discount_affinity,
        "margin_rate":      margin_rate,
        "basket_value":     basket_value,
        # Observed treatment and outcome
        "dose":             dose,
        "converted":        converted,
        # Hidden truth -- evaluation only
        "mu_0":             mu[0],
        "mu_5":             mu[5],
        "mu_10":            mu[10],
        "mu_15":            mu[15],
        "tau_10":           tau_10,
        "segment":          segment,
        "true_propensity":  propensity,
        "margin":           margin,
    })
