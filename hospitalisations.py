"""
Hospitalisation estimation for the RSV model.

The transmission model produces weekly recoveries. 
This module converts those recoveries into estimated hospitalisations.

Each recovered individual is assumed to be hospitalised independently
with a probability that depends on their age group and on the
treatment they received (treatment reduces the hospitalisation risk).
The conversion is a single vectorised binomial draw.
"""

import numpy as np


def compute_weekly_hospitalizations(
    weekly_recovered: np.ndarray,
    p_h_i: np.ndarray,
    k: np.ndarray,
    rng: np.random.Generator = None
) -> np.ndarray:
    """Estimate weekly hospitalisations from weekly recoveries.

    Each recovered individual is hospitalised independently with a
    per-cell probability p_h_i[age] * k[treatment] (clipped to
    [0, 1]). Hospitalisations are drawn from a binomial in a
    single vectorised call, broadcast over the weekly axis.

    Parameters
    ----------
    weekly_recovered : np.ndarray
        Weekly new recoveries, shape
        (n_weeks, n_age_groups, n_immunity, n_treatments).
        The immunity axis is summed out internally.
    p_h_i : np.ndarray of shape (n_age_groups,)
        Age-specific baseline hospitalisation probabilities.
    k : np.ndarray of shape (n_treatments,) or None
        Treatment effect modifiers on the hospitalisation risk
        (e.g. 1 - VE_hosp for treated layers, 1 for the
        untreated layer). If None, defaults to ones (no effect).
    rng : np.random.Generator, optional
        Random number generator. 

    Returns
    -------
    np.ndarray of shape (n_weeks, n_age_groups, n_treatments)
        Estimated weekly hospitalisations.
    """
    # --- Step 0: setup ---
    weekly_rec_agg = weekly_recovered.sum(axis=2)  # (n_weeks, n_age, n_trt)
    n_weeks, n_age, n_trt = weekly_rec_agg.shape

    if k is None:
        k = np.ones(n_trt)

    # --- Step 1: hospitalization probabilities ---
    phik = np.outer(p_h_i, k)              # (n_age, n_trt)
    phik_clipped = np.clip(phik, 0.0, 1.0) # ensure valid probs

    # broadcast to shape (n_weeks, n_age, n_trt)
    p_broadcast = np.broadcast_to(phik_clipped, (n_weeks, n_age, n_trt))

    # --- Step 2: RNG setup ---
    if rng is None:
        rng = np.random.default_rng()

    # --- Step 3: vectorized binomial sampling ---
    estimated_hosp = rng.binomial(
        n=weekly_rec_agg.astype(int),
        p=p_broadcast
    )

    return estimated_hosp