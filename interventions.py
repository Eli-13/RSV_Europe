"""
One-shot treatment interventions applied before the simulation loop.

This module provides the two interventions that are not repeated at
every simulation step:

- apply_catchup_vaccination: seasonal catch-up campaign that
  vaccinates a fraction of infants below a given age at season onset
  (with long-acting monoclonal antibodies, mAbs).
- apply_initial_MV_vaccination: places infants born to mothers
  vaccinated before the simulation start in the MV-protected layer,
  to account for pre-existing maternal-vaccine protection.

"""

import numpy as np


# ---------------------------------------------------------------------------
# External-facing functions: work on 3 layers (called BEFORE simulation)
# ---------------------------------------------------------------------------

def apply_catchup_vaccination(
        M0, S0, I0, R0,
        coverage_CU,
        age_indices=[0,1],
        from_trt=0,
        to_trt=1,
        rng=None
    ):
    """Apply a one-shot catch-up vaccination campaign at season onset.

    For each age group in age_indices, a fraction coverage_CU
    of the untreated population is moved to the target treatment
    layer (typically mAbs). Individuals are drawn jointly from all
    four compartments (M, S, I, R) and all immunity levels, with
    weights proportional to their current counts.

    Parameters
    ----------
    M0, S0, I0, R0 : np.ndarray
        Initial conditions in the 3-layer external representation,
        shape (n_age, n_imm, 3). The originals are not modified
        (internal copies are taken).
    coverage_CU : float in [0, 1]
        Fraction of the eligible (untreated) population in each
        targeted age group to vaccinate.
    age_indices : list of int, optional
        Indices of age groups to include in the catch-up. Default
        [0, 1], corresponding to infants under 6 months in the
        default age-group definition.
    from_trt : int, optional
        Source treatment layer (default 0, i.e. untreated).
    to_trt : int, optional
        Destination treatment layer (default 1, i.e. mAbs).
    rng : np.random.Generator, optional
        Random number generator. A fresh one is created if None.
        Pass a seeded RNG for reproducibility.

    Returns
    -------
    M, S, I, R : np.ndarray
        Updated initial conditions (integer arrays, same shape as
        the inputs).
    total_vaccinated : int
        Total number of doses administered across all targeted age
        groups.
    """
    if rng is None:
        rng = np.random.default_rng()

    M = M0.copy().astype(int)
    S = S0.copy().astype(int)
    I = I0.copy().astype(int)
    R = R0.copy().astype(int)

    total_vaccinated = 0

    for age_idx in age_indices:
        M_src = M[age_idx, :, from_trt].copy()
        S_src = S[age_idx, :, from_trt].copy()
        I_src = I[age_idx, :, from_trt].copy()
        R_src = R[age_idx, :, from_trt].copy()

        all_src = np.concatenate([M_src, S_src, I_src, R_src], axis=0)
        total_available = int(all_src.sum())
        n_immunity = M_src.shape[0]

        if total_available == 0:
            dummy_probs = np.ones(4 * n_immunity) / (4 * n_immunity)
            _ = rng.multinomial(0, dummy_probs)
            continue

        n_to_vaccinate = int(round(total_available * coverage_CU))
        n_to_vaccinate = min(n_to_vaccinate, total_available)

        if n_to_vaccinate == 0:
            probs = all_src.astype(float) / total_available
            _ = rng.multinomial(0, probs)
            continue

        alloc = rng.multivariate_hypergeometric(all_src, n_to_vaccinate)

        alloc_M = alloc[0:n_immunity]
        alloc_S = alloc[n_immunity:2*n_immunity]
        alloc_I = alloc[2*n_immunity:3*n_immunity]
        alloc_R = alloc[3*n_immunity:4*n_immunity]

        M[age_idx, :, from_trt] -= alloc_M
        M[age_idx, :, to_trt] += alloc_M
        S[age_idx, :, from_trt] -= alloc_S
        S[age_idx, :, to_trt] += alloc_S
        I[age_idx, :, from_trt] -= alloc_I
        I[age_idx, :, to_trt] += alloc_I
        R[age_idx, :, from_trt] -= alloc_R
        R[age_idx, :, to_trt] += alloc_R

        total_vaccinated += n_to_vaccinate

    return M, S, I, R, total_vaccinated


def apply_initial_MV_vaccination(
        M0, S0, I0, R0,
        vaccinations,
        age_indices=[6],
        from_trt=0,
        to_trt=2,
        rng=None
    ):
    """Place pre-existing MV-protected individuals in the MV layer.

    Accounts for infants whose mothers received the maternal vaccine
    before the simulation start. A total of vaccinations
    individuals are moved from the untreated layer to the MV layer,
    distributed across the targeted age groups in proportion to the
    untreated population in each group.

    Parameters
    ----------
    M0, S0, I0, R0 : np.ndarray
        Initial conditions in the 3-layer external representation,
        shape (n_age, n_imm, 3).
    vaccinations : int
        Total number of individuals to move into the MV layer
        across all age_indices. Unlike
        :func:`apply_catchup_vaccination`, this is an absolute count,
        not a coverage fraction.
    age_indices : list of int, optional
        Indices of age groups to vaccinate. Default [6], which
        corresponds to pregnant women in the default age-group
        definition.
    from_trt : int, optional
        Source treatment layer (default 0, i.e. untreated).
    to_trt : int, optional
        Destination treatment layer (default 2, i.e. MV).
    rng : np.random.Generator, optional
        Random number generator. A fresh one is created if None.

    Returns
    -------
    (dM, dS, dI, dR) : tuple of np.ndarray
        Integer deltas to add to the initial conditions. Note that,
        unlike apply_catchup_vaccination, this function does
        not return the updated state directly.

    Notes
    -----
    Distribution across age groups is proportional to the total
    untreated population (summed over M, S, I, R and immunity levels)
    in each age group. Allocation within an age group is sampled
    without replacement via
    numpy.random.Generator.multivariate_hypergeometric.

    Issues to review
    ----------------
    - M = M0.astype(int) (and the same for S, I, R) does not
      copy the array when M0 is already of integer dtype, so
      M may be a view on M0. Currently this does not cause a
      bug because the source arrays are only read (the deltas are
      built in dM, dS, dI, dR), but it is fragile. A defensive
      .copy() would match the behaviour of
      apply_catchup_vaccination.
    - The default value age_indices=[6] hardcodes the age-group
      index for pregnant women. Consider deriving it from
      age_groups instead, to avoid silent breakage if the
      age-group definition changes.
    - max(total_eligible, 1) guards against division by zero,
      but if total_eligible == 0 then total_available == 0
      for every age group and the early-exit branch is taken anyway,
      so the guard is redundant.
    """
    if rng is None:
        rng = np.random.default_rng()

    M = M0.astype(int)
    S = S0.astype(int)
    I = I0.astype(int)
    R = R0.astype(int)

    dM = np.zeros_like(M, dtype=int)
    dS = np.zeros_like(S, dtype=int)
    dI = np.zeros_like(I, dtype=int)
    dR = np.zeros_like(R, dtype=int)

    if vaccinations <= 0:
        for age_idx in age_indices:
            n_immunity = M[age_idx, :, from_trt].shape[0]
            dummy_probs = np.ones(4 * n_immunity) / (4 * n_immunity)
            _ = rng.multinomial(0, dummy_probs)
        return (dM, dS, dI, dR)

    total_eligible = 0
    for age_idx in age_indices:
        M_src = M[age_idx, :, from_trt]
        S_src = S[age_idx, :, from_trt]
        I_src = I[age_idx, :, from_trt]
        R_src = R[age_idx, :, from_trt]
        total_eligible += int(np.concatenate([M_src, S_src, I_src, R_src]).sum())

    for age_idx in age_indices:
        M_src = M[age_idx, :, from_trt].copy()
        S_src = S[age_idx, :, from_trt].copy()
        I_src = I[age_idx, :, from_trt].copy()
        R_src = R[age_idx, :, from_trt].copy()

        all_src = np.concatenate([M_src, S_src, I_src, R_src], axis=0)
        total_available = int(all_src.sum())
        n_immunity = M_src.shape[0]

        if total_available == 0:
            dummy_probs = np.ones(4 * n_immunity) / (4 * n_immunity)
            _ = rng.multinomial(0, dummy_probs)
            continue

        vacc_this_age = int(round(vaccinations * (total_available / max(total_eligible, 1))))
        n_to_vaccinate = min(vacc_this_age, total_available)

        if n_to_vaccinate == 0:
            probs = all_src.astype(float) / total_available
            _ = rng.multinomial(0, probs)
            continue

        alloc = rng.multivariate_hypergeometric(all_src, n_to_vaccinate)

        alloc_M = alloc[0:n_immunity]
        alloc_S = alloc[n_immunity:2*n_immunity]
        alloc_I = alloc[2*n_immunity:3*n_immunity]
        alloc_R = alloc[3*n_immunity:4*n_immunity]

        dM[age_idx, :, from_trt] -= alloc_M
        dM[age_idx, :, to_trt] += alloc_M
        dS[age_idx, :, from_trt] -= alloc_S
        dS[age_idx, :, to_trt] += alloc_S
        dI[age_idx, :, from_trt] -= alloc_I
        dI[age_idx, :, to_trt] += alloc_I
        dR[age_idx, :, from_trt] -= alloc_R
        dR[age_idx, :, to_trt] += alloc_R

    return (dM, dS, dI, dR)