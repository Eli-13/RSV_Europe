"""
Building blocks of one simulation day for the MSIRS3 model.

Each function in this module returns the delta (change) for the
(M, S, I, R) compartments due to a single biological or demographic
process: recruitment (births), ageing, removal (deaths), infection,
recovery, natural waning of immunity, vaccination, and waning of
treatment-derived protection.

Conventions
-----------
- State arrays have shape (n_age, n_imm, n_trt) where
  n_trt = 1 + 2*n_erlang is the internal treatment-axis size. 
  All steps accept n_erlang as a parameter
  (default 1, i.e. exponential waning).
- Return value: each oneStep_* returns a 4-tuple
  (dM, dS, dI, dR) of integer arrays with the same shape as the
  inputs. To apply the step, sum the deltas to the current state.
- Stochasticity: stochastic transitions are sampled via the provided
  rng. For reproducibility, always pass a seeded RNG.
- RNG synchronisation: some functions perform dummy RNG draws on
  no-op branches to keep the RNG state aligned across scenarios that
  share a seed (e.g. baseline vs. intervention runs).
"""

import warnings
import numpy as np
from typing import Tuple, Dict

from model.age_config import age_groups_default, convert_ranges_Y_to_M
from model.erlang import get_trt_indices


# ---------------------------------------------------------------------------
# Demography
# ---------------------------------------------------------------------------

def oneStep_recruitment(
        MSIRS3_0: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        b: float,
        coverage: Tuple[float, float, float],
        age_groups: Dict[str, Tuple[int, int]] = age_groups_default,
        steps_day: int = 1,
        n_erlang: int = 1,
        rng: np.random.Generator = None,
    ):
    """One stochastic recruitment (births) step.

    Newborns are allocated to either the maternal-immunity compartment
    M or the susceptible compartment S according to the
    proportion of recovered individuals in the fertile population. 
    Within each of these two groups, newborns are further
    split between untreated, mAbs-treated, and MV-protected layers
    according to coverage.

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
        Current state (M, S, I, R), each of shape
        (n_age, n_imm, n_trt).
    b : float
        Expected number of newborns per day.
    coverage : tuple of float, length 3
        Immunisation coverage among newborns:
        (no_immunisation, mAbs, MV). Must sum to 1.
    age_groups : dict, optional
        Age-group definition.
    steps_day : int, optional
        Number of simulation steps per day. Default 1.
    n_erlang : int, optional
        Number of Erlang stages per treatment. Default 1.
    rng : np.random.Generator, optional
        Random number generator. A new one is created if None.

    Returns
    -------
    (dM, dS, dI, dR) : tuple of np.ndarray
        Integer deltas to apply to the four compartments.
        dI and dR are always zero.
    """
    if rng is None:
        rng = np.random.default_rng()

    idx = get_trt_indices(n_erlang)

    M, S, I, R = MSIRS3_0
    dM = np.zeros_like(M, dtype=np.float64)
    dS = np.zeros_like(S, dtype=np.float64)

    # Identify age groups corresponding to fertile population
    age_indices_18_50 = []
    age_groups_c, _ = convert_ranges_Y_to_M(age_dict=age_groups)
    for i, (_, (start_month, _)) in enumerate(age_groups_c.items()):
        if 18 * 12 <= start_month < 50 * 12:
            age_indices_18_50.append(i)

    # Proportion of newborns receiving maternal immunity
    R_f = R[age_indices_18_50, :, :].sum()
    N_f = (M + S + I + R)[age_indices_18_50, :, :].sum()
    p_maternal = R_f / N_f if N_f > 0 else 0.0

    step_newborns = b / steps_day if steps_day > 0 else 0
    births_int = int(step_newborns)

    newborns_m = rng.binomial(n=births_int, p=p_maternal)
    newborns_s = births_int - newborns_m

    # Allocate newborns to treatment layers
    mAbs_coverage = coverage[1]
    MV_coverage = coverage[2]

    mAbs_m = int(round(newborns_m * mAbs_coverage))
    MV_m = int(round(newborns_m * MV_coverage))
    nonimm_m = newborns_m - mAbs_m - MV_m

    mAbs_s = int(round(newborns_s * mAbs_coverage))
    MV_s = int(round(newborns_s * MV_coverage))
    nonimm_s = newborns_s - mAbs_s - MV_s

    new_age_idx = 0
    new_immunity_level = 0

    dM[new_age_idx, new_immunity_level, idx['none']]       += nonimm_m
    dS[new_age_idx, new_immunity_level, idx['none']]       += nonimm_s
    dM[new_age_idx, new_immunity_level, idx['mAbs_entry']] += mAbs_m
    dS[new_age_idx, new_immunity_level, idx['mAbs_entry']] += mAbs_s
    dM[new_age_idx, new_immunity_level, idx['MV_entry']]   += MV_m
    dS[new_age_idx, new_immunity_level, idx['MV_entry']]   += MV_s

    return (np.round(dM).astype(int), np.round(dS).astype(int),
            np.zeros_like(I).astype(int), np.zeros_like(R).astype(int))


def oneStep_ageing(
    MSIRS3_0: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
    a_i: np.ndarray, 
    steps_day: int = 1
    ):
    """One deterministic ageing step.

    Each age group loses a fraction a_i / steps_day of its
    population to the next age group. The oldest age group does not age out.

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
        Current state (M, S, I, R).
    a_i : np.ndarray of shape (n_age,)
        Daily ageing rates per age group.
    steps_day : int, optional
        Number of simulation steps per day. Default 1.

    Returns
    -------
    (dM, dS, dI, dR) : tuple of np.ndarray
        Integer deltas to apply.
    """
    M, S, I, R = MSIRS3_0
    effective_a_i = a_i / steps_day if steps_day > 0 else a_i

    dM = -effective_a_i[:, np.newaxis, np.newaxis] * M
    dS = -effective_a_i[:, np.newaxis, np.newaxis] * S
    dI = -effective_a_i[:, np.newaxis, np.newaxis] * I
    dR = -effective_a_i[:, np.newaxis, np.newaxis] * R

    dM[1:, :, :] += effective_a_i[:-1, np.newaxis, np.newaxis] * M[:-1, :, :]
    dS[1:, :, :] += effective_a_i[:-1, np.newaxis, np.newaxis] * S[:-1, :, :]
    dI[1:, :, :] += effective_a_i[:-1, np.newaxis, np.newaxis] * I[:-1, :, :]
    dR[1:, :, :] += effective_a_i[:-1, np.newaxis, np.newaxis] * R[:-1, :, :]

    return (np.round(dM).astype(int), np.round(dS).astype(int),
            np.round(dI).astype(int), np.round(dR).astype(int))


def oneStep_removal(
    MSIRS3_0: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
    m_i: np.ndarray, 
    steps_day: int = 1
    ):
    """One removal (death) step.

    For each age group, deaths are distributed proportionally across
    all sub-cells, then rounded so that the rounded total matches the expected number of deaths.

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
        Current state (M, S, I, R).
    m_i : np.ndarray of shape (n_age,)
        Expected daily deaths per age group.
    steps_day : int, optional
        Number of simulation steps per day. Default 1.

    Returns
    -------
    (dM, dS, dI, dR) : tuple of np.ndarray
        Non-positive integer deltas (deaths are removals).

    """
    M, S, I, R = MSIRS3_0

    dM = np.zeros_like(M, dtype=np.float64)
    dS = np.zeros_like(S, dtype=np.float64)
    dI = np.zeros_like(I, dtype=np.float64)
    dR = np.zeros_like(R, dtype=np.float64)

    n_age, n_imm, n_trt = M.shape
    deaths_per_step = m_i / steps_day

    for age_idx in range(n_age):
        deaths = deaths_per_step[age_idx]
        if deaths == 0:
            continue

        pop_vector = np.concatenate([
            M[age_idx].flatten(),
            S[age_idx].flatten(),
            I[age_idx].flatten(),
            R[age_idx].flatten(),
        ])
        total_pop = pop_vector.sum()

        if total_pop <= 0:
            continue

        rate_deaths = (pop_vector / total_pop) * deaths

        # Largest-remainders rounding so the total matches exactly
        floored = np.floor(rate_deaths)
        remainder = int(round(deaths - floored.sum()))
        frac = rate_deaths - floored
        top_indices = (np.argpartition(-frac, range(remainder))[:remainder]
                       if remainder > 0 else [])
        rounded = floored.copy()
        rounded[top_indices] += 1

        # Never remove more individuals than present
        clipped = np.minimum(rounded, pop_vector)
        clipped_rounded = np.round(clipped).astype(int)

        if np.any(clipped_rounded < 0):
            warnings.warn(f"Negative death allocation at age_idx={age_idx}: "
                          f"{clipped_rounded}")

        n_sub = n_imm * n_trt
        dM[age_idx] = -clipped_rounded[0:n_sub].reshape((n_imm, n_trt))
        dS[age_idx] = -clipped_rounded[n_sub:2*n_sub].reshape((n_imm, n_trt))
        dI[age_idx] = -clipped_rounded[2*n_sub:3*n_sub].reshape((n_imm, n_trt))
        dR[age_idx] = -clipped_rounded[3*n_sub:].reshape((n_imm, n_trt))

    # Sanity check: applying the delta must not produce negative populations
    # if (np.any(M + dM < 0) or np.any(S + dS < 0)
    #         or np.any(I + dI < 0) or np.any(R + dR < 0)):
    #     warnings.warn("Removal step would produce negative populations.")

    return (np.round(dM).astype(int), np.round(dS).astype(int),
            np.round(dI).astype(int), np.round(dR).astype(int))


# ---------------------------------------------------------------------------
# Disease dynamics
# ---------------------------------------------------------------------------

def oneStep_infection(
    MSIRS3_0: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
    Lambda_j: np.ndarray, 
    Beta: float, 
    C_i_j: np.ndarray,
    VE_inf: np.ndarray = None, 
    steps_day: int = 1, 
    rng: np.random.Generator = None
    ):
    """One stochastic infection step.

    Susceptibles become infected with a force of infection that
    depends on (i) contacts with infected individuals across all age
    groups, (ii) the susceptibility reduction associated with their
    immunity level Lambda_j, and (iii) the residual risk after
    vaccination 1 - VE_inf. New infections are sampled from a
    binomial.

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
        Current state (M, S, I, R).
    Lambda_j : np.ndarray of shape (n_imm,)
        Susceptibility reduction per immunity level.
    Beta : float
        Transmission rate (per day).
    C_i_j : np.ndarray of shape (n_age, n_age)
        Age-stratified contact matrix.
    VE_inf : np.ndarray of shape (n_trt,), optional
        Vaccine efficacy against infection per treatment layer.
        If None, no efficacy is applied (RR = 1).
    steps_day : int, optional
        Number of simulation steps per day. Default 1.
    rng : np.random.Generator, optional

    Returns
    -------
    (dM, dS, dI, dR) : tuple of np.ndarray
        dS is non-positive, dI = -dS, dM and dR are zero.
    """
    if rng is None:
        rng = np.random.default_rng()

    M, S, I, R = MSIRS3_0
    N_i = (M + S + I + R).sum(axis=(1, 2))
    n_age, n_imm, n_trt = S.shape

    if VE_inf is None:
        VE_inf = np.zeros(n_trt, dtype=np.float64)
    else:
        VE_inf = np.asarray(VE_inf, dtype=np.float64)

    RR_trt = 1.0 - VE_inf

    infectious_pressure = np.sum(
        C_i_j[:, :, np.newaxis, np.newaxis] * I[np.newaxis, :, :, :],
        axis=(1, 2, 3)
    ) / np.maximum(N_i, 1e-12)

    susceptibility_multiplier = (
        Lambda_j[np.newaxis, :, np.newaxis]
        * RR_trt[np.newaxis, np.newaxis, :]
    )

    infection_rate = (
        susceptibility_multiplier * Beta
        * infectious_pressure[:, np.newaxis, np.newaxis]
        / steps_day
    )
    infection_rate = np.clip(infection_rate, 0.0, 1.0)

    new_infections = rng.binomial(S.astype(int), infection_rate)

    return (
        np.zeros_like(M, dtype=int),
        (-new_infections).astype(int),
        new_infections.astype(int),
        np.zeros_like(R, dtype=int),
    )


def oneStep_recovery(
    MSIRS3_0: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
    Gamma: float, 
    steps_day: int = 1, 
    rng: np.random.Generator = None
    ):
    """One stochastic recovery step.

    Each infected individual recovers with probability
    Gamma / steps_day per step (binomial draw).

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
    Gamma : float
        Daily recovery rate.
    steps_day : int, optional
    rng : np.random.Generator, optional

    Returns
    -------
    (dM, dS, dI, dR) : tuple of np.ndarray
        dI is non-positive, dR = -dI.
    """
    if rng is None:
        rng = np.random.default_rng()

    M, S, I, R = MSIRS3_0
    p_recovery = float(np.clip(Gamma / steps_day, 0.0, 1.0))
    recovered = rng.binomial(I.astype(int), p_recovery)

    return (
        np.zeros_like(M, dtype=int),
        np.zeros_like(S, dtype=int),
        (-recovered).astype(int),
        recovered.astype(int),
    )


def oneStep_waningImmunity(
    MSIRS3_0: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
    Omega_m: float, 
    Omega: float, 
    steps_day: int = 1, 
    rng: np.random.Generator = None
    ):
    """One stochastic step of natural waning of immunity.

    Maternal immunity (M) wanes to fully-susceptible (S at
    immunity level 0). Acquired immunity (R) wanes one level at
    a time toward S at the next-higher immunity level. The last
    immunity level loops onto itself.

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
    Omega_m : float
        Daily rate of maternal-immunity loss.
    Omega : float
        Daily rate of acquired-immunity waning per immunity level.
    steps_day : int, optional
    rng : np.random.Generator, optional

    Returns
    -------
    (dM, dS, dI, dR) : tuple of np.ndarray
    """
    if rng is None:
        rng = np.random.default_rng()

    M, S, I, R = MSIRS3_0
    dM = np.zeros_like(M, dtype=np.float64)
    dS = np.zeros_like(S, dtype=np.float64)
    dR = np.zeros_like(R, dtype=np.float64)

    # Maternal immunity waning
    p_m = np.clip(Omega_m / steps_day, 0.0, 1.0)
    waned_m = rng.binomial(M.astype(int), p_m)
    dM -= waned_m
    dS[:, 0, :] += waned_m[:, 0, :]   

    # Acquired-immunity waning 
    n_imm = R.shape[1]
    p_r = np.clip(Omega / steps_day, 0.0, 1.0)
    for imm in range(n_imm):
        waned_r = rng.binomial(R[:, imm, :].astype(int), p_r)
        dR[:, imm, :] -= waned_r
        target_imm = imm + 1 if imm + 1 < n_imm else imm
        dS[:, target_imm, :] += waned_r

    return (np.round(dM).astype(int), np.round(dS).astype(int),
            np.zeros_like(I).astype(int), np.round(dR).astype(int))


# ---------------------------------------------------------------------------
# Interventions 
# ---------------------------------------------------------------------------

def oneStep_vaccination(
    MSIRS3_0: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
    vaccinations: float = 0, 
    steps_day: int = 1,
    n_erlang: int = 1, 
    vacc_age_idx: int = 6, 
    rng: np.random.Generator = None
    ):
    """One stochastic step of in-simulation maternal vaccination (MV).

    A given number of doses per day are distributed to age group
    vacc_age_idx (default 6), proportionally to the current
    untreated population in that age group across all (compartment,
    immunity level) cells. Vaccinated individuals are moved from the
    untreated layer to the entry MV Erlang stage.

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
    vaccinations : float, optional
        Expected number of doses administered per day. Default 0.
    steps_day : int, optional
    n_erlang : int, optional
    vacc_age_idx : int, optional
        Age-group index targeted by the vaccination programme.
        Default 6 corresponds to pregnant women in the default
        age-group definition.
    rng : np.random.Generator, optional

    Returns
    -------
    (dM, dS, dI, dR) : tuple of np.ndarray
    """
    if rng is None:
        rng = np.random.default_rng()

    idx = get_trt_indices(n_erlang)
    M, S, I, R = MSIRS3_0
    dM = np.zeros_like(M, dtype=np.float64)
    dS = np.zeros_like(S, dtype=np.float64)
    dI = np.zeros_like(I, dtype=np.float64)
    dR = np.zeros_like(R, dtype=np.float64)

    from_trt = idx['none']
    to_trt = idx['MV_entry']

    # Source population in target age group, untreated layer
    M_src = M[vacc_age_idx, :, from_trt]
    S_src = S[vacc_age_idx, :, from_trt]
    I_src = I[vacc_age_idx, :, from_trt]
    R_src = R[vacc_age_idx, :, from_trt]

    all_src = np.concatenate([M_src, S_src, I_src, R_src], axis=0)
    total_available = int(all_src.sum())

    probs = (all_src / total_available if total_available > 0
             else np.ones_like(all_src) / len(all_src))

    if vaccinations <= 0 or total_available == 0:
        _ = rng.multinomial(0, probs)   # keep RNG in sync
        return (np.zeros_like(M).astype(int), np.zeros_like(S).astype(int),
                np.zeros_like(I).astype(int), np.zeros_like(R).astype(int))

    vacc_per_step = vaccinations / steps_day
    n_to_vaccinate = min(int(round(vacc_per_step)), total_available)
    alloc = rng.multinomial(n_to_vaccinate, probs)

    n_immunity = M_src.shape[0]
    alloc_M = alloc[0:n_immunity]
    alloc_S = alloc[n_immunity:2*n_immunity]
    alloc_I = alloc[2*n_immunity:3*n_immunity]
    alloc_R = alloc[3*n_immunity:4*n_immunity]

    dM[vacc_age_idx, :, from_trt] -= alloc_M
    dM[vacc_age_idx, :, to_trt]   += alloc_M
    dS[vacc_age_idx, :, from_trt] -= alloc_S
    dS[vacc_age_idx, :, to_trt]   += alloc_S
    dI[vacc_age_idx, :, from_trt] -= alloc_I
    dI[vacc_age_idx, :, to_trt]   += alloc_I
    dR[vacc_age_idx, :, from_trt] -= alloc_R
    dR[vacc_age_idx, :, to_trt]   += alloc_R

    return (np.round(dM).astype(int), np.round(dS).astype(int),
            np.round(dI).astype(int), np.round(dR).astype(int))


def oneStep_trtWaningImmunity(
    MSIRS3_0: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], 
    trt_wi: Tuple[float, float], 
    steps_day: int = 1,
    n_erlang: int = 1, 
    enabled: bool = True, 
    rng: np.random.Generator = None):
    """One stochastic step of waning of treatment-derived protection.

    Implements Erlang-distributed waning of protection conferred by
    mAbs and MV. Individuals move sequentially through the Erlang
    stages of their treatment and finally back to the untreated
    layer. With n_erlang=1 this reduces to a single exponential decay.

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
    trt_wi : tuple of float, length 2
        Daily mean rates of protection loss: (mAbs_rate, MV_rate).
        These are the rates of the overall Erlang distribution; the
        per-stage rate used internally is n_erlang * rate.
    steps_day : int, optional
    n_erlang : int, optional
    enabled : bool, optional
        If False, no transitions occur but the RNG is advanced by
        the same number of draws as in the enabled case. This keeps
        baseline and intervention runs synchronised when they share a
        seeded rng. Default True.
    rng : np.random.Generator, optional

    Returns
    -------
    (dM, dS, dI, dR) : tuple of np.ndarray
    """
    if rng is None:
        rng = np.random.default_rng()

    idx = get_trt_indices(n_erlang)
    M, S, I, R = MSIRS3_0

    dM = np.zeros_like(M, dtype=np.float64)
    dS = np.zeros_like(S, dtype=np.float64)
    dI = np.zeros_like(I, dtype=np.float64)
    dR = np.zeros_like(R, dtype=np.float64)

    if not enabled:
        # No-op: advance RNG to stay in sync with the enabled branch
        dummy = np.zeros_like(M[:, :, 0], dtype=int)
        for _ in range(4):
            for _ in range(2 * n_erlang):
                rng.binomial(dummy, 0.0)
        return (dM.astype(int), dS.astype(int),
                dI.astype(int), dR.astype(int))

    mAbs_wi = trt_wi[0]
    MV_wi = trt_wi[1]
    p_mAbs = np.clip(n_erlang * mAbs_wi / steps_day, 0.0, 1.0)
    p_MV   = np.clip(n_erlang * MV_wi   / steps_day, 0.0, 1.0)

    TRT_NONE = idx['none']
    mAbs_stg = idx['mAbs_stages']
    MV_stg = idx['MV_stages']

    def erlang_waning(X, dX):
        # mAbs chain: stage k -> stage k+1, last stage -> none
        for k in range(n_erlang):
            src = mAbs_stg[k]
            moved = rng.binomial(X[:, :, src].astype(int), p_mAbs)
            dX[:, :, src] -= moved
            dst = mAbs_stg[k + 1] if k + 1 < n_erlang else TRT_NONE
            dX[:, :, dst] += moved
        # MV chain
        for k in range(n_erlang):
            src = MV_stg[k]
            moved = rng.binomial(X[:, :, src].astype(int), p_MV)
            dX[:, :, src] -= moved
            dst = MV_stg[k + 1] if k + 1 < n_erlang else TRT_NONE
            dX[:, :, dst] += moved

    erlang_waning(M, dM)
    erlang_waning(S, dS)
    erlang_waning(I, dI)
    erlang_waning(R, dR)

    return (np.round(dM).astype(int), np.round(dS).astype(int),
            np.round(dI).astype(int), np.round(dR).astype(int))