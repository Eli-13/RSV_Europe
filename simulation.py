"""
Full simulation drivers for the MSIRS3 model.

This module ties the building blocks defined in model.steps
into the two simulation drivers used in the paper:

- oneStep_stochastic advances the system by one time step,
  applying demography, ageing, disease dynamics, and (optionally)
  treatment dynamics in sequence.
- oneSimulation_stochastic runs a full simulation over a
  date range with active immunisation interventions.
- oneSimulation_stochastic_lastday runs a long burn-in
  simulation with no interventions, returning the system state only
  at user-specified checkpoint dates (used to generate equilibrium
  initial conditions).

"""

import numpy as np
import pandas as pd
import datetime
from epydemix.utils import compute_simulation_dates
from model.age_config import age_groups_default
from model.erlang import expand_trt_layers, collapse_trt_layers, expand_VE_inf
from model.steps import oneStep_recruitment, oneStep_removal, oneStep_ageing, oneStep_infection, oneStep_recovery, oneStep_waningImmunity, oneStep_vaccination, oneStep_trtWaningImmunity

# ---------------------------------------------------------------------------
# Full step 
# ---------------------------------------------------------------------------

def oneStep_stochastic(
        MSIRS3_0, 
        b, 
        a_i, 
        Lambda_j, 
        Beta, 
        C_i_j, 
        Gamma, 
        Omega_m, 
        Omega,
        coverage, 
        vaccinations, 
        VE_inf, 
        trt_wi, 
        m_i,
        age_groups=age_groups_default, 
        steps_day=1, 
        n_erlang=1,
        rng=None, 
        rng_treatments=None,
        use_treatments=True, 
        trt_waning_enabled=True
        ):
    """Advance the MSIRS3 system by one simulation step.

    Compose the individual oneStep_* building blocks (see
    model.steps) into a full update of the (M, S, I, R)
    compartments. The four "blocks" are applied in fixed order:

    1. Demography — recruitment (births) and removal (deaths).
    2. Ageing — flow between successive age groups.
    3. Disease — infection, recovery, and natural waning of
       immunity.
    4. Treatments — in-step maternal vaccination and waning of
       treatment-derived protection (only if use_treatments).

    After each block, the resulting compartments are validated to be
    non-negative; a violation raises ValueError.

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
        Current state (M, S, I, R) in the internal treatment
        representation (last axis has size 1 + 2*n_erlang).
    b : float
        Expected daily births.
    a_i : np.ndarray of shape (n_age,)
        Daily ageing rates per age group.
    Lambda_j : np.ndarray of shape (n_imm,)
        Susceptibility multiplier per immunity level.
    Beta : float
        Transmission rate (per day).
    C_i_j : np.ndarray of shape (n_age, n_age)
        Age-stratified contact matrix.
    Gamma : float
        Daily recovery rate.
    Omega_m : float
        Daily rate of maternal-immunity loss.
    Omega : float
        Daily rate of acquired-immunity waning.
    coverage : tuple of float, length 3
        Newborn immunisation coverage (none, mAbs, MV).
    vaccinations : float
        Daily number of MV doses administered to pregnant women.
    VE_inf : np.ndarray of shape (n_trt,) or None
        Vaccine efficacy against infection in the internal representation.
    trt_wi : tuple of float, length 2
        Daily waning rates (mAbs_rate, MV_rate) of treatment-
        derived protection.
    m_i : np.ndarray of shape (n_age,)
        Expected daily deaths per age group.
    age_groups : dict, optional
        Age-group definition. Defaults to age_groups_default.
    steps_day : int, optional
        Number of simulation steps per day. Must be >= 1.
    n_erlang : int, optional
        Number of Erlang stages per treatment. Default 1.
    rng : np.random.Generator, optional
        RNG for disease-dynamics randomness.
    rng_treatments : np.random.Generator, optional
        RNG for treatment-related randomness. Defaults to rng.
    use_treatments : bool, optional
        If False, the vaccination and treatment-waning deltas are
        computed (so the RNG state advances) but not applied to
        the state. Used by the burn-in simulation. Default True.
    trt_waning_enabled : bool, optional
        Forwarded to oneStep_trtWaningImmunity. If False, treatment waning is skipped.

    Returns
    -------
    M, S, I, R : np.ndarray
        Updated compartments at the end of the step.
    dI : np.ndarray
        New infections produced during the disease block (delta from
        oneStep_infection's I component).
    dR : np.ndarray
        New recoveries produced during the disease block.

    Raises
    ------
    ValueError
        If any compartment is negative after demography, ageing, disease, or treatment blocks.
    """

    def check_non_negative(comp_dict, stage):
        for name, comp in comp_dict.items():
            if np.any(comp < 0):
                indices = np.argwhere(comp < 0)
                raise ValueError(
                    f"Negative values in '{name}' after {stage}: {indices.tolist()}")

    assert isinstance(steps_day, int) and steps_day >= 1

    if rng is None:
        rng = np.random.default_rng()
    if rng_treatments is None:
        rng_treatments = rng

    M, S, I, R = [comp.copy() for comp in MSIRS3_0]

    # --- Demography ---
    dMSIRS3_rcr = oneStep_recruitment((M, S, I, R), b, coverage, age_groups, steps_day,
                                       n_erlang=n_erlang, rng=rng)
    dMSIRS3_rem = oneStep_removal((M, S, I, R), m_i, steps_day)
    dMSIRS3_dem = tuple(sum(x) for x in zip(dMSIRS3_rcr, dMSIRS3_rem))
    M_dem, S_dem, I_dem, R_dem = (a + d for a, d in zip((M, S, I, R), dMSIRS3_dem))
    check_non_negative({'M': M_dem, 'S': S_dem, 'I': I_dem, 'R': R_dem}, "demography")

    # --- Ageing ---
    dMSIRS3_age = oneStep_ageing((M_dem, S_dem, I_dem, R_dem), a_i, steps_day)
    M_age, S_age, I_age, R_age = (a + d for a, d in zip((M_dem, S_dem, I_dem, R_dem), dMSIRS3_age))
    check_non_negative({'M': M_age, 'S': S_age, 'I': I_age, 'R': R_age}, "ageing")

    # --- Disease ---
    dMSIRS3_inf = oneStep_infection((M_age, S_age, I_age, R_age), Lambda_j, Beta, C_i_j,
                                     VE_inf, steps_day, rng=rng)
    dMSIRS3_rec = oneStep_recovery((M_age, S_age, I_age, R_age), Gamma, steps_day, rng=rng)
    dMSIRS3_wan = oneStep_waningImmunity((M_age, S_age, I_age, R_age), Omega_m, Omega,
                                          steps_day, rng=rng)
    dMSIRS3_dis = tuple(sum(x) for x in zip(dMSIRS3_inf, dMSIRS3_rec, dMSIRS3_wan))
    M_dis, S_dis, I_dis, R_dis = (a + d for a, d in zip((M_age, S_age, I_age, R_age), dMSIRS3_dis))
    check_non_negative({'M': M_dis, 'S': S_dis, 'I': I_dis, 'R': R_dis}, "disease")

    # --- Treatments ---
    dMSIRS3_vacc = oneStep_vaccination((M_dis, S_dis, I_dis, R_dis),
                                        vaccinations=vaccinations, steps_day=steps_day,
                                        n_erlang=n_erlang, rng=rng_treatments)
    dMSIRS3_trtWI = oneStep_trtWaningImmunity((M_dis, S_dis, I_dis, R_dis),
                                               trt_wi, steps_day, n_erlang=n_erlang,
                                               enabled=trt_waning_enabled, rng=rng_treatments)

    if use_treatments:
        dMSIRS3_trt = tuple(sum(x) for x in zip(dMSIRS3_vacc, dMSIRS3_trtWI))
        M_trt, S_trt, I_trt, R_trt = (a + d for a, d in zip((M_dis, S_dis, I_dis, R_dis), dMSIRS3_trt))
        check_non_negative({'M': M_trt, 'S': S_trt, 'I': I_trt, 'R': R_trt}, "treatment")
    else:
        M_trt, S_trt, I_trt, R_trt = M_dis, S_dis, I_dis, R_dis

    dI = dMSIRS3_inf[2]
    dR = dMSIRS3_rec[3]

    return M_trt, S_trt, I_trt, R_trt, dI, dR


# ---------------------------------------------------------------------------
# Simulation functions
# ---------------------------------------------------------------------------

def oneSimulation_stochastic(
    MSIRS3_0,
    Beta_t, 
    Lambda_j, 
    Gamma, 
    Omega_m, 
    Omega,
    b_t, 
    m_i_t, 
    a_i, 
    C_i_j,
    coverage, 
    vaccinations, 
    VE_inf, 
    trt_wi,
    steps_day,
    start_date, 
    end_date,
    age_groups=age_groups_default,
    n_erlang=1,
    rng=None, rng_treatments=None,
    use_treatments=True,
    trt_waning_enabled=True
):
    """Run a full stochastic simulation with immunisation interventions.

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
        Initial conditions (M, S, I, R) in the external
        3-layer representation, shape (n_age, n_imm, 3).
    Beta_t : array-like of shape (n_days,)
        Daily transmission rate.
    Lambda_j : np.ndarray of shape (n_imm,)
        Susceptibility multiplier per immunity level.
    Gamma : float
        Daily recovery rate.
    Omega_m, Omega : float
        Daily rates of maternal- and acquired-immunity waning.
    b_t : array-like of shape (n_days,)
        Daily expected births.
    m_i_t : np.ndarray of shape (n_age, n_days)
        Daily expected deaths per age group.
    a_i : np.ndarray of shape (n_age,)
        Daily ageing rates per age group.
    C_i_j : np.ndarray of shape (n_age, n_age)
        Contact matrix.
    coverage : tuple of float, length 3
        Newborn immunisation coverage (none, mAbs, MV) during
        the active immunisation window (see cutoff_date below).
    vaccinations : array-like of shape (n_days,) or None
        Daily MV doses for pregnant women. If None, no MV is
        administered (zero vector of length len(b_t) - 1).
    VE_inf : array-like of shape (3,) or None
        Vaccine efficacy against infection in the external
        representation [VE_none, VE_mAbs, VE_MV]. Expanded
        internally to the Erlang layout.
    trt_wi : tuple of float, length 2
        Waning rates (mAbs_rate, MV_rate) of treatment-derived
        protection.
    steps_day : int
        Sub-daily simulation steps.
    start_date, end_date : str or datetime
        Simulation window (inclusive).
    age_groups : dict, optional
    n_erlang : int, optional
    rng, rng_treatments : np.random.Generator, optional
        See module docstring for the role of the two RNGs.
    use_treatments : bool, optional
        If False, treatment deltas are computed but not applied. 
        Default True.
    trt_waning_enabled : bool, optional
        Forwarded to the per-step machinery.

    Returns
    -------
    all_M, all_S, all_I, all_R : np.ndarray
        Time series of compartments. Shape
        (n_steps+1, n_age, n_imm, 3), including the initial
        condition as the first row.
    all_dI : np.ndarray
        Time series of new infections per step (same shape).
    all_dR : np.ndarray
        Time series of new recoveries per step.
    simulation_dates : array-like
        Dates associated to each output row, as produced by
        epydemix.utils.compute_simulation_dates.

    Raises
    ------
    ValueError
        If Beta_t, b_t, or m_i_t have incompatible
        lengths with the requested date range.
    """
    if rng is None:
        rng = np.random.default_rng()
    if rng_treatments is None:
        rng_treatments = np.random.default_rng()
    if vaccinations is None:
        vaccinations = np.zeros(len(b_t) - 1)

    # --- Expand initial conditions from 3 to internal layers ---
    M0_3, S0_3, I0_3, R0_3 = MSIRS3_0
    M0 = expand_trt_layers(M0_3, n_erlang)
    S0 = expand_trt_layers(S0_3, n_erlang)
    I0 = expand_trt_layers(I0_3, n_erlang)
    R0 = expand_trt_layers(R0_3, n_erlang)

    # --- Expand VE_inf from 3 to internal layers ---
    if VE_inf is not None:
        VE_inf_full = expand_VE_inf(VE_inf, n_erlang)
    else:
        VE_inf_full = None

    dates = pd.date_range(start=start_date, end=end_date)
    n_days = len(dates)
    steps = np.arange(0, steps_day * n_days)

    if len(Beta_t) != n_days:
        raise ValueError(f"Length of Beta_t ({len(Beta_t)}) != number of days ({n_days})")
    if len(b_t) != n_days:
        raise ValueError(f"Length of b_t ({len(b_t)}) != number of days ({n_days})")
    if m_i_t.shape[1] != n_days:
        raise ValueError(f"m_i_t must be (n_age_groups, {n_days}), got {m_i_t.shape}")

    dI0 = np.zeros_like(I0).astype(int)
    dR0 = np.zeros_like(R0).astype(int)
    M, S, I, R, dI, dR = [M0], [S0], [I0], [R0], [dI0], [dR0]

    cutoff_date = datetime.strptime("31-03-2026", "%d-%m-%Y")

    for step in steps[1:]:
        day_index = step // steps_day
        Beta = Beta_t[day_index]
        b = b_t[day_index]
        m_i = m_i_t[:, day_index]
        day_vaccinations = vaccinations[day_index - 1]

        current_date = dates[day_index]
        current_coverage = (1, 0, 0) if current_date > cutoff_date else coverage

        M_new, S_new, I_new, R_new, dI_new, dR_new = oneStep_stochastic(
            MSIRS3_0=(M[-1], S[-1], I[-1], R[-1]),
            Beta=Beta, Lambda_j=Lambda_j, Gamma=Gamma,
            Omega_m=Omega_m, Omega=Omega,
            b=b, m_i=m_i, a_i=a_i, C_i_j=C_i_j,
            coverage=current_coverage, vaccinations=day_vaccinations,
            VE_inf=VE_inf_full, trt_wi=trt_wi,
            steps_day=steps_day, n_erlang=n_erlang,
            age_groups=age_groups,
            rng=rng, rng_treatments=rng_treatments,
            use_treatments=use_treatments,
            trt_waning_enabled=trt_waning_enabled
        )

        M.append(M_new)
        S.append(S_new)
        I.append(I_new)
        R.append(R_new)
        dI.append(dI_new)
        dR.append(dR_new)

    all_M  = np.array(M)
    all_S  = np.array(S)
    all_I  = np.array(I)
    all_R  = np.array(R)
    all_dI = np.array(dI)
    all_dR = np.array(dR)

    # --- Collapse back to 3 layers ---
    all_M  = collapse_trt_layers(all_M,  n_erlang)
    all_S  = collapse_trt_layers(all_S,  n_erlang)
    all_I  = collapse_trt_layers(all_I,  n_erlang)
    all_R  = collapse_trt_layers(all_R,  n_erlang)
    all_dI = collapse_trt_layers(all_dI, n_erlang)
    all_dR = collapse_trt_layers(all_dR, n_erlang)

    n_steps = len(steps[1:])
    simulation_dates = compute_simulation_dates(start_date=start_date, end_date=end_date, steps=n_steps)

    return all_M, all_S, all_I, all_R, all_dI, all_dR, simulation_dates



def oneSimulation_stochastic_lastday(
    MSIRS3_0,
    Beta_t, Lambda_j, Gamma, Omega_m, Omega,
    b_t, m_i_t, a_i, C_i_j,
    steps_day, dates,
    age_groups=age_groups_default,
    VE_inf=None, trt_wi=None,
    n_erlang=1,
    rng=None, rng_treatments=None,
    checkpoint_dates=None,
    trt_waning_enabled=True
):
    """Long-run stochastic burn-in without immunisation interventions.

    Used to generate equilibrium initial conditions for the main
    simulations. Identical mechanics to oneSimulation_stochastic
    but with coverage=(1.0, 0.0, 0.0), vaccinations=0.0,
    and use_treatments=False hardcoded — i.e. no intervention is
    applied at any time. To save memory, the state is recorded only
    at the dates listed in checkpoint_dates (typically end-of-
    season dates).

    Parameters
    ----------
    MSIRS3_0 : tuple of np.ndarray
        Initial conditions in the external 3-layer representation.
    Beta_t : array-like of shape (n_days,)
    Lambda_j : np.ndarray of shape (n_imm,)
    Gamma : float
    Omega_m, Omega : float
    b_t : array-like of shape (n_days,)
    m_i_t : np.ndarray of shape (n_age, n_days)
    a_i : np.ndarray of shape (n_age,)
    C_i_j : np.ndarray of shape (n_age, n_age)
    steps_day : int
    dates : array-like of dates
        Calendar dates corresponding to the simulation days.
    age_groups : dict, optional
    VE_inf : array-like of shape (3,) or None, optional
    trt_wi : tuple of float, length 2, or None, optional
    n_erlang : int, optional
    rng, rng_treatments : np.random.Generator, optional
    checkpoint_dates : array-like of dates or None, optional
        Dates at which the state is saved. If None, no states
        are saved and empty arrays are returned.
    trt_waning_enabled : bool, optional

    Returns
    -------
    M_cp, S_cp, I_cp, R_cp : np.ndarray
        Stacked states at the requested checkpoints, in the
        external 3-layer representation. Shape
        (n_checkpoint, n_age, n_imm, 3).
    cp_dates_arr : np.ndarray
        The dates actually hit, aligned with the first axis of the
        output arrays.
    """
    if rng is None:
        rng = np.random.default_rng()
    if rng_treatments is None:
        rng_treatments = np.random.default_rng()

    # --- Expand initial conditions ---
    M0_3, S0_3, I0_3, R0_3 = MSIRS3_0
    M = expand_trt_layers(M0_3, n_erlang)
    S = expand_trt_layers(S0_3, n_erlang)
    I = expand_trt_layers(I0_3, n_erlang)
    R = expand_trt_layers(R0_3, n_erlang)

    # --- Expand VE_inf ---
    if VE_inf is not None:
        VE_inf_full = expand_VE_inf(VE_inf, n_erlang)
    else:
        VE_inf_full = None

    dates = pd.to_datetime(dates)
    n_days = len(dates)
    steps = np.arange(0, steps_day * n_days)

    if len(Beta_t) != n_days:
        raise ValueError(f"Length of Beta_t ({len(Beta_t)}) != number of days ({n_days})")
    if len(b_t) != n_days:
        raise ValueError(f"Length of b_t ({len(b_t)}) != number of days ({n_days})")
    if m_i_t.shape[1] != n_days:
        raise ValueError(f"m_i_t must be (n_age_groups, {n_days}), got {m_i_t.shape}")

    dI = np.zeros_like(I).astype(int)
    dR = np.zeros_like(R).astype(int)

    checkpoint_day_indices = set()
    if checkpoint_dates is not None:
        checkpoint_dates_ts = pd.to_datetime(checkpoint_dates)
        checkpoint_day_indices = {
            i for i, d in enumerate(dates) if d in checkpoint_dates_ts
        }

    cp_M, cp_S, cp_I, cp_R, cp_dates_list = [], [], [], [], []

    for step in steps[1:]:
        day_index = step // steps_day
        Beta = Beta_t[day_index]
        b = b_t[day_index]
        m_i = m_i_t[:, day_index]

        M, S, I, R, dI, dR = oneStep_stochastic(
            MSIRS3_0=(M, S, I, R),
            b=b, a_i=a_i, Lambda_j=Lambda_j, Beta=Beta, C_i_j=C_i_j,
            Gamma=Gamma, Omega_m=Omega_m, Omega=Omega,
            coverage=(1.0, 0.0, 0.0), vaccinations=0.0,
            VE_inf=VE_inf_full, trt_wi=trt_wi, m_i=m_i,
            age_groups=age_groups, steps_day=steps_day, n_erlang=n_erlang,
            rng=rng, rng_treatments=rng_treatments,
            use_treatments=False, trt_waning_enabled=trt_waning_enabled
        )

        if day_index in checkpoint_day_indices:
            cp_M.append(M.copy())
            cp_S.append(S.copy())
            cp_I.append(I.copy())
            cp_R.append(R.copy())
            cp_dates_list.append(dates[day_index])

    if cp_M:
        M_cp = collapse_trt_layers(np.stack(cp_M, axis=0), n_erlang)
        S_cp = collapse_trt_layers(np.stack(cp_S, axis=0), n_erlang)
        I_cp = collapse_trt_layers(np.stack(cp_I, axis=0), n_erlang)
        R_cp = collapse_trt_layers(np.stack(cp_R, axis=0), n_erlang)
        cp_dates_arr = np.array(cp_dates_list)
    else:
        n_age, n_imm = M.shape[0], M.shape[1]
        M_cp = np.empty((0, n_age, n_imm, 3), dtype=M.dtype)
        S_cp = np.empty((0, n_age, n_imm, 3), dtype=S.dtype)
        I_cp = np.empty((0, n_age, n_imm, 3), dtype=I.dtype)
        R_cp = np.empty((0, n_age, n_imm, 3), dtype=R.dtype)
        cp_dates_arr = np.array([], dtype='datetime64[ns]')

    return (M_cp, S_cp, I_cp, R_cp, cp_dates_arr)