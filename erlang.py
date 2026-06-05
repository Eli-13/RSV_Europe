"""
Erlang-stage treatment layer utilities.

This module provides helpers to map between the model's external 3-layer
treatment representation and its internal multi-layer representation used
to implement Erlang-distributed waning of treatment-derived protection.

Background
----------
Treatments (long-acting monoclonal antibodies (mAbs), and the maternal
vaccine (MV)) confer protection that wanes over time. A single-exponential
waning (the default, n_erlang=1) gives a memory-less duration of
protection. An Erlang distribution with shape n_erlang is obtained 
by chaining n_erlang exponential stages.

Representation
--------------
- External (3 layers): the treatment axis has size 3, with indices
  [none, mAbs, MV]. This is the format used for initial conditions,
  vaccine efficacy inputs, and simulation outputs.
- Internal (1 + 2*n_erlang layers): each treatment is split into
  n_erlang consecutive Erlang stages. The treatment axis has size
  1 + 2*n_erlang and is laid out as
  [none, mAbs_1, ..., mAbs_n, MV_1, ..., MV_n].

Newly treated individuals enter the first stage of their treatment
(mAbs_entry or MV_entry); waning moves them through the stages
sequentially and finally back to none.

The functions in this module convert state arrays and parameters between
the two representations.
"""

import numpy as np
from typing import Dict, List, Union


def get_trt_indices(n_erlang: int = 1) -> Dict[str, Union[int, List[int]]]:
    """Return the index layout of the internal treatment axis.

    Given the number of Erlang stages per treatment, build a dictionary
    that maps semantic names to the corresponding indices along the
    internal treatment axis (size 1 + 2*n_erlang).

    Parameters
    ----------
    n_erlang : int, optional
        Number of Erlang stages per treatment. n_erlang=1 recovers
        the simple exponential-waning case (3 layers total). Default is 1.

    Returns
    -------
    dict
        Dictionary with the following keys:

        - 'n_trt' (int): total number of internal treatment layers,
          equal to 1 + 2*n_erlang.
        - 'none' (int): index of the untreated layer (always 0).
        - 'mAbs_stages' (list of int): indices of all mAbs Erlang
          stages, ordered from entry (just vaccinated) to exit
          (about to lose protection).
        - 'MV_stages' (list of int): indices of all MV Erlang stages,
          same ordering convention as mAbs_stages.
        - 'mAbs_entry' (int): index of the first mAbs stage; this is
          where newly vaccinated individuals enter.
        - 'MV_entry' (int): index of the first MV stage.
        - 'mAbs_all' (list of int): alias for 'mAbs_stages'.
        - 'MV_all' (list of int): alias for 'MV_stages'.
        - 'n_erlang' (int): the input value, stored for convenience.
    """
    n_trt = 1 + 2 * n_erlang
    mAbs_stages = list(range(1, 1 + n_erlang))
    MV_stages   = list(range(1 + n_erlang, 1 + 2 * n_erlang))

    return {
        'n_trt':       n_trt,
        'none':        0,
        'mAbs_stages': mAbs_stages,
        'MV_stages':   MV_stages,
        'mAbs_entry':  mAbs_stages[0],
        'MV_entry':    MV_stages[0],
        'mAbs_all':    mAbs_stages,
        'MV_all':      MV_stages,
        'n_erlang':    n_erlang,
    }


def expand_trt_layers(X: np.ndarray, n_erlang: int) -> np.ndarray:
    """Expand a 3-layer state array to the internal Erlang representation.

    Convert an array whose last axis has size 3 ([none, mAbs, MV])
    into an array whose last axis has size 1 + 2*n_erlang, with all
    mAbs individuals placed in the entry mAbs stage and all MV
    individuals placed in the entry MV stage. All intermediate Erlang
    stages are initialised to zero.

    This is the operation performed on initial conditions at the start
    of a simulation.

    Parameters
    ----------
    X : np.ndarray
        Input array with arbitrary leading dimensions and last axis of
        size 3. Typical shapes are (n_age, n_imm, 3) for a single
        compartment, or (T, n_age, n_imm, 3) for a time series.
    n_erlang : int
        Number of Erlang stages per treatment. If n_erlang == 1, the
        function returns a copy of X unchanged.

    Returns
    -------
    np.ndarray
        Expanded array with the same leading dimensions as X and last
        axis of size 1 + 2*n_erlang. Same dtype as X.
    """
    if n_erlang == 1:
        return X.copy()

    idx = get_trt_indices(n_erlang)
    shape_out = list(X.shape)
    shape_out[-1] = idx['n_trt']
    out = np.zeros(shape_out, dtype=X.dtype)

    out[..., idx['none']]       = X[..., 0]
    out[..., idx['mAbs_entry']] = X[..., 1]
    out[..., idx['MV_entry']]   = X[..., 2]

    return out


def collapse_trt_layers(X: np.ndarray, n_erlang: int = 1) -> np.ndarray:
    """Collapse the internal Erlang representation back to 3 layers.

    Sum all mAbs Erlang stages into a single mAbs layer, and likewise
    for MV, producing an array whose last axis has size 3
    ([none, mAbs, MV]).

    This is the operation performed on simulation outputs before they
    are returned to the user.

    Parameters
    ----------
    X : np.ndarray
        Input array whose last axis has size 1 + 2*n_erlang.
    n_erlang : int, optional
        Number of Erlang stages per treatment used to build X. If
        n_erlang == 1, the function returns a copy of X unchanged.
        Default is 1.

    Returns
    -------
    np.ndarray
        Array with the same leading dimensions as X and last axis of
        size 3. Same dtype as X.
    """
    if n_erlang == 1:
        return X.copy()

    idx = get_trt_indices(n_erlang)
    out_none = X[..., idx['none']]
    out_mAbs = np.sum(X[..., idx['mAbs_stages']], axis=-1)
    out_MV   = np.sum(X[..., idx['MV_stages']],   axis=-1)
    return np.stack([out_none, out_mAbs, out_MV], axis=-1)


def expand_VE_inf(VE_inf_3: np.ndarray, n_erlang: int = 1) -> np.ndarray:
    """Expand a 3-element vaccine-efficacy vector to the internal layout.

    Replicate the mAbs efficacy across all mAbs Erlang stages and the MV
    efficacy across all MV Erlang stages, producing a vector of length
    1 + 2*n_erlang aligned with the internal treatment axis.

    All stages of the same treatment share the same vaccine efficacy
    against infection.

    Parameters
    ----------
    VE_inf_3 : array-like of shape (3,)
        Vaccine efficacy against infection in the external 3-layer
        format: [VE_none, VE_mAbs, VE_MV]. VE_none is typically 0.
    n_erlang : int, optional
        Number of Erlang stages per treatment. If n_erlang == 1,
        the input is returned (as a float64 array) without modification.
        Default is 1.

    Returns
    -------
    np.ndarray of shape (1 + 2*n_erlang,), dtype float64
        Vaccine efficacy aligned with the internal treatment axis.
    """
    if n_erlang == 1:
        return np.asarray(VE_inf_3, dtype=np.float64)

    VE_inf_3 = np.asarray(VE_inf_3, dtype=np.float64)
    idx = get_trt_indices(n_erlang)
    VE_inf_full = np.zeros(idx['n_trt'], dtype=np.float64)
    VE_inf_full[idx['none']] = VE_inf_3[0]
    for s in idx['mAbs_stages']:
        VE_inf_full[s] = VE_inf_3[1]
    for s in idx['MV_stages']:
        VE_inf_full[s] = VE_inf_3[2]
    return VE_inf_full