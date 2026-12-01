"""Cumulative incidence from discrete-time cause-specific hazards (Aalen-Johansen form).

For each loan and month j = 0..J-1 after the landmark:

    S_j      = prod_{i <= j} (1 - h_default[i] - h_prepay[i])          survival to the end of month j
    CIF_e(j) = sum_{i <= j} S_{i-1} * h_e[i],   S_{-1} = 1

CIF_default(H - 1) is the probability of default within H months, with prepayment treated as a
competing event rather than as censoring.
"""
from __future__ import annotations

import numpy as np

#: h_default + h_prepay may exceed 1 by at most this much (softmax rounding); more is an error.
SUM_TOLERANCE = 1e-12


def cif(h_default, h_prepay):
    """Two (n, J) hazard arrays in month order -> (cif_default, cif_prepay, survival), each (n, J)."""
    h1 = np.asarray(h_default, dtype=float)
    h2 = np.asarray(h_prepay, dtype=float)
    if h1.ndim != 2 or h1.shape != h2.shape or h1.shape[1] == 0:
        raise ValueError("h_default and h_prepay must have the same shape (n, J) with J >= 1")
    if not (np.isfinite(h1).all() and np.isfinite(h2).all() and (h1 >= 0).all() and (h2 >= 0).all()):
        raise ValueError("hazards must be finite and >= 0")
    if (h1 + h2 > 1 + SUM_TOLERANCE).any():
        raise ValueError("h_default + h_prepay > 1 in at least one cell")
    survival = np.cumprod(np.maximum(1.0 - h1 - h2, 0.0), axis=1)        # max: drop -1e-16 when h1 + h2 ~ 1
    survival_before = np.hstack([np.ones((len(h1), 1)), survival[:, :-1]])  # S_{j-1}; column 0 = 1
    return np.cumsum(survival_before * h1, axis=1), np.cumsum(survival_before * h2, axis=1), survival
