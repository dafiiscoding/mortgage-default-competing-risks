"""Synthetic landmark data with known competing hazards, and the person-period expansion.

The real project uses licensed Freddie Mac data that cannot be shared. This generator produces data
with the same structure (one row per landmark, months to exit k, event type, censoring) and a known
true CIF, so every estimator in the package can be checked against the truth.

Convention (the one `ipcw` assumes): in month j a loan first faces default (1) or prepayment (2) from the
multinomial-logit hazards; if neither happens it may then be censored (event 0, k = j, observed event-free
through month j). Loans with no event and no censoring in months 0..H-1 get k = H, event 0.
"""
from __future__ import annotations

import numpy as np
from scipy.special import softmax


def true_hazards(X, beta_default, beta_prepay, base_default, base_prepay):
    """(n, J) default and prepay hazards: multinomial logit with month baselines (length J)."""
    X = np.asarray(X, dtype=float)
    eta1 = np.asarray(base_default)[None, :] + (X @ beta_default)[:, None]
    eta2 = np.asarray(base_prepay)[None, :] + (X @ beta_prepay)[:, None]
    p = softmax(np.stack([np.zeros_like(eta1), eta1, eta2]), axis=0)
    return p[1], p[2]


def simulate(n, H, beta_default, beta_prepay, base_default, base_prepay, censor_rate=0.0, seed=0):
    """Return X (n, p), k (n,), event (n,), and the true hazards (n, H) used to draw them."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(beta_default)))
    h1, h2 = true_hazards(X, np.asarray(beta_default), np.asarray(beta_prepay), base_default, base_prepay)
    k = np.full(n, H)
    event = np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    for j in range(H):
        u = rng.random(n)
        d = alive & (u < h1[:, j])
        p = alive & ~d & (u < h1[:, j] + h2[:, j])
        k[d | p] = j
        event[d], event[p] = 1, 2
        alive &= ~(d | p)
        censored = alive & (rng.random(n) < censor_rate)
        k[censored], alive[censored] = j, False
    return X, k, event, h1, h2


def person_period(X, k, event, H):
    """Expand landmarks to one row per observed month.

    Returns design (rows, H + p) with H month dummies first (unpenalised baseline), label y in {0, 1, 2},
    and the landmark index of each row. Event at k -> months 0..k with the event on the last row; censored
    at k -> months 0..k, no event; no event within H -> months 0..H-1.
    """
    X = np.asarray(X, dtype=float)
    k = np.asarray(k)
    event = np.asarray(event)
    n_rows = np.minimum(k, H - 1) + 1                           # last observed month is min(k, H - 1)
    idx = np.repeat(np.arange(len(k)), n_rows)
    month = np.arange(n_rows.sum()) - np.repeat(np.cumsum(n_rows) - n_rows, n_rows)
    y = np.where((month == k[idx]) & (event[idx] > 0), event[idx], 0)
    design = np.hstack([np.eye(H)[month], X[idx]])
    return design, y, idx
