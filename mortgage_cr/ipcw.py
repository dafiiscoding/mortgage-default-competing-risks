"""Inverse probability of censoring weights (IPCW) for a fixed horizon H.

G is the reverse Kaplan-Meier curve of the censoring time (marginal, design-weighted by w), on the
month-since-landmark axis k:

    c_j = sum w * [k = j, censored]      R_j = sum w * [k >= j]      (an event in month j stays in R_j)
    G(t) = prod_{j < t} (1 - c_j / R_j),  G(0) = 1,  only j < H

Weight (before multiplying by w): event at k < H -> 1 / G(k); no event within H -> 1 / G(H);
censored before H -> 0. A logistic model or a tree trained on the fixed-horizon label with these
weights targets the same quantity as CIF_default(H) from the hazard model.
"""
from __future__ import annotations

import numpy as np

#: G must stay above this wherever we divide by it; below it the weights are unstable, so fail.
G_MIN = 1e-12

CENSORED, DEFAULT, PREPAY = 0, 1, 2


def ipcw_weights(k, event, H, w):
    """IPCW factor (n,), not yet multiplied by w.

    k: months from landmark to exit; event: 1 default, 2 prepay, 0 censored / no event within H.
    """
    k = np.asarray(k)
    event = np.asarray(event)
    w = np.asarray(w, dtype=float)
    if k.ndim != 1 or event.shape != k.shape or w.shape != k.shape:
        raise ValueError("k, event and w must have the same shape (n,)")
    if H != int(H) or H < 1:
        raise ValueError(f"H = {H}: must be an integer >= 1")
    H = int(H)
    if not (np.isfinite(k).all() and (k >= 0).all() and (k == np.round(k)).all()):
        raise ValueError("k must be integers >= 0")
    k = k.astype(int)
    if not np.isin(event, (CENSORED, DEFAULT, PREPAY)).all():
        raise ValueError("event must be in {0, 1, 2}")
    if ((event > 0) & (k >= H)).any():
        raise ValueError(f"events must have k < H = {H}; k >= H means 'no event within H' (event = 0)")
    if not (np.isfinite(w).all() and (w > 0).all() and np.isfinite(w.sum())):
        raise ValueError("w must be finite and > 0")
    censored = (event == CENSORED) & (k < H)
    c = np.bincount(k[censored], weights=w[censored], minlength=H)                         # c_j, j < H
    R = np.bincount(np.minimum(k, H), weights=w, minlength=H + 1)[::-1].cumsum()[::-1][:H]  # R_j = sum w [k >= j]
    G = np.concatenate([[1.0], np.cumprod(1.0 - np.divide(c, R, out=np.zeros(H), where=R > 0))])  # G[t], t = 0..H
    t = np.where(event > 0, k, H)
    used = ~censored
    if (G[t[used]] <= G_MIN).any():
        raise ValueError(f"G <= {G_MIN} where a weight is needed (almost everything censored before H)")
    out = np.zeros(len(k))
    out[used] = 1.0 / G[t[used]]
    return out
