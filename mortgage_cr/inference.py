"""Paired comparison of two models on the same landmarks: standard error, Holm correction, cell labels.

delta = weighted mean of (loss_A - loss_B) over landmarks, weights = design weight x IPCW.
Landmarks in the same calendar month share the same macro shock, so they are resampled together
(cluster bootstrap by landmark month), and the bootstrap SE is inflated for autocorrelation across
months by max(AR(1), Newey-West) factor computed on the monthly delta series.

Pre-registered decision rules (practical margin 0.0010 in log-loss):
    "better"         one-sided test passes Holm AND delta >= margin in at least r of the windows
    "reversed"       the opposite one-sided test passes Holm
    "not better"     neither, and the test had enough power after Holm
    "undetermined"   otherwise
Non-inferiority cells: "non-inferior" (passes Holm) · "worse than margin" · "undetermined".
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

MARGIN = 0.0010
ALPHA = 0.05


def monthly_series(loss_diff: np.ndarray, weight: np.ndarray, month: np.ndarray) -> np.ndarray:
    """d_t = weighted mean of the loss difference in month t, in increasing month order; empty months dropped."""
    t, inv = np.unique(month, return_inverse=True)
    num = np.bincount(inv, weights=weight * loss_diff, minlength=len(t))
    den = np.bincount(inv, weights=weight, minlength=len(t))
    return num[den > 0] / den[den > 0]


def inflation_ar1(d: np.ndarray) -> float:
    x = np.asarray(d, dtype=float) - np.mean(d)
    if len(x) < 3 or x @ x == 0:
        return float("nan")
    r1 = float(np.clip((x[1:] @ x[:-1]) / (x @ x), -0.99, 0.99))
    return math.sqrt((1 + r1) / (1 - r1))


def inflation_newey_west(d: np.ndarray) -> float:
    """Bartlett kernel, bandwidth floor(4 n^(1/3)): c^2 = 1 + 2 sum_l (1 - l/(L+1)) rho_l."""
    x = np.asarray(d, dtype=float) - np.mean(d)
    n = len(x)
    if n < 3 or x @ x == 0:
        return float("nan")
    L = min(int(math.floor(4 * n ** (1 / 3))), n - 1)
    g0 = x @ x
    c2 = 1 + 2 * sum((1 - l / (L + 1)) * (x[l:] @ x[:-l]) / g0 for l in range(1, L + 1))
    return math.sqrt(max(c2, 0.0))


def inflation(d: np.ndarray) -> float:
    vals = [v for v in (inflation_ar1(d), inflation_newey_west(d)) if np.isfinite(v)]
    return max(vals) if vals else float("nan")


def cluster_bootstrap_se(loss_diff: np.ndarray, weight: np.ndarray, month: np.ndarray, B: int = 2000,
                         rng: np.random.Generator | None = None) -> float:
    """SE of the weighted mean difference, resampling landmark months with replacement; models stay fixed."""
    rng = np.random.default_rng(20261004) if rng is None else rng
    t, inv = np.unique(month, return_inverse=True)
    num = np.bincount(inv, weights=weight * loss_diff, minlength=len(t))
    den = np.bincount(inv, weights=weight, minlength=len(t))
    draw = rng.integers(0, len(t), size=(B, len(t)))
    return float(np.std(num[draw].sum(axis=1) / den[draw].sum(axis=1), ddof=1))


def adjusted_se(bootstrap_se: float, c: float) -> float:
    """Never deflate: the inflation factor is floored at 1."""
    return bootstrap_se * max(1.0, c if np.isfinite(c) else 1.0)


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (family-wise error control)."""
    order = sorted(p_values, key=p_values.get)
    m = len(order)
    out, running = {}, 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * p_values[key]))
        out[key] = running
    return out


def power_factor(m: int, k: int, two_sided: bool, G: int | None) -> float:
    """Quantile at alpha / (m k) (halved if two-sided) plus the 0.80 quantile; z if G is None, else t(G - 1)."""
    level = ALPHA / (m * k) / (2 if two_sided else 1)
    q = (lambda p: stats.norm.ppf(p)) if G is None else (lambda p: stats.t.ppf(p, G - 1))
    return float(q(1 - level) + q(0.80))


def powered_after_holm(se: dict[str, float], factor: dict[str, float], r: int, margin: float = MARGIN) -> bool:
    """At least r windows have factor x SE <= margin; a window with NaN SE does not count."""
    return sum(1 for w, s in se.items() if np.isfinite(s) and factor[w] * s <= margin) >= r


def windows_needed(n: int) -> int:
    """r = ceil(0.75 n): 3 of 4 windows."""
    return math.ceil(0.75 * n)


def label_better(passes_holm: bool, reversed_passes_holm: bool, n_windows_over_margin: int, r: int,
                 powered: bool) -> str:
    if passes_holm and n_windows_over_margin >= r:
        return "better"
    if reversed_passes_holm:
        return "reversed"
    if powered:
        return "not better"
    return "undetermined"


def label_non_inferior(passes_holm: bool, p_worse: float, m: int) -> str:
    if passes_holm:
        return "non-inferior"
    if p_worse <= ALPHA / m:
        return "worse than margin"
    return "undetermined"
