"""Weighted, L2-penalised maximum likelihood fitted with L-BFGS.

Minimise  L(beta) = sum_i s_i * (-log p(y_i | x_i)) + (1 / (2C)) * sum_{c >= n_base} sum_e beta_{c,e}^2,
with s = weights * n / sum(weights) and eta_e = x @ beta_e. The first n_base columns of X are baseline
columns (month dummies for the hazard model, the intercept for logistic) and are not penalised.

    "hazard"          multinomial logit, class 0 (no event) is the reference:
                      p(e) = exp(eta_e) / (1 + exp(eta_1) + exp(eta_2)),  e = 1 default, 2 prepay
    "hazard_cloglog"  sensitivity variant, grouped form of a continuous-time proportional hazard:
                      Lambda = exp(eta_1) + exp(eta_2),  p(0) = exp(-Lambda),
                      p(e) = (1 - exp(-Lambda)) * exp(eta_e) / Lambda
    "logistic"        p(1) = 1 / (1 + exp(-eta))

The objective is divided by n so the tolerance does not depend on sample size (sklearn's lbfgs does
the same). The analytic gradient is checked against finite differences in the tests.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

#: model type -> number of eta columns (class 0 is the reference).
N_ETA = {"hazard": 2, "hazard_cloglog": 2, "logistic": 1}
#: L-BFGS-B settings as in sklearn LogisticRegression, with a tighter gtol.
LBFGS_OPTIONS = {"maxiter": 10_000, "maxls": 50, "gtol": 1e-10, "ftol": 64 * np.finfo(float).eps}
#: After optimisation, max |d(L/n)/d beta| above this means no convergence: raise, never return a partial fit.
CONVERGENCE_TOL = 1e-6
#: cloglog: below this Lambda use a Taylor expansion (the direct formula becomes 0/0).
SMALL_LAMBDA = 1e-4
#: cloglog: cap log Lambda before exp. Line search can try huge eta; exp(-e^500) is already 0 in float64,
#: so the cap changes no probability but keeps loss and gradient finite.
LOG_LAMBDA_CAP = 500.0


def _check(X, y, weights, C, kind, n_base):
    if kind not in N_ETA:
        raise ValueError(f"kind = {kind!r}: expected one of {sorted(N_ETA)}")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    weights = np.asarray(weights, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0 or y.shape != (len(X),) or weights.shape != (len(X),):
        raise ValueError("X must be (n, p) with n, p >= 1; y and weights must be (n,)")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN/inf")
    classes = (0, 1) if kind == "logistic" else (0, 1, 2)
    if not np.isin(y, classes).all():
        raise ValueError(f"y has values outside {classes}")
    missing = [c for c in classes if not (y == c).any()]
    if missing:
        raise ValueError(f"class {missing} has no rows: its coefficients are not identified")
    if not (np.isfinite(weights).all() and (weights > 0).all() and np.isfinite(weights.sum())):
        raise ValueError("weights must be finite and > 0 (drop zero-weight rows before fitting)")
    if not (np.isfinite(C) and C > 0):
        raise ValueError(f"C = {C}: must be finite and > 0")
    if n_base != int(n_base) or not 0 <= n_base <= X.shape[1]:
        raise ValueError(f"n_base = {n_base}: must be an integer in [0, {X.shape[1]}]")
    return X, y.astype(int), weights


def _cloglog(eta):
    """log Lambda, pi_e = exp(eta_e) / Lambda (n, 2), capped Lambda."""
    log_lam = logsumexp(eta, axis=1)
    pi = np.exp(eta - log_lam[:, None])
    lam = np.exp(np.minimum(log_lam, LOG_LAMBDA_CAP))
    return log_lam, pi, lam


def _per_row(eta, y, kind):
    """Per-row loss -log p(y_i | eta_i) (n,) and its derivative w.r.t. eta (n, n_eta)."""
    if kind == "logistic":
        z = eta[:, 0]
        return np.logaddexp(0.0, z) - y * z, (expit(z) - y)[:, None]
    one_hot = np.eye(3)[y][:, 1:]                                         # 1[y = e], e = 1, 2
    if kind == "hazard":
        full = np.column_stack([np.zeros(len(eta)), eta])                 # eta_0 = 0 (reference)
        loss = logsumexp(full, axis=1) - full[np.arange(len(y)), y]       # log-softmax, no log(max(p, eps))
        return loss, softmax(full, axis=1)[:, 1:] - one_hot
    # hazard_cloglog. y = 0: -log p(0) = Lambda, derivative w.r.t. eta_e = pi_e * Lambda.
    # y = e: -log p(e) = -g(Lambda) - eta_e with g = log((1 - e^-Lambda) / Lambda); derivative w.r.t. eta_k is
    # pi_k * b(Lambda) - 1[k = e] with b = 1 - Lambda / (e^Lambda - 1). Small Lambda: g ~ -L/2 + L^2/24, b ~ L/2 - L^2/12.
    log_lam, pi, lam = _cloglog(eta)
    g, b = np.empty(len(lam)), np.empty(len(lam))
    small = lam < SMALL_LAMBDA
    g[small] = -lam[small] / 2 + lam[small] ** 2 / 24
    b[small] = lam[small] / 2 - lam[small] ** 2 / 12
    big = ~small
    p_event = -np.expm1(-lam[big])                                        # 1 - e^-Lambda, accurate for small Lambda
    g[big] = np.log(p_event) - log_lam[big]
    b[big] = 1 - lam[big] * np.exp(-lam[big]) / p_event
    has_event = y > 0
    loss = np.where(has_event, -g - eta[np.arange(len(y)), np.maximum(y, 1) - 1], lam)
    return loss, np.where(has_event[:, None], pi * b[:, None] - one_hot, pi * lam[:, None])


def _objective(beta, X, y, s, C, n_base, kind):
    """(L / n, d(L / n)/d beta) at flat beta; s already normalised to mean 1."""
    B = beta.reshape(X.shape[1], N_ETA[kind])
    loss, d = _per_row(X @ B, y, kind)
    penalised = np.ones((X.shape[1], 1))
    penalised[:n_base] = 0.0
    n = len(y)
    f = (s @ loss + (penalised * B ** 2).sum() / (2 * C)) / n
    g = (X.T @ (s[:, None] * d) + penalised * B / C) / n
    return f, g.ravel()


def fit(X, y, weights, C, kind, n_base):
    """Minimise L(beta). Returns a model dict for `predict`; raises RuntimeError if L-BFGS does not converge."""
    X, y, weights = _check(X, y, weights, C, kind, n_base)
    s = weights * (len(y) / weights.sum())
    q = N_ETA[kind]
    res = minimize(_objective, np.zeros(X.shape[1] * q), args=(X, y, s, float(C), int(n_base), kind),
                   method="L-BFGS-B", jac=True, options=LBFGS_OPTIONS)
    grad_max = float(np.abs(res.jac).max())
    if not (np.isfinite(res.fun) and np.isfinite(res.x).all()) or grad_max > CONVERGENCE_TOL:
        raise RuntimeError(f"L-BFGS did not converge ({kind}, C = {C}): {res.message}; max|grad| = {grad_max:.1e}")
    return {"kind": kind, "beta": res.x.reshape(X.shape[1], q), "n_base": int(n_base), "C": float(C),
            "n_iter": int(res.nit), "grad_max": grad_max}


def predict(model, X):
    """hazard, hazard_cloglog: (n, 3) [no event, default, prepay], rows sum to 1. logistic: (n,) P(y = 1)."""
    X = np.asarray(X, dtype=float)
    B = model["beta"]
    if X.ndim != 2 or X.shape[1] != B.shape[0] or not np.isfinite(X).all():
        raise ValueError(f"X must be finite with shape (n, {B.shape[0]}) as in fit")
    eta = X @ B
    if model["kind"] == "logistic":
        return expit(eta[:, 0])
    if model["kind"] == "hazard":
        return softmax(np.column_stack([np.zeros(len(eta)), eta]), axis=1)
    if model["kind"] == "hazard_cloglog":
        _, pi, lam = _cloglog(eta)
        return np.column_stack([np.exp(-lam), pi * -np.expm1(-lam)[:, None]])
    raise ValueError(f"kind = {model['kind']!r}: expected one of {sorted(N_ETA)}")
