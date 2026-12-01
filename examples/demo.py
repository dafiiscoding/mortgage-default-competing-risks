"""Why competing risks and IPCW matter, on synthetic data with a known answer.

Estimates the 12-month default probability five ways and compares each with the true CIF:
  1. discrete-time multinomial hazard -> CIF                 (main model of the project)
  2. fixed-horizon logistic with IPCW weights                (baseline model of the project)
  3. fixed-horizon logistic, censored loans simply dropped   (common shortcut: biased)
  4. 1 - Kaplan-Meier treating prepayment as censoring       (ignores competing risk: biased upward)
  5. fixed-horizon logistic, censored loans counted as "no default" (biased downward)

Run:  python examples/demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mortgage_cr import likelihood as lk  # noqa: E402
from mortgage_cr.cif import cif  # noqa: E402
from mortgage_cr.ipcw import ipcw_weights  # noqa: E402
from mortgage_cr.simulate import person_period, simulate  # noqa: E402

H = 12
BETA_DEFAULT = np.array([0.8, -0.5])
BETA_PREPAY = np.array([-0.3, 0.6])
BASE_DEFAULT = np.linspace(-6.0, -5.0, H)        # default hazard rises with loan age
BASE_PREPAY = np.full(H, -3.5)                   # prepayment ~3 % a month: the competing event dominates
CENSOR_RATE = 0.03
C = 1e4                                          # almost no penalty: we want the MLE here


def km_default_ignoring_prepay(k, event, H):
    """1 - KM where prepayment is treated as censoring: the classic competing-risks mistake."""
    surv = 1.0
    for j in range(H):
        at_risk = (k >= j).sum()
        d = ((k == j) & (event == 1)).sum()
        surv *= 1 - d / at_risk if at_risk else 1
    return 1 - surv


def main(n=60_000, seed=1):
    X, k, event, h1, h2 = simulate(n, H, BETA_DEFAULT, BETA_PREPAY, BASE_DEFAULT, BASE_PREPAY, CENSOR_RATE, seed)
    truth = cif(h1, h2)[0][:, -1]

    design, y, idx = person_period(X, k, event, H)
    hz = lk.fit(design, y, np.ones(len(y)), C, "hazard", n_base=H)
    grid = np.hstack([np.tile(np.eye(H), (n, 1)), np.repeat(X, H, axis=0)])
    p = lk.predict(hz, grid)
    cif_hazard = cif(p[:, 1].reshape(n, H), p[:, 2].reshape(n, H))[0][:, -1]

    Xl = np.hstack([np.ones((n, 1)), X])
    label = ((event == 1) & (k < H)).astype(int)
    w = ipcw_weights(k, event, H, np.ones(n))
    keep = w > 0
    lg_ipcw = lk.fit(Xl[keep], label[keep], w[keep], C, "logistic", n_base=1)
    observed = ~((event == 0) & (k < H))
    lg_drop = lk.fit(Xl[observed], label[observed], np.ones(observed.sum()), C, "logistic", n_base=1)
    lg_zero = lk.fit(Xl, label, np.ones(n), C, "logistic", n_base=1)

    rows = [
        ("true CIF", truth.mean(), 0.0),
        ("hazard model -> CIF", cif_hazard.mean(), np.abs(cif_hazard - truth).mean()),
        ("logistic + IPCW", lk.predict(lg_ipcw, Xl).mean(), np.abs(lk.predict(lg_ipcw, Xl) - truth).mean()),
        ("logistic, censored dropped", lk.predict(lg_drop, Xl).mean(), np.abs(lk.predict(lg_drop, Xl) - truth).mean()),
        ("logistic, censored = no default", lk.predict(lg_zero, Xl).mean(), np.abs(lk.predict(lg_zero, Xl) - truth).mean()),
        ("1 - KM, prepay as censoring", km_default_ignoring_prepay(k, event, H), float("nan")),
    ]
    print(f"n = {n:,} landmarks, H = {H} months, censoring {CENSOR_RATE:.0%}/month\n")
    print(f"{'estimator':34s} {'mean PD':>9s} {'mean |error|':>13s}")
    for name, mean, err in rows:
        print(f"{name:34s} {mean:9.4%} {err:13.5f}")
    return dict((name, (mean, err)) for name, mean, err in rows)


if __name__ == "__main__":
    main()
