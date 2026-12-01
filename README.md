# Mortgage Default Prediction with Competing Risks

HUST Project II (2026). Predicting the probability that a performing US mortgage enters serious
delinquency (90+ days past due) within 12 or 36 months, with **prepayment as a competing risk**,
**point-in-time features**, and model comparisons decided by **pre-registered statistical tests**
on held-out time periods.

This repository contains the estimation core of the project (cumulative incidence, IPCW, weighted
likelihood, out-of-time calendar rules, paired inference), its tests, and a runnable demo on synthetic
data. The data pipeline and the experiment scripts stay private because they are built around the
Freddie Mac Single-Family Loan-Level Dataset, whose license does not allow redistribution. Result
numbers below are copied from the project report.

## Problem setup

- **Unit:** a *landmark* = one loan at one calendar month s. Population: loans that are current at s - 1.
  670,066 landmarks in the development sample.
- **Target:** first entry into 90+ days delinquency within H = 12 or 36 months after s.
  Prepayment / payoff ends the loan before default can happen, so it is a **competing event**, not censoring.
  The quantity to predict is the cumulative incidence CIF_default(H), not 1 - Kaplan-Meier.
- **Point-in-time features:** loan performance from month s - 1, macro series (unemployment) as first
  published and lagged to s - 2, encoders fit inside each training fold.
- **Censoring** (loan leaves the dataset for other reasons) is handled with IPCW.

## Models

| Model | How the H-month default probability is produced |
|---|---|
| Discrete-time multinomial hazard (main) | person-month rows, classes {no event, default, prepay}; hazards -> CIF (`mortgage_cr/cif.py`) |
| Fixed-horizon logistic | one row per landmark, label "default within H", IPCW weights (`mortgage_cr/ipcw.py`) |
| Gradient boosting (`HistGradientBoostingClassifier`) | same label and weights as the logistic model |

Hazard and logistic models are fit with the same weighted, L2-penalised likelihood
(`mortgage_cr/likelihood.py`, L-BFGS with analytic gradient). Three feature sets were compared:
K0 (22 features), K1 (12 features, main) and K2 (K1 + 4 features).

## Evaluation design

- **Four training windows** W1-W4 (landmarks 2000-02, 2004-06, 2011-12, 2013-14), each model fit separately.
- **Four held-out blocks** E1-E4 (different loans, landmark years 2003-06, 2007-10, 2010-13, 2015-18), each
  opened once after the analysis plan was frozen. E5 (2020-23) was excluded by a pre-declared COVID rule.
- **Leakage across time:** a landmark at s with horizon H sees outcomes up to s + H, so a (train, test, H)
  triple is labelled *in-time*, *clean* or *adjacent* before scoring (`mortgage_cr/timeline.py`).
- **Metric:** weighted log-loss difference between two models on the same landmarks
  (weights = design weight x IPCW); ROC-AUC and PD ratio reported alongside.
- **Inference:** cluster bootstrap by landmark month, inflated for autocorrelation (max of AR(1) and
  Newey-West), **Holm** correction within 4 families (18 + 24 + 6 + 8 = 56 pre-registered cells),
  practical margin 0.0010 in log-loss, power check before calling anything "not better"
  (`mortgage_cr/inference.py`).

## Results (from the project report)

Pre-registered hypotheses, development windows:

| Hypothesis | Result |
|---|---|
| Reduced set K1 (12) is not worse than K0 (22) | Non-inferior at H = 12 for all three algorithms; undetermined at H = 36 (in W2 K1 is worse by 0.0023-0.0028) |
| Adding 4 features (K2) beats K1 | Rejected: not better by more than 0.0010 in any of 6 cells |
| State unemployment helps; national unemployment does not | State: rejected (no gain above margin). National: confirmed (dropping it loses nothing above margin) |
| Changing the default definition (90+ -> 180+, payoff) changes conclusions | No change in classification |

Held-out blocks, K1 + hazard model. PD ratio = predicted / actual default rate (1 = right level):

| Block | H | Actual PD | Ratio W1 | Ratio W2 | Ratio W3 | Ratio W4 | AUC W1 | AUC W2 | AUC W3 | AUC W4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 12 | 0.36% | 0.65 | 1.13 | 4.74 | 4.43 | 0.86 | 0.87 | 0.86 | 0.86 |
| E1 | 36 | 1.22% | 0.71 | 1.35 | 3.26 | 2.54 | 0.84 | 0.83 | 0.83 | 0.83 |
| E2 | 12 | 2.49% | 0.12 | 0.20 | 1.40 | 1.52 | 0.75 | 0.74 | 0.76 | 0.76 |
| E2 | 36 | 8.54% | 0.11 | 0.23 | 0.69 | 0.55 | 0.73 | 0.73 | 0.74 | 0.73 |
| E3 | 12 | 0.38% | 0.14 | 0.33 | 1.29 | 1.06 | 0.64 | 0.64 | 0.83 | 0.82 |
| E3 | 36 | 1.18% | 0.19 | 0.52 | 1.09 | 0.88 | 0.64 | 0.63 | 0.82 | 0.82 |
| E4 | 12 | 0.33% | 0.12 | 0.38 | 1.28 | 0.99 | 0.64 | 0.64 | 0.80 | 0.81 |
| E4 | 36 | 1.78% | 0.11 | 0.38 | 0.63 | 0.50 | 0.60 | 0.59 | 0.73 | 0.74 |

What this says:

- **Inside a window the level is right**: out-of-fold PD ratio 0.94-1.03, calibration slope 0.95-1.04.
- **Ranking transfers better than level.** Models from the post-crisis windows (W3, W4) keep AUC
  0.73-0.86 on every block, but the predicted level is off by up to about 9x across economic regimes
  (ratio 0.11 for W1 on E2).
- **Platt scaling fit on development data does not fix it** (ratio changes only 0.97-1.10), because on
  development data the level was already right.
- **Overall AUC hides weak ranking at the top** (development windows): overall AUC 0.80-0.86, but within
  the two highest-risk deciles only 0.65-0.77.

## Limitations

- One data source (Freddie Mac); no house-price index features; "default" means 90+ days delinquent, not loss.
- The cause of the level shift (calendar, vintage, borrower mix) is not separated.
- Calibration by score decile is still off (low-risk deciles over-predicted) even when the total is right.
- An earlier version of the project reported a validation AUC of 0.861 that dropped to 0.771 on unseen
  data; this version was rebuilt with a frozen plan because of that.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q          # 34 tests, ~10 s
python examples/demo.py      # synthetic data, ~15 s
```

Demo output (true 12-month default probability is known by construction):

```
estimator                            mean PD  mean |error|
true CIF                             6.2343%       0.00000
hazard model -> CIF                  6.0815%       0.00169
logistic + IPCW                      6.1075%       0.00192
logistic, censored dropped           6.8070%       0.00581
logistic, censored = no default      5.0600%       0.01179
1 - KM, prepay as censoring          7.5865%           nan
```

The last three rows are common shortcuts; each is biased in a predictable direction.

## Layout

```
mortgage_cr/
  cif.py          hazards -> cumulative incidence (Aalen-Johansen, discrete time)
  ipcw.py         reverse Kaplan-Meier censoring weights for a fixed horizon
  likelihood.py   weighted multinomial-hazard / cloglog / logistic likelihood + L-BFGS
  timeline.py     training windows, held-out blocks, in-time / clean / adjacent labels
  inference.py    cluster bootstrap SE, autocorrelation inflation, Holm, decision labels
  simulate.py     synthetic competing-risk data and person-period expansion
tests/            closed-form recovery, gradient checks, sklearn cross-check, calendar labels
examples/demo.py  the comparison above
```
