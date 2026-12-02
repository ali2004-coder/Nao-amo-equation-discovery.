# Discovering the equations linking the NAO and the AMO from 158 years of data

Can machine learning recover the equations that couple the **North Atlantic Oscillation (NAO)**, an atmospheric
pattern, and the **Atlantic Multidecadal Oscillation (AMO)**, a slow ocean-temperature pattern, from winter
observations alone (1865–2022)?

This repository compares four ways to discover a dynamical system `dX/dt = f(X)` from data: a linear coupled
model, a physically motivated stochastic model, **SINDy** (sparse regression) and a **neural network**. Every model
is tested on years it never saw (1991–2022).

![Winter NAO and AMO, 1865-2022](results/figures/01_series.png)

## Key findings

| | |
|---|---|
| **The data are best described by a simple stochastic model.** | NAO behaves almost like white noise from one winter to the next (it relaxes in about one year). AMO is a damped "red noise" with a time scale of **τ ≈ 3.7 years** (95% CI 2.3–4.6). This is Hasselmann's classic picture of a slow ocean integrating fast atmospheric noise. |
| **Nonlinear models do not generalize.** | A full quadratic SINDy model and a neural network fit the training years better, but they are worse on 1991–2022. Sparse SINDy, with its threshold chosen by cross-validation, throws away the nonlinear AMO terms and recovers the linear model. |
| **Predictability is short.** | Out of sample, the models beat persistence for next year's AMO (RMSE 0.178 vs 0.188 °C, −5%). From 2 years on, nobody beats persistence. |
| **The derivative estimator matters more than the model.** | With smoothed (Savitzky–Golay) derivatives, the fitted coupling collapses to zero (R² ≈ 0). This is a mathematical consequence of stationarity, explained below. |
| **One signal is still missing.** | Observations show NAO leading AMO by 6–18 years (correlation up to 0.18), as reported in the literature. The fitted model does not reproduce it, which points to a delayed ocean response (AMOC) as the next ingredient. |

## Context

This project grew out of two pieces of work at the École Hassania des Travaux Publics (EHTP, Casablanca):

1. **A group statistics project**, supervised by Salem Nafiri. Parameters of a two-equation NAO–AMO model were
   estimated with `curve_fit`, linear regression, Bayesian optimization and a stacking ensemble. The group already
   noted that stacking breaks the time order through random splits, which makes it unsuited to time series.
2. **My engineering internship at the Direction Générale de la Météorologie (DGM, Casablanca)**, supervised by
   Fouad El Guadouali (DGM) and Salem Nafiri (EHTP). It extended the work to wavelet denoising, SINDy and
   physics-informed neural networks.

This repository is a clean, fully reproducible rewrite of the internship pipeline. It adds what a rigorous answer
requires: a chronological train/test split, forecast baselines, bootstrap uncertainty and a check of the derivative
estimator. Some conclusions changed along the way. The internship report showed high in-sample R² for the nonlinear
models and the PINN. Under out-of-sample evaluation, those gains do not hold up.

## Data

`data/NAO_AMO_DATA.xlsx` holds the January, February and March values of the NAO index and of the North Atlantic
sea-surface-temperature anomaly for every year from 1865 to 2022 (474 rows). The data were provided by the DGM and
compiled from public archives.

Preprocessing (`src/data.py`):

- **Winter mean (JFM) per year**, giving 158 values per index. Winter is when the NAO is strongest and when it
  matters most for Moroccan rainfall.
- **Linear detrending.** The AMO is, by definition, the detrended North Atlantic SST (Enfield et al., 2001). This
  removes the warming trend of about 0.36 °C per century. The NAO is detrended in the same way.

## Method

### 1. Frame it as a stochastic system

A climate index is not a smooth deterministic trajectory. It is a signal driven by weather noise:

```
dX = f(X) dt + noise,      X = (NAO, AMO)
```

The goal is to estimate the **drift** `f`. With one value per year, the consistent estimator is the Euler pair
`(X_t, X_{t+1} − X_t)`: regressing next year's change on this year's state.

### 2. The derivative pitfall

The internship estimated `dX/dt` with a centered Savitzky–Golay filter, sometimes after wavelet denoising. For a
**stationary** process this cannot work. A centered derivative is uncorrelated with the current level, because
`E[x · dx/dt] = ½ d/dt E[x²] = 0`. Any damping term then becomes invisible.

| Derivative estimator | AMO drift R², 1865–1990 | AMO drift R², 1991–2022 | Fitted AMO damping (per year) | Next-year AMO RMSE on real data |
|---|---:|---:|---:|---:|
| Savitzky–Golay, raw data | 0.001 | −0.153 | +0.002 | 0.188 |
| Savitzky–Golay, wavelet-denoised | −0.004 | −0.617 | −0.003 | 0.188 |
| Forward difference, wavelet-denoised | 0.026 | −0.738 | −0.036 | 0.185 |
| **Forward difference, raw data (used here)** | **0.141** | **0.097** | **−0.280** | **0.178** |

Only the forward difference on raw data recovers the AMO's damping. It is also the only estimator that turns into a
real forecasting gain.

### 3. Models (`src/models.py`)

| Model | Form | Why it is here |
|---|---|---|
| Linear coupled | `dX/dt = A X` (2-D Ornstein–Uhlenbeck process) | Baseline from the original project |
| Hasselmann stochastic model | `dNAO/dt = −a NAO`, `dAMO/dt = c NAO − AMO/τ` | Physically interpretable: the ocean integrates atmospheric noise (Hasselmann, 1976) |
| SINDy | Sparse regression on a library {NAO, AMO, NAO², NAO·AMO, AMO²} with STLSQ (PySINDy) | Discovers which terms matter. Threshold chosen by forward-chaining cross-validation on the training years only |
| Ensemble-SINDy | 500 SINDy fits on 10-year block-bootstrap samples | Probability that each term belongs in the equation (Fasel et al., 2022) |
| Neural drift | MLP 2→16→16→2, weight decay, early stopping (PyTorch) | Flexible check: if it does not win out of sample, the missing skill is not hidden nonlinearity |

### 4. Evaluation

- **Chronological split:** models are fitted on 1865–1990 and tested on 1991–2022. Nothing from the test period
  is used to choose a hyperparameter.
- **Drift R²** on the test years.
- **k-year-ahead forecasts** (k = 1, 2, 5, 10), launched from every observed state in the test period. They are
  compared with **persistence** (the index stays the same) and **climatology** (the index returns to 0).
- **Block-bootstrap confidence intervals** (10-year blocks) for the physical parameters.
- **Physical check:** 1,000 simulations of the fitted stochastic model, comparing the lagged NAO–AMO correlations
  with the observed ones.

## Results

### Out-of-sample drift R² (test years 1991–2022)

| Model | NAO, train | AMO, train | **NAO, test** | **AMO, test** |
|---|---:|---:|---:|---:|
| Linear coupled | 0.438 | 0.141 | 0.498 | 0.097 |
| Hasselmann stochastic model | 0.438 | 0.141 | 0.498 | 0.097 |
| SINDy, full quadratic library | 0.451 | 0.170 | 0.522 | 0.001 |
| SINDy, CV-selected threshold (0.2) | 0.449 | 0.141 | 0.518 | 0.096 |
| Neural drift (MLP) | 0.457 | 0.164 | 0.469 | 0.022 |

The flexible models gain 0.02–0.03 of training R² on the AMO, then fall below the linear model on unseen years
(0.001 and 0.022 vs 0.097): classic overfitting with 125 training years. The NAO drift R² of about 0.5 mostly reflects the fact that the NAO forgets its
previous winter. It does not mean the NAO is predictable: next-year NAO forecasts are no better than climatology
(RMSE 1.156 vs 1.156).

### Forecast skill

![AMO forecast skill](results/figures/02_forecast_skill.png)

| AMO forecast RMSE (°C), 1991–2022 | 1 year | 2 years | 5 years | 10 years |
|---|---:|---:|---:|---:|
| Climatology | 0.251 | 0.254 | 0.255 | 0.278 |
| Persistence | 0.188 | 0.190 | **0.213** | **0.260** |
| Hasselmann / linear coupled | **0.178** | **0.189** | 0.232 | 0.275 |
| SINDy, CV-selected | 0.178 | 0.190 | 0.233 | 0.275 |
| SINDy, full quadratic | 0.187 | 0.197 | 0.236 | 0.276 |
| Neural drift (MLP) | 0.185 | 0.192 | 0.239 | 0.289 |

Beyond two years, persistence wins. The 1991–2022 AMO rose steadily (see the first figure), and any model that
relaxes toward the long-term mean is penalized for it.

### Which terms survive? (Ensemble-SINDy)

<img src="results/figures/04_sindy_inclusion.png" width="420" alt="Ensemble-SINDy inclusion probabilities">

The AMO equation is clear: only the damping term `AMO` survives (100% of bootstrap fits). Every nonlinear term stays
below 10%. In the NAO equation, AMO-dependent terms appear in 55–79% of the fits, but they do not improve
out-of-sample skill. They are best read as weak, uncertain effects.

### Physical parameters (full record, block bootstrap)

| Parameter | Estimate | 95% CI |
|---|---:|---:|
| NAO self-damping `a` (per year) | −0.90 | [−1.04, −0.75] |
| NAO → AMO forcing `c` | 0.005 | [−0.021, 0.022] |
| AMO damping `−1/τ` (per year) | −0.27 | [−0.43, −0.22] |
| **AMO time scale τ (years)** | **3.7** | **[2.3, 4.6]** |

The instantaneous NAO → AMO forcing is not significant: its interval contains 0. Discovered equations are in
[`results/equations.md`](results/equations.md).

### What the model misses

![Lagged NAO-AMO correlation](results/figures/03_lag_correlation.png)

The fitted stochastic model reproduces the observed lag-0 relation. It does **not** reproduce the positive
correlations when the NAO leads by 6–18 years, which repeatedly touch the edge of the model's 90% range. This matches
the literature: the NAO drives the ocean circulation (AMOC), which warms the North Atlantic 15–20 years later
(Li et al., 2013). A local-in-time ODE of two indices cannot represent this delay.

## Next steps

- Add the delayed ocean response explicitly: integrated past NAO as a library term, or a delay differential equation.
- Weak-form SINDy, which avoids pointwise derivatives altogether.
- Standardize the variables before thresholding. NAO and AMO differ in scale by about 5×, and a single threshold
  treats their coefficients differently.
- Add monthly or annual-mean data and other modes (ENSO, AMOC proxies).

## Reproduce

```bash
pip install -r requirements.txt
python -m src.run_all          # about 30 s on a laptop; writes results/ and results/figures/
```

```
├── data/NAO_AMO_DATA.xlsx
├── src/
│   ├── data.py       loading, winter means, detrending, derivatives, wavelet denoising
│   ├── models.py     linear, Hasselmann, SINDy (+ CV, ensemble), neural drift
│   └── run_all.py    full study: metrics, bootstrap, figures
└── results/          CSV tables, discovered equations, figures
```

## References

- Brunton, Proctor & Kutz (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *PNAS*.
- de Silva et al. (2020). PySINDy: a Python package for the sparse identification of nonlinear dynamics from data. *JOSS*.
- Fasel, Kutz, Brunton & Brunton (2022). Ensemble-SINDy: robust sparse model discovery in the low-data, high-noise limit. *Proc. R. Soc. A*.
- Hasselmann (1976). Stochastic climate models, Part I: Theory. *Tellus*.
- Enfield, Mestas-Nuñez & Trimble (2001). The Atlantic multidecadal oscillation and its relation to rainfall and river flows in the continental U.S. *GRL*.
- Li, Sun & Jin (2013). NAO implicated as a predictor of Northern Hemisphere mean temperature multidecadal variability. *GRL*.

## Author

Ali Ait Lahcen, engineering student in applied mathematics (EHTP, Casablanca / École des Ponts ParisTech, double degree).
