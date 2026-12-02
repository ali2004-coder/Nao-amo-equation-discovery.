"""Runs the whole study and writes every number and figure used in the README.

    python -m src.run_all

Outputs (results/):
    metrics_drift.csv        out-of-sample R2 of the estimated drift, per model
    metrics_forecast.csv     RMSE of k-year-ahead forecasts vs persistence/climatology
    derivative_pitfall.csv   how the derivative estimator changes the conclusions
    hasselmann_bootstrap.csv coefficient confidence intervals
    sindy_inclusion.csv      Ensemble-SINDy inclusion probabilities
    equations.md             discovered equations
    figures/*.png

Wavelet denoising is applied to the whole record here (as in the original
internship), which slightly favours it; it still loses out of sample.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import (TRAIN_END, centered_derivative, forward_difference, load_annual,
                   state_matrix, wavelet_denoise)
from .models import (HasselmannDrift, LinearDrift, NeuralDrift, SindyDrift,
                     choose_threshold, ensemble_inclusion)

OUT = "results"
FIG = os.path.join(OUT, "figures")
HORIZONS = [1, 2, 5, 10]
SEED = 0

# reference palette (validated categorical slots, light mode)
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
    "axes.titleweight": "bold", "axes.titlesize": 11,
})


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def forecast_rmse(model, years, X, k, start_year):
    """k-year-ahead deterministic forecasts launched from every observed state
    of year >= start_year whose target is still in the record."""
    idx = [i for i in range(len(X) - k) if years[i] >= start_year]
    preds = []
    for i in idx:
        x = X[i].copy()
        for _ in range(k):
            x = model.step(x)
        preds.append(x)
    preds, obs = np.array(preds), X[[i + k for i in idx]]
    return np.sqrt(np.mean((preds - obs) ** 2, axis=0)), preds, obs


class Persistence:
    name = "Persistence (x stays the same)"
    def step(self, x): return x


class Climatology:
    name = "Climatology (x = 0)"
    def step(self, x): return np.zeros_like(x)


def block_bootstrap(X, dX, n_boot=2000, block=10, seed=SEED):
    rng = np.random.default_rng(seed)
    n, out = len(X), []
    for _ in range(n_boot):
        starts = rng.integers(0, n - block, size=n // block + 1)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        m = HasselmannDrift().fit(X[idx], dX[idx])
        out.append([m.A[0, 0], m.A[1, 0], m.A[1, 1], m.tau])
    return np.array(out)


def simulate_cross_corr(model, n_years, n_runs=1000, lags=range(-20, 21), seed=SEED):
    """Cross-correlation corr(NAO_t, AMO_{t+lag}) of series simulated by the
    fitted stochastic model (Euler-Maruyama with the residual covariance)."""
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(model.noise_cov)
    lags = list(lags)
    res = np.empty((n_runs, len(lags)))
    for r in range(n_runs):
        x, xs = np.zeros(2), []
        for _ in range(n_years + 100):
            x = model.step(x) + L @ rng.standard_normal(2)
            xs.append(x)
        xs = np.array(xs[100:])
        res[r] = [lag_corr(xs[:, 0], xs[:, 1], k) for k in lags]
    return np.array(lags), res


def lag_corr(a, b, k):
    if k >= 0:
        return np.corrcoef(a[: len(a) - k], b[k:])[0, 1]
    return np.corrcoef(a[-k:], b[: len(b) + k])[0, 1]


def main():
    os.makedirs(FIG, exist_ok=True)
    annual = load_annual()
    years, X = state_matrix(annual)
    yt, Xt, dX = forward_difference(years, X)
    tr = yt < TRAIN_END          # pairs (t, t+1) entirely inside 1865-1990
    te = yt >= TRAIN_END         # pairs whose target year is 1991-2022

    # ------------------------------------------------------------------ models
    thresholds = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
    best_thr, cv = choose_threshold(Xt[tr], dX[tr], thresholds)
    models = [
        LinearDrift(),
        HasselmannDrift(),
        SindyDrift(0.0, name="SINDy, full quadratic library (no sparsity)"),
        SindyDrift(best_thr, name=f"SINDy, CV-selected threshold ({best_thr})"),
        NeuralDrift(),
    ]
    rows = []
    for m in models:
        m.fit(Xt[tr], dX[tr])
        p = m.predict(Xt)
        rows.append(dict(model=m.name,
                         r2_nao_train=r2(dX[tr, 0], p[tr, 0]), r2_amo_train=r2(dX[tr, 1], p[tr, 1]),
                         r2_nao_test=r2(dX[te, 0], p[te, 0]), r2_amo_test=r2(dX[te, 1], p[te, 1])))
    drift = pd.DataFrame(rows)
    drift.to_csv(f"{OUT}/metrics_drift.csv", index=False, float_format="%.3f")
    pd.DataFrame({"threshold": list(cv), "cv_mse": list(cv.values())}).to_csv(
        f"{OUT}/sindy_threshold_cv.csv", index=False, float_format="%.5f")
    print(drift.round(3).to_string(index=False))
    print("CV-selected SINDy threshold:", best_thr)

    # --------------------------------------------------------------- forecasts
    frows = []
    for m in [Climatology(), Persistence()] + models:
        for k in HORIZONS:
            rmse, *_ = forecast_rmse(m, years, X, k, TRAIN_END)
            frows.append(dict(model=m.name, horizon_years=k, rmse_nao=rmse[0], rmse_amo=rmse[1]))
    fc = pd.DataFrame(frows)
    fc.to_csv(f"{OUT}/metrics_forecast.csv", index=False, float_format="%.4f")
    print(fc.pivot(index="model", columns="horizon_years", values="rmse_amo").round(3))

    # ----------------------------------------------------- derivative pitfall
    pit = []
    X_den = np.c_[wavelet_denoise(X[:, 0]), wavelet_denoise(X[:, 1])]
    yrs_full = years
    for label, Z, kind in [
        ("Savitzky-Golay derivative, raw data", X, "centered"),
        ("Savitzky-Golay derivative, wavelet-denoised data", X_den, "centered"),
        ("Forward difference, wavelet-denoised data", X_den, "forward"),
        ("Forward difference, raw data (used here)", X, "forward"),
    ]:
        if kind == "centered":
            S, D, ys = Z, centered_derivative(Z), yrs_full
        else:
            ys, S, D = forward_difference(yrs_full, Z)
        a, b = ys < TRAIN_END, ys >= TRAIN_END
        lm = LinearDrift().fit(S[a], D[a])
        P = lm.predict(S)
        # skill on the quantity that matters: next year's observed AMO
        amo_rmse, *_ = forecast_rmse(lm, years, X, 1, TRAIN_END)
        pit.append(dict(derivative=label,
                        r2_amo_train=r2(D[a, 1], P[a, 1]), r2_amo_test=r2(D[b, 1], P[b, 1]),
                        amo_damping_per_year=lm.A[1, 1], one_year_amo_rmse_on_real_data=amo_rmse[1]))
    pit = pd.DataFrame(pit)
    pit.to_csv(f"{OUT}/derivative_pitfall.csv", index=False, float_format="%.3f")
    print(pit.round(3).to_string(index=False))

    # ------------------------------------------- Hasselmann physics + bootstrap
    hm = HasselmannDrift().fit(Xt, dX)  # full record for the physical estimate
    boot = block_bootstrap(Xt, dX)
    names = ["NAO self-damping a", "NAO -> AMO forcing c", "AMO damping -1/tau", "AMO time scale tau (years)"]
    point = [hm.A[0, 0], hm.A[1, 0], hm.A[1, 1], hm.tau]
    bs = pd.DataFrame({"parameter": names, "estimate": point,
                       "ci_2.5": np.percentile(boot, 2.5, axis=0),
                       "ci_97.5": np.percentile(boot, 97.5, axis=0)})
    bs.to_csv(f"{OUT}/hasselmann_bootstrap.csv", index=False, float_format="%.4f")
    print(bs.round(4).to_string(index=False))

    # -------------------------------------------------------- Ensemble-SINDy
    lib, incl = ensemble_inclusion(Xt, dX, threshold=best_thr if best_thr > 0 else 0.05)
    inc = pd.DataFrame(incl.T, index=lib, columns=["d(NAO)/dt", "d(AMO)/dt"])
    inc.to_csv(f"{OUT}/sindy_inclusion.csv", float_format="%.3f")
    print(inc.round(2))

    # ------------------------------------------------------------- equations
    full_sindy = SindyDrift(best_thr).fit(Xt, dX)
    with open(f"{OUT}/equations.md", "w") as f:
        f.write("# Discovered equations (fitted on the full record 1865-2022, time in years)\n\n")
        for m, title in [(LinearDrift().fit(Xt, dX), "Linear coupled model"),
                         (hm, "Hasselmann stochastic model"),
                         (full_sindy, f"SINDy, threshold {best_thr}")]:
            f.write(f"## {title}\n\n```\n" + "\n".join(m.equations()) + "\n```\n\n")
        f.write(f"AMO damping time scale tau = {hm.tau:.1f} years "
                f"(95% block-bootstrap CI {np.percentile(boot[:, 3], 2.5):.1f}-"
                f"{np.percentile(boot[:, 3], 97.5):.1f}).\n")

    # ----------------------------------------------------------------- figures
    fig_series(annual, years, X)
    fig_forecast(fc)
    fig_cross_corr(hm, years, X)
    fig_inclusion(inc)
    print("done")


# ---------------------------------------------------------------------- figures
def fig_series(annual, years, X):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    smooth = lambda v: pd.Series(v).rolling(11, center=True).mean()
    ax = axes[0]
    ax.bar(years, X[:, 0], color=BLUE, alpha=0.35, width=0.8, label="Winter NAO (yearly)")
    ax.plot(years, smooth(X[:, 0]), color=BLUE, label="11-year running mean")
    ax.set_ylabel("NAO index")
    ax.set_title("NAO: close to white noise from one winter to the next")
    ax.legend(loc="upper left", ncol=2)
    ax = axes[1]
    ax.plot(years, X[:, 1], color=ORANGE, alpha=0.45, lw=1.2, label="Winter AMO (yearly)")
    ax.plot(years, smooth(X[:, 1]), color=ORANGE, label="11-year running mean")
    ax.axvspan(TRAIN_END + 0.5, years[-1] + 0.5, color=GRID, alpha=0.6, lw=0)
    ax.text(TRAIN_END + 2, ax.get_ylim()[1] * 0.85, "test period", color=INK2)
    ax.set_ylabel("AMO (°C, detrended)")
    ax.set_title("AMO: slow, persistent multidecadal swings")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(f"{FIG}/01_series.png")
    plt.close(fig)


def fig_forecast(fc):
    keep = {"Climatology (x = 0)": (INK2, "--"), "Persistence (x stays the same)": (INK, ":"),
            "Hasselmann stochastic model": (AQUA, "-"),
            "Neural drift (MLP)": (VIOLET, "-")}
    sindy = [m for m in fc["model"].unique() if m.startswith("SINDy, full")][0]
    keep[sindy] = (ORANGE, "-")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, (c, ls) in keep.items():
        d = fc[fc["model"] == name]
        label = name.replace(" (no sparsity)", "")
        if name.startswith("Hasselmann"):
            label += "\n(= linear coupled model, same AMO forecasts)"
        ax.plot(d["horizon_years"], d["rmse_amo"], color=c, ls=ls, marker="o", ms=5, label=label)
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("Forecast horizon (years)")
    ax.set_ylabel("AMO forecast RMSE, 1991-2022 (°C)")
    ax.set_title("Out-of-sample AMO forecasts: models beat persistence only at 1 year")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/02_forecast_skill.png")
    plt.close(fig)


def fig_cross_corr(hm, years, X):
    lags, sims = simulate_cross_corr(hm, len(years))
    obs = [lag_corr(X[:, 0], X[:, 1], k) for k in lags]
    lo, hi = np.percentile(sims, [5, 95], axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.fill_between(lags, lo, hi, color=AQUA, alpha=0.25, lw=0,
                    label="Hasselmann model, 90% range (1,000 simulations)")
    ax.plot(lags, np.median(sims, axis=0), color=AQUA, lw=1.5, label="Hasselmann model, median")
    ax.plot(lags, obs, color=INK, marker="o", ms=4, lw=1.5, label="Observed")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Lag k (years)   ->   positive k: NAO leads AMO")
    ax.set_ylabel("corr( NAO(t), AMO(t+k) )")
    ax.set_title("Does the fitted model reproduce the observed NAO-AMO lag structure?")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/03_lag_correlation.png")
    plt.close(fig)


def fig_inclusion(inc):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    im = ax.imshow(inc.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(inc.shape[1]), inc.columns)
    ax.set_yticks(range(inc.shape[0]), inc.index)
    ax.grid(False)
    for i in range(inc.shape[0]):
        for j in range(inc.shape[1]):
            v = inc.iloc[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.6 else INK)
    ax.set_title("Ensemble-SINDy: share of 500 bootstrap\nfits that keep each term")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(f"{FIG}/04_sindy_inclusion.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
