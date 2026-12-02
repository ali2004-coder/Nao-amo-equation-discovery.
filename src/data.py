"""Data loading and preprocessing for the NAO-AMO study.

The raw file holds, for every year 1865-2022, the January, February and March values
of the NAO index and of the North Atlantic sea-surface-temperature anomaly (SSTA).
Winter (JFM) is when the NAO is strongest and most relevant for Moroccan rainfall.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pywt
from scipy.signal import savgol_filter

DATA_PATH = "data/NAO_AMO_DATA.xlsx"
TRAIN_END = 1990  # chronological split: fit on 1865-1990, test on 1991-2022


def load_annual(path: str = DATA_PATH) -> pd.DataFrame:
    """Winter (JFM) mean per year: columns NAO, SSTA, indexed by Year."""
    raw = pd.read_excel(path)
    winter = raw[raw["Month"].isin([1, 2, 3])]
    return winter.groupby("Year")[["NAO", "SSTA"]].mean()


def detrend(series: pd.Series) -> pd.Series:
    """Remove the linear trend over the full record.

    This is the standard AMO definition (Enfield et al., 2001): detrended North
    Atlantic SST. It removes the ~0.36 °C/century warming that would otherwise
    dominate the slow dynamics.
    """
    t = series.index.to_numpy(float)
    coef = np.polyfit(t, series.to_numpy(), 1)
    return series - np.polyval(coef, t)


def state_matrix(annual: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Returns (years, X) with X[:, 0] = NAO, X[:, 1] = AMO (both detrended)."""
    nao = detrend(annual["NAO"])
    amo = detrend(annual["SSTA"])
    return annual.index.to_numpy(), np.c_[nao.to_numpy(), amo.to_numpy()]


def forward_difference(years: np.ndarray, X: np.ndarray):
    """Euler pairs (X_t, X_{t+1} - X_t) with dt = 1 year.

    This is the estimator consistent with a stochastic system
    dX = f(X) dt + noise: regressing X_{t+1} - X_t on X_t recovers the drift f.
    """
    return years[:-1], X[:-1], X[1:] - X[:-1]


def centered_derivative(X: np.ndarray, window: int = 9, poly: int = 3) -> np.ndarray:
    """Savitzky-Golay derivative (used in the internship report) - kept to show
    why it fails on stationary noisy data (see README, 'derivative pitfall')."""
    return savgol_filter(X, window, poly, deriv=1, axis=0)


def wavelet_denoise(x: np.ndarray, wavelet: str = "db4", level: int = 2) -> np.ndarray:
    """Daubechies-4, 2-level DWT with universal soft threshold (Donoho-Johnstone)."""
    coeffs = pywt.wavedec(x, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(x)))
    coeffs = [coeffs[0]] + [pywt.threshold(d, thr, "soft") for d in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet)[: len(x)]
