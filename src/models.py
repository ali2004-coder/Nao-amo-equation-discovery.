"""Drift models for dX/dt = f(X) + noise, with X = (NAO, AMO).

Every model exposes:
    fit(X, dX)        X: states at year t, dX: X_{t+1} - X_t
    predict(X) -> dX  estimated drift
    step(x) -> x'     one-year deterministic step x + f(x)
"""

from __future__ import annotations

import numpy as np
import pysindy as ps

FEATURES = ["NAO", "AMO"]


class LinearDrift:
    """dX/dt = A X  (a 2-D Ornstein-Uhlenbeck process once noise is added)."""
    name = "Linear coupled (OLS)"

    def fit(self, X, dX):
        B, *_ = np.linalg.lstsq(X, dX, rcond=None)
        self.A = B.T  # rows = equations
        resid = dX - X @ B
        self.noise_cov = np.cov(resid.T)
        return self

    def predict(self, X):
        return X @ self.A.T

    def step(self, x):
        return x + self.A @ x

    def equations(self):
        a = self.A
        return [f"d(NAO)/dt = {a[0,0]:+.3f} NAO {a[0,1]:+.3f} AMO",
                f"d(AMO)/dt = {a[1,0]:+.3f} NAO {a[1,1]:+.3f} AMO"]


class HasselmannDrift(LinearDrift):
    """Stochastic climate model (Hasselmann, 1976): the atmosphere (NAO) is
    white noise, the ocean (AMO) integrates it and relaxes with time scale tau.

        d(NAO)/dt = -a NAO + noise
        d(AMO)/dt =  c NAO - AMO / tau + noise
    This is the 'simplified system' of the original group project.
    """
    name = "Hasselmann stochastic model"

    def fit(self, X, dX):
        a = np.linalg.lstsq(X[:, :1], dX[:, 0], rcond=None)[0][0]
        c, b = np.linalg.lstsq(X, dX[:, 1], rcond=None)[0]
        self.A = np.array([[a, 0.0], [c, b]])
        self.noise_cov = np.cov((dX - X @ self.A.T).T)
        return self

    @property
    def tau(self):
        return -1.0 / self.A[1, 1]


class SindyDrift:
    """SINDy (Brunton et al., 2016) with a degree-2 polynomial library and STLSQ.
    The sparsity threshold is chosen by forward-chaining cross-validation on the
    training years only."""

    def __init__(self, threshold=0.05, degree=2, name=None):
        self.threshold = threshold
        self.degree = degree
        self.name = name or f"SINDy (threshold {threshold})"

    def _model(self, threshold):
        return ps.SINDy(feature_library=ps.PolynomialLibrary(degree=self.degree, include_bias=False),
                        optimizer=ps.STLSQ(threshold=threshold, alpha=0.0))

    def fit(self, X, dX):
        self.model = self._model(self.threshold)
        self.model.fit(X, t=1.0, x_dot=dX, feature_names=FEATURES)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def step(self, x):
        return x + self.predict(x[None, :])[0]

    def equations(self):
        return [f"d({n})/dt = {eq}" for n, eq in zip(FEATURES, self.model.equations(precision=3))]

    def library_names(self):
        return self.model.get_feature_names()

    def coefficients(self):
        return self.model.coefficients()


def ensemble_inclusion(X, dX, threshold, degree=2, n_models=500, seed=0):
    """Ensemble-SINDy (Fasel et al., 2022) via bagging: share of bootstrap models
    in which each library term survives the threshold. Moving-block bootstrap
    (blocks of 10 years) keeps the time dependence."""
    rng = np.random.default_rng(seed)
    n, block = len(X), 10
    lib_names, keep = None, []
    for _ in range(n_models):
        starts = rng.integers(0, n - block, size=n // block + 1)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        m = SindyDrift(threshold, degree).fit(X[idx], dX[idx])
        lib_names = m.library_names()
        keep.append(np.abs(m.coefficients()) > 0)
    return lib_names, np.mean(keep, axis=0)


def choose_threshold(X, dX, thresholds, n_folds=5, min_train=60):
    """Forward-chaining CV: train on years [0, k), validate on the next block."""
    n = len(X)
    edges = np.linspace(min_train, n, n_folds + 1).astype(int)
    scores = {}
    for thr in thresholds:
        errs = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = SindyDrift(thr).fit(X[:lo], dX[:lo])
            errs.append(np.mean((m.predict(X[lo:hi]) - dX[lo:hi]) ** 2))
        scores[thr] = float(np.mean(errs))
    best = min(scores, key=scores.get)
    return best, scores


class NeuralDrift:
    """Non-parametric drift: a small MLP f_theta(X) trained on (X_t, X_{t+1} - X_t),
    with weight decay and early stopping on the last training years. Serves as a
    check: if a flexible model does not beat the linear one out of sample, the
    missing skill is not hidden nonlinearity."""
    name = "Neural drift (MLP)"

    def __init__(self, hidden=16, epochs=3000, lr=1e-2, weight_decay=1e-3, seed=0):
        self.hidden, self.epochs, self.lr, self.wd, self.seed = hidden, epochs, lr, weight_decay, seed

    def fit(self, X, dX):
        import torch
        torch.manual_seed(self.seed)
        self.mu, self.sd = X.mean(0), X.std(0)
        n_val = max(10, len(X) // 5)
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        Yt = torch.tensor(dX, dtype=torch.float32)
        tr, va = slice(0, len(X) - n_val), slice(len(X) - n_val, len(X))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2, self.hidden), torch.nn.Tanh(),
            torch.nn.Linear(self.hidden, self.hidden), torch.nn.Tanh(),
            torch.nn.Linear(self.hidden, 2))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_state, patience = np.inf, None, 0
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = torch.mean((self.net(Xt[tr]) - Yt[tr]) ** 2)
            loss.backward()
            opt.step()
            with torch.no_grad():
                v = torch.mean((self.net(Xt[va]) - Yt[va]) ** 2).item()
            if v < best - 1e-6:
                best, patience = v, 0
                best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                patience += 1
                if patience > 200:
                    break
        self.net.load_state_dict(best_state)
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            return self.net(torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)).numpy()

    def step(self, x):
        return x + self.predict(x[None, :])[0]
