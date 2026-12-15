"""Shared data loading, models and CV utilities for the re-analysis."""
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = Path(__file__).resolve().parents[1]
FEATS = ["logMWc", "r", "UPy", "ZIF"]
LEVELS = {"MWc": [230, 400, 2000, 4000], "r": [0.55, 0.70, 0.85, 1.00],
          "UPy": [5, 10, 15, 20], "ZIF": [5.5, 7.0, 8.5, 10.0]}


def load():
    d = pd.read_csv(ROOT / "data" / "liu2024_measured.csv")
    d["logMWc"] = np.log10(d.MWc)
    d["group"] = d.groupby(["MWc", "r", "UPy", "ZIF"], sort=False).ngroup()
    return d


def grid256():
    g = pd.MultiIndex.from_product([LEVELS[k] for k in ["MWc", "r", "UPy", "ZIF"]],
                                   names=["MWc", "r", "UPy", "ZIF"]).to_frame(index=False)
    g["logMWc"] = np.log10(g.MWc)
    return g


def onehot(df):
    X = df[["r", "UPy", "ZIF"]].to_numpy(float)
    oh = np.stack([(df.MWc.to_numpy() == m).astype(float) for m in LEVELS["MWc"]], 1)
    return np.hstack([oh, X])


class GP:
    """GP with sigma_f^2 * Matern52(ARD) + noise; inputs standardised, targets normalised.
    alpha: optional per-point fixed noise variance (in target units)."""

    def __init__(self, restarts=5, seed=0, alpha=None, white=True, ls0=None, fixed_kernel=None):
        self.restarts, self.seed, self.alpha, self.white = restarts, seed, alpha, white
        self.ls0, self.fixed_kernel = ls0, fixed_kernel

    def fit(self, X, y, alpha=None):
        X = np.asarray(X, float); y = np.asarray(y, float)
        self.sx = StandardScaler().fit(X)
        self.mu, self.sd = y.mean(), y.std() if y.std() > 0 else 1.0
        Z = self.sx.transform(X); t = (y - self.mu) / self.sd
        a = alpha if alpha is not None else self.alpha
        a_n = (np.asarray(a) / self.sd ** 2) if a is not None else 1e-8
        if self.fixed_kernel is not None:
            k, opt = self.fixed_kernel, None
        else:
            ls = self.ls0 if self.ls0 is not None else np.ones(X.shape[1])
            k = C(1.0, (1e-2, 1e2)) * Matern(ls, (1e-2, 1e3), nu=2.5)
            if self.white:
                k = k + WhiteKernel(0.1, (1e-6, 1.0))
            opt = "fmin_l_bfgs_b"
        self.m = GaussianProcessRegressor(k, alpha=a_n, optimizer=opt,
                                          n_restarts_optimizer=self.restarts if opt else 0,
                                          random_state=self.seed, normalize_y=False)
        self.m.fit(Z, t)
        return self

    def predict(self, X, return_std=False, latent=False):
        Z = self.sx.transform(np.asarray(X, float))
        m, s = self.m.predict(Z, return_std=True)
        if latent and self.white:  # remove white-noise variance to get f-uncertainty
            wn = self.m.kernel_.k2.noise_level
            s = np.sqrt(np.maximum(s ** 2 - wn, 1e-12))
        m = m * self.sd + self.mu; s = s * self.sd
        return (m, s) if return_std else m

    def noise_sd(self):
        return np.sqrt(self.m.kernel_.k2.noise_level) * self.sd if self.white else 0.0

    def lengthscales(self):
        return self.m.kernel_.k1.k2.length_scale


def rf(seed=0, n=500, jobs=1):
    return RandomForestRegressor(n_estimators=n, max_features=2, min_samples_leaf=1,
                                 random_state=seed, n_jobs=jobs)


def rf_tree_std(model, X):
    P = np.stack([t.predict(np.asarray(X, float)) for t in model.estimators_])
    return P.mean(0), P.std(0)


def group_folds(groups, k, rng):
    ug = np.unique(groups); rng.shuffle(ug)
    parts = np.array_split(ug, k)
    return [np.isin(groups, p) for p in parts]


def pooled_cv(make, X, y, groups, k=10, repeats=10, seed=0, fit_kw=None, std=False):
    """Pooled out-of-fold predictions per repeat. Returns list of (pred, std or None)."""
    out = []
    for rep in range(repeats):
        rng = np.random.default_rng(seed + rep)
        pred = np.zeros(len(y)); sd = np.zeros(len(y))
        for te in group_folds(groups, k, rng):
            m = make(rep)
            kw = {}
            if fit_kw:
                kw = {kk: (vv[~te] if hasattr(vv, "__len__") else vv) for kk, vv in fit_kw.items()}
            m.fit(X[~te], y[~te], **kw)
            if std:
                pred[te], sd[te] = m.predict(X[te], return_std=True)
            else:
                pred[te] = m.predict(X[te])
        out.append((pred, sd if std else None))
    return out


def metrics(y, p):
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    r2 = float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    return r2, rmse, float(np.mean(np.abs(y - p)))
