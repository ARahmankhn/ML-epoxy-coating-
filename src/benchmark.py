"""Semi-synthetic benchmark of selection strategies on the 256-formulation grid.

Usage: python3 src/benchmark.py <n_repeats> <out.csv> [setting ...]

Two regret definitions are recorded every round:
  regret_obs  = f* - f(x_obs),  x_obs = measured coating with the best *noisy* observation
                (what an experimenter would report; can rise when a lucky noisy value is replaced)
  regret_true = f* - max f(measured)  (best true value among all measured coatings; never rises)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, time, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as Ck, Matern as Mk, WhiteKernel as Wk

ROUNDS, BATCH = 6, 5
d = load(); G = grid256(); XG = G[FEATS].to_numpy(float)
SX = StandardScaler().fit(XG); ZG = SX.transform(XG)
X67 = d[FEATS].to_numpy(float); y67 = d.y.to_numpy()
ORACLES = {"GP": GP(restarts=5).fit(X67, y67).predict(XG),
           "RF": rf(seed=0, n=500).fit(X67, y67).predict(XG)}
ini = d[d.stage == "initial"]
OA_IDX = np.array([np.where((G.MWc == a) & (G.r == b) & (G.UPy == c) & (G.ZIF == e))[0][0]
                   for a, b, c, e in ini[["MWc", "r", "UPy", "ZIF"]].to_numpy()])


class SurGP:
    def __init__(self): self.kernel = None
    def fit(self, idx, y):
        self.mu, self.sd = y.mean(), y.std()
        k = self.kernel if self.kernel is not None else \
            Ck(1.0, (1e-2, 1e2)) * Mk(np.ones(4), (1e-2, 1e3), nu=2.5) + Wk(0.1, (1e-6, 1.0))
        # warm start from last round's hyperparameters plus 3 random restarts every round
        self.m = GaussianProcessRegressor(k, n_restarts_optimizer=3,
                                          random_state=len(idx)).fit(ZG[idx], (y - self.mu) / self.sd)
        self.kernel = self.m.kernel_  # warm start next round
        self.idx, self.t = idx, (y - self.mu) / self.sd
        return self
    def predict(self, latent=True):
        m, s = self.m.predict(ZG, return_std=True)
        if latent:
            s = np.sqrt(np.maximum(s ** 2 - self.m.kernel_.k2.noise_level, 1e-12))
        return m * self.sd + self.mu, s * self.sd
    def fantasise(self, idx, t):  # recondition with fixed hyperparameters (kriging believer)
        g = GaussianProcessRegressor(self.m.kernel_, optimizer=None).fit(ZG[idx], t)
        m, s = g.predict(ZG, return_std=True)
        s = np.sqrt(np.maximum(s ** 2 - self.m.kernel_.k2.noise_level, 1e-12))
        return m, s  # normalised units


class SurRF:
    def fit(self, idx, y):
        self.m = rf(seed=len(idx), n=200).fit(XG[idx], y); return self
    def predict(self):
        return rf_tree_std(self.m, XG)


def ei(m, s, best, xi=0.01):
    z = (m - best - xi) / s
    return (m - best - xi) * norm.cdf(z) + s * norm.pdf(z)


def run(args):
    setting, strategy, rep = args
    oracle_name, sigma, start = setting
    f = ORACLES[oracle_name]; fstar = f.max()
    rng = np.random.default_rng(10_000 + rep)
    idx = list(OA_IDX) if start == "ortho" else list(rng.choice(256, 8, replace=False))
    y = list(f[idx] + rng.normal(0, sigma, len(idx)))
    kind, sur_name = (strategy.split("-") + ["GP"])[:2] if strategy != "Random" else ("Random", "GP")
    sur = SurGP() if sur_name == "GP" else SurRF()
    rows = []
    for rnd in range(ROUNDS + 1):
        sur.fit(np.array(idx), np.array(y))
        m, s = sur.predict()
        ia = np.array(idx); ya = np.array(y)
        rows.append(dict(oracle=oracle_name, sigma=sigma, start=start, strategy=strategy, rep=rep,
                         n_new=rnd * BATCH, regret_obs=fstar - f[ia[np.argmax(ya)]],
                         regret_true=fstar - f[ia].max(), grid_rmse=float(np.sqrt(np.mean((m - f) ** 2))),
                         top3=bool(np.isin(np.argsort(f)[-3:], ia).any())))
        if rnd == ROUNDS:
            break
        cand = np.setdiff1d(np.arange(256), ia)
        if kind == "Random":
            pick = rng.choice(cand, BATCH, replace=False)
        elif kind == "Greedy":
            pick = cand[np.argsort(-m[cand])[:BATCH]]
        elif kind == "Uncertainty":
            pick = cand[np.argsort(-s[cand])[:BATCH]]
        elif kind == "UCB":
            pick = cand[np.argsort(-(m + 2 * s)[cand])[:BATCH]]
        elif kind == "EI":
            a = ei(m, np.maximum(s, 1e-9), ya.max())
            pick = cand[np.argsort(-a[cand])[:BATCH]]
        elif kind == "EIKB":
            pick, fi, ft = [], list(ia), list(sur.t)
            mm, ss = (m - sur.mu) / sur.sd, s / sur.sd
            best = max(ft)
            for _ in range(BATCH):
                c = np.setdiff1d(np.arange(256), fi)
                a = ei(mm, np.maximum(ss, 1e-9), best)
                j = c[np.argmax(a[c])]; pick.append(j); fi.append(j); ft.append(mm[j])
                mm, ss = sur.fantasise(np.array(fi), np.array(ft))
            pick = np.array(pick)
        idx += list(pick); y += list(f[pick] + rng.normal(0, sigma, BATCH))
    return rows


SETTINGS = {"gp035_ortho": ("GP", 0.35, "ortho"), "gp070_ortho": ("GP", 0.70, "ortho"),
            "gp035_rand8": ("GP", 0.35, "rand8"), "rf035_ortho": ("RF", 0.35, "ortho")}
STRATS = ["Random", "Greedy-GP", "Greedy-RF", "Uncertainty-GP", "Uncertainty-RF",
          "EI-GP", "EI-RF", "UCB-GP", "UCB-RF", "EIKB-GP"]

if __name__ == "__main__":
    n, out = int(sys.argv[1]), sys.argv[2]
    sets = sys.argv[3:] or list(SETTINGS)
    strats = os.environ.get("STRATS", ",".join(STRATS)).split(",")
    jobs = [(SETTINGS[s], st, r) for s in sets for st in strats for r in range(n)]
    t = time.time(); rows = []
    with ProcessPoolExecutor(int(os.environ.get("NPROC", "2"))) as ex:
        for i, rr in enumerate(ex.map(run, jobs, chunksize=4)):
            rows += rr
            if i % 200 == 0:
                print(i, len(jobs), round(time.time() - t), "s", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("done", round(time.time() - t), "s")
