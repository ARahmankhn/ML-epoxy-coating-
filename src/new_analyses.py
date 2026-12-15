"""New analyses requested in review: per-point-noise GP, categorical M_Wc,
Shapley with a uniform-grid background, binomial CIs, and aliasing in the OA."""
import sys, json, itertools, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, 'src')
from common import *

out = {}
d = load(); pre = d[d.stage != 'bo'].reset_index(drop=True)
y62 = pre.y.to_numpy(); g62 = pre.group.to_numpy(); X62 = pre[FEATS].to_numpy(float)


def summ(res, y):
    M = np.array([metrics(y, p) for p, _ in res])
    return dict(R2=M[:, 0].mean(), R2sd=M[:, 0].std(), RMSE=M[:, 1].mean(), RMSEsd=M[:, 1].std(), MAE=M[:, 2].mean())


# ---- 1. per-point (heteroscedastic) noise GP ---------------------------------
sd2 = pre.sd.to_numpy() ** 2
hetero = {}
for n in (1, 3):
    for white in (False, True):
        res = pooled_cv(lambda r, w=white: GP(restarts=5, seed=r, white=w), X62, y62, g62,
                        repeats=10, fit_kw={'alpha': sd2 / n})
        hetero[f'n={n}, white={white}'] = summ(res, y62)
out['hetero_cv'] = hetero

# calibration on all 67 (5 repeats), comparing homoscedastic GP with per-point-noise GP (n=3)
X67 = d[FEATS].to_numpy(float); y67 = d.y.to_numpy(); g67 = d.group.to_numpy(); sd67 = d.sd.to_numpy()
levels = [0.5, 0.683, 0.8, 0.9, 0.95]
zq = [stats.norm.ppf(0.5 + l / 2) for l in levels]


def calib(kind, n=3):
    cov = np.zeros((5, len(levels))); wid = np.zeros((5, len(levels)))
    for rep in range(5):
        rng = np.random.default_rng(100 + rep)
        mu = np.zeros(67); s = np.zeros(67)
        for te in group_folds(g67, 10, rng):
            if kind == 'homo':
                m = GP(restarts=5, seed=rep).fit(X67[~te], y67[~te])
                mu[te], s[te] = m.predict(X67[te], return_std=True)
            else:
                a = sd67[~te] ** 2 / n
                m = GP(restarts=5, seed=rep, white=False).fit(X67[~te], y67[~te], alpha=a)
                mt, st = m.predict(X67[te], return_std=True)   # latent sd (alpha only on train)
                mu[te], s[te] = mt, np.sqrt(st ** 2 + a.mean())  # add mean noise of a new measurement
        for j, z in enumerate(zq):
            cov[rep, j] = np.mean(np.abs(y67 - mu) <= z * s); wid[rep, j] = np.mean(2 * z * s)
    return dict(levels=levels, coverage=cov.mean(0).round(3).tolist(), width=wid.mean(0).round(2).tolist())


out['calib_homo'] = calib('homo')
out['calib_hetero_n3'] = calib('hetero', 3)

# ---- 2. categorical (one-hot) M_Wc ---------------------------------------------
Xoh = onehot(pre)
res_gp = pooled_cv(lambda r: GP(restarts=5, seed=r), Xoh, y62, g62, repeats=10)
res_rf = pooled_cv(lambda r: rf(seed=r), Xoh, y62, g62, repeats=10)
res_rf3 = pooled_cv(lambda r: RandomForestRegressor(n_estimators=500, max_features=3, random_state=r), Xoh, y62, g62, repeats=10)
out['onehot'] = {'GP one-hot': summ(res_gp, y62), 'RF one-hot (max_features=2)': summ(res_rf, y62),
                 'RF one-hot (max_features=3)': summ(res_rf3, y62)}

# ---- 3. exact interventional Shapley, two backgrounds ------------------------------
def shapley(f, Xexp, Xbg):
    p = Xexp.shape[1]; phi = np.zeros_like(Xexp, dtype=float)
    cache = {}
    def v(S):
        if S in cache: return cache[S]
        n, b = len(Xexp), len(Xbg)
        Z = np.repeat(Xbg[None, :, :], n, 0).copy()
        for j in S: Z[:, :, j] = Xexp[:, j][:, None]
        val = f(Z.reshape(-1, p)).reshape(n, b).mean(1); cache[S] = val; return val
    from math import factorial
    for j in range(p):
        others = [k for k in range(p) if k != j]
        for size in range(p):
            for S in itertools.combinations(others, size):
                w = factorial(size) * factorial(p - size - 1) / factorial(p)
                phi[:, j] += w * (v(tuple(sorted(S + (j,)))) - v(tuple(sorted(S))))
    base = v(tuple()); full = v(tuple(range(p)))
    assert np.allclose(phi.sum(1), full - base, atol=1e-6)
    return phi

G = grid256(); Xg = G[FEATS].to_numpy(float)
gp67 = GP(restarts=5).fit(X67, y67)
rf67 = rf(seed=0).fit(X67, y67)
shap = {}
for name, f in [('GP', gp67.predict), ('RF', rf67.predict)]:
    shap[name] = {
        'bg=67 measured, explain 67': np.abs(shapley(f, X67, X67)).mean(0).round(2).tolist(),
        'bg=256 grid, explain 256 grid': np.abs(shapley(f, Xg, Xg)).mean(0).round(2).tolist(),
        'bg=256 grid, explain 67': np.abs(shapley(f, X67, Xg)).mean(0).round(2).tolist(),
    }
out['shapley_order'] = FEATS
out['shapley'] = shap

# ---- 4. binomial (Wilson) intervals for coverage claims ------------------------------
def wilson(k, n, a=0.05):
    z = stats.norm.ppf(1 - a / 2); ph = k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(c - h, 3), round(c + h, 3)

out['wilson'] = {
    'GP 0.642 @0.683 (n=67)': wilson(round(0.642 * 67), 67), 'GP 0.910 @0.95 (n=67)': wilson(round(0.910 * 67), 67),
    'GP 0.448 @0.50 (n=67)': wilson(round(0.448 * 67), 67), 'GP 0.758 @0.80 (n=67)': wilson(round(0.758 * 67), 67),
    'RF tree 0.955 @0.90 (n=67)': wilson(round(0.955 * 67), 67),
    'prospective 7/30 @1sigma': wilson(7, 30), 'prospective 18/30 @2sigma': wilson(18, 30),
    'prospective+meas 21/30 @1sigma': wilson(21, 30), 'prospective+meas 29/30 @2sigma': wilson(29, 30),
}
# exact binomial tests against nominal
out['binom_p'] = {
    'GP 43/67 vs 0.683': stats.binomtest(round(0.642 * 67), 67, 0.683).pvalue,
    'GP 61/67 vs 0.95': stats.binomtest(round(0.910 * 67), 67, 0.95).pvalue,
    'GP 30/67 vs 0.50': stats.binomtest(round(0.448 * 67), 67, 0.50).pvalue,
    'prospective 7/30 vs 0.683': stats.binomtest(7, 30, 0.683).pvalue,
    'prospective 18/30 vs 0.954': stats.binomtest(18, 30, 0.954).pvalue,
}

# ---- 5. aliasing of two-factor interactions in the 32-run design --------------------
ini = d[d.stage == 'initial'].reset_index(drop=True)
facs = ['MWc', 'r', 'UPy', 'ZIF']
def dummies(col):
    lv = sorted(ini[col].unique()); return np.stack([(ini[col] == l).astype(float) for l in lv[1:]], 1)
ME = np.hstack([np.ones((32, 1))] + [dummies(f) for f in facs])
rank_me = np.linalg.matrix_rank(ME)
alias = {}
for a, b in itertools.combinations(facs, 2):
    Da, Db = dummies(a), dummies(b)
    I = np.stack([Da[:, i] * Db[:, j] for i in range(3) for j in range(3)], 1)
    full = np.hstack([ME, I]); extra = np.linalg.matrix_rank(full) - rank_me
    # canonical correlations between interaction space and main-effect space (after centering)
    Qm, _ = np.linalg.qr(ME); Ir = I - Qm @ (Qm.T @ I)
    unexplained = np.linalg.norm(Ir) ** 2 / np.linalg.norm(I - I.mean(0)) ** 2
    # partial F test of this interaction added to main effects, if estimable
    yv = ini.y.to_numpy()
    def rss(Xm):
        bta, *_ = np.linalg.lstsq(Xm, yv, rcond=None); return np.sum((yv - Xm @ bta) ** 2)
    r0, r1 = rss(ME), rss(full); df1 = extra; df2 = 32 - np.linalg.matrix_rank(full)
    F = ((r0 - r1) / df1) / (r1 / df2) if df1 > 0 and df2 > 0 else np.nan
    alias[f'{a}x{b}'] = dict(estimable_df=int(extra), of=9, frac_orthogonal_to_ME=round(float(unexplained), 3),
                             F=round(float(F), 2), df=(int(df1), int(df2)),
                             p=round(float(stats.f.sf(F, df1, df2)), 3) if df1 > 0 and df2 > 0 else None)
allI = np.hstack([ME] + [np.stack([dummies(a)[:, i] * dummies(b)[:, j] for i in range(3) for j in range(3)], 1)
                         for a, b in itertools.combinations(facs, 2)])
out['alias'] = dict(rank_main_effects=int(rank_me), rank_with_all_2FI=int(np.linalg.matrix_rank(allI)),
                    total_2FI_df=54, residual_df_main=32 - int(rank_me), per_pair=alias)

json.dump(out, open('results/new_analyses.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
