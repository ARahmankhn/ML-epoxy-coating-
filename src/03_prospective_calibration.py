"""Table 4 / Figure 3 (prospective test) and Table 5 / Figure 4a (calibration)."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "src")
from common import *
from models9 import make, ORDER

d = load()
stage_key = np.where(d.stage == "initial", -1, np.where(d.stage == "bo", 6, d["round"].fillna(-1))).astype(int)
d["step"] = stage_key

# ---------------- prospective (chronological) test ----------------
rows, preds = [], {}
for name in ORDER:
    p_all = []
    for step in range(0, 7):
        tr = d.step < step; te = d.step == step
        seeds = [0] if name in ("Linear regression", "Quadratic ridge", "SVR (original settings)") else range(5)
        p = np.mean([make(name, seed=s, jobs=2).fit(d.loc[tr, FEATS].to_numpy(float), d.loc[tr, "y"].to_numpy())
                     .predict(d.loc[te, FEATS].to_numpy(float)) for s in seeds], 0)
        p_all.append(pd.DataFrame({"step": step, "y": d.loc[te, "y"].values, "pred": p}))
    P = pd.concat(p_all); preds[name] = P
    print(name, flush=True)
orig = d[d.step >= 0][["step", "y", "pred"]]
preds["Original reported predictions"] = orig.rename(columns={"pred": "pred"})
for name, P in preds.items():
    e = P.pred - P.y
    rows.append(dict(model=name, RMSE=float(np.sqrt((e ** 2).mean())), MAE=float(e.abs().mean()),
                     bias=float(e.mean()), spearman=float(stats.spearmanr(P.pred, P.y)[0]),
                     bias_by_step=P.assign(e=e).groupby("step").e.mean().round(3).tolist()))
pt = pd.DataFrame(rows).sort_values("RMSE"); pt.to_csv("results/prospective.csv", index=False)
pd.concat([P.assign(model=n) for n, P in preds.items()]).to_csv("results/prospective_predictions.csv", index=False)
print(pt.drop(columns="bias_by_step").round(3).to_string())

# ---------------- calibration: 5 x grouped 10-fold CV on all 67 ----------------
X = d[FEATS].to_numpy(float); y = d.y.to_numpy(); g = d.group.to_numpy()
levels = np.array([0.5, 0.683, 0.8, 0.9, 0.95]); zq = stats.norm.ppf(0.5 + levels / 2)
cov = {k: np.zeros((5, 5)) for k in ["GP", "RF tree-spread", "RF + CV+"]}
wid = {k: np.zeros((5, 5)) for k in cov}
nll = {"GP": [], "RF tree-spread": []}
for rep in range(5):
    rng = np.random.default_rng(100 + rep)
    mu_g = np.zeros(67); s_g = np.zeros(67); mu_r = np.zeros(67); s_r = np.zeros(67)
    lo_c = np.zeros((67, 5)); hi_c = np.zeros((67, 5))
    for te in group_folds(g, 10, rng):
        gp = GP(restarts=5, seed=rep).fit(X[~te], y[~te]); mu_g[te], s_g[te] = gp.predict(X[te], return_std=True)
        m = rf(seed=rep, jobs=2).fit(X[~te], y[~te]); mu_r[te], s_r[te] = rf_tree_std(m, X[te])
        # CV+ (Barber et al.) with an inner grouped 10-fold split of the training part
        tri = np.where(~te)[0]; gin = g[tri]; Rk = np.zeros(len(tri)); Mt = np.zeros((len(tri), te.sum()))
        for ite in group_folds(gin, 10, np.random.default_rng(1000 + rep)):
            mi = rf(seed=rep, jobs=2).fit(X[tri[~ite]], y[tri[~ite]])
            Rk[ite] = np.abs(y[tri[ite]] - mi.predict(X[tri[ite]]))
            Mt[ite] = mi.predict(X[te])[None, :]
        n = len(tri)
        for j, a in enumerate(1 - levels):
            lo_c[te, j] = np.quantile(Mt - Rk[:, None], np.floor(a * (n + 1)) / n, axis=0, method="lower")
            hi_c[te, j] = np.quantile(Mt + Rk[:, None], min(1, np.ceil((1 - a) * (n + 1)) / n), axis=0, method="higher")
    for j, z in enumerate(zq):
        cov["GP"][rep, j] = np.mean(np.abs(y - mu_g) <= z * s_g); wid["GP"][rep, j] = np.mean(2 * z * s_g)
        cov["RF tree-spread"][rep, j] = np.mean(np.abs(y - mu_r) <= z * s_r); wid["RF tree-spread"][rep, j] = np.mean(2 * z * s_r)
        cov["RF + CV+"][rep, j] = np.mean((y >= lo_c[:, j]) & (y <= hi_c[:, j])); wid["RF + CV+"][rep, j] = np.mean(hi_c[:, j] - lo_c[:, j])
    nll["GP"].append(np.mean(-stats.norm.logpdf(y, mu_g, s_g)))
    nll["RF tree-spread"].append(np.mean(-stats.norm.logpdf(y, mu_r, np.maximum(s_r, 1e-6))))
    print("calibration repeat", rep, flush=True)
cal = pd.DataFrame({"nominal": levels})
for k in cov:
    cal[k + " coverage"] = cov[k].mean(0); cal[k + " width"] = wid[k].mean(0)
cal.to_csv("results/calibration.csv", index=False)
json.dump({k: float(np.mean(v)) for k, v in nll.items()}, open("results/nll.json", "w"))
print(cal.round(3).to_string()); print({k: round(float(np.mean(v)), 3) for k, v in nll.items()})

# reported uncertainties of the source (z-scores)
p = d[d.stage == "proposed"]
z1 = (p.y - p.pred) / p.pred_sd; z2 = (p.y - p.pred) / np.sqrt(p.pred_sd ** 2 + p.sd ** 2)
rep = dict(n=len(p), within1=float((z1.abs() <= 1).mean()), within2=float((z1.abs() <= 2).mean()),
           within1_meas=float((z2.abs() <= 1).mean()), within2_meas=float((z2.abs() <= 2).mean()),
           rmse=float(np.sqrt(((p.y - p.pred) ** 2).mean())), median_pred_sd=float(p.pred_sd.median()),
           median_meas_sd=float(p.sd.median()))
json.dump(rep, open("results/reported_uncertainty.json", "w"), indent=1); print(rep)
