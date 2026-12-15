"""Table 6 (ANOVA), Shapley values (Figure 5a-d), GP response surfaces (Figure 5e,f) and the in-range optimum (Figure S2)."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "src")
from common import *
from new_analyses_shap import shapley

d = load(); ini = d[d.stage == "initial"]; gm = ini.y.mean(); sst = ((ini.y - gm) ** 2).sum()
ss = {f: sum(len(g) * (g.y.mean() - gm) ** 2 for _, g in ini.groupby(f)) for f in ["MWc", "r", "UPy", "ZIF"]}
ssr = sst - sum(ss.values())
anova = pd.DataFrame([dict(factor=f, SS_share=100 * ss[f] / sst, F=(ss[f] / 3) / (ssr / 19),
                           p=stats.f.sf((ss[f] / 3) / (ssr / 19), 3, 19),
                           level_means=" / ".join(f"{v:.2f}" for v in ini.groupby(f).y.mean())) for f in ss])
anova.to_csv("results/anova.csv", index=False); print(anova.round(3).to_string(), "\nresidual SS share", round(100 * ssr / sst, 1))

X = d[FEATS].to_numpy(float); y = d.y.to_numpy()
gp = GP(restarts=5).fit(X, y); m_rf = rf(seed=0).fit(X, y)
phi = {"GP": shapley(gp.predict, X, X), "RF": shapley(m_rf.predict, X, X)}
np.save("results/shapley_values.npy", np.stack([phi["GP"], phi["RF"]]))
shap_tab = {k: dict(zip(FEATS, np.abs(v).mean(0).round(3).tolist())) for k, v in phi.items()}
json.dump(shap_tab, open("results/shapley_mean_abs.json", "w"), indent=1); print(shap_tab)
json.dump(dict(noise_sd=float(gp.noise_sd()), lengthscales=dict(zip(FEATS, gp.lengthscales().round(3).tolist()))),
          open("results/gp_hyperparameters.json", "w"), indent=1)

# dense in-range grid: r 0.01, UPy 1 mol%, ZIF 0.1 wt%, four M_Wc levels
r = np.round(np.arange(0.55, 1.0001, 0.01), 2); u = np.arange(5, 21, 1.0); z = np.round(np.arange(5.5, 10.0001, 0.1), 1)
G = pd.MultiIndex.from_product([LEVELS["MWc"], r, u, z], names=["MWc", "r", "UPy", "ZIF"]).to_frame(index=False)
G["logMWc"] = np.log10(G.MWc)
mu, sd = gp.predict(G[FEATS].to_numpy(float), return_std=True, latent=True)
G["mean"], G["sd"] = mu, sd
top = G.sort_values("mean", ascending=False).head(10)
top.to_csv("results/gp_inrange_top10.csv", index=False); print(top.round(3).to_string())
# surfaces for Figure 5e,f at the optimum filler loading
zb = float(top.ZIF.iloc[0])
for mw in (400, 2000):
    S = G[(G.MWc == mw) & (np.isclose(G.ZIF, zb))][["r", "UPy", "mean", "sd"]]
    S.to_csv(f"results/gp_surface_MWc{mw}.csv", index=False)
