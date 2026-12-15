"""Summarise the benchmark: final-round outcomes, paired Wilcoxon vs random, and a 25-repeat check."""
import sys, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
b = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "results/al_benchmark_100.csv")
b["setting"] = b.oracle + "_" + b.sigma.astype(str) + "_" + b.start
fin = b[b.n_new == 30]
out = {}
for s, g in fin.groupby("setting"):
    rnd = g[g.strategy == "Random"].set_index("rep")
    rows = {}
    nstrat = g.strategy.nunique() - 1
    for st, h in g.groupby("strategy"):
        h = h.set_index("rep").loc[rnd.index]
        r = dict(regret_obs=h.regret_obs.mean(), se_obs=h.regret_obs.std(ddof=1) / np.sqrt(len(h)),
                 regret_true=h.regret_true.mean(), se_true=h.regret_true.std(ddof=1) / np.sqrt(len(h)),
                 top3=h.top3.mean(), grid_rmse=h.grid_rmse.mean())
        if st != "Random":
            for k in ["regret_obs", "regret_true"]:
                dlt = h[k].values - rnd[k].values
                r["p_" + k] = float(wilcoxon(dlt, zero_method="zsplit").pvalue) if np.any(dlt != 0) else 1.0
        rows[st] = r
    out[s] = dict(n_strategies_vs_random=nstrat, alpha_bonf=0.05 / nstrat, rows=rows)
ini = b[b.n_new == 0].groupby("setting")[["regret_obs", "regret_true"]].mean()
out["initial"] = ini.round(3).to_dict()
# reproduction check against the paper's Table 7 (first 25 repeats, noisy-incumbent regret)
chk = fin[(fin.rep < 25) & (fin.setting == "GP_0.35_ortho")].groupby("strategy").regret_obs.mean().round(2)
out["check25_GP035ortho_regret_obs"] = chk.to_dict()
json.dump(out, open("results/bench_summary.json", "w"), indent=1, default=float)
for s in [k for k in out if k.startswith(("GP", "RF"))]:
    print("\n==", s, "alpha", round(out[s]["alpha_bonf"], 4))
    df = pd.DataFrame(out[s]["rows"]).T
    print(df[["regret_obs", "se_obs", "p_regret_obs", "regret_true", "p_regret_true", "top3", "grid_rmse"]].round(3).to_string())
print("\ninitial", out["initial"]); print("check25", out["check25_GP035ortho_regret_obs"])
