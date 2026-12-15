"""Table 3: nine models, 10 x grouped 10-fold CV on the 62 pre-BO samples, pooled out-of-fold metrics.
Also writes out-of-fold predictions of the GP and RF (Figure 2b)."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import *
from models9 import make, ORDER

d = load(); pre = d[d.stage != "bo"].reset_index(drop=True)
X = pre[FEATS].to_numpy(float); y = pre.y.to_numpy(); g = pre.group.to_numpy()
rows, oof = [], {}
for name in ORDER:
    res = pooled_cv(lambda r, n=name: make(n, seed=r, jobs=2), X, y, g, k=10, repeats=10)
    M = np.array([metrics(y, p) for p, _ in res])
    rows.append(dict(model=name, R2=M[:, 0].mean(), R2_sd=M[:, 0].std(), RMSE=M[:, 1].mean(),
                     RMSE_sd=M[:, 1].std(), MAE=M[:, 2].mean()))
    oof[name] = np.mean([p for p, _ in res], 0)
    print(rows[-1], flush=True)
t = pd.DataFrame(rows); t.to_csv("results/model_comparison.csv", index=False)
pd.DataFrame({"y": y, "GP": oof[ORDER[0]], "RF": oof[ORDER[1]]}).to_csv("results/oof_gp_rf.csv", index=False)
print(t.round(3).to_string())
