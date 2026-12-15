"""Table 2 and Figure S1: RF (original settings) accuracy on the same 62 samples under different protocols."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import *
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import r2_score, mean_squared_error

d = load(); pre = d[d.stage != "bo"].reset_index(drop=True)
X = pre[["MWc", "r", "UPy", "ZIF"]].to_numpy(float)   # raw features, as in the source notebook
y = pre.y.to_numpy(); g = pre.group.to_numpy()
rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))
out = []

# (a) mean of per-fold scores, shuffled (ungrouped) 10-fold CV, as in the notebook; 40 seeds
per = []
for s in range(40):
    r2s, rms = [], []
    for tr, te in KFold(10, shuffle=True, random_state=s).split(X):
        m = rf(seed=s, jobs=2).fit(X[tr], y[tr]); p = m.predict(X[te])
        r2s.append(r2_score(y[te], p)); rms.append(rmse(y[te], p))
    per.append(dict(seed=s, R2=np.mean(r2s), RMSE=np.mean(rms)))
per = pd.DataFrame(per); per.to_csv("results/liu_protocol_seed_distribution.csv", index=False)
out.append(dict(protocol="10-fold CV, mean of per-fold scores (40 seeds)", R2=per.R2.mean(), R2_sd=per.R2.std(),
                R2_min=per.R2.min(), R2_max=per.R2.max(), RMSE=per.RMSE.mean(), RMSE_min=per.RMSE.min(), RMSE_max=per.RMSE.max()))

# (e) pooled out-of-fold (grouped, 10 repeats) - same features as Section 3.2
Xl = pre[FEATS].to_numpy(float)
res = pooled_cv(lambda r: rf(seed=r, jobs=2), Xl, y, g, repeats=10)
M = np.array([metrics(y, p) for p, _ in res])
out.append(dict(protocol="10-fold CV, pooled out-of-fold (10 repeats)", R2=M[:, 0].mean(), R2_sd=M[:, 0].std(),
                R2_min=M[:, 0].min(), R2_max=M[:, 0].max(), RMSE=M[:, 1].mean(), RMSE_min=M[:, 1].min(), RMSE_max=M[:, 1].max()))

# (d) out-of-bag, 20 seeds
oob = []
for s in range(20):
    m = RandomForestRegressor(n_estimators=500, max_features=2, oob_score=True, random_state=s, n_jobs=2).fit(X, y)
    oob.append((r2_score(y, m.oob_prediction_), rmse(y, m.oob_prediction_)))
oob = np.array(oob)
out.append(dict(protocol="Out-of-bag (20 seeds)", R2=oob[:, 0].mean(), R2_sd=oob[:, 0].std(), R2_min=oob[:, 0].min(),
                R2_max=oob[:, 0].max(), RMSE=oob[:, 1].mean(), RMSE_min=oob[:, 1].min(), RMSE_max=oob[:, 1].max()))

# (b) the notebook's 80/20 split (random_state = 1), 20 model seeds
tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=1)
nb = np.array([(r2_score(y[te], p), rmse(y[te], p)) for p in
               [rf(seed=s, jobs=2).fit(X[tr], y[tr]).predict(X[te]) for s in range(20)]])
out.append(dict(protocol=f"80/20 split, notebook seed (n_test = {len(te)}; 20 model seeds)", R2=nb[:, 0].mean(), R2_sd=nb[:, 0].std(),
                R2_min=nb[:, 0].min(), R2_max=nb[:, 0].max(), RMSE=nb[:, 1].mean(), RMSE_min=nb[:, 1].min(), RMSE_max=nb[:, 1].max()))

# (c) 80/20 splits with 20 other seeds
oth = []
for s in range(2, 22):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=s)
    p = rf(seed=s, jobs=2).fit(X[tr], y[tr]).predict(X[te]); oth.append((r2_score(y[te], p), rmse(y[te], p)))
oth = np.array(oth)
out.append(dict(protocol="80/20 split, 20 other split seeds", R2=oth[:, 0].mean(), R2_sd=oth[:, 0].std(), R2_min=oth[:, 0].min(),
                R2_max=oth[:, 0].max(), RMSE=oth[:, 1].mean(), RMSE_min=oth[:, 1].min(), RMSE_max=oth[:, 1].max()))
t = pd.DataFrame(out); t.to_csv("results/protocol_sensitivity.csv", index=False)
print(t.round(3).to_string())
