"""First-order and total variance shares of fitted models over the uniform 256-point grid.
Explains why Shapley rankings differ from main-effects ANOVA (interactions are shared in Shapley)."""
import sys, json, numpy as np
sys.path.insert(0, 'src')
from common import *
d = load(); G = grid256(); Xg = G[FEATS].to_numpy(float)
idx = {f: G[c].to_numpy() for f, c in zip(FEATS, ['MWc', 'r', 'UPy', 'ZIF'])}
def shares(f):
    yg = f(Xg); V = yg.var(); first = []; total = []
    for j, k in enumerate(FEATS):
        m = np.array([yg[idx[k] == l].mean() for l in np.unique(idx[k])])
        first.append(((m - yg.mean()) ** 2).mean() / V)
        others = [c for c in FEATS if c != k]
        key = np.stack([idx[c] for c in others], 1)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        cm = np.array([yg[inv == u].mean() for u in range(inv.max() + 1)])
        total.append(1 - ((cm - yg.mean()) ** 2).mean() / V)
    return np.round(first, 3).tolist(), np.round(total, 3).tolist()
o = {}
for tag, sub in [('32 initial', d[d.stage == 'initial']), ('all 67', d)]:
    X = sub[FEATS].to_numpy(float); y = sub.y.to_numpy()
    o['GP ' + tag] = shares(GP(restarts=5).fit(X, y).predict)
    o['RF ' + tag] = shares(rf(seed=0).fit(X, y).predict)
o['order'] = FEATS
print(json.dumps(o, indent=0)); json.dump(o, open('results/sobol_grid.json', 'w'), indent=1)
