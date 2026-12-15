"""Does the Shapley/ANOVA disagreement come from the data (67 vs 32) or the background?"""
import sys, json, numpy as np
sys.path.insert(0, 'src')
from common import *
from new_analyses_shap import shapley
d = load(); ini = d[d.stage == 'initial']
Xi = ini[FEATS].to_numpy(float); yi = ini.y.to_numpy(); Xg = grid256()[FEATS].to_numpy(float)
gp = GP(restarts=5).fit(Xi, yi); r = rf(seed=0).fit(Xi, yi)
o = {'GP on 32, grid bg': np.abs(shapley(gp.predict, Xg, Xg)).mean(0).round(2).tolist(),
     'RF on 32, grid bg': np.abs(shapley(r.predict, Xg, Xg)).mean(0).round(2).tolist(),
     'GP on 32 lengthscales': gp.lengthscales().round(2).tolist()}
print(o); json.dump(o, open('results/shapley_initial.json', 'w'), indent=1)
