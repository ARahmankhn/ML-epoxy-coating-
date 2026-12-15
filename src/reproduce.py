import sys, time, numpy as np
sys.path.insert(0, 'src')
from common import *
d = load(); pre = d[d.stage != 'bo'].reset_index(drop=True)
X = pre[FEATS].to_numpy(float); y = pre.y.to_numpy(); g = pre.group.to_numpy()
t = time.time()
res = pooled_cv(lambda r: GP(restarts=5, seed=r), X, y, g, repeats=10)
M = np.array([metrics(y, p) for p, _ in res]); print('GP  R2 %.3f±%.3f RMSE %.3f±%.3f MAE %.3f' % (M[:,0].mean(), M[:,0].std(), M[:,1].mean(), M[:,1].std(), M[:,2].mean()), round(time.time()-t,1),'s')
t = time.time()
res = pooled_cv(lambda r: rf(seed=r), X, y, g, repeats=10)
M = np.array([metrics(y, p) for p, _ in res]); print('RF  R2 %.3f±%.3f RMSE %.3f±%.3f MAE %.3f' % (M[:,0].mean(), M[:,0].std(), M[:,1].mean(), M[:,1].std(), M[:,2].mean()), round(time.time()-t,1),'s')
gp = GP(restarts=5).fit(X, y); print('noise sd', gp.noise_sd().round(3), 'ls', gp.lengthscales().round(2))
Xa = d[FEATS].to_numpy(float); gpa = GP(restarts=5).fit(Xa, d.y.to_numpy()); print('all67 noise sd', gpa.noise_sd().round(3), 'ls', gpa.lengthscales().round(2))
