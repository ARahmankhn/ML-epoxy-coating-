"""Canonical correlations between each main effect and the MWc x r interaction space in the 32-run design."""
import sys, json, numpy as np
sys.path.insert(0, 'src')
from common import *
d = load(); ini = d[d.stage == 'initial'].reset_index(drop=True)
def dummies(c):
    lv = sorted(ini[c].unique()); D = np.stack([(ini[c] == l).astype(float) for l in lv[1:]], 1); return D - D.mean(0)
def cancorr(A, B):
    qa, _ = np.linalg.qr(A); qb, _ = np.linalg.qr(B); return np.linalg.svd(qa.T @ qb, compute_uv=False)
# interaction space orthogonal to MWc and r main effects
Dm, Dr = dummies('MWc'), dummies('r')
lvm = sorted(ini.MWc.unique()); lvr = sorted(ini.r.unique())
cell = np.stack([((ini.MWc == a) & (ini.r == b)).astype(float) for a in lvm for b in lvr], 1)
cell = cell - cell.mean(0)
q, _ = np.linalg.qr(np.hstack([Dm, Dr])); I = cell - q @ (q.T @ cell)
u, s, vt = np.linalg.svd(I, full_matrices=False); I = u[:, s > 1e-8]
o = {c: np.round(cancorr(dummies(c), I), 3).tolist() for c in ['UPy', 'ZIF']}
o['halves_UPy_determined_by_cell'] = bool(all(ini.iloc[h*16:(h+1)*16].groupby(['MWc','r']).UPy.nunique().max() == 1 for h in (0, 1)))
print(o); json.dump(o, open('results/confounding.json', 'w'))
