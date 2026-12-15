"""Regenerate Figures 1, 2 and 4 with the label fixes requested in review.
Values in Fig. 2a/2c and Fig. 4a come from the paper's Tables 2, 3 and 5 (reproduced by the scripts)."""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats
sys.path.insert(0, "src")
from common import *

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
C = {"initial": "#2b6cb0", "proposed": "#dd6b20", "bo": "#2f855a", "gp": "#2b6cb0", "rf": "#dd6b20", "cv": "#2f855a"}
d = load()


def letter(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")


# ---------------- Figure 1 -------------------------------------------------------
fig = plt.figure(figsize=(7.4, 2.9))
gs = fig.add_gridspec(1, 6, width_ratios=[1.6, 0.42, 1, 1, 1, 1], wspace=0.3)
ax = fig.add_subplot(gs[0]); letter(ax, "a")
bins = np.arange(4.5, 12.01, 0.5)
lab = {"initial": "Initial design (32)", "proposed": "Model-proposed (30)", "bo": "BO-proposed (5)"}
ax.hist([d[d.stage == s].y for s in ["initial", "proposed", "bo"]], bins=bins, stacked=True,
        color=[C[s] for s in ["initial", "proposed", "bo"]], label=[lab[s] for s in ["initial", "proposed", "bo"]],
        edgecolor="white", linewidth=0.5)
ax.set_xlabel("Measured lg(|Z|$_{0.01\\,Hz}$ / Ω cm²)"); ax.set_ylabel("Coatings")
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_ylim(0, 17)
ax.legend(loc="upper left", frameon=False, fontsize=6.8, handlelength=1.2)
ini = d[d.stage == "initial"]; gm = ini.y.mean(); sst = ((ini.y - gm) ** 2).sum()
ssr = sst - sum(sum(len(g) * (g.y.mean() - gm) ** 2 for _, g in ini.groupby(f)) for f in ["MWc", "r", "UPy", "ZIF"])
cols = ["#2b6cb0", "#dd6b20", "#2f855a", "#d69e2e"]
names = {"MWc": "M$_{Wc}$ (g mol$^{-1}$)", "r": "r", "UPy": "UPy-D400 (mol%)", "ZIF": "ZIF-8@Ca (wt%)"}
for k, f in enumerate(["MWc", "r", "UPy", "ZIF"]):
    a = fig.add_subplot(gs[k + 2], sharey=None)
    if k == 0: letter(a, "b")
    grp = ini.groupby(f).y; m = grp.mean(); se = grp.std(ddof=1) / np.sqrt(grp.count())
    ss = sum(len(g) * (g.y.mean() - gm) ** 2 for _, g in ini.groupby(f))
    p = stats.f.sf((ss / 3) / (ssr / 19), 3, 19)
    x = np.arange(4)
    a.errorbar(x, m.values, yerr=se.values, color=cols[k], marker="o", ms=4, capsize=2, lw=1.4)
    a.axhline(gm, ls="--", color="grey", lw=0.8)
    a.set_xticks(x); a.set_xticklabels([str(v).rstrip("0").rstrip(".") if isinstance(v, float) else str(v) for v in m.index],
                                       rotation=45 if f == "MWc" else 0, fontsize=7.5)
    a.set_xlabel(names[f], fontsize=8)
    a.set_ylim(5, 10.2)
    a.set_title(f"{100 * ss / sst:.0f}% of SS\np = {p:.3f}", fontsize=8)
    if k == 0:
        a.set_ylabel("Level mean lg(|Z|$_{0.01\\,Hz}$ / Ω cm²)", fontsize=8)
    else:
        a.tick_params(labelleft=False)
fig.savefig("figs/figure1.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 2 -------------------------------------------------------
pre = d[d.stage != "bo"].reset_index(drop=True)
X = pre[FEATS].to_numpy(float); y = pre.y.to_numpy(); g = pre.group.to_numpy()
import os
if os.path.exists("results/oof_gp_rf.npy"):
    _, gp_oof, rf_oof = np.load("results/oof_gp_rf.npy")
else:
    gp_oof = np.mean([p for p, _ in pooled_cv(lambda r: GP(restarts=5, seed=r), X, y, g, repeats=10)], 0)
    rf_oof = np.mean([p for p, _ in pooled_cv(lambda r: rf(seed=r), X, y, g, repeats=10)], 0)
    np.save("results/oof_gp_rf.npy", np.stack([y, gp_oof, rf_oof]))

fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.25, 1, 1.15], "wspace": 0.55})
models = [("GP (Matérn-5/2, ARD)", .720, .043), ("RF, original settings", .976, .043), ("Gradient boosting", 1.006, .072),
          ("Extra trees", 1.034, .037), ("Quadratic ridge", 1.039, .032), ("SVR, tuned", 1.092, .041),
          ("k-NN, tuned", 1.137, .032), ("SVR, original settings", 1.201, .047), ("Linear regression", 1.323, .016)]
ax = axs[0]; letter(ax, "a")
yy = np.arange(len(models))[::-1]
ax.barh(yy, [m[1] for m in models], xerr=[m[2] for m in models], color=["#2b6cb0"] + ["#a0aec0"] * 8, capsize=2, height=0.65)
ax.set_yticks(yy); ax.set_yticklabels([m[0] for m in models], fontsize=7)
ax.axvline(0.604, ls="--", color="k", lw=0.8)
ax.text(0.604, len(models) - 0.35, " RMS replicate SD (0.60)", fontsize=6.5, va="bottom", ha="left")
ax.set_xlim(0, 1.45); ax.set_ylim(-0.6, len(models) + 0.2)
ax.set_xlabel("Pooled out-of-fold RMSE (lg units)")
ax = axs[1]; letter(ax, "b")
ax.plot([4, 12], [4, 12], color="grey", lw=0.8, ls="--")
ax.scatter(y, rf_oof, s=14, color=C["rf"], alpha=0.8, label="RF, original settings")
ax.scatter(y, gp_oof, s=14, color=C["gp"], alpha=0.8, label="GP")
ax.set_xlim(4, 12); ax.set_ylim(4, 12); ax.set_aspect("equal")
ax.set_xlabel("Measured lg|Z|$_{0.01\\,Hz}$"); ax.set_ylabel("Out-of-fold prediction")
ax.legend(loc="upper left", frameon=False, fontsize=6.5, handletextpad=0.2)
ax = axs[2]; letter(ax, "c")
prot = [("Per-fold mean,\n10-fold CV", .497, .168, .676), ("Pooled\nout-of-fold", .696, .696, .696),
        ("Out-of-bag", .706, .692, .721), ("80/20 split,\nnotebook seed", .710, .675, .741), ("80/20 split,\nother seeds", .705, .440, .891)]
xx = np.arange(len(prot))
for i, (nm, m, lo, hi) in enumerate(prot):
    ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color="#2b6cb0", capsize=3, ms=5)
ax.axhline(0.709, ls="--", color="#c53030", lw=0.9, label="Reported in source (0.709)")
ax.legend(loc="upper left", frameon=False, fontsize=6.5)
ax.set_xticks(xx); ax.set_xticklabels([p[0] for p in prot], fontsize=6.3, rotation=40, ha="right")
ax.set_ylim(0.1, 1.0); ax.set_ylabel("R² (RF, original settings)")
fig.savefig("figs/figure2.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 4 -------------------------------------------------------
na = json.load(open("results/new_analyses.json"))
nom = [0.5, 0.683, 0.8, 0.9, 0.95]
cov = {"GP (fitted noise)": [0.448, 0.642, 0.758, 0.881, 0.910],
       "RF tree spread": [0.540, 0.719, 0.857, 0.955, 0.979],
       "RF + CV+ conformal": [0.534, 0.725, 0.818, 0.893, 0.955],
       "GP, per-point noise (n = 3)": na["calib_hetero_n3"]["coverage"]}
sty = {"GP (fitted noise)": ("#2b6cb0", "o", "-"), "RF tree spread": ("#dd6b20", "s", "-"),
       "RF + CV+ conformal": ("#2f855a", "^", "-"), "GP, per-point noise (n = 3)": ("#6b46c1", "D", ":")}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"wspace": 0.35})
ax = axs[0]; letter(ax, "a")
ax.plot([0.45, 1], [0.45, 1], color="grey", ls="--", lw=0.8)
lo = [stats.binom.ppf(0.025, 67, p) / 67 for p in nom]; hi = [stats.binom.ppf(0.975, 67, p) / 67 for p in nom]
ax.fill_between(nom, lo, hi, color="grey", alpha=0.15, lw=0, label="95% range for a calibrated\nmodel (n = 67)")
for k, v in cov.items():
    c, mk, ls = sty[k]; ax.plot(nom, v, marker=mk, color=c, ls=ls, ms=4, lw=1.2, label=k)
ax.set_xlim(0.45, 1.0); ax.set_ylim(0.35, 1.02)
ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Observed out-of-fold coverage")
ax.legend(loc="lower right", frameon=False, fontsize=6.2)
ax = axs[1]; letter(ax, "b")
p = d[d.stage == "proposed"]
z1 = (p.y - p.pred) / p.pred_sd; z2 = (p.y - p.pred) / np.sqrt(p.pred_sd ** 2 + p.sd ** 2)
b = np.arange(-8.5, 8.6, 1.0)
ax.hist(z1, bins=b, color="#dd6b20", alpha=0.75, label="Reported model SD only")
ax.hist(z2, bins=b, histtype="step", color="#1a202c", lw=1.3, label="Model SD + measurement SD")
zz = np.linspace(-8, 8, 400); ax.plot(zz, 30 * stats.norm.pdf(zz), color="#2b6cb0", lw=1.2, label="Calibrated N(0, 1)")
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_xlim(-8.5, 8.5); ax.set_ylim(0, 15)
ax.set_xlabel("Standardised error z = (measured − predicted) / σ"); ax.set_ylabel("Coatings (of 30)")
ax.legend(loc="upper left", frameon=False, fontsize=6.5)
fig.savefig("figs/figure4.png", bbox_inches="tight"); plt.close(fig)
print("figures 1, 2, 4 written")
