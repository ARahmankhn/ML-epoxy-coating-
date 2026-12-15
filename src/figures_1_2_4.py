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
oo = pd.read_csv("results/oof_gp_rf.csv"); y, gp_oof, rf_oof = oo.y.values, oo.GP.values, oo.RF.values
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.25, 1, 1.15], "wspace": 0.55})
mc = pd.read_csv("results/model_comparison.csv").sort_values("RMSE")
short = {"GP (Matérn-5/2, ARD)": "GP (Matérn-5/2, ARD)", "RF (original settings)": "RF, original settings",
         "Gradient boosting (tuned)": "Gradient boosting", "Extremely randomised trees": "Extra trees",
         "Quadratic ridge": "Quadratic ridge", "SVR (tuned)": "SVR, tuned", "k-nearest neighbours (tuned)": "k-NN, tuned",
         "SVR (original settings)": "SVR, original settings", "Linear regression": "Linear regression"}
models = [(short[m], r, e) for m, r, e in zip(mc.model, mc.RMSE, mc.RMSE_sd)]
rms_sd = float(np.sqrt((d.sd ** 2).mean()))
ax = axs[0]; letter(ax, "a")
yy = np.arange(len(models))[::-1]
ax.barh(yy, [m[1] for m in models], xerr=[m[2] for m in models], color=["#2b6cb0" if m[0].startswith("GP") else "#a0aec0" for m in models], capsize=2, height=0.65)
ax.set_yticks(yy); ax.set_yticklabels([m[0] for m in models], fontsize=7)
ax.axvline(rms_sd, ls="--", color="k", lw=0.8)
ax.text(rms_sd, len(models) - 0.35, f" RMS replicate SD ({rms_sd:.2f})", fontsize=6.5, va="bottom", ha="left")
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
pc = pd.read_csv("results/protocol_sensitivity.csv")
plab = ["Per-fold mean,\n10-fold CV", "Pooled\nout-of-fold", "Out-of-bag", "80/20 split,\nnotebook seed", "80/20 split,\nother seeds"]
prot = [(l, m, lo, hi) for l, m, lo, hi in zip(plab, pc.R2, pc.R2_min, pc.R2_max)]
xx = np.arange(len(prot))
for i, (nm, m, lo, hi) in enumerate(prot):
    ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color="#2b6cb0", capsize=3, ms=5)
ax.axhline(0.709, ls="--", color="#c53030", lw=0.9, label="Reported in source (0.709)")
ax.legend(loc="lower left", bbox_to_anchor=(0.12, 0.0), frameon=False, fontsize=6.5)
ax.set_xticks(xx); ax.set_xticklabels([p[0] for p in prot], fontsize=6.3, rotation=40, ha="right")
ax.set_ylim(-0.1, 1.0); ax.set_ylabel("R² (RF, original settings)")
fig.savefig("figs/figure2.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 4 -------------------------------------------------------
na = json.load(open("results/new_analyses.json"))
nom = [0.5, 0.683, 0.8, 0.9, 0.95]
cal = pd.read_csv("results/calibration.csv")
cov = {"GP (fitted noise)": cal["GP coverage"].tolist(), "RF tree spread": cal["RF tree-spread coverage"].tolist(),
       "RF + CV+ conformal": cal["RF + CV+ coverage"].tolist(),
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
