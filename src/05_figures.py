"""Figures 3, 5 and S1 from the results of scripts 01-04; then Figures 1, 2, 4 and 6."""
import sys, runpy, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "src")
from common import *

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
BL, OR, GR = "#2b6cb0", "#dd6b20", "#2f855a"


def letter(ax, s, x=-0.14):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")


# ---------------- Figure 3: prospective test ----------------
P = pd.read_csv("results/prospective_predictions.csv")
sel = [("GP (Matérn-5/2, ARD)", "GP (this work)", BL, "o"), ("RF (original settings)", "RF, original settings (this work)", OR, "o"),
       ("Original reported predictions", "Liu et al. (as reported)", GR, "s")]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.6], "wspace": 0.3})
ax = axs[0]; letter(ax, "a")
ax.plot([7, 12], [7, 12], ls="--", color="grey", lw=0.8)
for m, lab, c, mk in sel:
    q = P[P.model == m]; ax.scatter(q.y, q.pred, s=16, color=c, marker=mk, label=lab, edgecolor="white", lw=0.3)
ax.set_xlim(7.8, 12); ax.set_ylim(6.8, 12)
ax.set_xlabel("Measured lg(|Z|$_{0.01\\,Hz}$ / Ω cm²)"); ax.set_ylabel("Predicted before measurement")
ax.legend(frameon=False, fontsize=6.5, loc="upper left")
ax = axs[1]; letter(ax, "b", -0.1)
steps = list(range(7)); names = ["Init→R0", "R1", "R2", "R3", "R4", "R5", "BO"]
w = 0.26
for k, (m, lab, c, _) in enumerate(sel):
    q = P[P.model == m]; b = q.assign(e=q.pred - q.y).groupby("step").e.mean().reindex(steps)
    ax.bar(np.arange(7) + (k - 1) * w, b.values, width=w, color=c, label=lab.split(" (")[0] if k < 2 else "Liu et al.")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(range(7)); ax.set_xticklabels(names)
ax.set_xlabel("Experimental round predicted (5 coatings each)"); ax.set_ylabel("Mean bias, predicted − measured")
ax.legend(frameon=False, fontsize=7, loc="lower left", ncol=3)
fig.savefig("figs/figure3.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Figure 5: interpretation ----------------
d = load(); X = d[FEATS].to_numpy(float); y = d.y.to_numpy()
phi = np.load("results/shapley_values.npy")  # (model, n, feature)
gp = GP(restarts=5).fit(X, y)
fig = plt.figure(figsize=(7.4, 5.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.25], hspace=0.5, wspace=0.45)
ax = fig.add_subplot(gs[0, 0]); letter(ax, "a", -0.45)
lab = ["log$_{10}$ M$_{Wc}$", "r", "UPy-D400", "ZIF-8@Ca"]
ma = np.abs(phi).mean(1); yy = np.arange(4)[::-1]
ax.barh(yy + 0.2, ma[0], 0.4, color=BL, label="GP"); ax.barh(yy - 0.2, ma[1], 0.4, color=OR, label="RF")
ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=7.5); ax.set_xlabel("Mean |Shapley| (lg units)", fontsize=8)
ax.legend(frameon=False, fontsize=7, loc="lower right")
raw = {"logMWc": d.MWc, "r": d.r, "UPy": d.UPy}
xl = {"logMWc": "M$_{Wc}$ (g mol$^{-1}$)", "r": "r (amine/EP)", "UPy": "UPy-D400 (mol%)"}
for k, f in enumerate(["logMWc", "r", "UPy"]):
    ax = fig.add_subplot(gs[0, k + 1]); letter(ax, "bcd"[k], -0.3)
    j = FEATS.index(f); xv = raw[f].to_numpy(float)
    if f == "logMWc":
        ax.set_xscale("log"); ax.set_xticks([230, 400, 2000, 4000]); ax.set_xticklabels(["230", "400", "2000", "4000"], rotation=45, fontsize=7)
        ax.minorticks_off()
    ax.scatter(xv, phi[0, :, j], s=10, color=BL); ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel(xl[f], fontsize=8)
    if k == 0:
        ax.set_ylabel("GP Shapley value", fontsize=8)
r = np.linspace(0.55, 1.0, 91); u = np.linspace(5, 20, 61); R, U = np.meshgrid(r, u)
for k, mw in enumerate((400, 2000)):
    ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2]); letter(ax, "ef"[k], -0.1)
    Q = np.c_[np.full(R.size, np.log10(mw)), R.ravel(), U.ravel(), np.full(R.size, 7.8)]
    mu, sd = gp.predict(Q, return_std=True)
    cs = ax.contourf(R, U, mu.reshape(R.shape), levels=np.arange(4.5, 12.01, 0.5), cmap="Blues")
    ax.contour(R, U, sd.reshape(R.shape), levels=[0.6], colors="k", linestyles=":", linewidths=0.9)
    ax.contour(R, U, sd.reshape(R.shape), levels=[0.8], colors="k", linestyles="--", linewidths=0.9)
    q = d[d.MWc == mw]; ax.scatter(q.r, q.UPy, s=16, facecolor="white", edgecolor="k", lw=0.6, zorder=3, clip_on=False)
    ax.set_title(f"M$_{{Wc}}$ = {mw} g mol$^{{-1}}$ (ZIF-8@Ca 7.8 wt%)", fontsize=8)
    ax.set_xlabel("r (amine/EP)", fontsize=8)
    if k == 0:
        ax.set_ylabel("UPy-D400 (mol%)", fontsize=8)
cb = fig.colorbar(cs, ax=fig.axes[-2:], fraction=0.03, pad=0.02); cb.set_label("Predicted lg(|Z|$_{0.01\\,Hz}$ / Ω cm²)", fontsize=7.5)
fig.savefig("figs/figure5.png", bbox_inches="tight"); plt.close(fig)

# ---------------- Figure S1: per-fold-mean R2 across 40 seeds ----------------
s = pd.read_csv("results/liu_protocol_seed_distribution.csv")
fig, ax = plt.subplots(figsize=(4, 2.6))
ax.hist(s.R2, bins=np.arange(-0.1, 0.81, 0.05), color=BL, edgecolor="white")
ax.axvline(0.709, color="#c53030", ls="--", lw=1, label="Reported in source (0.709)")
ax.set_xlabel("RF R², mean of per-fold scores (one 10-fold CV)"); ax.set_ylabel("Seeds (of 40)")
ax.legend(frameon=False, fontsize=7)
fig.savefig("figs/figureS1.png", bbox_inches="tight"); plt.close(fig)
print("figures 3, 5, S1 written")

runpy.run_path("src/figures_1_2_4.py", run_name="__main__")
runpy.run_path("src/figure6.py", run_name="__main__")
