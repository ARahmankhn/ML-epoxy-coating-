"""Figure 6 from the 100-repeat benchmark (both regret definitions)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
b = pd.read_csv("results/al_benchmark_final.csv")
b["setting"] = b.oracle + "_" + b.sigma.astype(str) + "_" + b.start
S = json.load(open("results/bench_summary.json"))
show = [("Random", "#4a5568", "-"), ("Greedy-RF", "#dd6b20", "-"), ("EI-GP", "#2b6cb0", "-"),
        ("EIKB-GP", "#2c7a7b", "--"), ("UCB-GP", "#6b46c1", "-."), ("Uncertainty-GP", "#c53030", ":")]
lab = {"Random": "Random", "Greedy-RF": "Greedy, RF (original)", "EI-GP": "EI, GP", "EIKB-GP": "Batch EI (KB), GP",
       "UCB-GP": "UCB, GP", "Uncertainty-GP": "Uncertainty, GP"}


def letter(ax, s):
    ax.text(-0.16, 1.03, s, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")


fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw={"hspace": 0.45, "wspace": 0.32})
main = b[b.setting == "GP_0.35_ortho"]
for ax, col, title, L in [(axs[0, 0], "regret_obs", "Reported coating (best noisy measurement)", "a"),
                          (axs[0, 1], "regret_true", "Best formulation measured so far", "b")]:
    letter(ax, L)
    for st, c, ls in show:
        g = main[main.strategy == st].groupby("n_new")[col]
        m, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
        ax.plot(m.index, m.values, color=c, ls=ls, lw=1.4, marker="o", ms=2.5, label=lab[st])
        ax.fill_between(m.index, m - se, m + se, color=c, alpha=0.12, lw=0)
    ax.set_xlabel("Experiments after the 32-run design"); ax.set_ylabel("Regret (lg units)")
    ax.set_title(title, fontsize=8.5); ax.set_xticks(range(0, 31, 5)); ax.set_ylim(bottom=0)
ax = axs[1, 0]; letter(ax, "c")
for st, c, ls in show:
    g = main[main.strategy == st].groupby("n_new").grid_rmse
    ax.plot(g.mean().index, g.mean().values, color=c, ls=ls, lw=1.4, marker="o", ms=2.5, label=lab[st])
ax.set_xlabel("Experiments after the 32-run design"); ax.set_ylabel("Grid RMSE (lg units)")
ax.set_title("Model accuracy over the whole grid", fontsize=8.5); ax.set_xticks(range(0, 31, 5))
ax = axs[1, 1]; letter(ax, "d")
sets = [("GP_0.35_ortho", "GP oracle\nσ = 0.35"), ("GP_0.7_ortho", "GP oracle\nσ = 0.70"),
        ("RF_0.35_ortho", "RF oracle\nσ = 0.35"), ("GP_0.35_rand8", "8-point\nrandom start")]
w = 0.13
for k, (st, c, ls) in enumerate(show):
    for i, (s, _) in enumerate(sets):
        r = S[s]["rows"][st]; x = i + (k - 2.5) * w
        ax.errorbar(x, r["regret_obs"], yerr=1.96 * r["se_obs"], fmt="o", color=c, ms=3.5, capsize=1.5, lw=1,
                    label=lab[st] if i == 0 else None)
        p = r.get("p_regret_obs")
        if p is not None and p < S[s]["alpha_bonf"] and r["regret_obs"] < S[s]["rows"]["Random"]["regret_obs"]:
            ax.text(x, r["regret_obs"] + 1.96 * r["se_obs"] + 0.02, "*", ha="center", color=c, fontsize=9)
ax.set_xticks(range(len(sets))); ax.set_xticklabels([t for _, t in sets], fontsize=6.8)
ax.set_ylabel("Final reported-coating regret"); ax.set_ylim(bottom=0)
ax.set_title("Final round, all settings (mean ± 95% CI)", fontsize=8.5)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.savefig("figs/figure6.png", bbox_inches="tight"); plt.close(fig)
print("figure 6 written")
