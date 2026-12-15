"""Figures for the report (static PNG, 200 dpi). Called from trapsel.evaluate; colours = dataviz reference palette."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import softmax

from .data import ARTIFACTS, GROUP_NAMES, ROOT, groups
from .train import ARMS, SEEDS

OUT = ROOT / "results/figures"
MIN_KEPT = 20
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ARM_LABEL = {"erm": "ERM", "groupdro": "GroupDRO", "insert": "Artifact insertion"}
ART_LABEL = {"dark_corner": "Dark corners", "hair": "Hair"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def group_curves(score, correct, g, covs):
    """Selective accuracy of each group when the whole test pool is thresholded at overall coverage c."""
    o = np.argsort(-score, kind="stable")
    out = np.full((4, len(covs)), np.nan)
    for j, c in enumerate(covs):
        keep = np.zeros(len(score), bool); keep[o[:max(1, int(round(c * len(score))))]] = True
        for k in range(4):
            m = keep & (g == k)
            if m.sum() >= MIN_KEPT:  # fewer answered images than this: too noisy to plot
                out[k, j] = correct[m].mean()
    return out


def fig_group_curves(d, runs):
    te = np.flatnonzero((d.pool == "test").to_numpy()); yt = d.y.to_numpy()[te]
    covs = np.linspace(0.3, 1.0, 36)
    fig, axes = plt.subplots(len(ARTIFACTS), len(ARMS), figsize=(10, 6.2), sharex=True, sharey=True)
    for i, a in enumerate(ARTIFACTS):
        g = groups(d, a)[te]
        for j, arm in enumerate(ARMS):
            ax = axes[i, j]
            cur = []
            for s in SEEDS:
                r = runs.get((a, 0.9, arm, s))
                if r is None:
                    continue
                p = softmax(r["test_logits"], 1)
                cur.append(group_curves(p.max(1), p.argmax(1) == yt, g, covs))
            if not cur:
                continue
            cur = np.nanmean(cur, 0)
            for k in range(4):
                ax.plot(covs, 100 * cur[k], color=SERIES[k], label=GROUP_NAMES[k])
            ax.axvline(0.8, color=TEXT2, lw=1, ls=(0, (3, 3)))
            ax.set_title(f"{ART_LABEL[a]} — {ARM_LABEL[arm]}", color=TEXT, fontsize=9.5, loc="left")
            if j == 0: ax.set_ylabel("accuracy on answered images, %")
            ax.set_xlim(1.0, 0.3)  # read left to right: abstaining more
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(hspace=0.28, top=0.86)
    fig.supxlabel("coverage (share of test images the model answers)", y=0.02, fontsize=9, color=TEXT)
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Bias 0.9, max-softmax abstention: accuracy of each artifact × class group as the model abstains more\n"
                 f"(mean of 3 seeds; dashed line = 80% coverage; points with < {MIN_KEPT} answered images in a group hidden)",
                 y=1.0, fontsize=10, color=TEXT)
    fig.savefig(OUT / "fig_group_curves_bias09.png"); plt.close(fig)


def fig_gains(summary):
    scores = ["msp", "energy", "mcdrop", "ensemble"]
    fig, axes = plt.subplots(len(ARTIFACTS), 2, figsize=(9, 5.6), sharey=True)
    for i, a in enumerate(ARTIFACTS):
        for j, b in enumerate((0.0, 0.9)):
            ax = axes[i, j]
            rows = {r["score"]: r for r in summary["table"] if r["artifact"] == a and r["bias"] == b and r["arm"] == "erm"}
            x = np.arange(len(scores)); w = 0.36
            for k, (key, lab) in enumerate((("mean_gain_pp", "mean of 4 groups"), ("worst_gain_pp", "worst group"))):
                v = [rows[s][key] if s in rows else np.nan for s in scores]
                e = [rows[s].get(key + "_sd") or 0 if s in rows else 0 for s in scores]
                ax.bar(x + (k - 0.5) * (w + 0.02), v, w, yerr=e, color=SERIES[k], label=lab,
                       error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
            ax.axhline(0, color=TEXT2, lw=1)
            ax.axhline(3, color=TEXT2, lw=1, ls=(0, (3, 3)))
            ax.set_xticks(x, ["MSP", "Energy", "MC dropout", "Ensemble"])
            ax.set_title(f"{ART_LABEL[a]} — ERM, bias {b}", loc="left", fontsize=9.5, color=TEXT)
            if j == 0: ax.set_ylabel("accuracy gain at 80% coverage, pp")
            ax.grid(axis="x", visible=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(hspace=0.45)
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.99))
    fig.text(0.5, -0.02, "Bars: mean of 3 seeds ± SD (ensemble: one model). Dashed line: 3 pp, the H1 threshold for the worst group.",
             ha="center", color=TEXT2, fontsize=8)
    fig.savefig(OUT / "fig_gains_erm.png"); plt.close(fig)


def fig_worst_aurc(summary):
    scores = ["msp", "energy", "mcdrop", "ensemble"]
    fig, axes = plt.subplots(1, len(ARTIFACTS), figsize=(9, 3.2), sharey=True)
    for i, a in enumerate(ARTIFACTS):
        ax = axes[i]
        for k, arm in enumerate(ARMS):
            rows = {r["score"]: r for r in summary["table"] if r["artifact"] == a and r["bias"] == 0.9 and r["arm"] == arm}
            x = np.arange(len(scores)) + (k - 1) * 0.22
            v = [rows[s]["worst_aurc"] if s in rows else np.nan for s in scores]
            e = [rows[s].get("worst_aurc_sd") or 0 if s in rows else 0 for s in scores]
            ax.errorbar(x, v, yerr=e, fmt="o", ms=6, color=SERIES[k], ecolor=SERIES[k], elinewidth=1.5,
                        capsize=0, label=ARM_LABEL[arm], mec="white", mew=1)
        ax.set_xticks(np.arange(len(scores)), ["MSP", "Energy", "MC dropout", "Ensemble"])
        ax.set_title(f"{ART_LABEL[a]} — bias 0.9", loc="left", fontsize=9.5, color=TEXT)
        if i == 0: ax.set_ylabel("worst-group AURC (lower is better)")
        ax.set_ylim(bottom=0); ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.savefig(OUT / "fig_worst_aurc_bias09.png"); plt.close(fig)


def make_figures(d, runs, summary):
    OUT.mkdir(parents=True, exist_ok=True)
    fig_group_curves(d, runs)
    fig_gains(summary)
    fig_worst_aurc(summary)
