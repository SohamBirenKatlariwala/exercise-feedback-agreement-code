"""Paper 6 figures. Fig 1: accuracy vs decision agreement per model. Fig 2: decision flips by exercise and view,
with the flip rate expected if the two classifiers erred independently. Outputs: figures/paper5/fig{1,2}_*.pdf/png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from figstyle import AQUA, BLUE, INK, INK2, MUTED, ORANGE, W1, W2, save  # noqa: E402

R = ROOT / "results" / "paper5"; OUT = ROOT / "figures" / "paper5"
NAME = {"B0": "Majority", "B1": "Duration only", "B2": "Mocap LR (ref.)", "B3": "MediaPipe 3D LR", "B3_2d": "MediaPipe 2D LR",
        "P1": "MediaPipe RF", "P2": "MediaPipe 1D-CNN", "T": "Mocap-trained LR\non MediaPipe"}
ORDER = ["B0", "B1", "B2", "B3", "B3_2d", "P1", "P2", "T"]


def fig1():
    M = pd.read_csv(R / "metrics.csv"); M = M[M.scope == "all"].set_index("model").loc[ORDER]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(ORDER))[::-1]
    col = [MUTED if m in ("B0", "B1") else INK if m == "B2" else ORANGE if m == "T" else BLUE for m in ORDER]
    ax = axs[0]
    ax.errorbar(M.ba, y, xerr=[M.ba - M.ba_lo, M.ba_hi - M.ba], fmt="none", ecolor=MUTED, elinewidth=1, capsize=2)
    ax.scatter(M.ba, y, c=col, s=28, zorder=3)
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.set_yticks(y, [NAME[m] for m in ORDER]); ax.set_xlabel("Balanced accuracy vs physiotherapist (95% CI)")
    ax.set_title("Accuracy is similar across sources")
    ax = axs[1]
    K = M.drop("B2")
    yk = np.array([y[ORDER.index(m)] for m in K.index])
    ax.errorbar(K.kappa_vs_B2, yk, xerr=[K.kappa_vs_B2 - K.kappa_lo, K.kappa_hi - K.kappa_vs_B2], fmt="none", ecolor=MUTED,
                elinewidth=1, capsize=2)
    ax.scatter(K.kappa_vs_B2, yk, c=[col[ORDER.index(m)] for m in K.index], s=28, zorder=3)
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel("Cohen's κ with mocap-classifier decisions (95% CI)")
    ax.set_title("…but decisions rarely agree")
    save(fig, OUT, "fig1_accuracy_vs_agreement")


def fig2():
    F = pd.read_csv(R / "flips_by_view.csv")
    M = pd.read_csv(R / "metrics.csv")
    exname = {1: "Arm abduction", 2: "Arm VW", 3: "Push-up"}
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.1), sharey=True, gridspec_kw=dict(width_ratios=[3, 3, 1.3], wspace=0.1))
    for ax, ex in zip(axs, (1, 2, 3)):
        g = F[F.ex == ex]; views = list(dict.fromkeys(g.view))
        x = np.arange(len(views)); w = 0.26
        for k, (m, c) in enumerate((("B3", BLUE), ("P1", AQUA), ("P2", ORANGE))):
            v = [g[(g.view == vw) & (g.model == m)].flip.iloc[0] for vw in views]
            ax.bar(x + (k - 1) * w, v, w, color=c, label=NAME[m].replace("\n", " "))
        a2 = M[(M.scope == f"Ex{ex}") & (M.model == "B2")].ba.iloc[0]
        a3 = M[(M.scope == f"Ex{ex}") & (M.model == "B3")].ba.iloc[0]
        indep = a2 * (1 - a3) + a3 * (1 - a2)
        ax.axhline(indep, color=INK, lw=0.9, ls=(0, (3, 2)))
        ax.set_xticks(x, views); ax.set_title(exname[ex]); ax.set_ylim(0, 0.7)
    axs[0].set_ylabel("Decisions differing from\nmocap classifier")
    axs[0].annotate("expected if errors\nwere independent", xy=(0.02, 0.5), xycoords=("axes fraction", "data"),
                    fontsize=6.5, color=INK2, va="bottom")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.subplots_adjust(bottom=0.22)
    save(fig, OUT, "fig2_flips_by_view")


def fig3():
    """Exploratory: pairwise Cohen's kappa between the decisions of all source/model combinations."""
    K = pd.read_csv(R / "kappa_matrix.csv", index_col=0)
    lab = {"B2": "Mocap LR", "B3": "MP 3D LR", "B3_2d": "MP 2D LR", "P1": "MP 3D RF", "P2": "MP 1D-CNN"}
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    from figstyle import SEQ
    im = ax.imshow(K.values, cmap=SEQ, vmin=0, vmax=1)
    for i in range(len(K)):
        for j in range(len(K)):
            v = K.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else INK)
    ax.set_xticks(range(len(K)), [lab[k] for k in K.columns], rotation=35, ha="right")
    ax.set_yticks(range(len(K)), [lab[k] for k in K.index]); ax.grid(False)
    ax.set_title("Decision agreement (Cohen's κ)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    save(fig, OUT, "fig3_kappa_matrix")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); print("paper 6 figures ->", OUT)
