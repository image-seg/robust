"""Render the layer, candidate-selection, and steering-similarity figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

import figure_style as mf

NAME = {"SAM": "SAM (ViT-B)", "SAM2.1": "SAM 2.1 (Hiera-B+)", "SAM3": "SAM 3 (PE-L+)"}


def fig_layers():
    t = pd.read_csv(mf.DATA / "layers.csv")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(mf.WIDTH, 10.2 * mf.CM), sharex=True)
    xs = np.arange(len(mf.SITES))
    for ax in (ax1, ax2):
        ax.axvspan(mf.SITES.index("L2.norm2") - 0.45, mf.SITES.index("L2.norm3") + 0.45, color="#e1edfb", lw=0, zorder=0)
    for m in mf.MODELS:
        a = t[(t.model == m) & (t["mode"] == 0) & (t.panel == "a") & (t.line == "all")]
        a = a.set_index("site").value.reindex(mf.SITES)
        ax1.plot(xs, a.to_numpy(), color=mf.MODEL_C[m], marker=mf.MODEL_M[m], lw=1.3, ms=3.6, mec="white", mew=0.5,
                 label=NAME[m])
        for meth, ls, alpha in (("dm", "-", 1.0), ("rand", (0, (2.5, 1.6)), 0.6)):
            b = t[(t.model == m) & (t["mode"] == 1) & (t.panel == "b") & (t.line == meth)]
            b = b.set_index("site").value.reindex(mf.SITES)
            ax2.plot(xs, b.to_numpy(), color=mf.MODEL_C[m], marker=mf.MODEL_M[m] if meth == "dm" else None, ls=ls,
                     lw=1.3 if meth == "dm" else 0.9, ms=3.6, mec="white", mew=0.5, alpha=alpha)
    ax1.axhline(0.5, color=mf.MUTED, lw=0.7, ls=(0, (1, 2)))
    ax1.set_ylabel("ROC AUC пробинга")
    ax1.set_title("а) Линейный пробинг: различимость bottom50 и top50 по активациям слоя",
                  loc="left", fontsize=7.4)
    mf.comma_axis(ax1)
    mf.clean_axes(ax1)
    h1, _ = ax1.get_legend_handles_labels()
    h1.append(Line2D([], [], color=mf.MUTED, lw=0.7, ls=(0, (1, 2)), label="Случайное угадывание"))
    ax1.legend(handles=h1, frameon=False, loc="upper left", fontsize=6.6, handlelength=2.0)
    ax2.axhline(0, color=mf.AXIS, lw=0.8)
    ax2.set_ylabel("Доля закрытого разрыва")
    ax2.set_title("б) Стиринг активаций в слое: закрытая доля разрыва на bottom50", loc="left", fontsize=7.4)
    ax2.set_ylim(-0.12, 0.68)
    mf.comma_axis(ax2, nd=1)
    mf.clean_axes(ax2)
    ax2.legend(handles=[Line2D([], [], color=mf.INK2, lw=1.3, label="Разность средних (DM)"),
                        Line2D([], [], color=mf.INK2, lw=0.9, ls=(0, (2.5, 1.6)), alpha=0.6,
                               label="Случайный вектор той же нормы")],
               frameon=False, loc="upper left", fontsize=6.6, handlelength=2.4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(mf.SITES, rotation=30, ha="right")
    ax2.set_xlabel("Слой декодера масок (от входа к выходу)")
    fig.tight_layout(h_pad=0.8)
    fig.savefig(mf.FIG / "layers.png", dpi=300, facecolor="white")
    plt.close(fig)


def fig_cosines():
    c = pd.read_csv(mf.DATA / "cosines.csv")
    cmap = LinearSegmentedColormap.from_list("div", ["#d95926", "#f4f3ef", "#2a78d6"])
    cmap.set_bad("white")
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    n = len(mf.DS)
    fig, axes = plt.subplots(1, 3, figsize=(mf.WIDTH, 5.9 * mf.CM))
    for ax, m in zip(axes, mf.MODELS):
        M = c[c.model == m].pivot(index="a", columns="b", values="cos").reindex(index=mf.DS, columns=mf.DS).to_numpy()
        M = M.copy()
        M[np.diag_indices(n)] = 1.0
        M[np.tril_indices(n, -1)] = np.nan                              # the lower triangle stays empty
        ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm)
        for i in range(n):
            for j in range(i, n):
                v = M[i, j]
                txt = "1" if i == j else f"{v:.2f}".replace(".", ",").replace("-", "−")
                ax.text(j, i, txt, ha="center", va="center", fontsize=4.1,
                        color="white" if abs(v) > 0.55 else mf.INK, fontweight="bold" if i == j else "normal")
        ax.plot([6.5, 6.5], [-0.5, 6.5], color=mf.INK2, lw=0.6)            # medical datasets: only inside the triangle
        ax.plot([6.5, n - 0.5], [6.5, 6.5], color=mf.INK2, lw=0.6)
        lab = [mf.DS_RU.get(d, d) for d in mf.DS]
        ax.set_xticks(range(n))
        ax.set_xticklabels(lab, rotation=90, fontsize=5.2)
        ax.set_yticks(range(n))
        ax.set_yticklabels(lab if m == "SAM" else [], fontsize=5.2)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(NAME[m], fontsize=7.4, loc="left")
    fig.tight_layout(w_pad=0.4)
    fig.savefig(mf.FIG / "cosines.png", dpi=300, facecolor="white")
    plt.close(fig)


def fig_picks():
    """Plot the selected candidate families and steering strengths across all ten datasets."""
    from matplotlib.patches import Patch
    p = pd.read_csv(mf.DATA / "picks.csv")
    a = pd.read_csv(mf.DATA / "picks_alpha.csv")
    groups = [("Стиринг активаций", ["steer_mm0", "steer_mm1"], "#1baf7a"),
              ("Случайные смещения", ["bon_mm0", "bon_mm1"], "#008300"),
              ("Градиентная коррекция", ["grad_mm0", "grad_mm1"], "#eda100"),
              ("Исходные маски", ["undef", "hsel"], "#898781")]
    fig = plt.figure(figsize=(mf.WIDTH, 5.0 * mf.CM))
    ax1 = fig.add_axes([0.17, 0.33, 0.33, 0.55])
    ax2 = fig.add_axes([0.61, 0.33, 0.37, 0.55])
    ypos = np.arange(len(mf.MODELS))[::-1].astype(float)
    for m, y in zip(mf.MODELS, ypos):
        left = 0.0
        s = p[(p.model == m) & (p.block == "all")].set_index("family").share
        for name, fams, color in groups:
            v = s[fams].sum()
            ax1.barh(y, v, left=left, height=0.66, color=color, edgecolor="white", lw=0.8)
            if v >= 8:
                ax1.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=5.8, color="white")
            left += v
    ax1.set_yticks(ypos)
    ax1.set_yticklabels([NAME[m] for m in mf.MODELS], fontsize=6.6)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Доля рамок, %")
    mf.clean_axes(ax1, grid="x")
    ax1.set_title("а) Тип выбранного кандидата", loc="left", fontsize=7.4)
    alphas = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
    xs = np.arange(len(alphas))
    w = 0.26
    for k, m in enumerate(mf.MODELS):
        s = a[(a.model == m) & (a.block == "all")].set_index("alpha").share_of_steer.reindex(alphas)
        ax2.bar(xs + (k - 1) * w, s.to_numpy(), width=w, color=mf.MODEL_C[m], edgecolor="white", lw=0.4,
                label=NAME[m])
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(x) for x in alphas])
    ax2.set_xlabel("Сила сдвига α выбранного кандидата")
    ax2.set_ylabel("Доля, %")
    mf.clean_axes(ax2)
    ax2.set_title("б) Выбранная сила сдвига", loc="left", fontsize=7.4)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.2, handlelength=1.2)
    fig.legend(handles=[Patch(color=c, label=n) for n, _, c in groups], loc="lower left", ncol=4, frameon=False,
               bbox_to_anchor=(0.02, 0.0), fontsize=6.4, handlelength=1.2, columnspacing=1.2)
    fig.savefig(mf.FIG / "picks.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    mf.FIG.mkdir(parents=True, exist_ok=True)
    fig_layers()
    fig_cosines()
    fig_picks()
    print("wrote layers.png, cosines.png, picks.png")
