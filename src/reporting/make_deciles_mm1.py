"""Plot IoU by within-image annotation decile using the multimask baseline."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figure_style as mf
import prepare_data as pdta

BASE, PROPOSED, ORACLE = "hsel_iou", "cb_iou", "pool_oracle_iou"
COLS = {"hsel": BASE, "cb": PROPOSED, "oracle": ORACLE}
LABEL = {"hsel": "Без защиты", "cb": "Предложенный метод", "oracle": "Оракул (выбор по эталонной маске)"}
STYLE = {"hsel": ("#52514e", "X"), "cb": ("#2a78d6", "o"), "oracle": ("#eb6834", "s")}
TITLE = {"SAM": "SAM (ViT-B)", "SAM2.1": "SAM 2.1 (Hiera-B+)", "SAM3": "SAM 3 (PE-L+)"}


def deciles_mm1(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in pdta.MODELS:
        x = d[d.model == model].sort_values(["image_name", BASE, "case"]).reset_index(drop=True)
        x["rank"] = x.groupby("image_name").cumcount()
        x["n"] = x.groupby("image_name").image_name.transform("size")
        W = pdta.decile_weights(x["rank"].to_numpy(float), x["n"].to_numpy(float))
        img = x.image_name.to_numpy()
        den = pd.DataFrame(W).groupby(img).sum()
        sub_of = x.groupby("image_name").subset.first()
        for key, col in COLS.items():
            M = pd.DataFrame(W * x[col].to_numpy()[:, None]).groupby(img).sum() / den      # images x 10
            v = np.mean([M.loc[sub_of.index[sub_of == s]].to_numpy().mean(0) for s in pdta.BLOCKS["all"]], 0)
            rows.append({"model": model, "method": key, **{f"D{k + 1}": v[k] for k in range(10)},
                         "mean": v.mean(), "gap": v[9] - v[0], "n_images": int(len(sub_of))})
    return pd.DataFrame(rows)


def draw(dec: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(mf.WIDTH, 6.2 * mf.CM), sharey=True)
    x = np.arange(1, 11)
    for ax, model in zip(axes, pdta.MODELS):
        for key in ("hsel", "oracle", "cb"):                       # the proposed method drawn last, on top
            r = dec[(dec.model == model) & (dec.method == key)].iloc[0]
            color, marker = STYLE[key]
            ax.plot(x, r[[f"D{i}" for i in x]].to_numpy(float), color=color, lw=1.3, marker=marker, ms=3.8,
                    mec="white", mew=0.5, solid_joinstyle="round", solid_capstyle="round",
                    zorder={"hsel": 2, "oracle": 3, "cb": 4}[key], label=LABEL[key])
        ax.set_title(TITLE[model], loc="left", fontsize=7.8)
        ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        ax.set_xlim(0.6, 10.4)
        ax.set_ylim(0.40, 0.95)
        mf.clean_axes(ax)
        ax.tick_params(labelsize=6.5)
        ax.set_yticks(np.arange(0.40, 0.951, 0.10))
        mf.comma_axis(ax, nd=1)
    axes[0].set_ylabel("Средний IoU")
    fig.supxlabel("Дециль разметок внутри изображения по IoU без защиты (1 — худшие 10%, 10 — лучшие 10%)",
                  fontsize=7, color=mf.INK2, y=0.175)
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(LABEL[k]) for k in ("hsel", "cb", "oracle")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=3, frameon=False,
               handlelength=2.2, columnspacing=1.8, borderaxespad=0.1, fontsize=7)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.31, wspace=0.07)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    d = pdta.load_mp()
    dec = deciles_mm1(d)
    pdta.OUT.mkdir(parents=True, exist_ok=True)
    mf.FIG.mkdir(parents=True, exist_ok=True)
    dec.to_csv(pdta.OUT / "deciles_mm1.csv", index=False, float_format="%.6f")
    draw(dec, mf.FIG / "deciles_mm1.png")
    pd.set_option("display.width", 200)
    print(dec[["model", "method", "D1", "D5", "D10", "mean", "gap", "n_images"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
