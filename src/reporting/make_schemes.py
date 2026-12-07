"""Draw the method overview and candidate-generation diagrams."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

FIG = Path(__file__).resolve().parents[2] / "reports" / "figures"
MM = 1 / 25.4
W = 140

INK, INK2, MUTED, EDGE, FILL = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#f4f3ef"
C = {"bon": "#008300", "grad": "#eda100", "steer": "#1baf7a", "cb": "#eb6834", "hsel": "#e87ba4",
     "undef": "#52514e", "blue": "#2a78d6"}
WASH = {"bon": "#e3f1e3", "grad": "#fdf2d9", "steer": "#ddf3eb", "cb": "#fde7de", "hsel": "#fbe9f0",
        "undef": "#ecebe7", "blue": "#e1edfb"}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 6.4, "text.color": INK, "mathtext.fontset": "dejavusans"})


def canvas(h):
    fig = plt.figure(figsize=(W * MM, h * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


FS = 1.0  # font scale of the figure being drawn (set per figure, reset after)


def box(ax, x, y, w, h, text, kind=None, dashed=False, bold=False, size=6.4, align="center", lw=0.8):
    fc = WASH.get(kind, FILL) if kind else FILL
    ec = C.get(kind, EDGE) if kind else EDGE
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw,
                                ls=(0, (3, 1.5)) if dashed else "-"))
    tx = x + w / 2 if align == "center" else x + 1.5
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=size * FS, fontweight="bold" if bold else "normal",
            linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, color=INK2, dashed=False, lw=0.8, rad=0.0, text=None, toff=(0, 1.2), tsize=5.8):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, color=color, lw=lw,
                        ls=(0, (3, 1.5)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, ha="center", va="bottom",
                fontsize=tsize, color=INK2)


def R(b):   # right-middle of a box
    return (b[0] + b[2], b[1] + b[3] / 2)


def L(b):
    return (b[0], b[1] + b[3] / 2)


def T(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def B(b):
    return (b[0] + b[2] / 2, b[1])


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=600, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------------------
# B1: overview
# ---------------------------------------------------------------------------
def scheme_overview():
    """Draw the candidate generators, mask decoder, and ranker."""

    global FS
    FS = 1.15

    fig, ax = canvas(84)

    # Семейство шрифта оставляем единым, но не увеличиваем размер.
    plt.rcParams.update({
        "font.family": "Times New Roman",
    })

    # Единая высота основных блоков.
    MAIN_H = 13.5

    # Все вертикальные зазоры между блоками столбцов -- GAP мм.
    GAP = 3.0
    TOP_CENTER_Y = 69.0
    ROW_CENTER_Y = 37.0
    ORIG_CENTER_Y = ROW_CENTER_Y + MAIN_H + GAP
    LOW_CENTER_Y = ROW_CENTER_Y - MAIN_H - GAP

    def y_from_center(center_y):
        return center_y - MAIN_H / 2

    # Ширина столбца рамок, x кодировщика подсказок и декодера.
    BOX_W, PENC_X, DECODER_X = 30, 59, 82

    LEGEND_Y = 80.0
    ax.add_patch(Rectangle((1, LEGEND_Y - 1.5), 3, 3, fc=WASH["blue"], ec=C["blue"], lw=0.8))
    ax.text(
        5.5, LEGEND_Y,
        "Блоки исходной модели, веса не изменяются",
        fontsize=5.9 * FS,
        color=INK2,
        va="center",
    )

        # Правая легенда: прижата к правому верхнему углу,
    # зеркально левой легенде (там квадрат начинается с x=1).
    RIGHT_EDGE = 139  # правая граница холста, как правый край "Набора кандидатов"

    ax.text(
        RIGHT_EDGE - 15.3, LEGEND_Y,
        "Предлагаемые компоненты",
        fontsize=5.9 * FS,
        color=INK2,
        va="center",
        ha="right",
    )

    for i, k in enumerate(("bon", "grad", "steer", "cb")):
        ax.add_patch(Rectangle(
            (RIGHT_EDGE - 13.8 + i * 3.6, LEGEND_Y - 1.5), 3, 3,
            fc=WASH[k], ec=C[k], lw=0.8,
        ))

    img = box(
        ax, 1, y_from_center(TOP_CENTER_Y), 18, MAIN_H,
        "Изображение",
    )

    usr = box(
        ax, 0.3, y_from_center(ROW_CENTER_Y), 20.5, MAIN_H,
        "Ограничивающая\nрамка",
        size=6.0,
    )

    enc = box(
        ax, 24, y_from_center(TOP_CENTER_Y), BOX_W, MAIN_H,
        "Кодировщик\nизображения",
        kind="blue",
    )

    arrow(ax, R(img), L(enc))

    # Подпись "Рамки-кандидаты" удалена.
    orig = box(
        ax, 24, y_from_center(ORIG_CENTER_Y), BOX_W, MAIN_H,
        "Исходная рамка\nпользователя",
        kind="undef",
        size=6.0,
    )

    bon = box(
        ax, 24, y_from_center(ROW_CENTER_Y), BOX_W, MAIN_H,
        "15 рамок со случайным\nизменением размера\nи положения центра",
        kind="bon",
        size=5.8,
    )

    grad = box(
        ax, 24, y_from_center(LOW_CENTER_Y), BOX_W, MAIN_H,
        "Градиентная коррекция:\nподъём предсказанного\nIoU по координатам рамки;\n"
        "6 рамок по ходу коррекции",
        kind="grad",
        size=5.6,
    )

    for b in (orig, bon, grad):
        arrow(ax, R(usr), L(b), color=MUTED)

    # Строго на одной горизонтали с ограничивающей рамкой и bon.
    penc = box(
        ax, PENC_X, y_from_center(ROW_CENTER_Y), 20, MAIN_H,
        "Кодировщик\nподсказок",
        kind="blue",
        size=6.2,
    )

    for b in (orig, bon, grad):
        arrow(ax, R(b), L(penc), color=MUTED)


    dec = box(
        ax, DECODER_X, y_from_center(ROW_CENTER_Y), 20, MAIN_H,
        "Декодер\nмасок",
        kind="blue",
        size=6.2,
    )

    arrow(ax, R(penc), L(dec))
    arrow(ax, R(enc), T(dec), rad=-0.2)

    # Сдвиг активаций теперь на одном уровне с градиентной коррекцией.
    steer = box(
        ax, DECODER_X - 1, y_from_center(LOW_CENTER_Y), 22, MAIN_H,
        "Сдвиг активаций\nдекодера:\nh′ = h + α·v,\n10 значений силы α",
        kind="steer",
        size=5.7,
    )

    arrow(ax, T(steer), B(dec), color=C["steer"])

    # Правый столбец по строкам левого: итоговая маска на строке градиентной коррекции,
    # ранжировщик на строке bon, набор кандидатов от строки исходной рамки до верха кодировщика изображения.
    OUT_Y = y_from_center(LOW_CENTER_Y)
    CB_Y = y_from_center(ROW_CENTER_Y)
    CAND_Y = CB_Y + MAIN_H + GAP
    CAND_TOP = y_from_center(TOP_CENTER_Y) + MAIN_H
    cand = box(ax, 106, CAND_Y, 33, CAND_TOP - CAND_Y, "", kind="undef")

    ax.text(
        122.5, CAND_TOP - 2.6,
        "Набор кандидатов",
        fontsize=6.4 * FS,
        fontweight="bold",
        ha="center",
        va="center",
    )

    ax.text(
        122.5, CAND_TOP - 5.5,
        "(один выход и multimask)",
        fontsize=5.5 * FS,
        color=INK2,
        ha="center",
        va="center",
    )

    # Перенос "Градиентная коррекция" на две строки
    # убирает наложение на число 12 без изменения размера шрифта.
    items = [
        ("undef", "Исходная рамка", "2"),
        ("bon", "Случайные смещения", "32"),
        ("grad", "Градиентная\nкоррекция", "12"),
        ("steer", "Сдвиг активаций", "20"),
    ]

    item_ys = tuple(CAND_TOP - 9.5 - 4.0 * k for k in range(4))
    LINE_Y = item_ys[-1] - 2.5
    TOTAL_Y = LINE_Y - 2.6

    for (k, name, n), y in zip(items, item_ys):
        ax.add_patch(Rectangle((108.5, y - 1.2), 2.4, 2.4, fc=WASH[k], ec=C[k], lw=0.6))
        ax.text(111.8, y, name, fontsize=6.2, va="center")
        ax.text(136.8, y, n, fontsize=6.2, va="center", ha="right")

    ax.add_line(plt.Line2D([108.5, 137.8], [LINE_Y, LINE_Y], color=INK2, lw=0.6))

    ax.text(
        112.2, TOTAL_Y,
        "Всего",
        fontsize=6.0 * FS,
        va="center",
        fontweight="bold",
    )

    ax.text(
        136.8, TOTAL_Y,
        "66",
        fontsize=6.0 * FS,
        va="center",
        ha="right",
        fontweight="bold",
    )

    # Декодер -> набор кандидатов: набор выше декодера, стрелка с изломом в промежутке между ними.
    KNEE_X = 104
    ENTRY_Y = CAND_Y + 4
    ax.add_line(plt.Line2D([R(dec)[0], KNEE_X, KNEE_X], [R(dec)[1], R(dec)[1], ENTRY_Y], color=INK2, lw=0.8,
                           solid_joinstyle="miter"))
    arrow(ax, (KNEE_X, ENTRY_Y), (106, ENTRY_Y))

    cb = box(
        ax, 106, CB_Y, 33, MAIN_H,
        "Обучаемый ранжировщик\n(градиентный бустинг):\nвыбор по признакам\nбез эталона",
        kind="cb",
        size=5.8,
    )

    out = box(
        ax, 106, OUT_Y, 33, MAIN_H,
        "Итоговая маска",
        kind="cb",
        bold=True,
    )

    arrow(ax, B(cand), T(cb))
    arrow(ax, B(cb), T(out))

    y0 = OUT_Y - 1.5
    top = ax.get_ylim()[1]
    ax.set_ylim(y0, top)
    fig.set_size_inches(W * MM, (top - y0) * MM)

    save(fig, "scheme_overview")
    FS = 1.0


# ---------------------------------------------------------------------------
# B2: candidate generators
# ---------------------------------------------------------------------------

def draw_scene(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, fc="#f7f6f2", ec=EDGE, lw=0.6))
    ax.add_patch(Ellipse((x + w * 0.5, y + h * 0.48), w * 0.46, h * 0.5, angle=12, fc="#d9d7cf", ec="none"))


def scheme_candidates():
    global FS
    FS = 1.1
    plt.rcParams.update({"font.family": "sans-serif"})
    fig, ax = canvas(80)
    ax.text(1, 76.5, "а) Случайные смещения рамки", fontsize=7.4, fontweight="bold")
    draw_scene(ax, 2, 36, 34, 34)
    cx, cy, bw, bh = 2 + 17, 36 + 16.3, 19.5, 20
    # (width factor, height factor, centre shift in box widths / heights)
    for s_w, s_h, dx, dy in [(1.06, 0.95, 0.04, -0.02), (0.94, 1.05, -0.03, 0.03), (1.04, 1.07, -0.02, -0.04),
                             (0.95, 0.95, 0.05, 0.03), (1.08, 1.0, 0.0, 0.05)]:
        ax.add_patch(Rectangle((cx + dx * bw - bw * s_w / 2, cy + dy * bh - bh * s_h / 2), bw * s_w, bh * s_h,
                               fc="none", ec=C["bon"], lw=0.6))
    ax.add_patch(Rectangle((cx - bw / 2, cy - bh / 2), bw, bh, fc="none", ec=INK, lw=1.1))
    ax.plot([cx], [cy], marker="+", color=INK, ms=4, mew=0.8)
    ax.text(19, 32.5, "Чёрная — рамка пользователя;", ha="center", va="top", fontsize=6.2, color=INK,
            linespacing=1.25)
    ax.text(19, 29.6, "Зелёные — 15 рамок со случайно\nизменёнными шириной, высотой\nи положением центра",
            ha="center", va="top", fontsize=6.2, color=C["bon"], linespacing=1.25)
    d1 = box(ax, 40, 54, 29, 12, "Кодировщик подсказок\nи декодер масок:\nодин батч из 16 рамок", kind="blue",
             size=5.8)
    d2 = box(ax, 40, 33, 29, 15, "16 масок и их\nпредсказанные IoU", kind="bon", size=5.8)
    d3 = box(ax, 40, 11, 29, 15, "Все маски — кандидаты;\nотдельный метод: маска\nс наибольшим\nпредсказанным IoU",
             kind="bon", size=5.8)
    arrow(ax, (36, 60), L(d1))
    arrow(ax, B(d1), T(d2))
    arrow(ax, B(d2), T(d3))

    ax.add_line(plt.Line2D([71.5, 71.5], [4, 76], color=EDGE, lw=0.6))
    ax.text(74, 76.5, "б) Градиентная коррекция рамки", fontsize=7.4, fontweight="bold")
    # the optimisation loop on the left, the box's path on a scene like a) on the right
    g0 = box(ax, 74, 62, 28, 9, "Рамка: центр,\nширина и высота", kind="grad", size=6.0)
    g1 = box(ax, 74, 49, 28, 9, "Кодировщик подсказок", kind="blue", size=6.0)
    g2 = box(ax, 74, 36, 28, 9, "Декодер масок", kind="blue", size=6.0)
    g3 = box(ax, 74, 19, 28, 13, "IoU-голова:\nпредсказанный IoU\nвыбранной маски", kind="blue", size=6.0)
    for a_, b_ in [(g0, g1), (g1, g2), (g2, g3)]:
        arrow(ax, B(a_), T(b_))
    adam = box(ax, 107, 50, 32, 14, "Adam, lr = 1 (≈ 1 пкс),\n30 шагов: рамка\nсдвигается в сторону\nроста предсказанного IoU",
               kind="grad", size=6.0)
    ax.plot([102, 104.5, 104.5], [25.5, 25.5, 57], color=C["grad"], lw=0.8, ls=(0, (3, 1.5)))
    arrow(ax, (104.5, 57), L(adam), color=C["grad"], dashed=True)
    arrow(ax, T(adam), R(g0), color=C["grad"], rad=0.3)

    draw_scene(ax, 107, 14, 32, 32)
    oc, ohw = (123.0, 29.4), (8.0, 8.6)              # a slightly loose box around the scene's object
    uc, uhw = (128.8, 23.6), (7.8, 6.8)              # the user's box: shifted right and down, cuts the object
    shades = ["#f6d68e", "#f2c25a", "#eeae2c", "#eda100", "#cf8c00", "#a87100"]
    fs = [0.3, 0.55, 0.72, 0.84, 0.93, 0.98]
    centres = [uc]
    for f, col in zip(fs, shades):
        c = [u + f * (o - u) for u, o in zip(uc, oc)]
        hw = [u + f * (o - u) for u, o in zip(uhw, ohw)]
        ax.add_patch(Rectangle((c[0] - hw[0], c[1] - hw[1]), 2 * hw[0], 2 * hw[1], fc="none", ec=col,
                               lw=0.9 if f == fs[-1] else 0.6))
        centres.append(c)
    ax.add_patch(Rectangle((uc[0] - uhw[0], uc[1] - uhw[1]), 2 * uhw[0], 2 * uhw[1], fc="none", ec=INK, lw=1.1))
    # the path of the box centre: user's box -> step 30
    ax.plot([c[0] for c in centres], [c[1] for c in centres], color=INK2, lw=0.5, ls=(0, (1.5, 1.2)))
    arrow(ax, centres[-2], centres[-1], color=INK2, lw=0.5)
    ax.plot([uc[0]], [uc[1]], marker="+", color=INK, ms=4, mew=0.8)
    for c, col in zip(centres[1:], shades):
        ax.plot([c[0]], [c[1]], marker="o", ms=1.8, color=col, mec="none")
    ax.text(105.5, 12.5, "Чёрная — рамка пользователя;", ha="left", va="top", fontsize=6.2, color=INK,
            linespacing=1.25)
    ax.text(105.5, 9.6, "Оранжевые — шаги 5, 10, …, 30\n(темнее — позже);\nих маски — кандидаты", ha="left",
            va="top", fontsize=6.2, color="#c98a00", linespacing=1.25)
    save(fig, "scheme_candidates")
    FS = 1.0


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# B4: steering in the mask decoder
# ---------------------------------------------------------------------------



def main():
    FIG.mkdir(parents=True, exist_ok=True)
    scheme_overview()
    scheme_candidates()


if __name__ == "__main__":
    main()
