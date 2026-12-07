"""Prepare the data for the published tables and figures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


EXP = ROOT / "exp_res"


UNIV = EXP / "steer_universal"


OUT = ROOT / "reports" / "data"


MODELS = ["SAM", "SAM2.1", "SAM3"]


NATURAL = ["COCO_B", "Berkeley", "GrabCut", "DAVIS", "PASCAL", "ADE20K", "TETRIS"]


MEDICAL = ["ACDC", "BUID", "MedScribble"]


BLOCKS = {"all": NATURAL + MEDICAL}


GROUPS = ["all", "bottom50", "top50"]


ALPHAS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


N_BOOT = 2000


METHODS = {
    "undef": "undef_iou", "hsel": "hsel_iou",
    "grad_mm0": "grad_mm0_iou", "grad_mm1": "grad_mm1_iou",
    "bon_mm0": "bon_mm0_iou", "bon_mm1": "bon_mm1_iou",
    "steer_mm0": "steer_mm0_astar_iou", "steer_mm1": "steer_mm1_astar_iou",
    "cb": "cb_iou", "oracle": "pool_oracle_iou",
}


CS_METHODS = {
    "undef": "undef_iou", "hsel": "hsel_iou",
    "grad_mm0": "grad_mm0_iou", "grad_mm1": "grad_mm1_iou",
    "bon_mm0": "bon_mm0_iou", "bon_mm1": "bon_mm1_iou",
    "steer_mm0": "steer_mm0_astar_iou", "steer_mm1": "steer_mm1_astar_iou",
    "cb": "cb_us_iou", "cbT": "cbT_us_iou", "oracle": "pool_oracle_iou",
}


def load_mp() -> pd.DataFrame:
    """Read the 475 evaluation images, with 23 750 user boxes in the study protocol."""
    columns = ["model", "image_name", "subset", "case", "in_selector_eval", "group",
               *METHODS.values(), "cbT_iou", "cb_kind", "cb_alpha"]
    data = pd.read_csv(EXP / "paper_table_mp.csv", usecols=columns, low_memory=False)
    evaluation = data[data.in_selector_eval].reset_index(drop=True)
    images = evaluation.groupby("model").image_name.nunique()
    if set(images.index) != set(MODELS) or not images.eq(475).all():
        raise ValueError("Expected 475 evaluation images for each of the three backbones")
    return evaluation


def load_cs() -> pd.DataFrame:
    columns = ["model", "kind", "pair", "in_selector_eval", "cs_json_iou", *CS_METHODS.values()]
    data = pd.read_csv(EXP / "paper_table_cs.csv", usecols=columns, low_memory=False)
    return data[data.in_selector_eval].reset_index(drop=True)


def rng():
    return np.random.default_rng(0)


def decile_weights(rank: np.ndarray, n: np.ndarray, k: int = 10) -> np.ndarray:
    lo, hi = rank / n, (rank + 1) / n
    edges = np.arange(k + 1) / k
    w = np.minimum(hi[:, None], edges[None, 1:]) - np.maximum(lo[:, None], edges[None, :-1])
    return np.clip(w, 0, None) * k


def deciles(d: pd.DataFrame, methods) -> pd.DataFrame:
    mats = {}
    for model in MODELS:
        x = d[d.model == model].sort_values(["image_name", "undef_iou", "case"]).reset_index(drop=True)
        x["rank"] = x.groupby("image_name").cumcount()
        x["n"] = x.groupby("image_name").image_name.transform("size")
        W = decile_weights(x["rank"].to_numpy(float), x["n"].to_numpy(float))
        img = x.image_name.to_numpy()
        den = pd.DataFrame(W).groupby(img).sum()
        sub_of = x.groupby("image_name").subset.first()
        mats[model] = {m: pd.DataFrame(W * x[METHODS[m]].to_numpy()[:, None]).groupby(img).sum() / den
                       for m in methods}                                         # images x 10
    r = rng()
    boots = {s: r.integers(0, int((sub_of == s).sum()), size=(N_BOOT, int((sub_of == s).sum())))
             for s in BLOCKS["all"]}
    rows = []
    for model, per_m in mats.items():
        for m in methods:
            M = per_m[m]
            sub_mean, sub_boot = {}, {}
            for s in BLOCKS["all"]:
                A = M.loc[sub_of.index[sub_of == s]].to_numpy()
                sub_mean[s] = A.mean(0)
                sub_boot[s] = A[boots[s]].mean(1)                   # B x 10
            for b, subsets in BLOCKS.items():
                v = np.mean([sub_mean[s] for s in subsets], 0)
                bb = np.mean([sub_boot[s] for s in subsets], 0)
                gap_b = bb[:, 9] - bb[:, 0]
                rows.append({"model": model, "block": b, "method": m, **{f"D{k + 1}": v[k] for k in range(10)},
                             "mean": v.mean(), "gap": v[9] - v[0], "gap_lo": np.percentile(gap_b, 2.5),
                             "gap_hi": np.percentile(gap_b, 97.5), "n_images": int(sub_of.isin(subsets).sum())})
    return pd.DataFrame(rows)


def within_std(d: pd.DataFrame, methods) -> pd.DataFrame:
    """Population standard deviation of IoU within images, with a bootstrap over images."""
    mats = {}
    for model in MODELS:
        g = d[d.model == model].groupby("image_name")
        mats[model] = pd.DataFrame({m: g[METHODS[m]].std(ddof=0) for m in methods})
        sub_of = g.subset.first()
    r = rng()
    boots = {s: r.integers(0, int((sub_of == s).sum()), size=(N_BOOT, int((sub_of == s).sum())))
             for s in BLOCKS["all"]}
    rows = []
    for model, M in mats.items():
        for b, subsets in BLOCKS.items():
            parts = [M.loc[sub_of.index[sub_of == s]].to_numpy() for s in subsets]      # images x methods
            v = np.mean([A.mean(0) for A in parts], 0)
            bb = np.mean([A[boots[s]].mean(1) for A, s in zip(parts, subsets)], 0)   # B x methods
            for j, m in enumerate(methods):
                rows.append({"model": model, "block": b, "method": m, "std": v[j],
                             "std_lo": np.percentile(bb[:, j], 2.5), "std_hi": np.percentile(bb[:, j], 97.5),
                             "n_images": int(sub_of.isin(subsets).sum())})
    return pd.DataFrame(rows)


FAMILIES = ["undef", "hsel", "grad_mm0", "grad_mm1", "bon_mm0", "bon_mm1", "steer_mm0", "steer_mm1"]


def picks(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of boxes per chosen family (mean over datasets) and alpha of the chosen
    steering candidates (pooled over boxes)."""
    fam, alp = [], []
    for model in MODELS:
        x = d[d.model == model]
        for b, subsets in BLOCKS.items():
            sh = []
            for s in subsets:
                vc = x[x.subset == s].cb_kind.value_counts(normalize=True)
                sh.append([vc.get(f, 0.0) for f in FAMILIES])
            sh = 100 * np.mean(sh, 0)
            for f, v in zip(FAMILIES, sh):
                fam.append({"model": model, "block": b, "family": f, "share": v})
            st = x[x.subset.isin(subsets) & x.cb_kind.isin(["steer_mm0", "steer_mm1"])]
            for a in ALPHAS:
                alp.append({"model": model, "block": b, "alpha": a,
                            "share_of_steer": 100 * (st.cb_alpha == a).mean() if len(st) else np.nan,
                            "n_steer": len(st)})
    return pd.DataFrame(fam), pd.DataFrame(alp)


def reproduced(cs: pd.DataFrame) -> pd.DataFrame:
    """Only the pairs whose attack reproduces: the undef IoU of the attacked box in the pool within 0.1
    of the attack JSON. Drops 59 of SAM3's 647 pairs (its masks depend on the batch), none of SAM / SAM2.1."""
    bad = cs[cs.kind == "bad"]
    lost = bad.loc[(bad.undef_iou - bad.cs_json_iou).abs() > 0.1, ["model", "pair"]]
    key = pd.MultiIndex.from_frame(cs[["model", "pair"]])
    return cs[~key.isin(pd.MultiIndex.from_frame(lost))].reset_index(drop=True)


def layers() -> pd.DataFrame:
    """Both output modes; in mm1 the share closed is measured from the multimask mask without steering (the
    probe of panel a reads the same states in both modes)."""
    out = []
    for model in MODELS:
        for mode in (0, 1):
            t = pd.read_csv(EXP / f"steer_scan_{model}" / f"layers_mm{mode}.csv")
            out.append(t.assign(model=model, mode=mode))
    return pd.concat(out, ignore_index=True)


def cosines() -> pd.DataFrame:
    out = []
    for model in MODELS:
        c = pd.read_csv(UNIV / f"{model}_L2.norm3" / "cos_own.csv", index_col=0)
        g = pd.read_csv(UNIV / f"{model}_L2.norm3" / "geometry.csv").set_index("dataset")
        for a in c.index:
            for b in c.columns:
                v = g.loc[a, "split_half"] if a == b else c.loc[a, b]
                out.append({"model": model, "a": a, "b": b, "cos": float(v), "diag": a == b})
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    families, alphas = picks(load_mp())
    families.to_csv(OUT / "picks.csv", index=False, float_format="%.4f")
    alphas.to_csv(OUT / "picks_alpha.csv", index=False, float_format="%.4f")
    layers().to_csv(OUT / "layers.csv", index=False, float_format="%.6f")
    cosines().to_csv(OUT / "cosines.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
