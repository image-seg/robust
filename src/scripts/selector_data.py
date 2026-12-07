"""Group and transform candidate features for CatBoost."""

from __future__ import annotations

import numpy as np
import pandas as pd


CASE_KEYS = ["image_name", "kind", "user", "attempt"]


BORDA_TERMS = (
    ("f_pred", +1), ("f_agree_mean", +1), ("f_agree_min", +1),
    ("f_cluster_frac", +1), ("f_mask_largest_cc_frac", +1),
    ("x_iou_undef", +1), ("f_box_box_iou", +1),
    ("f_mask_n_components", -1), ("f_mask_frac_outside_box", -1),
)


def image_groups(df: pd.DataFrame) -> pd.Series:
    """Split each image's annotations at the median rank by baseline IoU."""
    base = df.groupby("case").agg(image_name=("image_name", "first"),
                                  v=("gt_undef_iou", "first"))
    out = pd.Series(index=base.index, dtype=object)
    for _, sub in base.groupby("image_name"):
        o = sub.v.sort_values(kind="mergesort").index
        cut = round(len(o) / 2)
        out[o[:cut]] = "bottom50"
        out[o[cut:]] = "top50"
    return out


def numeric_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if not c.startswith(("f_", "x_", "c_")):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        cols.append(c)
    return cols


def pool_relative(df: pd.DataFrame, cols: list[str], key: str = "case") -> pd.DataFrame:
    """z, margin-to-mean, margin-to-best, span position and percentile rank.

    These features compare masks generated for the same prompt.
    """
    g = df.groupby(key, sort=False)[cols]
    agg = g.agg(["mean", "std", "max", "min"])
    idx = df[key].values
    rank = g.rank(pct=True, method="average")
    out = {}
    for c in cols:
        mu = agg[(c, "mean")].reindex(idx).values
        sd = agg[(c, "std")].reindex(idx).values
        mx = agg[(c, "max")].reindex(idx).values
        mn = agg[(c, "min")].reindex(idx).values
        v = df[c].values
        with np.errstate(invalid="ignore", divide="ignore"):
            out["c_z_" + c] = np.where(sd > 0, (v - mu) / sd, np.nan)
            out["c_dmax_" + c] = v - mx
            out["c_dmean_" + c] = v - mu
            span = mx - mn
            out["c_span_" + c] = np.where(span > 0, (v - mn) / span, np.nan)
        out["c_rank_" + c] = rank[c].values
    # pool-level descriptors: they cancel in any within-pool comparison, but
    # they tell a tree HOW contested this pool is, which is what gates whether
    # the margin features mean anything
    for c in ("f_pred", "f_agree_mean", "x_iou_undef"):
        if c in cols:
            out["c_pool_std_" + c] = agg[(c, "std")].reindex(idx).values
            out["c_pool_mean_" + c] = agg[(c, "mean")].reindex(idx).values
    # Borda count over the features that point the same way as quality: one
    # consensus direction, handed to the model already formed. A tree would
    # eventually build something like it out of the individual ranks; a linear
    # model would not, since it cannot rank at all without help.
    borda = [(c, s) for c, s in BORDA_TERMS if c in cols]
    if borda:
        out["c_borda"] = np.mean([s * rank[c].values for c, s in borda], axis=0)
    return pd.DataFrame(out, index=df.index)


def single_pool_relative(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Vectorized pool_relative for one prompt on the inference path."""
    import warnings

    x = frame[cols]
    values = x.to_numpy(dtype=np.float64)
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # Entire columns may be missing for this prompt.
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0, ddof=1)
        high, low = np.nanmax(values, axis=0), np.nanmin(values, axis=0)
        rank = x.rank(pct=True, method="average").to_numpy()
        centered = values - mean
        blocks = (np.where(std > 0, centered / std, np.nan), values - high, centered,
                  np.where(high > low, (values - low) / (high - low), np.nan), rank)
    prefixes = ("c_z_", "c_dmax_", "c_dmean_", "c_span_", "c_rank_")
    out = {prefix + col: block[:, j] for prefix, block in zip(prefixes, blocks)
           for j, col in enumerate(cols)}
    positions = {col: j for j, col in enumerate(cols)}
    for col in ("f_pred", "f_agree_mean", "x_iou_undef"):
        if col in positions:
            j = positions[col]
            out[f"c_pool_std_{col}"] = std[j]
            out[f"c_pool_mean_{col}"] = mean[j]
    borda = [sign * rank[:, positions[col]] for col, sign in BORDA_TERMS if col in positions]
    if borda:
        out["c_borda"] = np.mean(borda, axis=0)
    return pd.DataFrame(out, index=frame.index)
