"""Generate activation-steering candidates from the saved decoder vectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


MODES = ((0, "tok0"), (1, "multi"))


def _a(alpha: float) -> str:
    return f"a{alpha:g}"


def stability(low: torch.Tensor) -> torch.Tensor:
    """|l > 1| / |l > -1| on the low-res logits."""
    hi = (low > 1.0).flatten(1).sum(1).float()
    lo = (low > -1.0).flatten(1).sum(1).float()
    return hi / lo.clamp_min(1.0)


def mask_change(m: torch.Tensor, m0: torch.Tensor) -> torch.Tensor:
    """|m XOR m0| / |m OR m0|, 0 when both are empty."""
    x = (m ^ m0).flatten(1).sum(1).float()
    u = (m | m0).flatten(1).sum(1).float()
    return x / u.clamp_min(1.0)


def site_shape(dec, site, v: np.ndarray) -> tuple:
    """The shape a site's vector must have on this decoder."""
    return {"tok": (dec.T, 256), "sparse": (dec.n_sparse, 256), "img": (256,)}.get(site.kind, (dec.n_mask, v.shape[-1]))


def load_scan(scan: Path, site, dec, A, args) -> dict:
    """The scan's vectors at the site, and the checks that it is this model's."""
    meta = json.loads((scan / "meta.json").read_text(encoding="utf-8"))
    split = json.loads((scan / "split.json").read_text(encoding="utf-8"))
    z = np.load(scan / "vectors.npz")
    folds = int(meta["folds"])
    V = {"all": z[f"all/{site.id}/dm"]}
    for k in range(folds):
        V[k] = z[f"{k}/{site.id}/dm"]
    lay = meta["layout"]
    c = {"scan_dir": str(scan), "model": meta["model_name"], "checkpoint": meta["checkpoint"],
         "same_model": meta["model_name"] == args.model_name,
         "same_checkpoint": meta["checkpoint"] == args.checkpoint_path,
         "same_layout": lay["token_names"] == dec.token_names and list(lay["emb_hw"]) == list(dec.emb_hw),
         "same_split_A": sorted(split["A"]) == sorted(A), "folds": folds, "seed": meta["args"]["seed"],
         "vector_shape": list(V["all"].shape)}
    c["ok"] = bool(c["same_model"] and c["same_layout"] and c["same_split_A"]
                   and tuple(V["all"].shape) == site_shape(dec, site, V["all"]))
    return {"V": V, "meta": meta, "check": c}


def image_pass(runner, dec, site, item: dict, v: torch.Tensor, alphas, checks: dict, first: bool, stride: int) -> dict:
    """Unsteered + every alpha -> per mode: IoU, predicted IoU, stability, mask
    fraction, mask change, head, and the strided masks (for the candidates)."""
    import steer_models_scan as SMS
    b, gt, st = item["b"], item["gt"], max(1, stride)
    low0, iou0 = runner.forward(b)
    lz, iz = runner.forward(b, edits={site.id: SMS.zero_edit})
    z = checks["zero_dose"]
    z["forwards"] += 1
    if not (torch.equal(lz, low0) and torch.equal(iz, iou0)):
        z["ok"] = False
        z["failures"].append(f"{item['dataset']}/{item['stem']}")
        raise SMS.CheckFailed(f"zero dose at {item['dataset']}/{item['stem']}")
    z["bit_exact"] += 1
    checks["zero_dose_multi"] = z            # one decoder pass serves both modes
    if first:
        SMS.check_official(dec, item, low0, iou0, SMS.score_modes(dec, low0, iou0, gt), checks)
    Vt = {site.id: {"dm": v}}
    runs = [(low0, iou0)] + [runner.forward(b, edits={site.id: SMS.make_edit(SMS.Cfg(-1, site.id, "all", "dm", a),
                                                                           site, dec, Vt)}) for a in alphas]
    ar = torch.arange(len(b), device=b.device)
    out = {}
    for mm, _ in MODES:
        res = {"iou": [], "pred": [], "stab": [], "frac": [], "chg": [], "head": [], "small": [], "heads_pred": []}
        m_base = None
        for low_all, iou_all in runs:
            low, head = dec.pick(low_all, iou_all, bool(mm))
            m = dec.masks(low)
            if m_base is None:
                m_base = m
            res["iou"].append(SMS.batch_iou(m, gt).cpu().numpy())
            res["pred"].append(iou_all[ar, head].float().cpu().numpy())
            res["stab"].append(stability(low).cpu().numpy())
            res["frac"].append(m.flatten(1).float().mean(1).cpu().numpy())
            res["chg"].append(mask_change(m, m_base).cpu().numpy())
            res["head"].append(head.cpu().numpy())
            res["small"].append(m[:, ::st, ::st].cpu())
            res["heads_pred"].append(iou_all[:, 1:].float().cpu().numpy())
        out[mm] = res
    return out


def multimask_rows(item: dict, res: dict, alphas, box_frac, log_aspect, table: str) -> pd.DataFrame:
    """Write per-box features for the unsteered and steered masks."""
    cols = {}
    for mm, pre in MODES:
        r = res[mm]
        cols[f"{pre}_iou0"], cols[f"{pre}_pred0"], cols[f"{pre}_stab0"] = r["iou"][0], r["pred"][0], r["stab"][0]
        cols[f"{pre}_mask_frac0"], cols[f"{pre}_fill0"] = r["frac"][0], r["frac"][0] / box_frac
        cols[f"{pre}_head0"] = r["head"][0]
        for j, a in enumerate(alphas, start=1):
            k = _a(a)
            cols[f"{pre}_iou_{k}"], cols[f"{pre}_pred_{k}"], cols[f"{pre}_chg_{k}"] = r["iou"][j], r["pred"][j], r["chg"][j]
            cols[f"{pre}_fill_{k}"], cols[f"{pre}_stab_{k}"] = r["frac"][j] / box_frac, r["stab"][j]
            cols[f"{pre}_head_{k}"] = r["head"][j]
    rows = item["rows"]
    return pd.DataFrame({"table": table, "dataset": item["dataset"], "image_name": item["stem"],
                         "role": "train" if table == "COCO_A" else "eval", "kind": [r["kind"] for r in rows],
                         "user": [r["user"] for r in rows], "attempt": [r["attempt"] for r in rows],
                         "half": item["half"], "fold": item["fold"], "box_frac": box_frac, "log_aspect": log_aspect,
                         **cols})
