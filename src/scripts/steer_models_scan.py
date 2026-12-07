"""Estimate steering directions on COCO A and sweep decoder layers in both output modes."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import sys
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from heatmaps.env_dispatch import maybe_dispatch_to_env  # noqa: E402

EPS = 1e-12
MODES = (0, 1)                       # multimask_output False / True
TOKEN_GROUPS = ("all", "mask0", "mask123", "prompt")
FINAL_GROUPS = ("all", "mask0", "mask123")
METHODS = ("dm", "rand")


class CheckFailed(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# The model's decoder, called the way its own predictor calls it
# ---------------------------------------------------------------------------

class Decoder:
    """Prompt encoder + mask decoder of SAM-1 (SamPredictor) or SAM-2.1 / SAM-3
    (SAM2ImagePredictor-shaped), with every output token kept, so one pass
    serves both output modes."""

    def __init__(self, predictor):
        self.p = predictor
        self.model = predictor.model
        self.sam1 = hasattr(predictor, "predict_torch")
        if self.sam1:
            self.pe_path, self.md_path = "prompt_encoder", "mask_decoder"
            self.frame = float(self.model.image_encoder.img_size)
            self.thr = float(self.model.mask_threshold)
        else:
            self.pe_path, self.md_path = "sam_prompt_encoder", "sam_mask_decoder"
            self.frame = float(predictor._transforms.resolution)
            self.thr = float(predictor.mask_threshold)
        self.pe = self.model.get_submodule(self.pe_path)
        self.md = self.model.get_submodule(self.md_path)
        self.device = next(self.md.parameters()).device
        self.emb_hw = tuple(int(x) for x in self.pe.image_embedding_size)
        self.depth = len(self.md.transformer.layers)
        self.s = 1 if getattr(self.md, "pred_obj_scores", False) else 0
        self.n_mask = int(self.md.num_mask_tokens)
        self.dynamic = bool(getattr(self.md, "dynamic_multimask_via_stability", False))
        self.stab_delta = float(getattr(self.md, "dynamic_multimask_stability_delta", math.nan))
        self.stab_thresh = float(getattr(self.md, "dynamic_multimask_stability_thresh", math.nan))
        self.training = bool(self.md.training)
        # sam2 keeps the flag only on the head (MLP.sigmoid_output)
        self.iou_sigmoid = bool(getattr(self.md, "iou_prediction_use_sigmoid",
                                        getattr(self.md.iou_prediction_head, "sigmoid_output", False)))
        self._pm_kw = set(inspect.signature(self.md.predict_masks).parameters)
        self._fw_kw = set(inspect.signature(self.md.forward).parameters)
        with torch.inference_mode():
            sparse, _ = self._encode(torch.tensor([[10.0, 10.0, 100.0, 120.0]], device=self.device))
        self.n_sparse = int(sparse.shape[1])
        self.T = self.s + 1 + self.n_mask + self.n_sparse
        n0 = self.s + 1
        self.rows = OrderedDict([("all", list(range(self.T))), ("mask0", [n0]),
                                 ("mask123", list(range(n0 + 1, n0 + self.n_mask))),
                                 ("prompt", list(range(n0 + self.n_mask, self.T)))])
        self.token_names = ((["obj"] if self.s else []) + ["iou"] + [f"mask{i}" for i in range(self.n_mask)]
                            + ["corner_tl", "corner_br"] + ["pad"] * (self.n_sparse - 2))

    def layout(self) -> dict:
        return {"family": "sam1" if self.sam1 else "sam2", "predictor": type(self.p).__name__,
                "decoder": type(self.md).__name__, "prompt_encoder_path": self.pe_path,
                "mask_decoder_path": self.md_path, "frame": self.frame, "emb_hw": list(self.emb_hw),
                "low_res_hw": [4 * self.emb_hw[0], 4 * self.emb_hw[1]], "depth": self.depth,
                "n_tokens": self.T, "token_names": self.token_names, "obj_score_token": bool(self.s),
                "n_mask_tokens": self.n_mask, "n_sparse": self.n_sparse, "rows": self.rows,
                "dynamic_multimask_via_stability": self.dynamic, "stability_delta": self.stab_delta,
                "stability_thresh": self.stab_thresh, "decoder_training": self.training,
                "mask_threshold": self.thr,
                "iou_prediction_use_sigmoid": self.iou_sigmoid,
                "use_high_res_features": bool(getattr(self.md, "use_high_res_features", False))}

    def model_boxes(self, boxes_1024: np.ndarray) -> torch.Tensor:
        """This repo's SAM-1 1024 frame -> the model's input frame. SAM-2.1 /
        SAM-3: back to original pixels (boxes_to_original, the integer user
        bbox) and through the predictor's own transform, as
        defend_critical_shifts._predict_single_box -> predictor.predict does."""
        if self.sam1:
            return torch.as_tensor(np.asarray(boxes_1024, np.float32), device=self.device)
        from heatmaps.model_backend import get_original_size
        from heatmaps.geometry import boxes_to_original
        hw = get_original_size(self.p)
        orig = boxes_to_original(np.asarray(boxes_1024, np.float64), hw)
        b = torch.as_tensor(orig, dtype=torch.float, device=self.device)
        return self.p._transforms.transform_boxes(b, normalize=True, orig_hw=hw).reshape(-1, 4)

    def original_boxes(self, boxes_1024: np.ndarray) -> np.ndarray:
        from heatmaps.model_backend import get_original_size
        from heatmaps.geometry import boxes_to_original
        return boxes_to_original(np.asarray(boxes_1024, np.float64), get_original_size(self.p))

    def _encode(self, b: torch.Tensor):
        if self.sam1:
            return self.pe(points=None, boxes=b, masks=None)
        labels = torch.tensor([[2, 3]], dtype=torch.int, device=b.device).repeat(b.shape[0], 1)
        return self.pe(points=(b.reshape(-1, 2, 2), labels), boxes=None, masks=None)

    def _kwargs(self, b: torch.Tensor, allowed: set) -> dict:
        sparse, dense = self._encode(b)
        if self.sam1:
            feats, extra = self.p.features, {}
        else:
            f = self.p._features
            feats = f["image_embed"][-1].unsqueeze(0)
            extra = {"repeat_image": b.shape[0] > 1,
                     "high_res_features": [x[-1].unsqueeze(0) for x in f["high_res_feats"]]}
        kw = dict(image_embeddings=feats, image_pe=self.pe.get_dense_pe(),
                  sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense)
        kw.update({k: v for k, v in extra.items() if k in allowed})
        return kw

    def decode(self, b: torch.Tensor):
        """-> low-res logits of every mask token (N, n_mask, h, w) and their
        predicted IoU (N, n_mask): MaskDecoder.forward before its slicing."""
        out = self.md.predict_masks(**self._kwargs(b, self._pm_kw))
        return out[0], out[1]

    def official(self, b: torch.Tensor, multimask: bool) -> torch.Tensor:
        """MaskDecoder.forward()'s own low-res logits (N, 1 or 3, h, w)."""
        kw = self._kwargs(b, self._fw_kw)
        return self.md(**kw, multimask_output=multimask)[0]

    def pick(self, low_all: torch.Tensor, iou_all: torch.Tensor, multimask: bool):
        """The mask forward() returns, and its token index. multimask: argmax
        of predicted IoU over tokens 1..; single: token 0, or with the
        stability fallback the same argmax where token 0's mask is unstable
        (MaskDecoder._dynamic_multimask_via_stability)."""
        ar = torch.arange(low_all.shape[0], device=low_all.device)
        best = iou_all[:, 1:].argmax(1) + 1
        if multimask:
            head = best
        elif self.dynamic and not self.md.training:
            stable = self.md._get_stability_scores(low_all[:, 0]) >= self.stab_thresh
            head = torch.where(stable, torch.zeros_like(best), best)
        else:
            head = torch.zeros_like(best)
        return low_all[ar, head], head

    def masks(self, low: torch.Tensor) -> torch.Tensor:
        """(N, h, w) low-res logits -> bool masks at the original resolution."""
        if self.sam1:
            up = self.model.postprocess_masks(low[:, None], self.p.input_size, self.p.original_size)
        else:
            from heatmaps.model_backend import get_original_size
            up = self.p._transforms.postprocess_masks(low[:, None], get_original_size(self.p))
        return (up > self.thr)[:, 0]

    def public(self, boxes_1024: np.ndarray, multimask: bool) -> torch.Tensor:
        """The predictor's own public call on the same boxes -> bool masks (N, H, W)."""
        if self.sam1:
            b = self.model_boxes(boxes_1024)
            m, s, _ = self.p.predict_torch(None, None, boxes=b, multimask_output=multimask)
            if multimask:
                m = m[torch.arange(len(m)), s.argmax(1)]
            else:
                m = m[:, 0]
            return m.bool()
        m, s, _ = self.p.predict(point_coords=None, point_labels=None, box=self.original_boxes(boxes_1024),
                                 multimask_output=multimask, return_logits=False)
        m, s = np.asarray(m), np.asarray(s)
        if m.ndim == 3:                       # a single box
            m, s = m[None], s[None]
        m = m[np.arange(len(m)), s.argmax(1)] if multimask else m[:, 0]
        return torch.from_numpy(m > 0)


# ---------------------------------------------------------------------------
# Sites, hooks, edits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Site:
    id: str
    paths: tuple       # module paths under predictor.model whose outputs are steered / recorded
    kind: str          # sparse | tok | img | vec
    groups: tuple


def build_sites(dec: Decoder) -> list[Site]:
    md = dec.md_path
    out = [Site("prompt_tok", (dec.pe_path,), "sparse", ("prompt",))]
    for li in range(dec.depth):
        p = f"{md}.transformer.layers.{li}"
        for k in (1, 2, 3):
            out.append(Site(f"L{li + 1}.norm{k}", (f"{p}.norm{k}",), "tok", TOKEN_GROUPS))
        out.append(Site(f"L{li + 1}.norm4", (f"{p}.norm4",), "img", ("box",)))
    out.append(Site("final_norm", (f"{md}.transformer.norm_final_attn",), "tok", FINAL_GROUPS))
    out.append(Site("hyper", tuple(f"{md}.output_hypernetworks_mlps.{i}" for i in range(dec.n_mask)), "vec", ("all",)))
    return out


def site_rows(dec: Decoder, site: Site, group: str):
    """Token rows a group steers, or None for the whole tensor."""
    if site.kind == "tok" and group != "all":
        return dec.rows[group]
    return None


class Ctx:
    def __init__(self, runner: "Runner", boxes: torch.Tensor, sl: slice):
        self.r, self.sl, self.boxes = runner, sl, boxes[sl]
        self._cells = None

    @property
    def cells(self):
        if self._cells is None:
            self._cells = self.r.cells(self.boxes)
        return self._cells


class Runner:
    """Decoder passes on one image's boxes, in fixed chunks, with forward hooks
    that edit (steer) and / or record sites."""

    def __init__(self, dec: Decoder, sites, batch: int):
        self.d, self.batch = dec, batch
        self.sites = OrderedDict((s.id, s) for s in sites)
        self.mods = {p: dec.model.get_submodule(p) for s in sites for p in s.paths}
        self.fired = Counter()
        self.chunks = 0

    @torch.inference_mode()
    def forward(self, b: torch.Tensor, edits=None, record=None):
        """b (N, 4) in the model's frame -> (low_all (N, n_mask, h, w), iou_all
        (N, n_mask)). edits {site: fn(t, ctx, i) -> t}, record {site: fn(t, ctx, i)}
        (i = which of the site's modules; record sees the edited tensor)."""
        edits, record = edits or {}, record or {}
        holder, handles = {}, []
        for sid in dict.fromkeys([*edits, *record]):
            site = self.sites[sid]
            for i, path in enumerate(site.paths):
                handles.append(self.mods[path].register_forward_hook(
                    self._hook(site, i, path, edits.get(sid), record.get(sid), holder)))
        lows, ious = [], []
        before = Counter(self.fired)
        try:
            for s0 in range(0, len(b), self.batch):
                sl = slice(s0, min(s0 + self.batch, len(b)))
                holder["ctx"] = Ctx(self, b, sl)
                low, iou = self.d.decode(b[sl])
                lows.append(low)
                ious.append(iou)
        finally:
            for h in handles:
                h.remove()
        n = math.ceil(len(b) / self.batch)
        self.chunks += n
        for sid in dict.fromkeys([*edits, *record]):
            for path in self.sites[sid].paths:
                if self.fired[path] - before[path] != n:
                    raise CheckFailed(f"hook {path} fired {self.fired[path] - before[path]} times in {n} forwards")
        return torch.cat(lows), torch.cat(ious)

    def _hook(self, site, i, path, edit, rec, holder):
        tup = site.kind == "sparse"

        def fn(_mod, _inp, out):
            self.fired[path] += 1
            t = out[0] if tup else out
            ctx = holder["ctx"]
            if edit is not None:
                t = edit(t, ctx, i)
            if rec is not None:
                rec(t, ctx, i)
            if edit is None:
                return None
            return (t, *out[1:]) if tup else t
        return fn

    def cells(self, boxes: torch.Tensor) -> torch.Tensor:
        """(B, h*w) float: 1 on the image-embedding cells whose centre lies in
        the box (model frame); a box with no centre inside gets the cell under
        its centre."""
        eh, ew = self.d.emb_hw
        sy, sx = self.d.frame / eh, self.d.frame / ew
        cy = (torch.arange(eh, device=boxes.device) + 0.5) * sy
        cx = (torch.arange(ew, device=boxes.device) + 0.5) * sx
        x0, y0, x1, y1 = boxes.unbind(1)
        inx = (cx[None] >= x0[:, None]) & (cx[None] <= x1[:, None])
        iny = (cy[None] >= y0[:, None]) & (cy[None] <= y1[:, None])
        m = iny[:, :, None] & inx[:, None, :]
        empty = (~m.flatten(1).any(1)).nonzero().squeeze(1)
        if empty.numel():
            ci = ((y0 + y1)[empty] / 2 / sy).long().clamp(0, eh - 1)
            cj = ((x0 + x1)[empty] / 2 / sx).long().clamp(0, ew - 1)
            m[empty, ci, cj] = True
        return m.flatten(1).float()


class Recorder:
    """Raw site tensors of every box of one forward (on the device)."""

    def __init__(self, sites):
        self.buf = {s.id: {} for s in sites}

    def fns(self):
        return {sid: (lambda t, ctx, i, _s=sid: self.buf[_s].setdefault(i, []).append(t.detach().clone()))
                for sid in self.buf}

    def raw(self, sid: str) -> torch.Tensor:
        """(N, ...); a site of several modules (hyper) stacked on dim 1."""
        parts = [torch.cat(self.buf[sid][i]) for i in sorted(self.buf[sid])]
        return parts[0] if len(parts) == 1 else torch.stack(parts, dim=1)


def feature(site: Site, raw: torch.Tensor, cells: torch.Tensor) -> np.ndarray:
    """What vectors and probes are built from (float32, CPU): the tensor as it
    is, the image stream pooled over the box's cells."""
    if site.kind == "img":
        return ((raw * cells[..., None]).sum(1) / cells.sum(1, keepdim=True)).float().cpu().numpy()
    return raw.float().cpu().numpy()


def edit_rows(W):
    return lambda t, ctx, i: t + W.to(t.dtype)


def edit_vec(W):
    return lambda t, ctx, i: t + W[i].to(t.dtype)


def edit_cells(w):
    return lambda t, ctx, i: t + (ctx.cells[..., None] * w).to(t.dtype)


def zero_edit(t, ctx, i):
    return t + torch.zeros_like(t)


@dataclass(frozen=True)
class Cfg:
    cid: int
    site: str
    group: str
    method: str        # dm | rand
    alpha: float


def build_configs(sites, alphas) -> list[Cfg]:
    cfgs: list[Cfg] = []
    for s in sites:
        for g in s.groups:
            for m in METHODS:
                for a in alphas:
                    cfgs.append(Cfg(len(cfgs), s.id, g, m, float(a)))
    return cfgs


def make_edit(cfg: Cfg, site: Site, dec: Decoder, V: dict):
    rows = site_rows(dec, site, cfg.group)
    W = cfg.alpha * V[site.id][cfg.method]
    if site.kind == "img":
        return edit_cells(W)
    if site.kind == "vec":
        return edit_vec(W)
    if rows is not None:
        keep = torch.zeros(W.shape[0], 1, device=W.device, dtype=W.dtype)
        keep[rows] = 1
        W = W * keep
    return edit_rows(W)


# ---------------------------------------------------------------------------
# Vectors and probes
# ---------------------------------------------------------------------------

def random_directions(sites, feats: dict, seed: int) -> dict:
    """One fixed random direction per site: unit norm per token row (tokens,
    corners, hypernet rows), unit norm overall for the image stream."""
    R = {}
    for i, s in enumerate(sites):
        u = np.random.default_rng([seed, 101, i]).standard_normal(feats[s.id].shape[1:]).astype(np.float32)
        u /= np.linalg.norm(u, axis=-1, keepdims=True) if s.kind != "img" else np.linalg.norm(u)
        R[s.id] = u
    return R


def image_dms(X: np.ndarray, df: pd.DataFrame):
    """Per image mean(top50) - mean(bottom50) -> (stems, D (n_img, ...), boxes used)."""
    stems, D, used = [], [], 0
    img, grp = df.image_name.to_numpy(), df.group.to_numpy()
    for stem in sorted(set(img)):
        idx = np.where(img == stem)[0]
        top, bot = idx[grp[idx] == "top50"], idx[grp[idx] == "bottom50"]
        if len(top) == 0 or len(bot) == 0:
            raise CheckFailed(f"{stem}: an empty half ({len(bot)} bottom50, {len(top)} top50)")
        stems.append(stem)
        D.append(X[top].mean(0) - X[bot].mean(0))
        used += len(top) + len(bot)
    return stems, np.stack(D).astype(np.float32), used


def scaled_rand(site: Site, u: np.ndarray, dm: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(dm, axis=-1, keepdims=True) if site.kind != "img" else np.linalg.norm(dm)
    return (u * n).astype(np.float32)


def build_vectors(sites, feats: dict, df: pd.DataFrame, fold_of: dict, k: int, R: dict):
    """-> V {"all" | fold: {site: {"dm", "rand"}}}, the per-image DMs, boxes used."""
    V = {"all": {}, **{f: {} for f in range(k)}}
    per_img, used = {}, None
    for s in sites:
        stems, D, n = image_dms(feats[s.id], df)
        used = n
        per_img[s.id] = (stems, D)
        fold = np.array([fold_of[x] for x in stems])
        for key, sel in [("all", np.ones(len(stems), bool)), *[(f, fold != f) for f in range(k)]]:
            dm = D[sel].mean(0)
            V[key][s.id] = {"dm": dm.astype(np.float32), "rand": scaled_rand(s, R[s.id], dm)}
    return V, per_img, used


def vectors_to_device(V: dict, device) -> dict:
    return {sid: {m: torch.as_tensor(v, device=device) for m, v in d.items()} for sid, d in V.items()}


def vectors_sha256(V: dict) -> str:
    h = hashlib.sha256()
    for s in sorted(V):
        for m in sorted(V[s]):
            h.update(f"{s}/{m}".encode())
            h.update(np.ascontiguousarray(V[s][m], dtype=np.float32).tobytes())
    return h.hexdigest()


def vector_stats(sites, dec: Decoder, V: dict, feats: dict, k: int) -> pd.DataFrame:
    rows = []
    for s in sites:
        X = feats[s.id]
        for g in s.groups:
            r = site_rows(dec, s, g)
            sel = (lambda a: a[..., r, :]) if r is not None else (lambda a: a)
            hn = float(np.linalg.norm(sel(X).reshape(len(X), -1), axis=1).mean())
            v = sel(V["all"][s.id]["dm"]).ravel()
            fv = [sel(V[f][s.id]["dm"]).ravel() for f in range(k)]
            cos = [float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), EPS))
                   for i, a in enumerate(fv) for b in fv[i + 1:]]
            rows.append({"site": s.id, "kind": s.kind, "group": g, "dim": int(v.size),
                         "v_norm": float(np.linalg.norm(v)), "h_norm": hn,
                         "dose_alpha1": float(np.linalg.norm(v) / max(hn, EPS)),
                         "fold_cos_mean": float(np.mean(cos)) if cos else math.nan,
                         "fold_cos_min": float(np.min(cos)) if cos else math.nan})
    return pd.DataFrame(rows)


def config_table(cfgs, sites, dec: Decoder, V: dict, feats: dict) -> pd.DataFrame:
    """dose = ||alpha v|| / mean ||h|| over the A boxes, on the steered rows
    (box-pooled for the image stream)."""
    by = {s.id: s for s in sites}
    rows = []
    for c in cfgs:
        s = by[c.site]
        r = site_rows(dec, s, c.group)
        X, v = feats[s.id], V["all"][s.id][c.method]
        if r is not None:
            X, v = X[:, r], v[r]
        hn = np.linalg.norm(X.reshape(len(X), -1), axis=1).mean()
        dose = float(c.alpha * np.linalg.norm(v) / max(hn, EPS))
        rows.append({"cid": c.cid, "site": c.site, "kind": s.kind, "group": c.group, "method": c.method,
                     "alpha": c.alpha, "dose": dose})
    return pd.DataFrame(rows)


LANES = [{"id": "S", "label": "token sub-layers"}, {"id": "T", "label": "tokens (residual stream)"},
         {"id": "X", "label": "cross-attention"}, {"id": "I", "label": "image embedding (residual stream)"}]
BLOCK_PARTS = ("self_attn", "norm1", "cross_attn_token_to_image", "norm2", "mlp", "norm3",
               "cross_attn_image_to_token", "norm4")


# ---------------------------------------------------------------------------
# Per image
# ---------------------------------------------------------------------------

def load_item(dec: Decoder, root: Path, dataset: str, half: str, stem: str, recs, fold: int):
    import user_study as SUS
    cases, boxes, gt = SUS.load_image_cases(dec.p, root, stem, recs[stem], dec.device)
    rows = [{"dataset": dataset, "image_name": stem, "kind": c["kind"], "user": c["user"],
             "attempt": c["attempt"], "half": half, "fold": fold} for c in cases]
    return {"stem": stem, "dataset": dataset, "half": half, "fold": fold, "rows": rows,
            "boxes": boxes, "b": dec.model_boxes(boxes), "gt": gt}


def score_modes(dec: Decoder, low_all, iou_all, gt):
    out = {}
    for mm in MODES:
        low, head = dec.pick(low_all, iou_all, bool(mm))
        out[mm] = (batch_iou(dec.masks(low), gt).cpu().numpy(), head.cpu().numpy().astype(np.int8))
    return out


def batch_iou(m: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """heatmaps/comp_hw.py batch_iou_torch: inter / (union + 1e-6)."""
    gt = gt[None] if gt.dim() == 2 else gt
    inter = (m & gt).flatten(1).sum(1).float()
    union = (m | gt).flatten(1).sum(1).float()
    return inter / (union + 1e-6)


def check_zero(runner: Runner, b, low0, iou0, site_ids, checks: dict, where: str):
    z = checks["zero_dose"]
    for sid in site_ids:
        low, iou = runner.forward(b, edits={sid: zero_edit})
        z["forwards"] += 1
        if torch.equal(low, low0) and torch.equal(iou, iou0):
            z["bit_exact"] += 1
            continue
        z["ok"] = False
        z["failures"].append(f"{where}/{sid}")
        raise CheckFailed(f"zero dose at {where}/{sid}")


def check_official(dec: Decoder, item: dict, low_all, iou_all, base: dict, checks: dict):
    """Own decoder pass vs MaskDecoder.forward (stop on any difference) and
    vs the predictor's public call (reported)."""
    c = checks["own_forward"]
    with torch.inference_mode():
        for mm in MODES:
            low, head = dec.pick(low_all, iou_all, bool(mm))
            off = dec.official(item["b"], bool(mm))
            ref = off[torch.arange(len(off)), head - 1] if mm else off[:, 0]
            same = torch.equal(low, ref)
            c["compared"] += 1
            c["bit_exact"] += int(same)
            if not same:
                c["ok"] = False
                c["failures"].append(f"{item['dataset']}/{item['stem']}/mm{mm}: max |d| "
                                     f"{(low - ref).abs().max().item():.3g}")
                raise CheckFailed(f"own decoder pass != MaskDecoder.forward at {item['stem']} mm{mm}")
            p = checks["public_api"]
            try:
                pub = dec.public(item["boxes"], bool(mm)).to(item["gt"].device)
            except Exception as e:          # reported, not fatal: own_forward above is the hard check
                p["where"].append(f"{item['dataset']}/{item['stem']}/mm{mm}: {type(e).__name__}: {e}")
                continue
            iou_pub = batch_iou(pub, item["gt"]).cpu().numpy()
            d = float(np.abs(iou_pub - base[mm][0]).max())
            p["compared"] += len(iou_pub)
            p["max_abs_iou_diff"] = max(p["max_abs_iou_diff"], d)
            p["n_over_1e-4"] += int((np.abs(iou_pub - base[mm][0]) > 1e-4).sum())
            if d > 1e-4:
                p["where"].append(f"{item['dataset']}/{item['stem']}/mm{mm}: {d:.3g}")
            # one box per call, as the reference csvs were made: the box frame
            # must match exactly; what is left is batch-dependent numerics (TF32)
            q = checks["public_single"]
            try:
                one = torch.stack([dec.public(item["boxes"][j:j + 1], bool(mm))[0] for j in range(len(item["boxes"]))])
            except Exception as e:
                q["where"].append(f"{item['dataset']}/{item['stem']}/mm{mm}: {type(e).__name__}: {e}")
                continue
            dd = np.abs(batch_iou(one.to(item["gt"].device), item["gt"]).cpu().numpy() - base[mm][0])
            q["compared"] += len(dd)
            q["max_abs_iou_diff"] = max(q["max_abs_iou_diff"], float(dd.max()))
            q["n_over_1e-3"] += int((dd > 1e-3).sum())
            if dd.max() > 1e-3:
                q["where"].append(f"{item['dataset']}/{item['stem']}/mm{mm}: {dd.max():.3g}")


def base_pass(runner: Runner, dec: Decoder, sites, item: dict, checks: dict, full_checks: bool):
    """Record the reference decoder states and IoUs for one image."""
    rec = Recorder(sites)
    low0, iou0 = runner.forward(item["b"], record=rec.fns())
    base = score_modes(dec, low0, iou0, item["gt"])
    where = f"{item['dataset']}/{item['stem']}"
    if full_checks:
        check_official(dec, item, low0, iou0, base, checks)
        check_zero(runner, item["b"], low0, iou0, [s.id for s in sites], checks, where)
    else:
        check_zero(runner, item["b"], low0, iou0, ["L2.norm2"], checks, where)
    cells = runner.cells(item["b"])
    best = int(np.argmax(base[0][0]))
    feats = {}
    for s in sites:
        raw = rec.raw(s.id)
        feats[s.id] = feature(s, raw, cells)
    item.update(base=base, best=best, low0=low0, iou0=iou0)
    return feats


def steer_pass(runner: Runner, dec: Decoder, sites, item: dict, cfgs, V: dict):
    """Every config on the image's boxes -> {mode: (iou (N, n_cfg), head (N, n_cfg))}."""
    by = {s.id: s for s in sites}
    N = len(item["rows"])
    out = {mm: (np.zeros((N, len(cfgs)), np.float32), np.zeros((N, len(cfgs)), np.int8)) for mm in MODES}
    for c in cfgs:
        low_all, iou_all = runner.forward(item["b"], edits={c.site: make_edit(c, by[c.site], dec, V)})
        for mm, (iou, head) in score_modes(dec, low_all, iou_all, item["gt"]).items():
            out[mm][0][:, c.cid] = iou
            out[mm][1][:, c.cid] = head
    return out



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def package_versions() -> dict:
    out = {"torch": torch.__version__}
    for name in ("segment_anything", "sam2", "sam3"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "installed")
        except Exception:
            pass
    return out


def run(args) -> int:
    import user_study as SUS
    from heatmaps.model_backend import load_model
    from user_study import assign_folds

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    device = torch.device(args.device)
    datasets = list(dict.fromkeys(["COCO", *args.datasets]))
    checks = {"zero_dose": {"forwards": 0, "bit_exact": 0, "ok": True, "failures": []},
              "own_forward": {"compared": 0, "bit_exact": 0, "ok": True, "failures": []},
              "public_api": {"compared": 0, "max_abs_iou_diff": 0.0, "n_over_1e-4": 0, "where": []},
              "public_single": {"compared": 0, "max_abs_iou_diff": 0.0, "n_over_1e-3": 0, "where": []}}

    predictor = load_model(model_name=args.model_name, model_type=args.model_type,
                           checkpoint=args.checkpoint_path, device=device)
    for prm in predictor.model.parameters():
        prm.requires_grad_(False)
    # sam3.model_builder turns TF32 matmuls on at import (Ampere and newer), and
    # a box's mask then depends on the batch it is decoded in. Every model runs
    # with fp32 matmuls while cuDNN keeps torch's default.
    tf32 = {"matmul_after_load": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn": bool(torch.backends.cudnn.allow_tf32)}
    if not args.keep_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    tf32["matmul_run"] = bool(torch.backends.cuda.matmul.allow_tf32)
    checks["tf32"] = tf32
    dec = Decoder(predictor)
    if dec.training:
        raise CheckFailed("mask decoder is in training mode: the stability fallback would be off")
    sites = build_sites(dec)
    runner = Runner(dec, sites, args.batch)
    cfgs = build_configs(sites, args.alphas)
    print(f"{args.model_name}: {dec.layout()['decoder']}, {dec.T} tokens {dec.token_names}, grid {dec.emb_hw}, "
          f"frame {dec.frame:g}, fallback {dec.dynamic} (thr {dec.stab_thresh:g}); {len(sites)} sites, "
          f"{len(cfgs)} configs; TF32 matmul {tf32['matmul_after_load']} after load -> {tf32['matmul_run']}, "
          f"cuDNN {tf32['cudnn']}", flush=True)

    root = Path(args.root)
    recs = SUS.index_study(root, args.use, datasets)
    for d in datasets:
        if not recs[d]:
            raise SystemExit(f"no user masks for {d} under {root}")
    A, B = SUS.split_halves(recs["COCO"].keys(), args.split_seed)
    split_ok = not set(A) & set(B) and len(A) == len(B) == len(recs["COCO"]) // 2
    checks["split"] = {"A": len(A), "B": len(B), "disjoint": not set(A) & set(B), "ok": split_ok}
    if not split_ok:
        raise CheckFailed(f"split: {checks['split']}")
    (out / "split.json").write_text(json.dumps({"seed": args.split_seed, "A": A, "B": B}, indent=1), encoding="utf-8")
    fold_of = assign_folds(A, args.folds, args.seed)
    lim = (lambda xs: list(xs)[:args.limit_images]) if args.limit_images > 0 else list
    A_run = lim(A)
    if args.limit_images > 0:
        # Retain an image from every fold used for out-of-fold vectors and probes.
        representatives = {fold_of[stem]: stem for stem in reversed(A)}
        present = {fold_of[stem] for stem in A_run}
        A_run += [stem for fold, stem in sorted(representatives.items()) if fold not in present]

    # --- pass 1: half A, unsteered, every site recorded --------------------------
    feats_A, items_A = {s.id: [] for s in sites}, []
    t0 = time.time()
    for i, stem in enumerate(A_run):
        item = load_item(dec, root, "COCO", "A", stem, recs["COCO"], fold_of[stem])
        f = base_pass(runner, dec, sites, item, checks, full_checks=i == 0)
        for sid in feats_A:
            feats_A[sid].append(f[sid])
        item["base1"] = {mm: v[0].copy() for mm, v in item["base"].items()}
        for k in ("low0", "iou0", "b", "gt"):
            item.pop(k)
        items_A.append(item)
        print(f"[A 1/2] [{i + 1}/{len(A_run)}] {stem}: {len(item['rows'])} boxes, undef "
              f"{item['base'][0][0].mean():.4f}, head-select {item['base'][1][0].mean():.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    feats_A = {sid: np.concatenate(v) for sid, v in feats_A.items()}
    df_A = pd.DataFrame([r for it in items_A for r in it["rows"]])
    df_A["undef_iou"] = np.concatenate([it["base"][0][0] for it in items_A])
    df_A["group"] = SUS.assign_groups(df_A).to_numpy()

    # Fit the per-layer directions on COCO A.
    R = random_directions(sites, feats_A, args.seed)
    V, per_img, used = build_vectors(sites, feats_A, df_A, fold_of, args.folds, R)
    checks["vector_boxes"] = {"used": used, "expected": len(df_A), "images": len(A_run),
                              "ok": used == len(df_A)}
    checks["vector_sha256"] = vectors_sha256(V["all"])
    cfg_df = config_table(cfgs, sites, dec, V, feats_A)
    cfg_df.to_csv(out / "configs.csv", index=False)
    vector_stats(sites, dec, V, feats_A, args.folds).to_csv(out / "vector_stats.csv", index=False)
    npz = {}
    for key, d in V.items():
        for sid, mv in d.items():
            for m, v in mv.items():
                npz[f"{key}/{sid}/{m}"] = v
    np.savez_compressed(out / "vectors.npz", **npz)
    np.savez_compressed(out / "states_A.npz", **{sid: x.astype(np.float16) for sid, x in feats_A.items()},
                        **{f"dimg/{sid}": d for sid, (_, d) in per_img.items()})

    # --- pass 2: steering on A (fold vectors) and the test sets (all-A vectors) ----
    Vdev = {key: vectors_to_device(d, device) for key, d in V.items()}
    results = []
    checks["baseline_repeat"] = {"images": 0, "max_abs_iou_diff": 0.0}
    plan = [("COCO", "A", stem) for stem in A_run] + [("COCO", "B", stem) for stem in lim(B)]
    for d in datasets[1:]:
        plan += [(d, "-", stem) for stem in lim(recs[d].keys())]
    first_of = {}
    t0 = time.time()
    for i, (d, half, stem) in enumerate(plan):
        key = f"{d}_{half}" if d == "COCO" else d
        fold = fold_of[stem] if half == "A" else -1
        item = load_item(dec, root, d, half, stem, recs[d], fold)
        first = key not in first_of
        first_of.setdefault(key, stem)
        base_pass(runner, dec, sites, item, checks, full_checks=first and half != "A")
        if half == "A":
            prev = next(it for it in items_A if it["stem"] == stem)["base1"]
            dd = max(float(np.abs(prev[mm] - item["base"][mm][0]).max()) for mm in MODES)
            checks["baseline_repeat"]["images"] += 1
            checks["baseline_repeat"]["max_abs_iou_diff"] = max(checks["baseline_repeat"]["max_abs_iou_diff"], dd)
        st = steer_pass(runner, dec, sites, item, cfgs, Vdev[fold if half == "A" else "all"])
        base = {mm: (item["base"][mm][0], item["base"][mm][1], np.full(len(item["rows"]), item["base"][mm][0][item["best"]]))
                for mm in MODES}
        results.append((item["rows"], base, st))
        a1 = next((c.cid for c in cfgs if c.site == "L2.norm2" and c.group == "all" and c.method == "dm"
                   and math.isclose(c.alpha, 1.0)), None)
        msg = f"undef {base[0][0].mean():.4f}, head-select {base[1][0].mean():.4f}"
        if a1 is not None:
            msg += f", L2.norm2 dm a=1: {st[0][0][:, a1].mean():.4f} / {st[1][0][:, a1].mean():.4f}"
        print(f"[2/2 {key}] [{i + 1}/{len(plan)}] {stem}: {msg} ({time.time() - t0:.0f}s)", flush=True)
        del item

    # --- tables per mode ------------------------------------------------------------
    rows = pd.DataFrame([r for res in results for r in res[0]])
    rows["undef_iou"] = np.concatenate([res[1][0][0] for res in results])
    rows["group"] = SUS.assign_groups(rows).to_numpy()
    gcount = rows.groupby(["image_name", "group"]).size().unstack(fill_value=0)
    ok_12_13 = bool(((gcount.get("bottom50", 0) == 12) & (gcount.get("top50", 0) == 13)).all())
    checks["groups"] = {"images": int(len(gcount)), "all_12_13": ok_12_13, "ok": ok_12_13}
    if not checks["groups"]["ok"]:
        raise CheckFailed(f"groups are not 12 / 13 on every image: {gcount.head()}")
    for mm in MODES:
        df = rows.copy()
        df["base_iou"] = np.concatenate([res[1][mm][0] for res in results])
        df["base_head"] = np.concatenate([res[1][mm][1] for res in results])
        df["best_iou"] = np.concatenate([res[1][mm][2] for res in results])
        iou = np.concatenate([res[2][mm][0] for res in results])
        head = np.concatenate([res[2][mm][1] for res in results])
        wide = pd.concat([pd.DataFrame(iou, columns=[f"iou_c{c.cid}" for c in cfgs]),
                          pd.DataFrame(head, columns=[f"head_c{c.cid}" for c in cfgs])], axis=1)
        df = pd.concat([df.reset_index(drop=True), wide], axis=1)
        df.to_csv(out / f"per_case_mm{mm}.csv.gz", index=False, float_format="%.6f")

    keyc = np.where(rows.dataset == "COCO", "COCO_" + rows.half.astype(str), rows.dataset)
    meta = {"script": "steer_models_scan.py", "created": time.strftime("%Y-%m-%d %H:%M"),
            "model_name": args.model_name, "checkpoint": args.checkpoint_path, "device": str(device),
            "versions": package_versions(), "layout": dec.layout(), "args": vars(args),
            "sites": [{"id": s.id, "paths": list(s.paths), "kind": s.kind, "groups": list(s.groups)} for s in sites],
            "datasets": list(dict.fromkeys(keyc)), "images": rows.groupby(keyc).image_name.nunique().to_dict(),
            "boxes": rows.groupby(keyc).size().to_dict(), "folds": args.folds, "alphas": list(args.alphas),
            "n_configs": len(cfgs), "seconds": round(time.time() - t_start)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=_json_default), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=_json_default), encoding="utf-8")
    print(f"done in {time.time() - t_start:.0f}s -> {out}; checks: zero dose "
          f"{checks['zero_dose']['bit_exact']}/{checks['zero_dose']['forwards']}, own forward "
          f"{checks['own_forward']['bit_exact']}/{checks['own_forward']['compared']}, public API max |dIoU| "
          f"{checks['public_api']['max_abs_iou_diff']:.3g} (one box per call "
          f"{checks['public_single']['max_abs_iou_diff']:.3g}), baseline repeat "
          f"{checks['baseline_repeat']['max_abs_iou_diff']:.3g}", flush=True)
    return 0


def _floats(s: str) -> list:
    return [float(x) for x in s.split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", required=True, choices=["SAM", "SAM2.1", "SAM3"])
    p.add_argument("--checkpoint_path", required=True,
                   help="checkpoint for the selected backbone; empty for SAM 3 via Hugging Face")
    p.add_argument("--model_type", default="vit_b", help="SAM-1 only")
    p.add_argument("--root", required=True, help="user study BREPS_user_study (images/, masks/, user_masks/)")
    p.add_argument("--use", default="m", help="user mask kinds: m (mobile), p, or pm")
    p.add_argument("--datasets", nargs="*", default=["Berkeley", "GrabCut"],
                   help="test subsets besides COCO B (steer_user_study.DATASETS)")
    p.add_argument("--alphas", type=_floats, default=_floats("0.5,1,2,4,8,12,16"))
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--folds", type=int, default=5, help="image folds of half A (out-of-fold vectors and probes)")
    p.add_argument("--seed", type=int, default=0, help="folds and random directions")
    p.add_argument("--batch", type=int, default=64, help="boxes per decoder pass (one image = one pass)")
    p.add_argument("--keep_tf32", action="store_true",
                   help="leave TF32 matmuls as the model loader set them (sam3 turns them on)")
    p.add_argument("--limit_images", type=int, default=0, help="per half / subset, for a smoke run; 0 = all")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_dir", required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    maybe_dispatch_to_env(args.model_name, __file__)
    try:
        return run(args)
    except CheckFailed as e:
        print(f"[check failed] {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
