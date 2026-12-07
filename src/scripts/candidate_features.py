"""Best-of-N prompts and mask features for the candidate ranker."""

import cv2
import numpy as np
import torch

from heatmaps.geometry import boxes_to_original


def sample_size_and_center_perturbed_boxes(
    base_box: torch.Tensor,
    image_shape: tuple[int, int],
    num_samples: int = 10,
    sigma_w: float = 0.05,
    sigma_h: float = 0.05,
    sigma_cx: float = 0.03,
    sigma_cy: float = 0.03,
    seed: int = 0,
) -> torch.Tensor:
    """Generate Best-of-N box prompts by perturbing size and centre.

    Each sample independently draws:
      - width  noise ~ N(0, sigma_w) * w
      - height noise ~ N(0, sigma_h) * h
      - cx     noise ~ N(0, sigma_cx) * w   (scaled by box width)
      - cy     noise ~ N(0, sigma_cy) * h   (scaled by box height)

    The first sample is always the original (unperturbed) box.
    All coordinates are clipped to the valid image range.

    Args:
        base_box:   [x0, y0, x1, y1] tensor (float).
        image_shape: (H, W) of the image.
        num_samples: total number of boxes to return (incl. original).
        sigma_w:    std-dev of relative width  perturbation.
        sigma_h:    std-dev of relative height perturbation.
        sigma_cx:   std-dev of relative center-x shift (fraction of w).
        sigma_cy:   std-dev of relative center-y shift (fraction of h).
        seed:       random seed.

    Returns:
        Tensor of shape ``(num_samples, 4)`` with [x0, y0, x1, y1] boxes.
    """
    H, W = image_shape
    rng = np.random.default_rng(seed)

    gx0, gy0, gx1, gy1 = base_box.tolist()
    w  = gx1 - gx0
    h  = gy1 - gy0
    cx = (gx0 + gx1) / 2.0
    cy = (gy0 + gy1) / 2.0

    boxes: list[torch.Tensor] = [base_box.float()]

    attempts = 0
    while len(boxes) < num_samples and attempts < num_samples * 20:
        attempts += 1

        new_w  = max(1.0, w  + rng.normal(0.0, sigma_w)  * w)
        new_h  = max(1.0, h  + rng.normal(0.0, sigma_h)  * h)
        new_cx = cx + rng.normal(0.0, sigma_cx) * w
        new_cy = cy + rng.normal(0.0, sigma_cy) * h

        x0 = new_cx - new_w / 2.0
        x1 = new_cx + new_w / 2.0
        y0 = new_cy - new_h / 2.0
        y1 = new_cy + new_h / 2.0

        cand = torch.tensor(
            [
                float(np.clip(x0, 0, W - 1)),
                float(np.clip(y0, 0, H - 1)),
                float(np.clip(x1, 0, W - 1)),
                float(np.clip(y1, 0, H - 1)),
            ],
            dtype=torch.float32,
        )
        boxes.append(cand)

    while len(boxes) < num_samples:
        boxes.append(base_box.float())

    return torch.stack(boxes[:num_samples])


def sample_bon_boxes(bad_box, predictor, count, sigma, sigma_center, seed):
    frame = getattr(predictor, "input_size", (1024, 1024))
    base = torch.as_tensor(bad_box, dtype=torch.float32)
    return sample_size_and_center_perturbed_boxes(
        base, frame, count, sigma, sigma, sigma_center, sigma_center, seed
    )


def _iou_matrix(masks) -> np.ndarray:
    """Pairwise IoU of a stack of bool masks (N,H,W), as an (N,N) float array."""
    n = masks.shape[0]
    flat = masks.reshape(n, -1).float()
    inter = (flat @ flat.T).numpy().astype(np.float64)
    area = flat.sum(1).numpy().astype(np.float64)
    union = area[:, None] + area[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / np.maximum(union, 1e-9), 1.0)


def _cluster(M: np.ndarray, tau: float) -> np.ndarray:
    """Connected components of the graph 'pairwise IoU >= tau', labels 0..k-1.

    Single-linkage on purpose: two masks belong together if a chain of
    near-identical masks connects them, which is what "these trajectories
    landed in the same basin" means.
    """
    n = M.shape[0]
    lab = -np.ones(n, dtype=int)
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        stack, lab[i] = [i], c
        while stack:
            j = stack.pop()
            for k in np.where((M[j] >= tau) & (lab < 0))[0]:
                lab[k] = c
                stack.append(int(k))
        c += 1
    return lab


def _pair_iou(a, b) -> float:
    a = a.bool(); b = b.bool()
    inter = (a & b).sum().item(); union = (a | b).sum().item()
    return inter / union if union > 0 else 1.0


def _mask_shape_feats(mask, box_orig, prefix: str) -> dict:
    """Is this mask geometrically plausible for the box that prompted it?
    Catches the two failure modes plain IoU-vs-GT would show but a gate cannot
    see: the mask drifting onto a neighbouring object (frac_outside_box), and
    the mask shattering (n_components / largest_cc_frac)."""
    m = mask.numpy().astype(np.uint8)
    H, W = m.shape
    area = float(m.sum())
    x0, y0, x1, y1 = (float(v) for v in box_orig)
    box_area = max(1.0, (x1 - x0)) * max(1.0, (y1 - y0))
    xi0, yi0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    xi1, yi1 = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
    inside = float(m[yi0:yi1, xi0:xi1].sum()) if (xi1 > xi0 and yi1 > yi0) else 0.0
    if area > 0:
        n_cc, lab = cv2.connectedComponents(m, connectivity=8)
        sizes = np.bincount(lab.ravel())[1:]
        largest = float(sizes.max()) / area if sizes.size else 0.0
        n_comp = float(max(0, n_cc - 1))
    else:
        largest, n_comp = 0.0, 0.0
    return {
        f"{prefix}_area_frac_img": area / float(H * W),
        f"{prefix}_area_over_box": area / box_area,
        f"{prefix}_frac_outside_box": (area - inside) / area if area > 0 else 0.0,
        f"{prefix}_n_components": n_comp,
        f"{prefix}_largest_cc_frac": largest,
        f"{prefix}_is_empty": 1.0 if area == 0 else 0.0,
    }


def _giou_ciou(b1, b0) -> tuple:
    """(IoU, GIoU, CIoU) between two axis-aligned boxes [x0,y0,x1,y1]."""
    ix0, iy0 = max(b1[0], b0[0]), max(b1[1], b0[1])
    ix1, iy1 = min(b1[2], b0[2]), min(b1[3], b0[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a0 = max(0.0, b0[2] - b0[0]) * max(0.0, b0[3] - b0[1])
    union = a1 + a0 - inter
    iou = inter / union if union > 0 else 0.0
    ex0, ey0 = min(b1[0], b0[0]), min(b1[1], b0[1])
    ex1, ey1 = max(b1[2], b0[2]), max(b1[3], b0[3])
    ec = max(0.0, ex1 - ex0) * max(0.0, ey1 - ey0)
    giou = iou - (ec - union) / ec if ec > 0 else iou
    c2 = (ex1 - ex0) ** 2 + (ey1 - ey0) ** 2
    cx1, cy1 = (b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2
    cx0, cy0 = (b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2
    rho2 = (cx1 - cx0) ** 2 + (cy1 - cy0) ** 2
    w1, h1 = max(1e-6, b1[2] - b1[0]), max(1e-6, b1[3] - b1[1])
    w0, h0 = max(1e-6, b0[2] - b0[0]), max(1e-6, b0[3] - b0[1])
    v = (4.0 / np.pi ** 2) * (np.arctan(w0 / h0) - np.arctan(w1 / h1)) ** 2
    denom = (1.0 - iou) + v
    alpha = v / denom if denom > 1e-12 else 0.0
    ciou = iou - rho2 / c2 - alpha * v if c2 > 0 else iou
    return float(iou), float(giou), float(ciou)


def _box_metrics(box_new, box_ref) -> dict:
    """Displacement of box_new relative to box_ref (both [x0,y0,x1,y1], 1024 px)."""
    b1 = np.asarray(box_new, dtype=np.float64)
    b0 = np.asarray(box_ref, dtype=np.float64)
    c1 = np.array([(b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2])
    c0 = np.array([(b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2])
    return {
        "corner_l2": float(np.linalg.norm(b1 - b0)),
        "center_shift": float(np.linalg.norm(c1 - c0)),
        "w_delta": float((b1[2] - b1[0]) - (b0[2] - b0[0])),
        "h_delta": float((b1[3] - b1[1]) - (b0[3] - b0[1])),
    }


def _box_move_feats(box_new, box_ref, prefix: str) -> dict:
    """(4) Displacement normalised by the REFERENCE box's own size, plus the
    bounded box-overlap family."""
    b1 = np.asarray(box_new, dtype=np.float64)
    b0 = np.asarray(box_ref, dtype=np.float64)
    w0, h0 = max(1.0, b0[2] - b0[0]), max(1.0, b0[3] - b0[1])
    diag = float(np.hypot(w0, h0))
    m = _box_metrics(b1, b0)
    iou, giou, ciou = _giou_ciou(b1, b0)
    a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    return {
        f"{prefix}_corner_l2_rel": m["corner_l2"] / diag,
        f"{prefix}_center_shift_rel": m["center_shift"] / diag,
        f"{prefix}_w_delta_rel": m["w_delta"] / w0,
        f"{prefix}_h_delta_rel": m["h_delta"] / h0,
        f"{prefix}_box_iou": iou,
        f"{prefix}_box_giou": giou,
        f"{prefix}_box_ciou": ciou,
        f"{prefix}_log_area_ratio": float(np.log(a1 / (w0 * h0))),
    }


def _box_prior_feats(box_orig, orig_hw, prefix: str) -> dict:
    """(5) The prompt box as a prior on risk, in ORIGINAL pixels."""
    H, W = orig_hw
    b = np.asarray(box_orig, dtype=np.float64)
    w, h = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return {
        f"{prefix}_area_frac_img": (w * h) / float(H * W),
        f"{prefix}_log_aspect": float(np.log(w / h)),
        f"{prefix}_rel_w": w / float(W),
        f"{prefix}_rel_h": h / float(H),
        f"{prefix}_center_off_rel": float(
            np.hypot(cx - W / 2.0, cy - H / 2.0) / np.hypot(W / 2.0, H / 2.0)),
        f"{prefix}_touches_border": float(
            b[0] <= 1 or b[1] <= 1 or b[2] >= W - 1 or b[3] >= H - 1),
    }


_AGREE_KEYS = ("f_agree_mean", "f_agree_min", "f_agree_max",
               "f_cluster_frac", "f_n_clusters")


def cand_feats(mask_small, box_1024, bad_box_1024, orig_hw, stride,
               pred, head=0, head_preds=None) -> dict:
    """The unified f_* block: one candidate mask, described the same way
    whichever policy produced it.

    mask_small is already subsampled by `stride`; box_1024 is this candidate's
    prompt box in the repo's 1024 frame, bad_box_1024 the user's own box that
    every displacement is measured against.
    """
    box_orig = boxes_to_original(np.asarray(box_1024, dtype=np.float64)[None],
                                 orig_hw)[0].astype(np.float64)
    f = {"f_pred": float(pred), "f_head": float(head)}
    if head_preds is not None and np.size(head_preds) > 1:
        hp = np.sort(np.asarray(head_preds, dtype=np.float64).ravel())
        f["f_head_pred_spread"] = float(hp[-1] - hp[0])
        f["f_head_pred_std"] = float(hp.std())
    else:
        # single-output token: there are no sibling heads to disagree with.
        # NaN, not 0 -- "no disagreement measured" is not "the heads agree".
        f["f_head_pred_spread"] = f["f_head_pred_std"] = float("nan")
    f.update(_mask_shape_feats(mask_small, np.asarray(box_orig) / float(stride),
                                 "f_mask"))
    f.update(_box_move_feats(box_1024, bad_box_1024, "f_box"))
    f.update(_box_prior_feats(box_orig, orig_hw, "f_prior"))
    return f


def agree_feats(agree_row, self_idx, cluster_frac, n_clusters) -> dict:
    """How far this candidate agrees with the others in ITS OWN pool -- the
    block SAM's predicted-IoU head has no access to, and the reason to expect a
    learned selector to beat it.

    A candidate with no pool (the undefended mask) gets NaN, not 1.0: a
    reduction over no pairs is missing, not perfect agreement, and CatBoost
    reads NaN as missing.
    """
    if agree_row is None:
        return {k: float("nan") for k in _AGREE_KEYS}
    oth = np.delete(np.asarray(agree_row, dtype=np.float64), self_idx)
    if oth.size == 0:
        return {k: float("nan") for k in _AGREE_KEYS}
    return {"f_agree_mean": float(oth.mean()),
            "f_agree_min": float(oth.min()),
            "f_agree_max": float(oth.max()),
            "f_cluster_frac": float(cluster_frac),
            "f_n_clusters": float(n_clusters)}
