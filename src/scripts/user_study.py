"""Index the BREPS user-study masks, load box prompts, and split images."""

import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from loguru import logger

import selector_data as SD
from heatmaps.geometry import _find_file, _load_gt, _prepare_image, get_bbox_from_mask, original_to_1024
from heatmaps.model_backend import get_original_size


DATASETS = OrderedDict([("COCO", "COCO_MVal_"), ("Berkeley", "Berkeley_"), ("GrabCut", "GrabCut_"),
                        ("DAVIS", "DAVIS_"), ("PASCAL", "PASCAL_"), ("ADE20K", "ADE20K_"), ("TETRIS", "TETRIS_"),
                        ("ACDC", "ACDC_"), ("BUID", "BUID_"), ("MedScribble", "MedScribble_")])


KEY = SD.CASE_KEYS                     # image_name, kind, user, attempt

USER_MASK_RE = re.compile(
    r"^(?P<stem>.+?)_(?P<inst>\d+)_(?P<user>[0-9a-f]+)--(?P<attempt>[0-9a-f]+)_(?P<kind>[pm])\.png$"
)


@dataclass
class UserMaskRecord:
    stem: str
    inst: str
    user: str
    attempt: str
    kind: str          # 'p' or 'm'
    path: Path


def index_user_masks(user_masks_dir: Path, kinds: tuple[str, ...]) -> list[UserMaskRecord]:
    records: list[UserMaskRecord] = []
    skipped = 0
    for p in sorted(user_masks_dir.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        m = USER_MASK_RE.match(p.name)
        if m is None:
            skipped += 1
            continue
        if m["kind"] not in kinds:
            continue
        records.append(UserMaskRecord(
            stem=m["stem"], inst=m["inst"], user=m["user"],
            attempt=m["attempt"], kind=m["kind"], path=p,
        ))
    if skipped:
        logger.warning(f"{skipped} files in {user_masks_dir} did not match the user_mask filename pattern.")
    return records


def _load_binary_mask(path: Path, target_shape: Optional[tuple[int, int]] = None) -> np.ndarray:
    """Load a uint8 mask, binarise it (> 0), optionally resize to target_shape (H,W)."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    if target_shape is not None and m.shape != target_shape:
        m = cv2.resize(m, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    return (m > 0)


def user_box(record: UserMaskRecord, original_size: tuple[int, int]) -> np.ndarray | None:
    """Extract a valid user box in the common 1024 frame."""
    mask = _load_binary_mask(record.path, target_shape=original_size)
    if not mask.any():
        return None
    rmin, rmax, cmin, cmax = get_bbox_from_mask(mask.astype(np.uint8))
    if cmax <= cmin or rmax <= rmin:
        return None
    coords = np.array([[cmin, rmin, cmax, rmax]], dtype=np.int32)
    return original_to_1024(coords, original_size)[0]


def build_user_cases(raw_tasks, predictor, gt_tensor):
    """user_study: turn each user mask into a case dict with bad_box (tight user
    bbox, 1024 frame) and best_box (tight GT bbox, 1024 frame = the ideal box)."""
    orig_size = get_original_size(predictor)
    gt_np = gt_tensor.numpy().astype(np.uint8)
    if gt_np.sum() == 0:
        return []
    rmin, rmax, cmin, cmax = get_bbox_from_mask(gt_np)
    gt_bbox = np.array([cmin, rmin, cmax, rmax], dtype=np.int32)
    best_box_1024 = original_to_1024(gt_bbox[None], orig_size)[0]

    cases = []
    for rec in raw_tasks:
        try:
            bad_box_1024 = user_box(rec, orig_size)
        except Exception:
            continue
        if bad_box_1024 is None:
            continue
        cases.append({"bad_box": bad_box_1024.tolist(),
                      "best_box": best_box_1024.tolist(),
                      "bad_iou": float("nan"), "best_iou": float("nan"),
                      "kind": rec.kind, "user": rec.user, "attempt": rec.attempt})
    return cases


def index_study(root: Path, use: str, datasets) -> dict:
    """{dataset: {stem: [UserMaskRecord]}} for the subsets in `datasets`."""
    recs = index_user_masks(root / "user_masks", kinds=tuple(sorted(set(use))))
    out = {d: {} for d in datasets}
    for r in recs:
        for d in datasets:
            if r.stem.startswith(DATASETS[d]):
                out[d].setdefault(r.stem, []).append(r)
    return {d: dict(sorted(v.items())) for d, v in out.items()}


def split_halves(stems, seed: int):
    stems = sorted(stems)
    perm = np.random.default_rng(seed).permutation(len(stems))
    k = len(stems) // 2
    return sorted(stems[i] for i in perm[:k]), sorted(stems[i] for i in perm[k:])


def load_image_cases(predictor, root: Path, stem: str, recs, device):
    """Encode an image and extract the bounding boxes of its user masks:
    -> (cases, boxes (N, 4) float32 in the 1024 frame, GT bool tensor on device)."""
    img_path = _find_file(str(root / "images"), stem)
    gt_path = _find_file(str(root / "masks"), stem)
    if img_path is None or gt_path is None:
        raise FileNotFoundError(f"{stem}: {'image' if img_path is None else 'mask'} not found under {root}")
    _prepare_image(str(img_path), predictor)
    gt = _load_gt(gt_path, predictor)
    cases = build_user_cases(recs, predictor, gt)
    boxes = np.asarray([c["bad_box"] for c in cases], dtype=np.float32).reshape(-1, 4)
    return cases, boxes, gt.to(device)


def assign_groups(df: pd.DataFrame) -> pd.Series:
    d = df.rename(columns={"undef_iou": "gt_undef_iou"})
    case = d[KEY].astype(str).agg("|".join, axis=1)
    if case.duplicated().any():
        raise RuntimeError(f"duplicate case keys {KEY}: {case[case.duplicated()].tolist()[:5]}")
    g = SD.image_groups(d.assign(case=case))
    return case.map(g)


def assign_folds(names, k: int, seed: int) -> dict:
    names = sorted(names)
    order = np.random.default_rng([seed, 5]).permutation(len(names))
    return {names[j]: int(i % k) for i, j in enumerate(order)}
