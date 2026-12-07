"""Image loading and prompt coordinates in the SAM ViT-B reference frame."""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from heatmaps.model_backend import get_original_size


def resized_shape(height: int, width: int, longest_side: int = 1024) -> tuple[int, int]:
    """Return the dimensions after SAM's aspect-ratio-preserving resize."""
    scale = longest_side / max(height, width)
    return int(height * scale + 0.5), int(width * scale + 0.5)


def boxes_to_original(
    boxes: np.ndarray,
    original_size: tuple,
    target_length: int = 1024,
) -> np.ndarray:
    """SAM-internal 1024-space → original image pixel space."""
    old_h, old_w = original_size
    new_h, new_w = resized_shape(old_h, old_w, target_length)
    b = boxes.astype(np.float64, copy=True).reshape(-1, 2, 2)
    b[..., 0] *= float(old_w) / float(new_w)
    b[..., 1] *= float(old_h) / float(new_h)
    return np.round(b.reshape(-1, 4)).astype(np.int32)


def original_to_1024(
    boxes: np.ndarray,
    original_size: tuple,
    target_length: int = 1024,
) -> np.ndarray:
    """Original image pixel space → SAM-internal 1024-space."""
    old_h, old_w = original_size
    new_h, new_w = resized_shape(old_h, old_w, target_length)
    b = boxes.astype(np.float64, copy=True).reshape(-1, 2, 2)
    b[..., 0] *= float(new_w) / float(old_w)
    b[..., 1] *= float(new_h) / float(old_h)
    return b.reshape(-1, 4)


def read_prepared_image(image_path: str | Path) -> np.ndarray:
    """Read RGB pixels in the user-study image frame, before model preprocessing."""
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if img.shape[0] > 1024 and img.shape[1] > 1024:
        img = cv2.resize(img, (1024, 1024))
    return img


def _prepare_image(image_path: str, predictor) -> tuple[int, int]:
    """Load and encode an image. Return (H, W)."""
    img = read_prepared_image(image_path)
    predictor.set_image(img)
    return img.shape[:2]


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


_MASK_EXTS  = {".png", ".bmp", ".jpg", ".jpeg"}


def _find_file(directory: str, stem: str) -> Optional[Path]:
    """Find any file in *directory* whose stem equals *stem* (case-insensitive)."""
    d = Path(directory)
    for ext in _IMAGE_EXTS | _MASK_EXTS:
        p = d / (stem + ext)
        if p.exists():
            return p
    for p in d.rglob("*"):
        if p.stem.lower() == stem.lower() and p.suffix.lower() in (_IMAGE_EXTS | _MASK_EXTS):
            return p
    return None


def get_bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return int(rmin), int(rmax), int(cmin), int(cmax)


def _load_gt(mask_path, predictor) -> torch.Tensor:
    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(mask_path)
    gt = (gt > 0).astype(np.uint8)
    H, W = get_original_size(predictor)
    if gt.shape != (H, W):
        gt = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST)
    return torch.from_numpy(gt > 0)
