"""Score the centred bounding-box grid for the critical-shift search."""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from loguru import logger
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


from heatmaps.geometry import get_bbox_from_mask, resized_shape


def generate_bounding_boxes(
    x: int,
    y: int,
    height: int,
    width: int,
    max_h: int,
    max_w: int,
    step: int = 1,
) -> np.ndarray:
    """Every box centred at (x, y) with height 0..max_h and width 0..max_w,
    in steps of `step` px, clipped to the image; duplicates dropped (sorted)."""
    h, w = np.meshgrid(
        np.arange(0, max_h + 1, step), np.arange(0, max_w + 1, step), indexing="ij"
    )
    bboxes_arr = np.stack(
        [
            np.clip(x - w // 2, 0, width - 1),
            np.clip(y - h // 2, 0, height - 1),
            np.clip(x + (w + 1) // 2, 0, width - 1),
            np.clip(y + (h + 1) // 2, 0, height - 1),
        ],
        axis=-1,
    ).reshape(-1, 4).astype(np.int32)
    return np.unique(bboxes_arr, axis=0)


def boxes_to_1024(boxes: torch.Tensor, orig_hw: tuple[int, int]) -> torch.Tensor:
    """Express boxes and critical-shift distances in the SAM ViT-B reference frame."""
    old_h, old_w = orig_hw
    new_h, new_w = resized_shape(old_h, old_w)
    out = boxes.to(torch.float32).clone()
    out[:, [0, 2]] *= new_w / old_w
    out[:, [1, 3]] *= new_h / old_h
    return out


def batch_iou_torch(
    gt_masks: torch.Tensor,
    pred_masks: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if gt_masks.ndim == 4 and gt_masks.size(1) == 1:
        gt = gt_masks.squeeze(1).bool()
    else:
        gt = gt_masks.bool()

    if pred_masks.ndim == 4 and pred_masks.size(1) == 1:
        pred = pred_masks.squeeze(1).bool()
    else:
        pred = pred_masks.bool()

    gt_flat = gt.flatten(1)
    pred_flat = pred.flatten(1)

    inter = (gt_flat & pred_flat).sum(dim=1).float()
    union = (gt_flat | pred_flat).sum(dim=1).float()

    return inter / (union + eps)


def load_model(model_name: str, **kwargs):
    from heatmaps.model_backend import load_model as load_backend

    predictor = load_backend(model_name, **kwargs)
    if model_name == "SAM3":
        torch.backends.cuda.matmul.allow_tf32 = False
    return predictor


def prepare_input(
    image_path: str,
    predictor,
    all_bboxes: np.ndarray,
) -> tuple[np.ndarray, torch.Tensor]:
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    if image.shape[0] > 1024 and image.shape[1] > 1024:
        image = cv2.resize(image, (1024, 1024))

    predictor.set_image(image)

    boxes_tensor = torch.as_tensor(
        all_bboxes,
        device="cpu",
        dtype=torch.float32,
    )

    if hasattr(predictor, "transform"):
        transformed_boxes = predictor.transform.apply_boxes_torch(
            boxes_tensor,
            predictor.original_size,
        )
    else:
        transformed_boxes = boxes_tensor

    return image, transformed_boxes


@torch.inference_mode()
def multi_bbox_inference(
    image_path: str,
    predictor,
    all_bboxes_list: np.ndarray,
    rank: int,
    batch_size: int = 8,
):
    image, transformed_boxes = prepare_input(
        image_path=image_path,
        predictor=predictor,
        all_bboxes=all_bboxes_list,
    )
    orig_hw = image.shape[:2]

    predictor.model.eval()
    indice = 0

    def predict(bboxes):
        if hasattr(predictor, "predict_torch"):
            masks, scores, _ = predictor.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=bboxes.to(rank),
                multimask_output=False,
            )
            return masks, scores, bboxes
        # SAM2ImagePredictor (SAM2.1) and SAM3's port of it have
        # no public batched call; their private _predict takes a batch of
        # boxes in the model's own frame and repeats the cached image
        # embedding across it.
        model_boxes = predictor._transforms.transform_boxes(
            bboxes.to(rank), normalize=True, orig_hw=orig_hw
        ).reshape(-1, 4)
        masks, scores, _ = predictor._predict(
            None, None, boxes=model_boxes, multimask_output=False
        )
        return masks, scores, boxes_to_1024(bboxes, orig_hw)

    while indice < transformed_boxes.size(0):
        bboxes = transformed_boxes[indice : indice + batch_size]
        out = None
        try:
            out = predict(bboxes)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
        if out is None:
            # The GPUs are shared: another job can take the memory mid-run.
            # Halve the batch for the rest of this image instead of dying
            # (outside the except block, so the failed call's tensors are free).
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            logger.warning(f"CUDA out of memory, batch size -> {batch_size}")
            continue
        masks, scores, boxes_1024 = out

        yield {
            "indice": indice,
            "masks": masks,
            "scores": scores,
            "boxes": boxes_1024,
        }

        indice += bboxes.size(0)


_PREDICTORS: dict = {}


def _cached_predictor(args, device: torch.device):
    """One model per process instead of one per image: set_image() resets
    the predictor, and building SAM3 alone takes tens of seconds."""
    key = (args.model_name, args.model_type, args.checkpoint_path, str(device))
    if key not in _PREDICTORS:
        _PREDICTORS[key] = load_model(
            model_name=args.model_name,
            model_type=args.model_type,
            checkpoint=args.checkpoint_path,
            device=device,
        )
    return _PREDICTORS[key]


def grid_step_for(args, height: int, width: int) -> int:
    """--grid_step for images whose longest side is >= --grid_step_from, 1 below."""
    return args.grid_step if max(height, width) >= args.grid_step_from else 1


def evaluate_mask(args, device: torch.device, rank: int):
    mask = cv2.imread(args.mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        logger.warning(f"Failed to read mask: {args.mask_path}")
        return None

    if mask.shape[0] > 1024 and mask.shape[1] > 1024:
        mask = cv2.resize(mask, (1024, 1024), cv2.INTER_LINEAR)

    mask = mask > 0

    logger.debug(f"Mask shape: {mask.shape}")

    if mask.sum() == 0:
        return None

    rmin, rmax, cmin, cmax = get_bbox_from_mask(mask)
    bbox = np.array([cmin, rmin, cmax, rmax], dtype=np.int32)

    bbox_center = [
        (bbox[2] - bbox[0]) // 2 + bbox[0],
        (bbox[3] - bbox[1]) // 2 + bbox[1],
    ]

    height, width = mask.shape

    step = grid_step_for(args, height, width)
    all_bboxes = generate_bounding_boxes(
        width=width,
        height=height,
        x=bbox_center[0],
        y=bbox_center[1],
        max_h=height * 2,
        max_w=width * 2,
        step=step,
    )
    logger.info(f"{len(all_bboxes)} boxes, grid step {step} px")

    local_boxes = all_bboxes
    results: dict[str, list[dict]] = {
        args.image_path: [],
        "original_bbox": bbox.tolist(),
    }

    batch_size = args.batch_size

    predictor = _cached_predictor(args, device)

    gt_masks = (
        torch.from_numpy(mask)
        .to(rank)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    total_batches = (len(local_boxes) + batch_size - 1) // batch_size

    for res in tqdm(
        multi_bbox_inference(
            args.image_path,
            predictor=predictor,
            all_bboxes_list=local_boxes,
            rank=rank,
            batch_size=batch_size,
        ),
        total=total_batches,
        desc=f"Processing {args.image_path}",
    ):
        gt_batch = gt_masks.repeat_interleave(
            repeats=res["masks"].size(0),
            dim=0,
        )

        iou_scores = batch_iou_torch(res["masks"], gt_batch).cpu()

        for bbox_item, iou_score in zip(
            res["boxes"].tolist(),
            iou_scores.tolist(),
        ):
            results[args.image_path].append(
                {
                    "bbox": bbox_item,
                    "iou": iou_score,
                }
            )

    return results


def get_output_filename(image_name: str) -> str:
    stem = os.path.splitext(image_name)[0]
    return f"res_final_{stem}_.csv"


def get_output_path(output_dir: str, image_name: str) -> str:
    return os.path.join(output_dir, get_output_filename(image_name))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate SAM with bounding boxes"
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default="datasets/BREPS_user_study/images",
        help="directory containing input images",
    )
    parser.add_argument(
        "--masks_dir",
        type=str,
        default="datasets/BREPS_user_study/masks",
        help="directory containing ground truth masks",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="directory for output files",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="checkpoints/SAM/sam_vit_b_01ec64.pth",
        help="model checkpoint path",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        choices=["SAM", "SAM2.1", "SAM3"],
        default="SAM",
        help="segmentation backbone",
    )
    parser.add_argument(
        "--grid_step",
        type=int,
        default=1,
        help="box width/height step of the grid in px (1 = every box); "
             "only for images whose longest side is >= --grid_step_from",
    )
    parser.add_argument(
        "--grid_step_from",
        type=int,
        default=0,
        help="longest image side in px (after the >1024 resize) from which "
             "--grid_step applies; 0 = every image",
    )
    parser.add_argument(
        "--continue_from",
        action="store_true",
        default=False,
        help="skip images that already have output CSV",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="vit_b",
        help="model type / backbone name",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1024,
        help="batch size",
    )
    parser.add_argument(
        "--mask_ext",
        type=str,
        default=".png",
        help="extension of mask files (e.g. .png, .bmp)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="limit number of images to process (0 for all)",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
    )

    all_images = sorted(
        [
            f
            for f in os.listdir(args.images_dir)
            if os.path.isfile(os.path.join(args.images_dir, f))
        ]
    )
    if args.limit > 0:
        all_images = all_images[:args.limit]

    my_images: list[str] = []

    for image_name in all_images:
        output_path = get_output_path(
            output_dir=args.output_dir,
            image_name=image_name,
        )

        if args.continue_from and os.path.exists(output_path):
            logger.info(f"Skipping existing result: {output_path}")
            continue

        my_images.append(image_name)

    my_images = sorted(my_images)
    my_images = my_images[rank::world_size]

    for image_name in my_images:
        image_path = os.path.join(args.images_dir, image_name)
        mask_name = os.path.splitext(image_name)[0] + args.mask_ext
        mask_path = os.path.join(args.masks_dir, mask_name)

        if not os.path.exists(mask_path):
            logger.warning(
                f"No corresponding mask found for {image_name}, skipping..."
            )
            continue

        args.image_path = image_path
        args.mask_path = mask_path

        output_path = get_output_path(
            output_dir=args.output_dir,
            image_name=image_name,
        )

        results = evaluate_mask(args, device=device, rank=rank)

        if results is None:
            logger.warning(f"Failed to process item: {args.image_path}")
            continue

        # Written under a temporary name and renamed: a run killed mid-write
        # leaves no CSV that --continue_from would take for a finished image.
        tmp_path = output_path + ".tmp"
        pd.DataFrame(results[args.image_path]).to_csv(
            tmp_path,
            index=False,
        )
        os.replace(tmp_path, output_path)

    dist.destroy_process_group()
