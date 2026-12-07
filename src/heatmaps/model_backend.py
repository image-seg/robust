"""Load the three frozen segmentation backbones used in the paper."""

import torch

from heatmaps.sam3_adapter import adopt_native_predictor, build_sam3_model


def load_sam_model(
    checkpoint: str,
    device: torch.device,
    model_type: str = "vit_b",
):
    from segment_anything import sam_model_registry, SamPredictor

    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    for _, p in sam.named_parameters():
        p.requires_grad = False

    sam.to(device)
    predictor = SamPredictor(sam)
    return predictor


def load_sam2_model(
    checkpoint: str,
    device: torch.device,
    model_type: str = "vit_b",
):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model_config = "configs/sam2.1/sam2.1_hiera_b+.yaml"
    sam2 = build_sam2(model_config, checkpoint, device=device)

    for _, p in sam2.named_parameters():
        p.requires_grad = False

    sam2.to(device)
    predictor = SAM2ImagePredictor(sam2)
    return predictor



def load_sam3_model(checkpoint: str, device: torch.device, model_type: str = "vit_b"):
    model = build_sam3_model(checkpoint=checkpoint, device=device)
    model.requires_grad_(False)
    model.to(device)
    model.eval()
    predictor = model.inst_interactive_predictor
    if predictor is None:
        raise RuntimeError("SAM 3 must be loaded with interactive prompting enabled")
    return adopt_native_predictor(predictor, image_model=model, device=device)


def load_model(model_name: str, **kwargs):
    match model_name:
        case "SAM":
            return load_sam_model(**kwargs)
        case "SAM2.1":
            return load_sam2_model(**kwargs)
        case "SAM3":
            return load_sam3_model(**kwargs)
        case _:
            raise ValueError(f"Unknown model name: {model_name}")


def get_original_size(predictor) -> tuple:
    """(H, W) of the last image passed to predictor.set_image(), portable
    across predictor backends.

    SAM's SamPredictor exposes a single
    ``.original_size`` (H, W) tuple. The SAM 2.1 and SAM 3 predictors has no such attribute
    -- it keeps ``._orig_hw``, a LIST of (H, W) tuples (one per image, since
    its API also supports batched set_image_batch()); index 0 is the single
    image set by set_image().
    """
    if hasattr(predictor, "original_size"):
        return predictor.original_size
    orig_hw = getattr(predictor, "_orig_hw", None)
    if orig_hw:
        return tuple(orig_hw[0])
    raise AttributeError(
        f"{type(predictor).__name__} exposes neither .original_size nor "
        "._orig_hw -- unknown predictor backend, cannot determine the "
        "original image size"
    )
