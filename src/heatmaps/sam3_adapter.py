"""Adapt SAM 3's interactive predictor to the shared box decoder path."""

from __future__ import annotations

from importlib.util import find_spec
import os
from pathlib import Path

import numpy as np
import torch


def find_bpe_path() -> str:
    """Find the CLIP vocabulary used by the SAM 3 text encoder."""
    override = os.environ.get("BREPS_SAM3_BPE_PATH")
    if override:
        path = Path(override)
    else:
        spec = find_spec("open_clip")
        if spec is None or spec.origin is None:
            raise FileNotFoundError("Install open-clip-torch or set BREPS_SAM3_BPE_PATH.")
        path = Path(spec.origin).with_name("bpe_simple_vocab_16e6.txt.gz")
    with path.open("rb") as vocab:
        if vocab.read(2) != b"\x1f\x8b":
            raise ValueError(f"Expected a gzip-compressed CLIP vocabulary at {path}")
    return str(path)


def adopt_native_predictor(predictor, image_model, device):
    """Connect the interactive predictor to the shared vision backbone."""
    tracker = predictor.model
    if not hasattr(tracker, "sam_prompt_encoder") or not hasattr(tracker, "sam_mask_decoder"):
        raise RuntimeError("SAM 3's interactive predictor must provide both prompt and mask decoders.")
    align_predictor_device(predictor, device)
    if _tracker_lacks_backbone(tracker):
        install_shared_backbone_set_image(predictor, image_model, device)
    return predictor


SAM3_HF_REPO_URL = "https://huggingface.co/facebook/sam3"


def _is_gated_repo_error(e: BaseException) -> bool:
    """Hugging Face refused the download because access is not granted --
    distinct from 'not logged in' and from a network failure."""
    if type(e).__name__ in ("GatedRepoError", "RepositoryNotFoundError"):
        return True
    text = str(e)
    return ("gated repo" in text.lower()
            or "not in the authorized list" in text.lower())


def build_sam3_model(checkpoint: str | None = None, device="cuda"):
    """Build SAM 3 with its interactive box predictor."""
    from sam3.model_builder import build_sam3_image_model

    bpe_path = find_bpe_path()
    kwargs = dict(bpe_path=bpe_path, device=str(device),
                  enable_inst_interactivity=True)
    if checkpoint:
        kwargs["checkpoint_path"] = checkpoint
        # The builder fetches its config from HF whenever load_from_HF is on,
        # even with an explicit checkpoint_path -- which fails on a gated or
        # offline repo for no reason when the weights are already local.
        kwargs.setdefault("load_from_HF", False)

    try:
        return build_sam3_image_model(**kwargs)
    except Exception as e:  # noqa: BLE001 -- re-raised below, annotated
        if not _is_gated_repo_error(e):
            raise
        raise RuntimeError(
            f"SAM3's weights are on Hugging Face behind an access gate, and "
            f"this account has not been granted access:\n    {e}\n\n"
            f"Being authenticated is NOT enough -- `hf auth login` succeeds "
            f"and even `list_repo_files` works (gated repos expose metadata), "
            f"but downloads return 403 until the request is approved.\n"
            f"  1. Open {SAM3_HF_REPO_URL} while signed in as the same account "
            f"(`hf auth whoami`) and submit the access request.\n"
            f"  2. Wait for approval, then re-run.\n"
            f"Alternatively, if sam3.pt is already on disk somewhere, pass it "
            f"as --checkpoint_path: that sets load_from_HF=False and skips "
            f"Hugging Face entirely."
        ) from e


def describe_devices(predictor, image_model=None) -> dict[str, str]:
    """Where every module involved in set_image actually lives.

    Worth printing whenever a device/dtype mismatch shows up: the traceback
    for one only names torch internals, so it cannot distinguish a stray
    module inside the shared backbone from a stray one in the tracker.
    """
    def describe(mod) -> str:
        if mod is None:
            return "<none>"
        try:
            p = next(mod.parameters())
        except (AttributeError, StopIteration):
            return "<no parameters>"
        return f"{p.device} {p.dtype}"

    tracker = getattr(predictor, "model", None)
    decoder = getattr(tracker, "sam_mask_decoder", None)
    out = {
        "predictor.model (tracker)": describe(tracker),
        "tracker.sam_prompt_encoder": describe(getattr(tracker, "sam_prompt_encoder", None)),
        "tracker.sam_mask_decoder": describe(decoder),
        "predictor.device (reported)": str(getattr(predictor, "device", "<none>")),
    }
    for name in ("conv_s0", "conv_s1"):
        conv = getattr(decoder, name, None)
        w = getattr(conv, "weight", None)
        out[f"sam_mask_decoder.{name}.weight"] = (
            f"{w.device} {w.dtype}" if w is not None else "<none>")
    if image_model is not None:
        out["image_model"] = describe(image_model)
        out["image_model.backbone"] = describe(getattr(image_model, "backbone", None))
        vb = getattr(getattr(image_model, "backbone", None), "vision_backbone", None)
        out["backbone.vision_backbone"] = describe(vb)
        # a single stray CPU submodule is what we are hunting
        if isinstance(image_model, torch.nn.Module):
            strays = sorted({
                n.rsplit(".", 1)[0] or "<root>"
                for n, p in image_model.named_parameters()
                if p.device.type == "cpu"
            })
            out["submodules still on CPU"] = (
                ", ".join(strays[:8]) + (f" (+{len(strays) - 8} more)" if len(strays) > 8 else "")
                if strays else "none")
    return out


def _tracker_lacks_backbone(tracker) -> bool:
    """build_sam3_image_model creates the interactive predictor with
        build_tracker(apply_temporal_disambiguation=False)
    i.e. with_backbone=False (the default) -- SAM3 runs ONE vision backbone
    and shares it. So the tracker has no image encoder of its own and
    SAM3InteractiveImagePredictor.set_image(), which calls
    self.model.forward_image(), dies with
        AttributeError: 'NoneType' object has no attribute 'forward_image'
    """
    for attr in ("image_encoder", "vision_backbone", "backbone", "trunk"):
        if getattr(tracker, attr, None) is not None:
            return False
    return True


def _cast_tree(obj, *, device, dtype):
    """Move every tensor in a nested dict/list to (device, dtype).

    Float tensors get the dtype too; integer/bool ones only move, since
    casting an index tensor to bfloat16 would corrupt it.
    """
    if torch.is_tensor(obj):
        if obj.is_floating_point():
            return obj.to(device=device, dtype=dtype)
        return obj.to(device=device)
    if isinstance(obj, dict):
        return {k: _cast_tree(v, device=device, dtype=dtype) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cast_tree(v, device=device, dtype=dtype) for v in obj)
    return obj


def align_predictor_device(predictor, device=None) -> torch.device:
    """Put SAM3's interactive predictor on *device* and report where it is.

    build_sam3_image_model's _setup_device_and_mode does NOT move it, even
    though Sam3Image registers it as a child module -- confirmed the hard
    way: the shared backbone returns CUDA bfloat16 while the tracker's
    conv_s0 weights are still a CPU torch.FloatTensor, giving
        RuntimeError: Input type (CUDABFloat16Type) and weight type
        (torch.FloatTensor) should be the same
    """
    if device is not None:
        predictor.to(torch.device(device))
    try:
        return next(predictor.model.parameters()).device
    except StopIteration:  # pragma: no cover -- a parameterless tracker
        return torch.device(device) if device is not None else torch.device("cpu")


def _sam3_transform(image_model, resolution: int, device):
    """SAM3's own preprocessing, borrowed rather than re-derived.

    Sam3Processor normalises with mean=std=0.5 -- NOT the ImageNet statistics
    SAM1/SAM2 use. Since the image goes through SAM3's SHARED backbone, its
    normalisation is the one that matters, and getting it wrong degrades masks
    quietly instead of raising.
    """
    from sam3.model.sam3_image_processor import Sam3Processor

    processor = Sam3Processor(image_model, resolution=resolution, device=str(device))
    return processor.transform


def install_shared_backbone_set_image(predictor, image_model, device=None) -> None:
    """Give SAM3's interactive predictor a working set_image().

    Replicates SAM3InteractiveImagePredictor.set_image() exactly, except that
    the backbone output comes from the SHARED vision backbone
    (Sam3Image.backbone) instead of the tracker's absent one -- which is what
    Sam3Processor.set_image() does, including running fpn levels 0 and 1
    through the mask decoder's conv_s0 / conv_s1.

    Use no_grad for cached image features so the decoder can still
    differentiate with respect to box coordinates.
    """
    tracker = predictor.model
    resolution = int(predictor._transforms.resolution)
    device = align_predictor_device(predictor, device)
    # The shared backbone runs in bfloat16 while the tracker's own weights are
    # float32; harvest into the tracker's dtype so predict() and the gradient
    # path stay in plain fp32 rather than depending on an autocast region.
    ref = next(tracker.parameters())
    transform = _sam3_transform(image_model, resolution, device)

    def set_image(image_rgb: np.ndarray) -> None:
        from torchvision.transforms import v2

        h, w = image_rgb.shape[:2]
        img = v2.functional.to_image(image_rgb).to(device)
        batch = transform(img).unsqueeze(0)

        with torch.no_grad():          # NOT inference_mode -- see docstring
            try:
                backbone_out = image_model.backbone.forward_image(batch)
            except RuntimeError as e:
                # A device/dtype mismatch in here looks identical to one in
                # the tracker: the traceback names only torch internals.
                raise RuntimeError(
                    f"SAM3: the SHARED BACKBONE failed on a {batch.dtype} "
                    f"{batch.device} input -- {e}\nModule placement:\n  "
                    + "\n  ".join(f"{k:32s} {v}" for k, v in
                                  describe_devices(predictor, image_model).items())
                ) from e
            if "sam2_backbone_out" not in backbone_out:
                raise NotImplementedError(
                    "SAM3's shared backbone returned no 'sam2_backbone_out' "
                    f"(keys: {sorted(backbone_out)}). That key is what feeds "
                    "the interactive/box path; the model was probably built "
                    "with enable_inst_interactivity=False, which also changes "
                    "_create_vision_backbone."
                )
            sam2_out = _cast_tree(dict(backbone_out["sam2_backbone_out"]),
                                  device=ref.device, dtype=ref.dtype)
            fpn = list(sam2_out["backbone_fpn"])
            try:
                fpn[0] = tracker.sam_mask_decoder.conv_s0(fpn[0])
                fpn[1] = tracker.sam_mask_decoder.conv_s1(fpn[1])
            except RuntimeError as e:
                raise RuntimeError(
                    f"SAM3: the TRACKER's conv_s0/conv_s1 failed on "
                    f"{fpn[0].dtype} {fpn[0].device} features -- {e}\n"
                    "Module placement:\n  "
                    + "\n  ".join(f"{k:32s} {v}" for k, v in
                                  describe_devices(predictor, image_model).items())
                ) from e
            sam2_out["backbone_fpn"] = fpn

            _, vision_feats, _, _ = tracker._prepare_backbone_features(sam2_out)
            vision_feats[-1] = vision_feats[-1] + tracker.no_mem_embed
            feats = [
                feat.permute(1, 2, 0).view(1, -1, *feat_size)
                for feat, feat_size in zip(vision_feats[::-1],
                                           predictor._bb_feat_sizes[::-1])
            ][::-1]

        predictor._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
        predictor._orig_hw = [(h, w)]
        predictor._is_image_set = True
        predictor._is_batch = False

    # Plain attribute on an nn.Module: not a Parameter/Module/Tensor, so it
    # lands in __dict__ and shadows the class method.
    predictor.set_image = set_image
