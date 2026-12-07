"""Measure the cosine similarity of steering directions across datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from heatmaps.env_dispatch import maybe_dispatch_to_env
from heatmaps.model_backend import load_model
import steer_models_scan as scan
import steering_candidates
import user_study


EPS = 1e-12


def cos(a, b) -> float:
    a, b = np.ravel(a), np.ravel(b)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), EPS))


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), EPS))


def cosine_tables(directions, n_split, seed):
    """Compute pairwise cosines and the split-half cosine for each dataset."""
    means = {dataset: vectors.mean(0) for dataset, vectors in directions.items()}
    datasets = list(means)
    cosines = pd.DataFrame(
        [[cos(means[a], means[b]) for b in datasets] for a in datasets],
        index=datasets, columns=datasets,
    )
    rng = np.random.default_rng(seed)
    estimates = []
    for dataset, vectors in directions.items():
        half = len(vectors) // 2
        split_half = []
        for _ in range(n_split if half else 0):
            order = rng.permutation(len(vectors))
            split_half.append(cos(vectors[order[:half]].mean(0), vectors[order[half:2 * half]].mean(0)))
        estimates.append({"dataset": dataset, "images": len(vectors),
                          "split_half": float(np.mean(split_half)) if split_half else np.nan})
    return cosines, pd.DataFrame(estimates)


def collect_directions(args):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    predictor = load_model(args.model_name, checkpoint=args.checkpoint_path, device=torch.device(args.device))
    torch.backends.cuda.matmul.allow_tf32 = False
    dec = scan.Decoder(predictor)
    if dec.training:
        raise scan.CheckFailed("The mask decoder must be in evaluation mode")
    site = next(site for site in scan.build_sites(dec) if site.id == "L2.norm3")
    runner = scan.Runner(dec, [site], args.batch)

    root = Path(args.root)
    index = user_study.index_study(root, "m", user_study.DATASETS)
    halves = {d: user_study.split_halves(images.keys(), args.split_seed) for d, images in index.items()}
    reference = steering_candidates.load_scan(Path(args.scan_dir), site, dec, halves["COCO"][0], args)
    if not reference["check"]["ok"]:
        raise scan.CheckFailed(f"Incompatible steering scan: {reference['check']}")
    directions = {}
    for dataset, (half_a, _) in halves.items():
        stems = half_a[:args.limit_images] if args.limit_images else half_a
        if not stems:
            raise scan.CheckFailed(f"No calibration images for {dataset} in {root}")
        vectors = []
        for stem in stems:
            item = scan.load_item(dec, root, dataset, "A", stem, index[dataset], -1)
            states = []

            def record(t, _ctx, _indices):
                states.append(t.detach().float().cpu())

            low, pred = runner.forward(item["b"], record={site.id: record})
            baseline = scan.score_modes(dec, low, pred, item["gt"])[0][0]
            rows = pd.DataFrame(item["rows"]).assign(undef_iou=baseline)
            groups = user_study.assign_groups(rows).to_numpy()
            features = torch.cat(states).numpy()
            top, bottom = groups == "top50", groups == "bottom50"
            if not top.any() or not bottom.any():
                raise scan.CheckFailed(f"{dataset}/{stem} needs both annotation groups")
            vectors.append(features[top].mean(0) - features[bottom].mean(0))
        directions[dataset] = np.stack(vectors).astype(np.float32)
        print(f"{dataset}: {len(vectors)} images", flush=True)
    if not args.limit_images and not reference["meta"]["args"].get("limit_images"):
        error = rel_diff(directions["COCO"].mean(0), reference["V"]["all"])
        if error > 1e-4:
            raise scan.CheckFailed(f"COCO direction differs from the layer scan (relative error {error:.2g})")
    return directions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", choices=["SAM", "SAM2.1", "SAM3"])
    parser.add_argument("--checkpoint_path", default="")
    parser.add_argument("--root", default="datasets/BREPS_user_study")
    parser.add_argument("--scan_dir")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--from_dump", help="saved vectors.npz with per-image directions")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--n_split", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit_images", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    if args.from_dump:
        with np.load(args.from_dump) as archive:
            directions = {d: archive[f"dimg/{d}"] for d in user_study.DATASETS if f"dimg/{d}" in archive}
        if not directions:
            parser.error("--from_dump must contain per-image directions under dimg/")
    else:
        if not args.model_name or not args.scan_dir:
            parser.error("--model_name and --scan_dir are required to collect directions")
        maybe_dispatch_to_env(args.model_name, __file__)
        directions = collect_directions(args)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "vectors.npz", **{f"dimg/{d}": x for d, x in directions.items()})
    out.mkdir(parents=True, exist_ok=True)
    matrix, geometry = cosine_tables(directions, args.n_split, args.seed)
    matrix.to_csv(out / "cos_own.csv")
    geometry.to_csv(out / "geometry.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
