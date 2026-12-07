"""Measure single-box latency, including image encoding, for the paper's six methods."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRanker, Pool, __version__ as catboost_version
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import candidate_features as features
import selector_data as sd
import steer_models_scan as scan
import steering_candidates as steer
import user_study as study
from build_candidate_pool import Frames, agree_block, feat_row, visit_gradient_checkpoints
from heatmaps.geometry import _find_file, read_prepared_image, resized_shape
from heatmaps.model_backend import get_original_size, load_model

MODELS = ("SAM", "SAM2.1", "SAM3")
METHODS = ("baseline", "gradient", "random_shifts", "steering", "proposed", "proposed_without_grad")
MANIFEST_COLUMNS = ["subset", "dataset", "image_name", "case", "kind", "user", "attempt"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sample_manifest(table, seed, images_per_subset, boxes_per_kind):
    """Sample the same number of mobile and desktop prompts on each selected image."""
    if table.empty:
        raise ValueError("No user-study boxes eligible for the CatBoost evaluation")
    rng = np.random.default_rng(seed)
    model = min(table.model)
    base = table.loc[table.model.eq(model), MANIFEST_COLUMNS].sort_values("case")
    samples = []
    for name, subset in base.groupby("subset", sort=True):
        groups = {stem: rows for stem, rows in subset.groupby("image_name", sort=True)
                  if rows.kind.value_counts().reindex(["m", "p"], fill_value=0).min() >= boxes_per_kind}
        if len(groups) < images_per_subset:
            raise ValueError(f"{name}: need {images_per_subset} images with {boxes_per_kind} boxes of each kind")
        for image in rng.choice(list(groups), size=images_per_subset, replace=False):
            for kind in ("m", "p"):
                rows = groups[image].loc[groups[image].kind.eq(kind)]
                samples.append(rows.iloc[rng.choice(len(rows), size=boxes_per_kind, replace=False)])
    return pd.concat(samples, ignore_index=True)


def validate_manifest(manifest, table, model):
    if manifest.empty or not manifest.case.is_unique:
        raise ValueError("The manifest must contain unique cases")
    eligible = table.loc[table.model.eq(model), MANIFEST_COLUMNS].set_index("case")
    selected = manifest.set_index("case")
    if not eligible.index.is_unique or not selected.index.isin(eligible.index).all():
        raise ValueError(f"The manifest contains cases outside the held-out boxes of {model}")
    if not eligible.loc[selected.index].equals(selected):
        raise ValueError(f"The manifest metadata does not match the held-out boxes of {model}")


def read_manifest(path, table, args):
    manifest = (pd.read_csv(path, dtype=str, keep_default_na=False)[MANIFEST_COLUMNS] if path
                else sample_manifest(table, args.seed, args.images_per_subset, args.boxes_per_kind))
    validate_manifest(manifest, table, args.model)
    return manifest


def timed(fn, *args):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    value = fn(*args)
    torch.cuda.synchronize()
    return value, (time.perf_counter_ns() - start) / 1e6


class Inference:
    def __init__(self, config, alphas, full_dir, without_grad_dir, threads):
        self.config, self.alphas, self.threads = config, alphas, threads
        self.predictor = load_model(model_name=config.model_name, model_type=config.model_type,
                                    checkpoint=config.checkpoint_path, device=torch.device("cuda"))
        self.predictor.model.requires_grad_(False)
        if not config.keep_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        self.decoder = scan.Decoder(self.predictor)
        self.frames = Frames(self.decoder)
        site, = (s for s in scan.build_sites(self.decoder) if s.id == config.site)
        if site.kind != "tok":
            raise ValueError(f"Expected a token steering site, got {config.site}")
        self.runner = scan.Runner(self.decoder, [site], config.batch)
        self.site = site.id
        with np.load(Path(config.scan_dir) / "vectors.npz") as vectors:
            self.direction = torch.as_tensor(vectors[f"all/{self.site}/dm"], device=self.decoder.device)
        if tuple(self.direction.shape) != steer.site_shape(self.decoder, site, self.direction):
            raise ValueError(f"Wrong steering vector shape for {config.model_name} at {self.site}")
        self.alpha = read_json(full_dir / "meta.json")["alpha_star"]["1"]["alpha"]
        folds = read_json(full_dir / "folds.json")["folds"]
        self.fold_of = {image: f for f, images in enumerate(folds) for image in images}
        if read_json(without_grad_dir / "folds.json")["folds"] != folds:
            raise ValueError("Both rankers must have the same image folds")
        self.selectors = {}
        for method, path in (("proposed", full_dir), ("proposed_without_grad", without_grad_dir)):
            meta = read_json(path / "meta.json")
            if meta["args"].get("without_grad", False) != (method == "proposed_without_grad"):
                raise ValueError(f"Incorrect ranker for {method}: {path}")
            if (meta["pool_meta"]["model_name"] != config.model_name
                    or meta["args"].get("steering_only") or meta["args"].get("apply_model")):
                raise ValueError(f"Expected a ranker trained on the {config.model_name} pool at {path}")
            self.selectors[method] = (read_json(path / "features.json"),
                                      [CatBoostRanker().load_model(str(path / f"model_fold{f}.cbm"))
                                       for f in range(len(folds))])

    def bon_boxes(self, box):
        a = self.config
        return features.sample_bon_boxes(box, self.predictor, a.Y, a.sigma, a.sigma_center, a.bon_seed).numpy()

    def joint_decode(self, box, prompt):
        shifted = self.bon_boxes(box)
        end = len(shifted) + 1
        prompts = torch.cat((prompt, self.decoder.model_boxes(shifted), prompt.expand(len(self.alphas), -1)))
        strengths = self.direction.new_tensor([0.] * end + self.alphas)

        def edit(tokens, ctx, _):
            scale = strengths[ctx.sl, None, None]
            return torch.where(scale != 0, tokens + (scale * self.direction).to(tokens.dtype), tokens)

        logits, ious = self.runner.forward(prompts, edits={self.site: edit})
        return shifted, (logits[:1], ious[:1]), (logits[1:end], ious[1:end]), (logits[end:], ious[end:])

    def trajectory(self, prompt, multimask, every):
        a = self.config
        checkpoints = []

        def record(step, box, logits, head, ious, _):
            checkpoints.append((step, box, logits, head, ious))

        visit_gradient_checkpoints(self.decoder, prompt, a.steps, a.lr, multimask, every, record)
        return checkpoints

    @torch.no_grad()
    def predict(self, method, box, fold):
        dec = self.decoder
        prompt = dec.model_boxes(box[None])
        if method in self.selectors:
            return self.select(method, box, prompt, fold)
        if method == "gradient":
            logits = self.trajectory(prompt, True, self.config.steps)[-1][2]
        elif method == "random_shifts":
            raw, scores = self.runner.forward(dec.model_boxes(self.bon_boxes(box)))
            logits, heads = dec.pick(raw, scores, True)
            pick = scores.gather(1, heads[:, None])[:, 0].argmax()
            logits = logits.index_select(0, pick[None])
        else:
            edits = {self.site: scan.edit_rows(self.alpha * self.direction)} if method == "steering" else None
            logits, _ = dec.pick(*self.runner.forward(prompt, edits=edits), True)
        return dec.masks(logits)[0].cpu()

    def select(self, method, box, prompt, fold):
        dec, a = self.decoder, self.config
        bon_boxes, base, bon, steered = self.joint_decode(box, prompt)
        orig_hw = get_original_size(self.predictor)
        h, w = resized_shape(*orig_hw)
        box64 = box.astype(np.float64)
        bw, bh = np.maximum(box[2:] - box[:2], 1e-3)
        area = float(bw * bh / float(h * w))
        options, refs, baselines = {}, {}, {}
        no_agreement = features.agree_feats(None, 0, np.nan, np.nan)

        def add(kind, boxes, low, heads, ious, mm, *, ref=None, steps=None, alphas=None, agreement=False):
            masks = dec.masks(low)
            small = masks[:, ::a.stride, ::a.stride].cpu()
            preds = ious.gather(1, heads[:, None])[:, 0].float().cpu().numpy()
            head_preds = ious[:, 1:].float().cpu().numpy() if mm else [None] * len(masks)
            heads = heads.cpu().numpy()
            agreeing = agree_block(features, small) if agreement else [no_agreement] * len(masks)
            if ref:
                refs[kind] = small[int(preds.argmax()) if ref == "best" else -1]
            for j in range(len(masks)):
                row = feat_row(features, small[j], boxes[j], box64, orig_hw, a.stride,
                               preds[j], heads[j], head_preds[j])
                row.update(agreeing[j], f_step=float(steps[j]) if steps else np.nan,
                           f_step_frac=steps[j] / a.steps if steps else np.nan,
                           f_is_start0=1.0 if steps else np.nan, f_steer_alpha=alphas[j] if alphas else np.nan)
                options[kind, j] = row, masks[j], low[j], small[j]

        for mm, name in enumerate(("undef", "hsel")):
            low, heads = dec.pick(*base, bool(mm))
            add(name, box[None], low, heads, base[1], mm, ref="last")
            low, heads = dec.pick(*bon, bool(mm))
            add(f"bon_mm{mm}", bon_boxes, low, heads, bon[1], mm, agreement=True, ref="best")
            if method == "proposed":
                steps, boxes, lows, heads, ious = zip(*self.trajectory(prompt, bool(mm), a.checkpoint_every))
                add(f"grad_mm{mm}", self.frames.to_1024(torch.cat(boxes)), torch.cat(lows), torch.cat(heads),
                    torch.cat(ious), mm, steps=steps, ref="last")
            low, heads = dec.pick(*steered, bool(mm))
            add(f"steer_mm{mm}", np.repeat(box[None], len(self.alphas), axis=0), low, heads, steered[1], mm,
                alphas=self.alphas, agreement=True)
            row, mask, logits, _ = options[name, 0]
            frac = float(mask.float().mean())
            baselines[mm] = row["f_pred"], float(steer.stability(logits[None])[0]), frac / area, frac, mask

        keys = sorted(options)
        rows = []
        for kind, j in keys:
            row, mask, logits, small = options[kind, j]
            row.update({f"x_iou_{name}": features._pair_iou(small, ref) for name, ref in refs.items()})
            row.update(c_reg_box_frac=area, c_reg_log_aspect=float(np.log(bw / bh)), c_kind=kind)
            for mm, values in baselines.items():
                row.update({f"c_reg_{name}_mm{mm}": val for name, val in
                            zip(("pred0", "stab0", "fill0", "mask_frac0"), values[:4])})
            reg = dict.fromkeys(("stab", "fill", "chg", "d_pred", "d_fill", "d_stab"), np.nan)
            if kind in ("undef", "hsel"):
                _, stab, fill, _, _ = baselines[int(kind == "hsel")]
                reg.update(stab=stab, fill=fill, chg=0., d_pred=0., d_fill=0., d_stab=0.)
            elif kind.startswith("steer"):
                pred0, stab0, fill0, _, mask0 = baselines[int(kind[-1])]
                stab = float(steer.stability(logits[None])[0])
                fill = float(mask.float().mean()) / area
                change = float(steer.mask_change(mask[None], mask0[None])[0])
                reg.update(stab=stab, fill=fill, chg=change,
                           d_pred=row["f_pred"] - pred0, d_fill=fill - fill0, d_stab=stab - stab0)
            row.update({f"f_reg_{name}": val for name, val in reg.items()})
            rows.append(row)

        spec, models = self.selectors[method]
        frame = pd.DataFrame(rows)
        base = frame[spec["base"]].astype(np.float32)
        relative = sd.single_pool_relative(base, spec["rel_base"]).astype(np.float32)
        matrix = pd.concat([base, relative, frame[["c_kind"]]], axis=1)[spec["features"]]
        scores = models[fold].predict(Pool(matrix, cat_features=spec["cat"], thread_count=self.threads),
                                      thread_count=self.threads)
        return options[keys[int(np.argmax(scores))]][1].cpu()


def load_prompts(root, manifest, use):
    index = study.index_study(root, use, sorted(manifest.dataset.unique()))
    prompts = []
    for stem, rows in manifest.groupby("image_name", sort=True):
        dataset = rows.dataset.iloc[0]
        image_path = _find_file(str(root / "images"), stem)
        if image_path is None:
            raise FileNotFoundError(f"No image for {stem} in {root / 'images'}")
        pixels = read_prepared_image(image_path)
        records = {(rec.kind, rec.user, rec.attempt): rec for rec in index[dataset][stem]}
        boxes = {}
        for row in rows.itertuples(index=False):
            box = study.user_box(records[row.kind, row.user, row.attempt], pixels.shape[:2])
            if box is None:
                raise ValueError(f"Invalid user box: {row.case}")
            boxes[row.case] = box.astype(np.float32)
        prompts.append((stem, dataset, pixels, boxes))
    return prompts


def measure(engine, prompts, methods, repeats, seed):
    rng = np.random.default_rng(seed)
    for stem, _, pixels, boxes in prompts[:3]:
        engine.predictor.set_image(pixels)
        for box in list(boxes.values())[:2]:
            for method in methods:
                engine.predict(method, box, engine.fold_of[stem])
    records = []
    for repeat in range(repeats):
        for i in rng.permutation(len(prompts)):
            stem, dataset, pixels, boxes = prompts[i]
            _, image_ms = timed(engine.predictor.set_image, pixels)
            for case in rng.permutation(list(boxes)):
                for method in rng.permutation(methods):
                    _, prompt_ms = timed(engine.predict, method, boxes[case], engine.fold_of[stem])
                    records.append((repeat, stem, dataset, case, method, image_ms, prompt_ms))
        print(f"Repeat {repeat + 1}/{repeats}: {len(records)} measurements", flush=True)
    data = pd.DataFrame(records, columns=["repeat", "image_name", "dataset", "case", "method", "image_ms", "prompt_ms"])
    data["total_ms"] = data.image_ms + data.prompt_ms
    return data


def cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--results", type=Path, default=Path("exp_res"))
    parser.add_argument("--tag", default="_mp", help="suffix of the paper run, e.g. _mp_smoke")
    parser.add_argument("--out_dir", type=Path, default=Path("exp_res/latency"))
    parser.add_argument("--manifest", type=Path, help="use an existing list of benchmark boxes")
    parser.add_argument("--images_per_subset", type=int, default=5)
    parser.add_argument("--boxes_per_kind", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.images_per_subset, args.boxes_per_kind, args.repeats, args.threads) < 1:
        parser.error("images, boxes, repeats and threads must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    table = pd.read_csv(args.results / f"paper_table{args.tag}.csv",
                        usecols=["model", "in_selector_eval", *MANIFEST_COLUMNS],
                        dtype={name: str for name in MANIFEST_COLUMNS}, keep_default_na=False)
    eligible = table.loc[table.in_selector_eval]
    manifest = read_manifest(args.manifest, eligible, args)
    folder = args.results / f"pool_{args.model}{args.tag}"
    meta = read_json(folder / "meta.json")
    config = argparse.Namespace(**meta["args"])
    if config.model_name != args.model or config.use != "mp" or config.critical_shifts:
        raise ValueError(f"Expected the mobile and desktop user-study pool for {args.model}: {folder}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the latency benchmark")

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = Path(config.root)
    full = args.results / f"cb_{args.model}{args.tag}"
    no_grad = args.results / f"cb_{args.model}_without_grad{args.tag}"
    with threadpool_limits(limits=args.threads):
        engine = Inference(config, meta["alphas"], full, no_grad, args.threads)
        if not set(manifest.image_name).issubset(engine.fold_of):
            raise ValueError("The sampled images must be covered by the CatBoost folds")
        prompts = load_prompts(root, manifest, config.use)
        data = measure(engine, prompts, METHODS, args.repeats, args.seed)

    out = args.out_dir / args.model
    out.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out / "manifest.csv", index=False)
    data.to_csv(out / "measurements.csv", index=False)
    summary = data.groupby("method", sort=False).total_ms.agg(median_ms="median", measurements="size")
    summary["p95_ms"] = data.groupby("method").total_ms.quantile(.95)
    summary.reindex(METHODS).to_csv(out / "summary.csv")
    environment = {"model": args.model, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
                   "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "python": platform.python_version(),
                   "cpu": cpu_name(), "torch": torch.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__, "catboost": catboost_version,
                   "threads": args.threads, "seed": args.seed, "repeats": args.repeats,
                   "boxes": len(manifest), "images": len(prompts), "site": config.site,
                   "decoder_batch": config.batch, "checkpoint": config.checkpoint_path,
                   "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                   "tf32_cudnn": torch.backends.cudnn.allow_tf32}
    (out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print(summary.reindex(METHODS).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
