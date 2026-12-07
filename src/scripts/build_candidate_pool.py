"""Evaluate the 66 mask candidates per input box and write training features and IoUs."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

NAN = float("nan")
MODES = (0, 1)


def _a(alpha: float) -> str:
    return f"a{alpha:g}"


class Frames:
    """Convert from the model's input frame to the SAM ViT-B reference frame."""

    def __init__(self, dec):
        self.dec = dec

    def to_1024(self, b: torch.Tensor) -> np.ndarray:
        from heatmaps.model_backend import get_original_size
        from heatmaps.geometry import original_to_1024
        x = b.detach().cpu().numpy().astype(np.float64).reshape(-1, 4)
        if self.dec.sam1:
            return x
        H, W = get_original_size(self.dec.p)
        sc = np.array([W, H, W, H], dtype=np.float64)
        return original_to_1024(x / self.dec.frame * sc, (H, W))


def visit_gradient_checkpoints(dec, b0: torch.Tensor, steps: int, lr: float, multimask: bool, every: int,
                               record, *, include_start: bool = False) -> None:
    """Run Adam on the predicted IoU and pass checkpoint outputs to record."""
    N = b0.shape[0]
    cx, cy = (b0[:, 0] + b0[:, 2]) / 2, (b0[:, 1] + b0[:, 3]) / 2
    w, h = (b0[:, 2] - b0[:, 0]).clamp(min=2.0), (b0[:, 3] - b0[:, 1]).clamp(min=2.0)
    params = torch.stack([cx, cy, w, h], dim=1).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([params], lr=lr)

    def to_boxes(p):
        ww, hh = p[:, 2].clamp(min=2.0), p[:, 3].clamp(min=2.0)
        return torch.stack([p[:, 0] - ww / 2, p[:, 1] - hh / 2, p[:, 0] + ww / 2, p[:, 1] + hh / 2], dim=1)

    ar = torch.arange(N, device=b0.device)
    with torch.inference_mode(False), torch.enable_grad():
        for step in range(steps + 1):
            bx = to_boxes(params)
            low_all, iou_all = dec.decode(bx)
            low, head = dec.pick(low_all, iou_all, multimask)
            scores = iou_all[ar, head]
            if (include_start or step > 0) and (step % every == 0 or step == steps):
                with torch.no_grad():
                    record(step, bx.detach(), low.detach(), head, iou_all.detach(), scores.detach())
            if step == steps:
                break
            opt.zero_grad()
            (-scores.sum()).backward()
            opt.step()


def ascend(dec, b0: torch.Tensor, gt: torch.Tensor, steps: int, lr: float, multimask: bool, every: int,
           stride: int, frames: Frames) -> list:
    """Record gradient checkpoints with ground-truth IoU for the offline pool."""
    import steer_models_scan as SMS

    out = []

    def record(step, box, low, head, ious, scores):
        masks = dec.masks(low)
        out.append({"step": step, "iou": SMS.batch_iou(masks, gt).cpu().numpy(),
                    "pred": scores.float().cpu().numpy(), "head": head.cpu().numpy(),
                    "heads_pred": ious[:, 1:].float().cpu().numpy(),
                    "box_1024": frames.to_1024(box), "small": masks[:, ::stride, ::stride].cpu()})

    visit_gradient_checkpoints(dec, b0, steps, lr, multimask, every, record, include_start=True)
    return out


def bon_pass(runner, dec, boxes_1024: np.ndarray, gt, a, stride: int) -> dict:
    """The Y BoN boxes of every box -> per mode (N, Y) IoU / predicted IoU / head,
    the heads' predictions, the strided masks, and the boxes."""
    import candidate_features as R
    import steer_models_scan as SMS
    N = len(boxes_1024)
    pert = np.stack([R.sample_bon_boxes(list(map(float, boxes_1024[i])), dec.p, a.Y, a.sigma, a.sigma_center,
                                        a.bon_seed).cpu().numpy().reshape(-1, 4) for i in range(N)])
    Y = pert.shape[1]
    flat = pert.reshape(-1, 4)
    res = {mm: {"iou": [], "pred": [], "head": [], "heads_pred": [], "small": []} for mm in MODES}
    for s in range(0, len(flat), a.batch):
        b = dec.model_boxes(flat[s:s + a.batch])
        low_all, iou_all = runner.forward(b)
        ar = torch.arange(len(b), device=b.device)
        for mm in MODES:
            low, head = dec.pick(low_all, iou_all, bool(mm))
            m = dec.masks(low)
            r = res[mm]
            r["iou"].append(SMS.batch_iou(m, gt).cpu().numpy())
            r["pred"].append(iou_all[ar, head].float().cpu().numpy())
            r["head"].append(head.cpu().numpy())
            r["heads_pred"].append(iou_all[:, 1:].float().cpu().numpy())
            r["small"].extend(list(m[:, ::stride, ::stride].cpu()))
    out = {"boxes": pert}
    for mm in MODES:
        r = res[mm]
        out[mm] = {k: np.concatenate(r[k]).reshape((N, Y) + np.concatenate(r[k]).shape[1:])
                   for k in ("iou", "pred", "head", "heads_pred")}
        out[mm]["small"] = [r["small"][i * Y:(i + 1) * Y] for i in range(N)]
    return out


def feat_row(DS, small, box, user_box, orig_hw, stride, pred, head, head_preds) -> dict:
    return DS.cand_feats(small, box, user_box, orig_hw, stride, float(pred), head=int(head), head_preds=head_preds)


def agree_block(DS, smalls) -> list:
    """Measure each mask's agreement with other candidates from its generator."""
    S = torch.stack(list(smalls))
    M = DS._iou_matrix(S)
    lab = DS._cluster(M, 0.90)
    sizes = np.bincount(lab)
    return [DS.agree_feats(M[j], j, sizes[lab[j]] / len(S), sizes.size) for j in range(len(S))]


def image_rows(ctx: dict, item: dict, res: dict, bon: dict, grad: dict, clean: float, groups: np.ndarray,
               alphas, a) -> tuple:
    """The pool rows and the per-box rows of one image."""
    import candidate_features as DS
    from heatmaps.model_backend import get_original_size
    st, orig_hw = a.stride, tuple(get_original_size(ctx["predictor"]))
    nan_agree = DS.agree_feats(None, 0, NAN, NAN)
    steps_ck = [c["step"] for c in grad[0]]
    pool, per_box = [], []
    for i, row in enumerate(item["rows"]):
        ub = item["boxes"][i].astype(np.float64)
        ident = {"image_name": item["stem"], "kind": row["kind"], "user": row["user"], "attempt": row["attempt"],
                 "dataset": item["dataset"], "half": item["half"], "fold": item["fold"], "group": groups[i]}
        ident.update({k: v for k, v in row.items() if k.startswith("cs_")})       # critical shifts: the JSON's numbers
        bpick = {mm: int(np.argmax(bon[mm]["pred"][i])) for mm in MODES}
        ref = {"undef": res[0]["small"][0][i], "hsel": res[1]["small"][0][i],
               "bon_mm0": bon[0]["small"][i][bpick[0]], "bon_mm1": bon[1]["small"][i][bpick[1]],
               "grad_mm0": grad[0][-1]["small"][i], "grad_mm1": grad[1][-1]["small"][i]}
        gt_ref = {"gt_undef_iou": float(res[0]["iou"][0][i]), "gt_hsel_iou": float(res[1]["iou"][0][i]),
                  "gt_clean_iou": clean}
        cands = []

        def add(kind, cid, slot, small, box, pred, head, head_preds, target, n_fwd, step=-1, alpha=NAN, agree=None):
            r = dict(ident)
            r.update({"cand_kind": kind, "cand_id": cid, "method_slot": slot,
                      "step": step, "n_forwards": n_fwd, "n_batched_fwd": 1,
                      "f_step": float(step) if step >= 0 else NAN,
                      "f_step_frac": step / max(1, a.steps) if step >= 0 else NAN,
                      "f_steer_alpha": alpha})
            r.update(feat_row(DS, small, box, ub, orig_hw, st, pred, head, head_preds))
            r.update(agree if agree is not None else nan_agree)
            for k, mk in ref.items():
                r[f"x_iou_{k}"] = DS._pair_iou(small, mk)
            r["target_iou"] = float(target)
            r.update(gt_ref)
            cands.append(r)

        add("undef", 0, "undef", ref["undef"], ub, res[0]["pred"][0][i], res[0]["head"][0][i], None,
            res[0]["iou"][0][i], 1)
        add("hsel", 0, "hsel", ref["hsel"], ub, res[1]["pred"][0][i], res[1]["head"][0][i],
            res[1]["heads_pred"][0][i], res[1]["iou"][0][i], 1)
        for mm in MODES:
            ck = [c for c in grad[mm] if c["step"] > 0]
            for j, c in enumerate(ck):
                add(f"grad_mm{mm}", j, f"grad_mm{mm}" if j == len(ck) - 1 else "", c["small"][i], c["box_1024"][i],
                    c["pred"][i], c["head"][i], c["heads_pred"][i] if mm else None, c["iou"][i], c["step"] + 1,
                    step=c["step"])
            ag = agree_block(DS, bon[mm]["small"][i])
            for j in range(bon[mm]["iou"].shape[1]):
                add(f"bon_mm{mm}", j, f"bon_mm{mm}" if j == bpick[mm] else "", bon[mm]["small"][i][j],
                    bon["boxes"][i][j], bon[mm]["pred"][i, j], bon[mm]["head"][i, j],
                    bon[mm]["heads_pred"][i, j] if mm else None, bon[mm]["iou"][i, j], j + 1, agree=ag[j])
            r = res[mm]
            ag = agree_block(DS, [r["small"][j + 1][i] for j in range(len(alphas))])
            for j, al in enumerate(alphas):
                add(f"steer_mm{mm}", j, "", r["small"][j + 1][i], ub, r["pred"][j + 1][i], r["head"][j + 1][i],
                    r["heads_pred"][j + 1][i] if mm else None, r["iou"][j + 1][i], j + 1, alpha=float(al), agree=ag[j])
        pool += cands
        pb = dict(ident)
        pb.update({"undef_iou": res[0]["iou"][0][i], "undef_pred": res[0]["pred"][0][i],
                   "undef_head": int(res[0]["head"][0][i]), "hsel_iou": res[1]["iou"][0][i],
                   "hsel_pred": res[1]["pred"][0][i], "clean_iou": clean})
        for mm in MODES:
            for c in grad[mm]:
                pb[f"grad_mm{mm}_s{c['step']}_iou"] = c["iou"][i]
            pb[f"grad_mm{mm}_iou"], pb[f"grad_mm{mm}_pred"] = grad[mm][-1]["iou"][i], grad[mm][-1]["pred"][i]
            pb[f"bon_mm{mm}_iou"] = bon[mm]["iou"][i, bpick[mm]]
            pb[f"bon_mm{mm}_pred"] = bon[mm]["pred"][i, bpick[mm]]
            pb[f"bon_mm{mm}_oracle_iou"] = bon[mm]["iou"][i].max()
            for j, al in enumerate(alphas):
                pb[f"steer_mm{mm}_{_a(al)}_iou"] = res[mm]["iou"][j + 1][i]
        pb["oracle_iou"] = max(c["target_iou"] for c in cands)
        pb["n_candidates"] = len(cands)
        per_box.append(pb)
    return pool, per_box, steps_ck


def method_summary(PB: pd.DataFrame, alphas) -> str:
    """Mean IoU of every method over all boxes / bottom50 / top50 (and % to undef)."""
    cols = ["undef_iou", "hsel_iou"] + [f"{f}_mm{mm}_iou" for f in ("grad", "bon") for mm in MODES]
    cols += [f"steer_mm{mm}_{_a(a)}_iou" for mm in MODES for a in alphas] + ["oracle_iou"]
    cols = [c for c in cols if c in PB.columns]
    L = [f"{'method':22s} {'all':>8s} {'bottom50':>9s} {'top50':>8s}   % to undef (all / b50 / t50)"]
    base = {g: PB[PB.group == g].undef_iou.mean() if g != "all" else PB.undef_iou.mean() for g in ("all", "bottom50", "top50")}
    for c in cols:
        v = {g: (PB[PB.group == g][c].mean() if g != "all" else PB[c].mean()) for g in base}
        L.append(f"{c[:-4]:22s} {v['all']:8.4f} {v['bottom50']:9.4f} {v['top50']:8.4f}   "
                 + " / ".join(f"{(v[g] / base[g] - 1) * 100:+.2f}" for g in base))
    return "\n".join(L)


CS_ROLES = ("bad", "best")


def load_cs_plan(path: Path, A: list, B: list, lim) -> tuple[list, dict]:
    """--critical_shifts: the JSON's cases grouped by image, in the subsets'
    order -> (plan [(dataset, half, stem)], {stem: [case, ...]})."""
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    by = {}
    for c in cases:
        by.setdefault((c["dataset"], c["image_name"]), []).append(c)
    order = ["COCO", "Berkeley", "GrabCut", "DAVIS", "PASCAL", "ADE20K", "TETRIS", "ACDC", "BUID", "MedScribble"]
    plan, per = [], {}
    for ds in order + sorted({d for d, _ in by} - set(order)):
        stems = sorted(s for d, s in by if d == ds)
        if ds == "COCO":
            halves = [("A", s) for s in stems if s in set(A)] + [("B", s) for s in stems if s in set(B)]
            halves = [x for h in ("A", "B") for x in lim([x for x in halves if x[0] == h])]
        else:
            halves = [("-", s) for s in lim(stems)]
        for half, s in halves:
            plan.append((ds, half, s))
            # the JSON lists biggest drop first; keep a stable per-image order for the case ids
            per[s] = sorted(by[(ds, s)], key=lambda c: (-c["iou_drop"], c["bad_box"], c["best_box"]))
    return plan, per


def load_cs_item(dec, root: Path, dataset: str, half: str, stem: str, cases: list, fold: int):
    """An image of --critical_shifts as an item of the pool: every case gives two
    boxes, the attack (kind "bad": bad_box) and its good neighbour (kind "best":
    best_box), both in SAM-1's 1024 frame as the JSON keeps them; user = the
    case id inside the image. cs_* carry the JSON's numbers (never features)."""
    from heatmaps.geometry import _find_file, _load_gt, _prepare_image, get_bbox_from_mask, original_to_1024
    from heatmaps.model_backend import get_original_size
    img_path, gt_path = _find_file(str(root / "images"), stem), _find_file(str(root / "masks"), stem)
    if img_path is None or gt_path is None:
        raise FileNotFoundError(f"{stem}: {'image' if img_path is None else 'mask'} not found under {root}")
    _prepare_image(str(img_path), dec.p)
    gt = _load_gt(gt_path, dec.p)
    rows, boxes = [], []
    for j, c in enumerate(cases):
        for role in CS_ROLES:
            other = "best" if role == "bad" else "bad"
            boxes.append(c[f"{role}_box"])
            rows.append({"dataset": dataset, "image_name": stem, "kind": role, "user": f"c{j:02d}", "attempt": "own",
                         "half": half, "fold": fold, "cs_json_iou": float(c[f"{role}_iou"]),
                         "cs_pair_json_iou": float(c[f"{other}_iou"]), "cs_iou_drop": float(c["iou_drop"])})
    rmin, rmax, cmin, cmax = get_bbox_from_mask(gt.numpy().astype(np.uint8))
    tight = original_to_1024(np.array([[cmin, rmin, cmax, rmax]], dtype=np.int32), get_original_size(dec.p))[0]
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return {"stem": stem, "dataset": dataset, "half": half, "fold": fold, "rows": rows, "boxes": boxes,
            "b": dec.model_boxes(boxes), "gt": gt.to(dec.device), "best_box": tight.tolist()}


def json_check(PB: pd.DataFrame) -> dict:
    """--critical_shifts: the single output's IoU here against the JSON's (comp_hw's
    batched heatmap), per role. Critical boxes sit on a knife edge, so a few can
    flip on batch-dependent numerics (SAM-3)."""
    if "cs_json_iou" not in PB.columns:
        return {"available": False}
    out = {"available": True}
    for role, s in PB.groupby("kind"):
        d = (s.undef_iou - s.cs_json_iou).abs()
        out[role] = {"boxes": int(len(s)), "max_abs": float(d.max()), "share_over_0.01": float((d > 0.01).mean()),
                     "share_over_0.1": float((d > 0.1).mean()), "mean_ours": float(s.undef_iou.mean()),
                     "mean_json": float(s.cs_json_iou.mean())}
    return out


def group_check(PB: pd.DataFrame) -> dict:
    """bottom50 / top50 inside every image as selector_data.image_groups cuts
    them: the round(n / 2) worst annotations of the image's n are bottom50
    (12 / 13 for the 25 mobile ones; --use mp has about twice as many)."""
    c = PB.groupby(["image_name", "group"]).size().unstack(fill_value=0)
    n = c.get("bottom50", 0) + c.get("top50", 0)
    want = (n * 0.5).round().astype(int)            # numpy rounds half to even, as round() in image_groups
    off = int((c.get("bottom50", 0) != want).sum())
    sizes = n.value_counts().sort_index()
    return {"images": int(len(c)), "n_images_off": off, "n_images_not_12_13": off,
            "annotations_per_image": {int(k): int(v) for k, v in sizes.items()}, "ok": off == 0}


def run(args) -> int:
    import steering_candidates as SMC
    import steer_models_scan as SMS
    import user_study as SUS
    from heatmaps.model_backend import get_original_size, load_model
    from heatmaps.geometry import resized_shape
    from user_study import assign_folds

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    checks = {"zero_dose": {"forwards": 0, "bit_exact": 0, "ok": True, "failures": []},
              "own_forward": {"compared": 0, "bit_exact": 0, "ok": True, "failures": []},
              "public_api": {"compared": 0, "max_abs_iou_diff": 0.0, "n_over_1e-4": 0, "where": []},
              "public_single": {"compared": 0, "max_abs_iou_diff": 0.0, "n_over_1e-3": 0, "where": []}}

    def write_checks():
        (out / "checks.json").write_text(json.dumps(checks, indent=1, default=SMS._json_default), encoding="utf-8")

    predictor = load_model(model_name=args.model_name, model_type=args.model_type,
                           checkpoint=args.checkpoint_path, device=device)
    for prm in predictor.model.parameters():
        prm.requires_grad_(False)
    tf32 = {"matmul_after_load": bool(torch.backends.cuda.matmul.allow_tf32), "cudnn": bool(torch.backends.cudnn.allow_tf32)}
    if not args.keep_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
    tf32["matmul_run"] = bool(torch.backends.cuda.matmul.allow_tf32)
    checks["tf32"] = tf32
    dec = SMS.Decoder(predictor)
    sites = SMS.build_sites(dec)
    site = next(s for s in sites if s.id == args.site)
    runner = SMS.Runner(dec, sites, args.batch)
    frames = Frames(dec)
    ctx = {"predictor": predictor, "device": device}

    root = Path(args.root)
    datasets = list(dict.fromkeys(["COCO", *args.datasets]))
    index = SUS.index_study(root, args.use, datasets)
    A, B = SUS.split_halves(index["COCO"].keys(), args.split_seed)
    scan = SMC.load_scan(Path(args.scan_dir), site, dec, A, args)
    checks["scan"] = scan["check"]
    print(f"{args.model_name}: {dec.T} tokens, fallback {dec.dynamic}, TF32 matmul {tf32['matmul_after_load']} -> "
          f"{tf32['matmul_run']}; steering {site.id} from {args.scan_dir}: ok {scan['check']['ok']}", flush=True)
    if not scan["check"]["ok"]:
        write_checks()
        raise SMS.CheckFailed(f"--scan_dir is not this model's run: {scan['check']}")
    fold_of = assign_folds(A, scan["check"]["folds"], scan["check"]["seed"])
    Vdev = {k: torch.as_tensor(v, device=device) for k, v in scan["V"].items()}
    alphas = list(args.alphas)
    lim = (lambda xs: list(xs)[:args.limit_images]) if args.limit_images > 0 else list
    cs_cases = None
    if args.critical_shifts:
        plan, cs_cases = load_cs_plan(Path(args.critical_shifts), A, B, lim)
        print(f"critical shifts {args.critical_shifts}: {sum(len(v) for v in cs_cases.values())} cases on "
              f"{len(cs_cases)} images (x2 boxes: the attack and its good neighbour)", flush=True)
    else:
        plan = [("COCO", "A", s) for s in lim(A)] + [("COCO", "B", s) for s in lim(B)]
        plan += [(d, "-", s) for d in datasets[1:] for s in lim(index[d].keys())]
    # one process per GPU: every n-th image (images are independent; groups are inside an image)
    plan = plan[args.shard::args.n_shards]

    fh = gzip.open(out / "pool.csv.gz", "wt", newline="", encoding="utf-8")
    writer, per_box, mm_rows, seen, n_pool, steps_ck = None, [], [], set(), 0, None
    try:
        for k, (ds, half, stem) in enumerate(plan):
            table = f"COCO_{half}" if ds == "COCO" else ds
            fold = fold_of[stem] if half == "A" else -1
            item = (load_cs_item(dec, root, ds, half, stem, cs_cases[stem], fold) if cs_cases is not None
                    else SMS.load_item(dec, root, ds, half, stem, index[ds], fold))
            first = table not in seen
            seen.add(table)
            res = SMC.image_pass(runner, dec, site, item, Vdev[fold if half == "A" else "all"], alphas, checks,
                                 first, args.stride)
            bon = bon_pass(runner, dec, item["boxes"], item["gt"], args, args.stride)
            grad = {mm: ascend(dec, item["b"], item["gt"], args.steps, args.lr, bool(mm), args.checkpoint_every,
                               args.stride, frames) for mm in MODES}
            low_c, _ = dec.pick(*runner.forward(dec.model_boxes(np.asarray([item["best_box"]], np.float32))), False)
            clean = float(SMS.batch_iou(dec.masks(low_c), item["gt"])[0])
            g = pd.DataFrame(item["rows"]).assign(undef_iou=res[0]["iou"][0])
            groups = SUS.assign_groups(g).to_numpy()
            pool, pb, steps_ck = image_rows(ctx, item, res, bon, grad, clean, groups, alphas, args)
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(pool[0]))
                writer.writeheader()
            writer.writerows(pool)
            n_pool += len(pool)
            per_box += pb
            hw = get_original_size(predictor)
            ih, iw = resized_shape(*hw)
            bx = item["boxes"]
            bw, bh = (bx[:, 2] - bx[:, 0]).clip(min=1e-3), (bx[:, 3] - bx[:, 1]).clip(min=1e-3)
            mm_rows.append(SMC.multimask_rows(item, res, alphas, bw * bh / float(ih * iw), np.log(bw / bh), table))
            P = pd.DataFrame(pb)
            sa = _a(min(alphas, key=lambda x: abs(x - args.log_alpha)))
            print(f"[{table}] [{k + 1}/{len(plan)}] {stem}: undef {P.undef_iou.mean():.4f} hsel {P.hsel_iou.mean():.4f} "
                  f"grad {P.grad_mm0_iou.mean():.4f}/{P.grad_mm1_iou.mean():.4f} bon {P.bon_mm0_iou.mean():.4f}/"
                  f"{P.bon_mm1_iou.mean():.4f} steer {sa} {P[f'steer_mm0_{sa}_iou'].mean():.4f}/"
                  f"{P[f'steer_mm1_{sa}_iou'].mean():.4f} oracle {P.oracle_iou.mean():.4f}, {len(pool)} candidates "
                  f"({time.time() - t0:.0f}s)", flush=True)
            del item, res, bon, grad
    except SMS.CheckFailed as e:
        write_checks()
        print(f"[check failed] {e}", file=sys.stderr, flush=True)
        return 2
    finally:
        fh.close()

    PB = pd.DataFrame(per_box)
    PB.to_csv(out / "per_box.csv.gz", index=False, float_format="%.6f")
    D = pd.concat(mm_rows, ignore_index=True)
    D["group"] = SUS.assign_groups(D.rename(columns={"tok0_iou0": "undef_iou"})).to_numpy()
    D.to_csv(out / "rows.csv.gz", index=False, float_format="%.6f")
    checks["groups"] = group_check(PB)
    bad = checks["groups"]["n_images_off"]
    checks["critical_shifts_json"] = json_check(PB)
    write_checks()
    meta = {"script": "build_candidate_pool.py", "created": time.strftime("%Y-%m-%d %H:%M"),
            "model_name": args.model_name, "checkpoint": args.checkpoint_path, "site": site.id, "tokens": "all",
            "alphas": alphas, "grad_checkpoints": steps_ck, "layout": dec.layout(), "args": vars(args),
            "boxes": int(len(PB)), "pool_rows": n_pool, "candidates_per_box": float(PB.n_candidates.mean()),
            "versions": SMS.package_versions(), "seconds": round(time.time() - t0)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=SMS._json_default), encoding="utf-8")
    print(method_summary(PB, alphas), flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}: {len(PB)} boxes, {n_pool} candidates; zero dose "
          f"{checks['zero_dose']['bit_exact']}/{checks['zero_dose']['forwards']}, own forward "
          f"{checks['own_forward']['bit_exact']}/{checks['own_forward']['compared']}"
          + f"; groups off {bad}", flush=True)
    return 0


def _floats(s: str) -> list:
    return [float(x) for x in s.split(",") if x.strip()]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", required=True, choices=["SAM", "SAM2.1", "SAM3"])
    p.add_argument("--checkpoint_path", required=True, help="the scan's checkpoint ('' = SAM3 from the HF cache)")
    p.add_argument("--model_type", default="vit_b")
    p.add_argument("--root", required=True, help="user study BREPS_user_study")
    p.add_argument("--use", default="m")
    p.add_argument("--datasets", nargs="*", default=["Berkeley", "GrabCut", "DAVIS", "PASCAL", "ADE20K", "TETRIS",
                                                     "ACDC", "BUID", "MedScribble"])
    p.add_argument("--scan_dir", required=True, help="steer_models_scan.py run of this model (the steering vector)")
    p.add_argument("--site", default="L2.norm3")
    p.add_argument("--alphas", type=_floats, default=_floats("1,2,3,4,6,8,12,16,24,32"))
    p.add_argument("--steps", type=int, default=30, help="gradient ascent steps")
    p.add_argument("--lr", type=float, default=1.0, help="Adam learning rate")
    p.add_argument("--checkpoint_every", type=int, default=5)
    p.add_argument("--Y", type=int, default=16, help="BoN boxes (the user's box included)")
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--sigma_center", type=float, default=0.03)
    p.add_argument("--bon_seed", type=int, default=42)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=64, help="boxes per decoder pass")
    p.add_argument("--stride", type=int, default=4, help="subsampling stride for mask features")
    p.add_argument("--log_alpha", type=float, default=8.0, help="steering alpha shown in the per-image log line")
    p.add_argument("--critical_shifts", default="",
                   help="critical_shifts_all.json of sample_critical_shifts.py: its attack boxes and their good "
                        "neighbours instead of the user annotations")
    p.add_argument("--keep_tf32", action="store_true")
    p.add_argument("--limit_images", type=int, default=0, help="per half / subset, for a smoke run")
    p.add_argument("--shard", type=int, default=0, help="this process's part of the images (one per GPU)")
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_dir", required=True)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Merging the shards of a multi-GPU run (CPU)
# ---------------------------------------------------------------------------

def merge_shards(out: Path) -> int:
    """<out>/shard_<i>/ -> <out>/pool.csv.gz, per_box.csv.gz, rows.csv.gz,
    checks.json (counters summed, maxima taken, the reference / group checks
    redone on the merged boxes), meta.json."""
    import shutil
    import steer_models_scan as SMS
    shards = sorted(out.glob("shard_*"), key=lambda p: int(p.name.split("_")[1]))
    if not shards:
        raise SystemExit(f"no shard_* under {out}")
    metas = [json.loads((s / "meta.json").read_text(encoding="utf-8")) if (s / "meta.json").is_file() else None
             for s in shards]
    n = (metas[0] or {}).get("args", {}).get("n_shards", len(shards))
    missing = [s.name for s, m in zip(shards, metas) if m is None]
    if missing or len(shards) != n:
        raise SystemExit(f"{len(shards)} shard dirs for n_shards {n}; unfinished: {missing}")
    header = None
    with gzip.open(out / "pool.csv.gz", "wt", newline="", encoding="utf-8") as fo:
        for s in shards:
            with gzip.open(s / "pool.csv.gz", "rt", newline="", encoding="utf-8") as fi:
                h = fi.readline()
                if header is None:
                    header = h
                    fo.write(h)
                elif h != header:
                    raise SystemExit(f"{s}: pool columns differ from {shards[0]}")
                shutil.copyfileobj(fi, fo)
    dt = {"image_name": str, "kind": str, "user": str, "attempt": str, "half": str}
    PB = pd.concat([pd.read_csv(s / "per_box.csv.gz", dtype=dt) for s in shards], ignore_index=True)
    PB[["kind", "user", "attempt"]] = PB[["kind", "user", "attempt"]].fillna("")
    PB.to_csv(out / "per_box.csv.gz", index=False, float_format="%.6f")
    D = pd.concat([pd.read_csv(s / "rows.csv.gz", dtype=dt) for s in shards], ignore_index=True)
    D.to_csv(out / "rows.csv.gz", index=False, float_format="%.6f")

    cs = [json.loads((s / "checks.json").read_text(encoding="utf-8")) for s in shards]
    checks = {"shards": len(shards), "tf32": cs[0].get("tf32"), "scan": cs[0].get("scan")}
    for k, counters in (("zero_dose", ("forwards", "bit_exact")), ("own_forward", ("compared", "bit_exact"))):
        checks[k] = {f: sum(c[k][f] for c in cs) for f in counters}
        checks[k]["failures"] = sum((c[k]["failures"] for c in cs), [])
        checks[k]["ok"] = all(c[k]["ok"] for c in cs)
    checks["zero_dose_multi"] = checks["zero_dose"]
    for k in ("public_api", "public_single"):
        checks[k] = {"compared": sum(c[k]["compared"] for c in cs),
                     "max_abs_iou_diff": max(c[k]["max_abs_iou_diff"] for c in cs),
                     "where": sum((c[k]["where"] for c in cs), [])}
        for f in ("n_over_1e-4", "n_over_1e-3"):
            if f in cs[0][k]:
                checks[k][f] = sum(c[k][f] for c in cs)
    checks["groups"] = group_check(PB)
    bad = checks["groups"]["n_images_off"]
    checks["critical_shifts_json"] = json_check(PB)
    if checks["critical_shifts_json"].get("available"):
        print("critical shifts, single output here vs the JSON: " + "; ".join(
            f"{k}: max |d| {v['max_abs']:.3f}, >0.01 {v['share_over_0.01']:.1%}, >0.1 {v['share_over_0.1']:.1%}, "
            f"mean {v['mean_ours']:.4f} vs {v['mean_json']:.4f}"
            for k, v in checks["critical_shifts_json"].items() if isinstance(v, dict)), flush=True)
    a0 = metas[0]["args"]
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=SMS._json_default), encoding="utf-8")
    meta = dict(metas[0])
    meta.update({"boxes": int(len(PB)), "pool_rows": int(sum(m["pool_rows"] for m in metas)),
                 "candidates_per_box": float(PB.n_candidates.mean()), "shards": len(shards),
                 "seconds": max(m["seconds"] for m in metas), "seconds_per_shard": [m["seconds"] for m in metas]})
    meta["args"] = {**a0, "shard": None}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=SMS._json_default), encoding="utf-8")
    print(method_summary(PB, a0["alphas"]), flush=True)
    print(f"merged {len(shards)} shards -> {out}: {len(PB)} boxes, {meta['pool_rows']} candidates; zero dose "
          f"{checks['zero_dose']['bit_exact']}/{checks['zero_dose']['forwards']} ok {checks['zero_dose']['ok']}, "
          f"own forward ok {checks['own_forward']['ok']}, groups off {bad}", flush=True)
    return 0 if checks["zero_dose"]["ok"] and checks["own_forward"]["ok"] and bad == 0 else 2


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--merge" in argv:
        m = argparse.ArgumentParser(description="merge the shards of a multi-GPU run (CPU)")
        m.add_argument("--merge", action="store_true")
        m.add_argument("--out_dir", required=True)
        ma = m.parse_args(argv)
        return merge_shards(Path(ma.out_dir))
    args = parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
