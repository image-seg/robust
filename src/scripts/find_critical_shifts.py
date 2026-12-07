"""Find pairs of nearby boxes with a sharp drop in IoU."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def find_critical_shift(csv_path, dist_thresh=10.0, iou_drop_thresh=0.75, max_cases=5):
    # Search neighbours by the largest coordinate difference. The exact
    # threshold and candidate order determine the result, including ties.
    try:
        df = pd.read_csv(csv_path)
        if df.empty:
            return []
        
        # parse bbox: "[x0, y0, x1, y1]" -> float64, the values ast.literal_eval
        # gives (both parse decimals exactly), ~7x faster on a full grid
        bboxes = df['bbox'].str.strip('[]').str.split(',', expand=True).astype(np.float64).to_numpy()
        ious = df['iou'].values
        
        # Find base predictions with IoU > 0.85
        base_mask = ious > 0.85
        if not base_mask.any():
            return []
            
        base_indices = np.where(base_mask)[0]
        # Check higher IoU cases first
        base_indices = base_indices[np.argsort(-ious[base_indices])]
        
        found_cases = []
        used_bad_indices = set()
        tree = cKDTree(bboxes)
        radius = dist_thresh * (1 + 1e-9) + 1e-9

        for idx in base_indices:
            base_iou = ious[idx]
            base_box = bboxes[idx]

            cand = np.sort(np.asarray(tree.query_ball_point(base_box, r=radius, p=np.inf), dtype=np.int64))
            diffs = np.max(np.abs(bboxes[cand] - base_box), axis=1)
            close_mask = (diffs > 0) & (diffs <= dist_thresh)

            if not close_mask.any():
                continue

            close_indices = cand[close_mask]
            if used_bad_indices:
                close_indices = close_indices[~np.isin(close_indices, list(used_bad_indices))]
            if close_indices.size == 0:
                continue
                
            bad_idx = close_indices[np.argmin(ious[close_indices])]
            bad_iou = ious[bad_idx]
            bad_box = bboxes[bad_idx]
            
            iou_drop = base_iou - bad_iou
            if iou_drop >= iou_drop_thresh:
                used_bad_indices.add(bad_idx)
                csv_stem = Path(csv_path).stem
                if csv_stem.startswith('res_final_'):
                    csv_stem = csv_stem[len('res_final_'):]
                if csv_stem.endswith('_'):
                    csv_stem = csv_stem[:-1]
                image_name = csv_stem
                found_cases.append({
                    "csv_path": str(csv_path),
                    "image_name": image_name,
                    "best_box": base_box.tolist(),
                    "bad_box": bad_box.tolist(),
                    "best_iou": float(base_iou),
                    "bad_iou": float(bad_iou),
                    "iou_drop": float(iou_drop)
                })
                
                if len(found_cases) >= max_cases:
                    break
        
        return found_cases
    except Exception as e:
        print(f"Error processing {csv_path}: {e}")
        return []
