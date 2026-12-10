from typing import Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree


def mask_centroid(mask: np.ndarray) -> Optional[np.ndarray]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return np.array([xs.mean(), ys.mean()], dtype=np.float64)


def mask_bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def fallback_penalty(height: int, width: int) -> float:
    return float(np.sqrt(width * width + height * height) / height)


def mask_iou(gen_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    gen = gen_mask.astype(bool)
    gt = gt_mask.astype(bool)
    union = np.logical_or(gen, gt).sum()
    if union == 0:
        return float("nan")
    inter = np.logical_and(gen, gt).sum()
    return float(inter / union)


def centroid_distance(gen_mask: np.ndarray, gt_mask: np.ndarray, height: int, width: int) -> float:
    gen_center = mask_centroid(gen_mask)
    gt_center = mask_centroid(gt_mask)
    if gen_center is None and gt_center is None:
        return float("nan")
    if gen_center is None or gt_center is None:
        return fallback_penalty(height, width)
    return float(np.linalg.norm(gen_center - gt_center) / height)


def chamfer_distance(gen_mask: np.ndarray, gt_mask: np.ndarray, height: int, width: int) -> float:
    gen_points = np.column_stack(np.where(gen_mask > 0)).astype(np.float64)
    gt_points = np.column_stack(np.where(gt_mask > 0)).astype(np.float64)

    if len(gen_points) == 0 and len(gt_points) == 0:
        return float("nan")
    if len(gen_points) == 0 or len(gt_points) == 0:
        return fallback_penalty(height, width)

    gen_tree = cKDTree(gen_points)
    gt_tree = cKDTree(gt_points)
    gen_to_gt = gt_tree.query(gen_points, k=1)[0].mean()
    gt_to_gen = gen_tree.query(gt_points, k=1)[0].mean()
    return float((gen_to_gt + gt_to_gen) / height)


def nanmean(values) -> float:
    arr = np.array(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))
