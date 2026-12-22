"""Decide which detection belongs to which track."""
import numpy as np
from scipy.optimize import linear_sum_assignment

NOT_ALLOWED = 1e6  # large but finite: the solver can fail on infinity


def iou_matrix(a, b):
    """Overlap of every box in a with every box in b. Boxes are [x1, y1, x2, y2]."""
    a, b = np.reshape(a, (-1, 4)), np.reshape(b, (-1, 4))
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match(iou, min_iou):
    """Pair rows (tracks) with columns (detections) for the best total overlap.

    Returns (pairs, unmatched_rows, unmatched_columns).
    """
    cost = np.where(iou >= min_iou, 1.0 - iou, NOT_ALLOWED)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] < NOT_ALLOWED]
    used_rows = {r for r, _ in pairs}
    used_cols = {c for _, c in pairs}
    return (
        pairs,
        [r for r in range(iou.shape[0]) if r not in used_rows],
        [c for c in range(iou.shape[1]) if c not in used_cols],
    )
