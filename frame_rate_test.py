"""What happens when frames arrive less often? Run: python frame_rate_test.py

Runs the improved tracker on the two TUNING videos, keeping only some of the frames.
"right dt" uses the real time between frames. "wrong dt" always pretends it is 1/30 s.
The IDF1 here is a short version, so it differs a little from TrackEval. Compare only
the numbers in this table with each other.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent / "scripts")]
import evaluate as ev  # noqa: E402
from tracker.association import iou_matrix  # noqa: E402
from tracker.camera_tracker import CameraMotionTracker  # noqa: E402
from tracker.tracker import Settings  # noqa: E402


def corners(rows, first):
    return np.hstack([rows[:, first : first + 2], rows[:, first : first + 2] + rows[:, first + 2 : first + 4]])


def track(seq, warps, step, right_dt):
    """Track every step-th frame. Camera motion of the skipped frames is added up."""
    length, fps = ev.sequence_info(seq)
    det, tracker, rows, moved = ev.load_detections(seq), CameraMotionTracker(Settings()), [], np.eye(3)
    for frame in range(1, length + 1):
        moved = np.vstack([warps[frame - 1], [0, 0, 1]]) @ moved
        if (frame - 1) % step:
            continue
        d = det[det[:, 0] == frame]
        dt = step / fps if right_dt else 1 / fps
        for tid, (x1, y1, x2, y2), _ in tracker.update(corners(d, 2), d[:, 6], dt, moved[:2]):
            rows.append([frame, tid, x1, y1, x2 - x1, y2 - y1])
        moved = np.eye(3)
    return np.array(rows)


def idf1(rows, seq, step):
    truth = np.array(ev.ground_truth_rows(seq))
    truth = truth[(truth[:, 0] - 1) % step == 0]
    people, ids = np.unique(truth[:, 1]).tolist(), np.unique(rows[:, 1]).tolist()
    same = np.zeros((len(people), len(ids)))
    for frame in np.unique(truth[:, 0]):
        t, r = truth[truth[:, 0] == frame], rows[rows[:, 0] == frame]
        for i, j in zip(*np.where(iou_matrix(corners(t, 2), corners(r, 2)) >= 0.5)):
            same[people.index(t[i, 1]), ids.index(r[j, 1])] += 1
    i, j = linear_sum_assignment(-same)
    return 200 * same[i, j].sum() / (len(truth) + len(rows))


if __name__ == "__main__":
    print("measuring camera motion, about a minute...")
    warps = {seq: ev.camera_warps(seq) for seq in ev.TUNE}
    print(f"{'frames/s':<10}{'still, right dt':>17}{'still, wrong dt':>17}{'moving, right dt':>18}{'moving, wrong dt':>18}")
    for step in (1, 2, 6, 15):
        s = [idf1(track(q, warps[q], step, ok), q, step) for q in ev.TUNE for ok in (True, False)]
        print(f"{30 // step:<10}{s[0]:17.1f}{s[1]:17.1f}{s[2]:18.1f}{s[3]:18.1f}")
