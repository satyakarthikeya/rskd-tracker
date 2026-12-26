"""Time each tracker step with 20 and 500 people. Run: python crowd_timing.py"""
import copy
import time
import numpy as np
from tracker.association import iou_matrix, match
from tracker.tracker import Tracker, to_centre

DT, FRAMES = 1 / 30, 60


def crowd(n, rng):
    """n people, 40 x 100 pixels, in a 1920 x 1080 picture, walking at random speeds."""
    start = np.c_[rng.uniform(0, 1880, n), rng.uniform(0, 980, n)]
    speed = rng.normal(0, 60, (n, 2))
    for i in range(FRAMES):
        p = start + speed * DT * i + rng.normal(0, 2, (n, 2))
        yield np.c_[p, p + [40, 100]]


def measure(n):
    rng, tracker = np.random.default_rng(0), Tracker()
    times = {"predict": [], "IoU": [], "Hungarian": [], "update": []}
    for i, boxes in enumerate(crowd(n, rng)):
        if i > 10:  # let the tracks settle first
            tracks = copy.deepcopy(tracker.tracks)
            t0 = time.perf_counter()
            for t in tracks:
                t.kalman.predict(DT)
            t1 = time.perf_counter()
            guesses = [t.box for t in tracks]
            t2 = time.perf_counter()
            iou = iou_matrix(guesses, boxes)
            t3 = time.perf_counter()
            pairs, _, _ = match(iou, 0.2)
            t4 = time.perf_counter()
            for r, c in pairs:
                tracks[r].kalman.update(to_centre(boxes[c]))
            t5 = time.perf_counter()
            for k, v in zip(times, (t1 - t0, t3 - t2, t4 - t3, t5 - t4)):
                times[k].append(1000 * v)
        tracker.update(boxes, np.ones(n), DT)
    return {k: float(np.median(v)) for k, v in times.items()}


small, big = measure(20), measure(500)
print(f"{'step':<11}{'20 (ms)':>9}{'500 (ms)':>10}{'times more':>12}")
for k in small:
    print(f"{k:<11}{small[k]:9.3f}{big[k]:10.2f}{big[k] / small[k]:12.0f}")
a, b = sum(small.values()), sum(big.values())
print(f"{'total':<11}{a:9.3f}{b:10.2f}{b / a:12.0f}")
