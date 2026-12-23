"""Choose the score limit for YOLOX-Tiny boxes, on the tuning sequences only.

YOLOX scores are on a different scale from the MOT17 detections, so min_score needs
its own value. Every other tracker setting stays as frozen.

    python scripts/tune_detector.py     writes results/tuning_detector.txt
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (  # noqa: E402
    ROOT,
    TUNE,
    CameraMotion,
    CameraMotionTracker,
    Settings,
    score,
    sequence_info,
)
from service.detector import PersonDetector  # noqa: E402


def detect(seq):
    """[(boxes, scores, camera warp), ...] for every frame, in label pixels."""
    detector, motion, frames = PersonDetector(threads=4), CameraMotion(), []
    video = cv2.VideoCapture(str(ROOT / "data" / "videos" / f"{seq}-raw.webm"))
    while True:
        ok, image = video.read()
        if not ok:
            return frames
        boxes, scores = detector(image)
        warp = motion.update(image, boxes)
        to_label = 1920 / image.shape[1]
        warp[:, 2] *= to_label
        frames.append((boxes * to_label, scores, warp))


def track(frames, fps, min_score):
    tracker, rows = CameraMotionTracker(Settings(min_score=min_score)), []
    for number, (boxes, scores, warp) in enumerate(frames, 1):
        for tid, (x1, y1, x2, y2), s in tracker.update(boxes, scores, 1 / fps, warp):
            rows.append([number, tid, x1, y1, x2 - x1, y2 - y1, s])
    return rows


def main():
    with ProcessPoolExecutor(2) as pool:
        frames = dict(zip(TUNE, pool.map(detect, TUNE)))
    lines = [f"{'min_score':<11}{'sequence':<16}{'HOTA':>7}{'IDF1':>7}{'MOTA':>7}{'switches':>10}"]
    for limit in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        rows = {s: track(frames[s], sequence_info(s)[1], limit) for s in TUNE}
        table = score(rows, "yolox")
        for seq, r in table.items():
            lines.append(
                f"{limit:<11}{seq:<16}{r['HOTA']:7.1f}{r['IDF1']:7.1f}{r['MOTA']:7.1f}{r['IDSW']:10d}"
            )
        lines.append(f"{limit:<11}{'mean IDF1':<16}{np.mean([r['IDF1'] for r in table.values()]):14.1f}")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "tuning_detector.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
