"""Run the tracker on MOT17 detections and score it with TrackEval.

Compares the baseline with camera motion correction. Both use the same
detections and settings; only the tracker class differs.

    python scripts/evaluate.py              tuning sequences
    python scripts/evaluate.py --check      score the ground truth itself (expect ~100)
    python scripts/evaluate.py --test       test sequences; only with settings frozen
"""
import argparse
import configparser
import contextlib
import io
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "TrackEval")]

import cv2  # noqa: E402
import trackeval  # noqa: E402
from tracker.camera_motion import CameraMotion  # noqa: E402
from tracker.camera_tracker import CameraMotionTracker  # noqa: E402
from tracker.tracker import Settings, Tracker  # noqa: E402

LABELS = ROOT / "data" / "labels" / "train"
TUNE = ["MOT17-02-FRCNN", "MOT17-10-FRCNN"]
TEST = ["MOT17-04-FRCNN", "MOT17-13-FRCNN"]


def sequence_info(seq):
    ini = configparser.ConfigParser()
    ini.read(LABELS / seq / "seqinfo.ini")
    return int(ini["Sequence"]["seqLength"]), float(ini["Sequence"]["frameRate"])


def load_detections(seq):
    return np.loadtxt(LABELS / seq / "det" / "det.txt", delimiter=",")


def camera_warps(seq):
    """Camera motion for every frame, in label pixels, estimated from the preview video."""
    det = load_detections(seq)
    video = cv2.VideoCapture(str(ROOT / "data" / "videos" / f"{seq}-raw.webm"))
    motion, warps = CameraMotion(), []
    for frame in range(1, sequence_info(seq)[0] + 1):
        ok, image = video.read()
        if not ok:
            raise RuntimeError(f"{seq}: video ended at frame {frame}")
        to_video = image.shape[1] / 1920  # previews are smaller than the label size
        d = det[det[:, 0] == frame]
        warp = motion.update(image, np.hstack([d[:, 2:4], d[:, 2:4] + d[:, 4:6]]) * to_video)
        warp[:, 2] /= to_video
        warps.append(warp)
    return warps


def track_sequence(seq, settings, trace=None, warps=None):
    """Returns rows of [frame, id, x, y, w, h, score].

    Runs the base tracker, or the camera motion tracker when warps are given.
    """
    length, fps = sequence_info(seq)
    det = load_detections(seq)
    tracker = (Tracker if warps is None else CameraMotionTracker)(settings, trace)
    rows = []
    for frame in range(1, length + 1):  # every frame, including ones with no detections
        d = det[det[:, 0] == frame]
        boxes = np.hstack([d[:, 2:4], d[:, 2:4] + d[:, 4:6]])
        camera = () if warps is None else (warps[frame - 1],)
        for tid, (x1, y1, x2, y2), score in tracker.update(boxes, d[:, 6], 1 / fps, *camera):
            rows.append([frame, tid, x1, y1, x2 - x1, y2 - y1, score])
    return rows


def ground_truth_rows(seq):
    gt = np.loadtxt(LABELS / seq / "gt" / "gt.txt", delimiter=",")
    return gt[(gt[:, 6] == 1) & (gt[:, 7] == 1), :7].tolist()


def score(rows_by_seq, name, identity_only=False):
    """Returns {sequence: {HOTA, IDF1, MOTA, IDSW}}."""
    out = ROOT / "outputs" / "results"
    folder = out / name / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for seq, rows in rows_by_seq.items():
        lines = (
            f"{int(f)},{int(i)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},{s:.4f},-1,-1,-1\n"
            for f, i, x, y, w, h, s in rows
        )
        (folder / f"{seq}.txt").write_text("".join(lines))
    m = trackeval.metrics
    metrics = [m.Identity] if identity_only else [m.HOTA, m.CLEAR, m.Identity]
    quiet = {"PRINT_CONFIG": False}
    with contextlib.redirect_stdout(io.StringIO()):
        dataset = trackeval.datasets.MotChallenge2DBox(
            {
                "GT_FOLDER": str(LABELS),
                "TRACKERS_FOLDER": str(out),
                "TRACKERS_TO_EVAL": [name],
                "SEQ_INFO": {seq: None for seq in rows_by_seq},
                "SKIP_SPLIT_FOL": True,
                **quiet,
            }
        )
        evaluator = trackeval.Evaluator(
            {
                "PRINT_RESULTS": False,
                "TIME_PROGRESS": False,
                "OUTPUT_SUMMARY": False,
                "OUTPUT_DETAILED": False,
                "PLOT_CURVES": False,
                "LOG_ON_ERROR": None,
                **quiet,
            }
        )
        result, _ = evaluator.evaluate([dataset], [k(quiet) for k in metrics])
    table = {}
    for seq in rows_by_seq:
        r = result["MotChallenge2DBox"][name][seq]["pedestrian"]
        table[seq] = {"IDF1": 100 * r["Identity"]["IDF1"]}
        if not identity_only:
            table[seq] |= {
                "HOTA": 100 * r["HOTA"]["HOTA"].mean(),
                "MOTA": 100 * r["CLEAR"]["MOTA"],
                "IDSW": int(r["CLEAR"]["IDSW"]),
            }
    return table


def evaluate(seq):
    """Score both versions on one sequence."""
    start = time.perf_counter()
    warps = camera_warps(seq)
    warp_ms = 1000 * (time.perf_counter() - start) / len(warps)
    lines = []
    for name, w in [("baseline", None), ("camera_motion", warps)]:
        start = time.perf_counter()
        rows = track_sequence(seq, Settings(), warps=w)
        ms = 1000 * (time.perf_counter() - start) / len(warps) + (warp_ms if w else 0)
        r = score({seq: rows}, name)[seq]
        lines.append(
            f"{name:<15}{seq:<16}{r['HOTA']:7.1f}{r['IDF1']:7.1f}{r['MOTA']:7.1f}{r['IDSW']:10d}{ms:10.1f}"
        )
    return lines


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.check:
        for seq, r in score({s: ground_truth_rows(s) for s in TUNE}, "ground_truth").items():
            print(seq, r)
        return
    print(Settings())
    print(f"{'version':<15}{'sequence':<16}{'HOTA':>7}{'IDF1':>7}{'MOTA':>7}{'switches':>10}{'ms/frame':>10}")
    with ProcessPoolExecutor(2) as pool:
        for lines in pool.map(evaluate, TEST if args.test else TUNE):
            print("\n".join(lines))


if __name__ == "__main__":
    main()
