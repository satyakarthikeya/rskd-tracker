"""Run the tracker on MOT17 detections and score it with TrackEval.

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
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "third_party" / "TrackEval")]

import trackeval  # noqa: E402
from tracker.tracker import Settings, Tracker  # noqa: E402

LABELS = ROOT / "data" / "labels" / "train"
TUNE = ["MOT17-02-FRCNN", "MOT17-10-FRCNN"]
TEST = ["MOT17-04-FRCNN", "MOT17-13-FRCNN"]


def sequence_info(seq):
    ini = configparser.ConfigParser()
    ini.read(LABELS / seq / "seqinfo.ini")
    return int(ini["Sequence"]["seqLength"]), float(ini["Sequence"]["frameRate"])


def track_sequence(seq, settings, trace=None):
    """Returns rows of [frame, id, x, y, w, h, score]."""
    length, fps = sequence_info(seq)
    det = np.loadtxt(LABELS / seq / "det" / "det.txt", delimiter=",")
    tracker, rows = Tracker(settings, trace), []
    for frame in range(1, length + 1):  # every frame, including ones with no detections
        d = det[det[:, 0] == frame]
        boxes = np.hstack([d[:, 2:4], d[:, 2:4] + d[:, 4:6]])
        for tid, (x1, y1, x2, y2), score in tracker.update(boxes, d[:, 6], 1 / fps):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--test", action="store_true")
    args = parser.parse_args()
    sequences = TEST if args.test else TUNE
    if args.check:
        name, rows = "ground_truth", {s: ground_truth_rows(s) for s in sequences}
    else:
        name, rows = "baseline", {}
        for seq in sequences:
            start = time.perf_counter()
            rows[seq] = track_sequence(seq, Settings())
            ms = 1000 * (time.perf_counter() - start) / sequence_info(seq)[0]
            print(f"{seq}: {ms:.1f} ms per frame, tracker only")
    print(f"\n{name}: {'' if args.check else Settings()}")
    print(f"{'sequence':<16}{'HOTA':>7}{'IDF1':>7}{'MOTA':>7}{'ID switches':>13}")
    for seq, r in score(rows, name).items():
        print(f"{seq:<16}{r['HOTA']:7.1f}{r['IDF1']:7.1f}{r['MOTA']:7.1f}{r['IDSW']:13d}")


if __name__ == "__main__":
    main()
