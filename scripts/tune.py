"""Try a small grid of settings on the TUNING sequences only, ranked by mean IDF1."""
import csv
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import ROOT, TUNE, Settings, score, track_sequence  # noqa: E402

GRID = {
    "min_score": [0.5, 0.7, 0.9],
    "min_iou": [0.1, 0.2, 0.3],
    "confirm_s": [0.1, 0.2],
    "max_lost_s": [1.0, 2.0, 3.0],
}


def trial(values):
    settings = Settings(**dict(zip(GRID, values)))
    rows = {seq: track_sequence(seq, settings) for seq in TUNE}
    result = score(rows, "tune_" + "_".join(map(str, values)), identity_only=True)
    idf1 = [round(result[seq]["IDF1"], 2) for seq in TUNE]
    return [*values, *idf1, round(sum(idf1) / len(idf1), 2)]


def main():
    with ProcessPoolExecutor(6) as pool:
        rows = sorted(pool.map(trial, itertools.product(*GRID.values())), key=lambda r: -r[-1])
    dest = ROOT / "results" / "tuning_baseline.csv"
    dest.parent.mkdir(exist_ok=True)
    with open(dest, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([*GRID, *(f"IDF1 {s}" for s in TUNE), "mean IDF1"])
        writer.writerows(rows)
    print(dest.read_text())


if __name__ == "__main__":
    main()
