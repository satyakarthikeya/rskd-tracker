"""Find every ID switch the way TrackEval counts them, with the tracker's own reason.

Lists every switch on the moving test sequence, then draws the three explained in
docs/id_switches.md. Run scripts/evaluate.py --test first; it saves the tracks used here.

    python scripts/id_switches.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import (  # noqa: E402
    LABELS,
    ROOT,
    CameraMotionTracker,
    Settings,
    Tracker,
    camera_warps,
    load_detections,
    sequence_info,
    track_sequence,
)
import trackeval  # noqa: E402

SEQ = "MOT17-13-FRCNN"
ORANGE, BLUE, YELLOW, WHITE = (0, 140, 255), (255, 120, 0), (0, 255, 255), (255, 255, 255)

# file name, person, IDs to draw in orange, IDs to draw in blue, three (tracker, frame, caption)
PICTURES = [
    (
        "1_camera_moved", 22, [272, 220], [274],
        [
            ("baseline", 490, "BEFORE: ID 272"),
            ("baseline", 502, "AFTER: new ID 274"),
            ("camera_motion", 502, "With correction: still ID 220"),
        ],
    ),
    (
        "2_id_taken_by_another_person", 7, [8], [168],
        [
            ("camera_motion", 264, "BEFORE: far person has 8"),
            ("camera_motion", 270, "Near person takes 8"),
            ("camera_motion", 285, "AFTER: far person gets 168"),
        ],
    ),
    (
        "3_bad_guess_at_the_edge", 27, [228], [229],
        [
            ("camera_motion", 574, "BEFORE: ID 228"),
            ("camera_motion", 582, "No good box, guess drifts"),
            ("camera_motion", 590, "AFTER: new ID 229"),
        ],
    ),
]


def scored_frames(seq, version):
    """The boxes TrackEval really scores, after it drops vehicles, reflections and so on."""
    quiet = {"PRINT_CONFIG": False}
    dataset = trackeval.datasets.MotChallenge2DBox(
        {
            "GT_FOLDER": str(LABELS),
            "TRACKERS_FOLDER": str(ROOT / "outputs" / "results"),
            "TRACKERS_TO_EVAL": [version],
            "SEQ_INFO": {seq: None},
            "SKIP_SPLIT_FOL": True,
            **quiet,
        }
    )
    raw = dataset.get_raw_seq_data(version, seq)
    data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
    for t in range(raw["num_timesteps"]):  # TrackEval renumbers IDs; undo that
        for side in ("gt", "tracker"):
            kept, every = data[f"{side}_dets"][t], raw[f"{side}_dets"][t]
            rows = [int(np.flatnonzero((every == box).all(axis=1))[0]) for box in kept]
            data[f"{side}_ids"][t] = raw[f"{side}_ids"][t][rows].astype(int)
    return data


def find_switches(data):
    """Same rule as TrackEval's CLEAR metric. One dict per switch."""
    last, previous, switches = {}, {}, []  # person -> (frame, track ID, box)
    for t in range(data["num_timesteps"]):
        people, tracks = data["gt_ids"][t], data["tracker_ids"][t]
        if len(people) == 0 or len(tracks) == 0:
            continue
        overlap = data["similarity_scores"][t]
        same = np.array([[previous.get(p) == k for k in tracks] for p in people])
        value = np.where(overlap >= 0.5 - 1e-9, 1000 * same + overlap, 0)
        previous = {}
        for r, c in zip(*linear_sum_assignment(-value)):
            if value[r, c] <= 0:
                continue
            p, k = int(people[r]), int(tracks[c])
            if p in last and last[p][1] != k:
                switches.append(
                    {"person": p, "frame": t + 1, "new": k, "old": last[p][1], "seen": last[p][0]}
                )
            previous[p] = k
            last[p] = (t + 1, k)
    return switches


def snapshots(warps, frames):
    """{frame: {track ID: (box, seconds missing)}}, including tracks that are missing."""
    det, dt = load_detections(SEQ), 1 / sequence_info(SEQ)[1]
    tracker, saved = Tracker() if warps is None else CameraMotionTracker(), {}
    for frame in range(1, max(frames) + 1):
        d = det[det[:, 0] == frame]
        boxes = np.hstack([d[:, 2:4], d[:, 2:4] + d[:, 4:6]])
        tracker.update(boxes, d[:, 6], dt, *(() if warps is None else (warps[frame - 1],)))
        if frame in frames:
            saved[frame] = {t.id: (t.box, t.lost_s) for t in tracker.tracks}
    return saved


def draw_panel(image, person_box, tracks, orange, blue, caption):
    """Crop around the person. Solid box: matched. Thin yellow box: only a guess."""
    image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    zoom = image.shape[1] / 1920  # boxes are in label pixels
    height, width = 480, 640
    centre = (person_box[:2] + person_box[2:]) / 2 * zoom
    left = int(np.clip(centre[0] - width / 2, 0, image.shape[1] - width))
    top = int(np.clip(centre[1] - height / 2, 0, image.shape[0] - height))
    panel = image[top : top + height, left : left + width].copy()
    for track_id, (box, lost_s) in tracks.items():
        if track_id not in orange + blue:
            continue
        x1, y1, x2, y2 = (box * zoom - [left, top, left, top]).astype(int)
        colour = YELLOW if lost_s else BLUE if track_id in blue else ORANGE
        cv2.rectangle(panel, (x1, y1), (x2, y2), colour, 1 if lost_s else 3)
        text = f"{track_id} guess" if lost_s else str(track_id)
        at = (int(np.clip(x1, 4, width - 130)), y2 + 24 if lost_s else max(y1 - 8, 60))
        cv2.putText(panel, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(panel, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    panel[:36] = 0
    cv2.putText(panel, caption, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    return cv2.copyMakeBorder(panel, 0, 0, 3, 3, cv2.BORDER_CONSTANT, value=WHITE)


def draw_pictures(warps):
    panels = [panel for picture in PICTURES for panel in picture[4]]
    states = {
        version: snapshots(w, {f for v, f, _ in panels if v == version})
        for version, w in [("baseline", None), ("camera_motion", warps)]
    }
    wanted, images = {f for _, f, _ in panels}, {}
    video = cv2.VideoCapture(str(ROOT / "data" / "videos" / f"{SEQ}-raw.webm"))
    for frame in range(1, max(wanted) + 1):
        ok, image = video.read()
        if not ok:
            raise RuntimeError(f"{SEQ}: video ended at frame {frame}")
        if frame in wanted:
            images[frame] = image
    gt = np.loadtxt(LABELS / SEQ / "gt" / "gt.txt", delimiter=",")
    folder = ROOT / "docs" / "id_switches"
    folder.mkdir(parents=True, exist_ok=True)
    for name, person, orange, blue, parts in PICTURES:
        row = []
        for version, frame, caption in parts:
            x, y, w, h = gt[(gt[:, 0] == frame) & (gt[:, 1] == person)][0, 2:6]
            box = np.array([x, y, x + w, y + h])
            tracks = states[version][frame]
            row.append(draw_panel(images[frame], box, tracks, orange, blue, caption))
        cv2.imwrite(str(folder / f"{name}.jpg"), np.hstack(row), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    warps = camera_warps(SEQ)
    draw_pictures(warps)
    for version, w in [("baseline", None), ("camera_motion", warps)]:
        trace = []
        track_sequence(SEQ, Settings(), trace, w)
        switches = find_switches(scored_frames(SEQ, version))
        gt = np.loadtxt(LABELS / SEQ / "gt" / "gt.txt", delimiter=",")
        print(f"\n{version}: {len(switches)} switches")
        for s in switches:
            box = gt[(gt[:, 0] == s["frame"]) & (gt[:, 1] == s["person"])][0]
            born = next(e["frame"] for e in trace if s["new"] in e["started"])
            misses = {
                e["frame"]: dict(e["missed"])[s["old"]]
                for e in trace[s["seen"] - 1 : s["frame"]]
                if s["old"] in dict(e["missed"])
            }
            ended = next((e["frame"] for e in trace if s["old"] in e["removed"]), None)
            first = min(misses.items(), default=None)
            print(
                f"person {s['person']:3d}  ID {s['old']} (last frame {s['seen']}) -> {s['new']} "
                f"(frame {s['frame']}, born {born})  old missed first at {first}, ended {ended}  "
                f"height {box[5]:.0f} visible {box[8]:.2f}"
            )


if __name__ == "__main__":
    main()
