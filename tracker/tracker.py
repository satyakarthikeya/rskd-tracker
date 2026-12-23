"""Multi-object tracker: predict, score pairs, match, start and end tracks.

Life of a track:
    tentative -> confirmed   once it has been matched for `confirm_s` seconds
    tentative -> removed     on its first miss (probably a false detection)
    confirmed -> removed     after `max_lost_s` seconds without a match
A confirmed track that is missing keeps its ID and keeps being predicted, but is
not output until a detection matches it again.
"""
from dataclasses import dataclass

import numpy as np

from .association import iou_matrix, match
from .kalman import BoxKalman


@dataclass(frozen=True)
class Settings:
    """All times are in seconds, so they mean the same at any frame rate.

    Defaults chosen by scripts/tune.py; see results/tuning_baseline.csv.
    """

    min_score: float = 0.7  # ignore weaker detections
    min_iou: float = 0.2  # least overlap that can count as the same target
    confirm_s: float = 0.1  # how long a new track must survive to be shown
    max_lost_s: float = 2.0  # how long a missing track keeps its ID


class Track:
    def __init__(self, track_id, box, score):
        self.id = track_id
        self.kalman = BoxKalman(to_centre(box))
        self.score = score
        self.age_s = 0.0
        self.lost_s = 0.0
        self.confirmed = False

    @property
    def box(self):
        cx, cy, w, h = self.kalman.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def to_centre(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


class Tracker:
    def __init__(self, settings=Settings(), trace=None):
        """Pass a list as `trace` to record every decision for debugging."""
        self.settings = settings
        self.trace = trace
        self.tracks = []
        self.next_id = 1
        self.frame = 0

    def update(self, boxes, scores, dt, warp=None):
        """Process one frame. Call it for empty frames too, so lost tracks age.

        boxes: N x 4 [x1, y1, x2, y2]; scores: N; dt: seconds since the last frame.
        warp: optional 2x3 camera motion since the last frame (see camera_motion.py).
        Returns the visible confirmed tracks as [(id, box, score), ...].
        """
        s = self.settings
        self.frame += 1
        boxes = np.reshape(np.asarray(boxes, dtype=float), (-1, 4))
        scores = np.reshape(np.asarray(scores, dtype=float), -1)
        good = (scores >= s.min_score) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        boxes, scores = boxes[good], scores[good]

        # 1. Predict where each target should be now.
        for track in self.tracks:
            track.kalman.predict(dt)
            if warp is not None:
                track.kalman.move_camera(warp)
            track.age_s += dt
            track.lost_s += dt

        # 2. Score every track against every detection, then match.
        iou = iou_matrix([t.box for t in self.tracks], boxes)
        pairs, missed, new = match(iou, s.min_iou)
        for row, col in pairs:
            track = self.tracks[row]
            track.kalman.update(to_centre(boxes[col]))
            track.score = scores[col]
            track.lost_s = 0.0
            track.confirmed |= track.age_s >= s.confirm_s - 1e-9

        # 3. End tracks: tentative ones at once, confirmed ones after max_lost_s.
        dead = [
            self.tracks[row]
            for row in missed
            if not self.tracks[row].confirmed or self.tracks[row].lost_s > s.max_lost_s + 1e-9
        ]
        if self.trace is not None:
            self._record(iou, pairs, missed, dead, len(new))
        self.tracks = [t for t in self.tracks if t not in dead]

        # 4. Start a track for every detection nobody claimed.
        for col in new:
            track = Track(self.next_id, boxes[col], scores[col])
            track.confirmed = s.confirm_s <= 0
            self.tracks.append(track)
            self.next_id += 1

        return [
            (t.id, t.box, float(t.score)) for t in self.tracks if t.confirmed and t.lost_s == 0
        ]

    def _record(self, iou, pairs, missed, dead, n_new):
        ids = [t.id for t in self.tracks]
        self.trace.append(
            {
                "frame": self.frame,
                "matched": [(ids[r], c, round(float(iou[r, c]), 3)) for r, c in pairs],
                # For each miss, the best overlap it had: near min_iou means a close call.
                "missed": [
                    (ids[r], round(float(iou[r].max()), 3) if iou.shape[1] else 0.0)
                    for r in missed
                ],
                "removed": [t.id for t in dead],
                "started": list(range(self.next_id, self.next_id + n_new)),
            }
        )
