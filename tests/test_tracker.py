import numpy as np
import pytest

from tracker.association import iou_matrix, match
from tracker.tracker import Settings, Tracker

DT = 1 / 30


def box(x, y=100, w=40, h=100):
    return [x, y, x + w, y + h]


def run(tracker, frames, dt=DT):
    """frames is a list of box lists; returns the set of IDs shown per frame."""
    return [{t[0] for t in tracker.update(b, [1.0] * len(b), dt)} for b in frames]


def test_iou_known_values():
    iou = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(iou, [[1, 1 / 3, 0]])


def test_match_takes_best_total_not_greedy_best():
    # Greedy would take 0.9 first and leave row 1 with nothing.
    pairs, missed, new = match(np.array([[0.9, 0.8], [0.8, 0.0]]), 0.3)
    assert sorted(pairs) == [(0, 1), (1, 0)] and not missed and not new


def test_match_never_accepts_pairs_below_the_gate():
    pairs, missed, new = match(np.array([[0.2, 0.1]]), 0.3)
    assert pairs == [] and missed == [0] and new == [0, 1]


@pytest.mark.parametrize("fps", [14, 30])
def test_short_gap_keeps_id_and_long_gap_does_not(fps):
    def ids_after_gap(gap_s):
        speed, dt = 60, 1 / fps
        n1, gap = fps, round(gap_s * fps)
        frames = [
            [] if n1 <= i < n1 + gap else [box(100 + speed * i * dt)] for i in range(2 * n1 + gap)
        ]
        shown = run(Tracker(Settings(max_lost_s=1.0)), frames, dt)
        assert all(not s for s in shown[n1 : n1 + gap])  # nothing drawn while hidden
        return shown[n1 - 1], shown[-1]

    before, after = ids_after_gap(0.5)
    assert before == after and len(before) == 1
    before, after = ids_after_gap(2.0)
    assert len(before) == len(after) == 1 and before != after


def test_two_targets_crossing_keep_their_ids():
    tracker = Tracker()
    left, right = {}, {}
    for i in range(90):
        a, b = box(100 + 4 * i, y=100), box(460 - 4 * i, y=130)
        for tid, bx, _ in tracker.update([a, b], [1, 1], DT):
            (left if abs(bx[1] - 100) < abs(bx[1] - 130) else right).setdefault(tid, 0)
    assert len(left) == len(right) == 1 and set(left) != set(right)


def test_one_frame_false_alarm_is_never_shown():
    shown = run(Tracker(), [[box(100)]] + [[]] * 5)
    assert shown == [set()] * 6


def test_empty_and_invalid_input():
    tracker = Tracker()
    assert tracker.update([], [], DT) == []
    assert tracker.update([[10, 10, 10, 50]], [1.0], DT) == []  # zero width
    assert tracker.tracks == []


def test_each_tracker_numbers_from_one():
    for _ in range(2):
        assert run(Tracker(), [[box(100)]] * 10)[-1] == {1}
