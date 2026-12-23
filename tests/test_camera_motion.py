import cv2
import numpy as np

from tracker.camera_motion import CameraMotion
from tracker.camera_tracker import CameraMotionTracker
from tracker.tracker import Tracker

DT = 1 / 30


def textured_image():
    noise = np.random.default_rng(0).integers(0, 255, (54, 96), np.uint8)
    return cv2.cvtColor(cv2.resize(noise, (960, 540)), cv2.COLOR_GRAY2BGR)


def test_recovers_a_known_shift_and_zoom():
    image = textured_image()
    true = np.array([[1.01, 0, 7.0], [0, 1.01, -4.0]])
    moved = cv2.warpAffine(image, true, (960, 540))
    motion = CameraMotion()
    assert np.allclose(motion.update(image), np.eye(2, 3))
    assert np.allclose(motion.update(moved), true, atol=[0.005, 0.005, 0.7])


def test_shift_is_in_original_pixels_when_the_frame_is_shrunk():
    image = cv2.resize(textured_image(), (1920, 1080))
    moved = cv2.warpAffine(image, np.array([[1, 0, 12.0], [0, 1, 0]]), (1920, 1080))
    motion = CameraMotion()
    motion.update(image)
    assert np.allclose(motion.update(moved)[:, 2], [12, 0], atol=0.7)


def test_blank_frames_mean_no_motion():
    motion = CameraMotion()
    for _ in range(2):
        assert np.allclose(motion.update(np.zeros((540, 960, 3), np.uint8)), np.eye(2, 3))


def test_sudden_camera_jump_keeps_the_id_only_with_correction():
    def ids(corrected):
        tracker, seen = (CameraMotionTracker if corrected else Tracker)(), set()
        for i in range(40):
            x = 100 + (80 if i >= 20 else 0)  # camera jumps 80 px; the person is 40 px wide
            warp = np.array([[1, 0, 80.0 if i == 20 else 0], [0, 1, 0]])
            out = tracker.update([[x, 100, x + 40, 200]], [1], DT, *([warp] if corrected else []))
            seen |= {t[0] for t in out}
        return len(seen)

    assert ids(corrected=False) == 2
    assert ids(corrected=True) == 1
