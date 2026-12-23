import cv2
import numpy as np

from tracker.camera_motion import CameraMotion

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
