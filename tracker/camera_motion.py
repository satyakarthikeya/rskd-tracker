"""Estimate how the camera moved between two frames.

Follow corner points on the background from the previous frame to this one, then
find the single shift + rotation + zoom that explains most of them. RANSAC
ignores points that disagree, such as those on people we failed to mask out.
"""
import cv2
import numpy as np

STILL = np.eye(2, 3)
MIN_POINTS = 12  # with fewer agreeing points, do not trust the estimate


class CameraMotion:
    def __init__(self, width=960):
        self.width = width  # frames are shrunk to this width for speed
        self.previous = None

    def update(self, image, people=()):
        """Returns a 2x3 matrix taking last frame's pixels to this frame's.

        people: [x1, y1, x2, y2] boxes in THIS image, ignored when following points.
        """
        scale = min(1.0, self.width / image.shape[1])
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        background = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in (np.reshape(people, (-1, 4)) * scale).astype(int):
            background[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)] = 0
        points = cv2.goodFeaturesToTrack(gray, 400, 0.01, 8, mask=background)

        previous, self.previous = self.previous, (gray, points)
        if previous is None or previous[0].shape != gray.shape:
            return STILL.copy()
        return self._estimate(*previous, gray, scale)

    @staticmethod
    def _estimate(old_gray, old_points, gray, scale):
        if old_points is None or len(old_points) < MIN_POINTS:
            return STILL.copy()
        new_points, found, _ = cv2.calcOpticalFlowPyrLK(old_gray, gray, old_points, None)
        found = found.ravel() == 1
        if found.sum() < MIN_POINTS:
            return STILL.copy()
        warp, inliers = cv2.estimateAffinePartial2D(
            old_points[found], new_points[found], ransacReprojThreshold=2.0
        )
        if warp is None or inliers.sum() < MIN_POINTS:
            return STILL.copy()
        warp[:, 2] /= scale  # only the shift depends on image size
        return warp
