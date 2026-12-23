"""The improvement: the base tracker plus camera motion correction.

The base tracker (tracker.py, kalman.py) knows nothing about this file. Here we
only move its remembered boxes by the camera's own motion, then let it run as usual.
"""
import numpy as np

from .tracker import Tracker


class CameraMotionTracker(Tracker):
    def update(self, boxes, scores, dt, warp):
        """Like Tracker.update, plus warp: the 2x3 matrix from CameraMotion.update."""
        for track in self.tracks:
            move_camera(track.kalman, warp)
        return super().update(boxes, scores, dt)


def move_camera(kalman, warp):
    """Move one Kalman state by the camera's motion. warp is [A | t]."""
    A, t = warp[:, :2], warp[:, 2]
    zoom = np.sqrt(abs(np.linalg.det(A)))
    T = np.zeros((8, 8))
    T[0:2, 0:2] = T[4:6, 4:6] = A  # centre and its speed rotate and zoom
    T[2:4, 2:4] = T[6:8, 6:8] = zoom * np.eye(2)  # size only zooms
    kalman.x = T @ kalman.x
    kalman.x[:2] += t
    kalman.P = T @ kalman.P @ T.T
