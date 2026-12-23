"""Constant-velocity Kalman filter for one box.

State x = [cx, cy, w, h, vx, vy, vw, vh]: box centre and size in pixels, and
how fast each changes in pixels per SECOND. Noise grows with box height, because
a person near the camera moves more pixels than one far away.
"""
import numpy as np

H = np.eye(4, 8)  # we measure the first four state values: cx, cy, w, h


class BoxKalman:
    def __init__(self, z, measure_std=0.05, accel_std=1.0, start_speed_std=1.0):
        """z is the first measured box as [cx, cy, w, h]."""
        self.measure_std = measure_std  # detector error, in box heights
        self.accel_std = accel_std  # unexpected acceleration, box heights / s^2
        height = z[3]
        self.x = np.r_[z, np.zeros(4)].astype(float)
        self.P = np.diag(
            np.r_[np.full(4, measure_std * height), np.full(4, start_speed_std * height)] ** 2
        )

    def predict(self, dt):
        """Move the box forward dt seconds and grow the uncertainty."""
        F = np.eye(8)
        F[:4, 4:] = dt * np.eye(4)
        # Random acceleration a over dt shifts position by a*dt^2/2 and speed by a*dt.
        G = np.vstack([0.5 * dt**2 * np.eye(4), dt * np.eye(4)])
        accel = self.accel_std * max(self.x[3], 1.0)
        self.x = F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)  # a box cannot shrink below a pixel
        self.P = F @ self.P @ F.T + accel**2 * G @ G.T

    def move_camera(self, warp):
        """Shift the state by the camera's own motion. warp is a 2x3 matrix [A | t]."""
        A, t = warp[:, :2], warp[:, 2]
        zoom = np.sqrt(abs(np.linalg.det(A)))
        T = np.zeros((8, 8))
        T[0:2, 0:2] = T[4:6, 4:6] = A  # centre and its speed rotate and zoom
        T[2:4, 2:4] = T[6:8, 6:8] = zoom * np.eye(2)  # size only zooms
        self.x = T @ self.x
        self.x[:2] += t
        self.P = T @ self.P @ T.T

    def update(self, z):
        """Blend in a measured box, trusting whichever is less uncertain."""
        R = np.eye(4) * (self.measure_std * max(z[3], 1.0)) ** 2
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(8) - K @ H) @ self.P
        self.P = 0.5 * (self.P + self.P.T)  # keep it symmetric despite rounding
