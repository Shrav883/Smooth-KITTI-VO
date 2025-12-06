# src/vo/camera.py
from dataclasses import dataclass
import numpy as np


@dataclass
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float

    def K(self) -> np.ndarray:
        """Return 3x3 intrinsic matrix."""
        return np.array([
            [self.fx, 0.0,     self.cx],
            [0.0,     self.fy, self.cy],
            [0.0,     0.0,     1.0]
        ], dtype=float)

    def project(self, X_cam: np.ndarray) -> np.ndarray:
        """
        Project 3D points in camera coordinates (N,3) -> pixel coords (N,2).
        """
        X = X_cam[:, 0]
        Y = X_cam[:, 1]
        Z = X_cam[:, 2] + 1e-8  # avoid divide-by-zero
        u = self.fx * (X / Z) + self.cx
        v = self.fy * (Y / Z) + self.cy
        return np.stack([u, v], axis=-1)
