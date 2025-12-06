# src/vo/frame.py
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Frame:
    idx: int
    image: np.ndarray       # grayscale image
    timestamp: float = 0.0
    K: np.ndarray = None
    keypoints: any = field(default=None)
    descriptors: any = field(default=None)
    pose: np.ndarray = field(default=None)  # 4x4 SE3 matrix
