# tests/test_geometry.py
import numpy as np
from vo.geometry import se3_identity


def test_se3_identity():
    T = se3_identity()
    assert T.shape == (4, 4)
    assert np.allclose(T, np.eye(4))
