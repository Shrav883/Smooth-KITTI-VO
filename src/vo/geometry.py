# src/vo/geometry.py
import numpy as np
import cv2


def se3_identity() -> np.ndarray:
    """Return 4x4 identity pose."""
    return np.eye(4, dtype=float)


def build_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Build a 4x4 SE(3) matrix from rotation R (3x3) and translation t (3,).
    """
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t.reshape(3)
    return T


def estimate_motion_from_matches(kps1, kps2, matches, K: np.ndarray,
                                 ransac_thresh: float = 1.0):
    """
    Given keypoints in frame 1 and 2, and good matches, estimate relative motion
    using Essential matrix + recoverPose.

    Returns:
        R (3x3), t (3,), mask (inlier mask)
        or (None, None, None) if estimation fails.
    """
    if len(matches) < 8:
        # Need at least 8 points for 8-point algorithm
        return None, None, None

    pts1 = np.float32([kps1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kps2[m.trainIdx].pt for m in matches])

    # Essential matrix with RANSAC
    E, mask = cv2.findEssentialMat(
        pts1, pts2, K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=ransac_thresh
    )
    if E is None:
        return None, None, None

    # Recover relative pose
    _, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, K)
    # t is up to scale (monocular), we just keep direction
    t = t.squeeze()  # (3,1) -> (3,)

    return R, t, mask_pose


# ========= SE(3) utilities for smoothing / pose-graph ==========

def skew(w: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix from a 3-vector."""
    return np.array([
        [0,      -w[2],  w[1]],
        [w[2],   0,     -w[0]],
        [-w[1],  w[0],   0   ]
    ], dtype=float)


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Exponential map from so(3) to SO(3)."""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)

    k = w / theta
    K = skew(k)
    return (
        np.eye(3)
        + np.sin(theta) * K
        + (1 - np.cos(theta)) * (K @ K)
    )


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map from SO(3) to so(3) (3-vector)."""
    # Clamp trace to valid range [-1, 3] to avoid numerical issues
    tr = np.clip(np.trace(R), -1.0, 3.0)
    cos_theta = (tr - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    if theta < 1e-12:
        return np.zeros(3)

    w = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ]) / (2 * np.sin(theta)) * theta
    return w


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """
    Exponential map from se(3) (6-vector) to SE(3) (4x4).
    xi = [w_x, w_y, w_z, v_x, v_y, v_z]
    """
    w = xi[:3]
    v = xi[3:]

    R = so3_exp(w)

    theta = np.linalg.norm(w)
    if theta < 1e-12:
        V = np.eye(3)
    else:
        K = skew(w / theta)
        theta2 = theta * theta
        V = (
            np.eye(3)
            + (1 - np.cos(theta)) / theta2 * K
            + (theta - np.sin(theta)) / (theta2 * theta) * (K @ K)
        )

    t = V @ v

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    """
    Logarithm map from SE(3) (4x4) to se(3) (6-vector).
    Returns xi = [w_x, w_y, w_z, v_x, v_y, v_z].
    """
    R = T[:3, :3]
    t = T[:3, 3]

    w = so3_log(R)
    theta = np.linalg.norm(w)

    if theta < 1e-12:
        V_inv = np.eye(3)
    else:
        K = skew(w / theta)
        theta2 = theta * theta
        V_inv = (
            np.eye(3)
            - 0.5 * K
            + (1.0 / theta2 - (1 + np.cos(theta)) / (2 * theta * np.sin(theta))) * (K @ K)
        )

    v = V_inv @ t
    return np.concatenate([w, v])
