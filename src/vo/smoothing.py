import numpy as np

def smooth_trajectory_simple(poses_raw, alpha=0.3):
    """
    Simple motion smoothing for 4x4 pose matrices.

    The method smooths:
      - translation using exponential moving average
      - rotation using weighted averaging + re-orthonormalization

    This avoids complex mathematical operations and provides a clean,
    stable smoothed trajectory suitable for monocular VO.
    """

    N = len(poses_raw)
    if N == 0:
        return poses_raw

    poses_smooth = [poses_raw[0].copy()]

    for i in range(1, N):
        T_prev = poses_smooth[-1]
        T_curr = poses_raw[i]

        # Extract rotations and translations
        R_prev = T_prev[:3, :3]
        t_prev = T_prev[:3, 3]

        R_curr = T_curr[:3, :3]
        t_curr = T_curr[:3, 3]

        # --- Smooth translation (EMA) ---
        t_smooth = (1 - alpha) * t_prev + alpha * t_curr

        # --- Smooth rotation by interpolation ---
        R_tmp = (1 - alpha) * R_prev + alpha * R_curr

        # Re-orthonormalize using SVD
        U, _, Vt = np.linalg.svd(R_tmp)
        R_smooth = U @ Vt

        # Build smoothed SE(3)
        T_smooth = np.eye(4)
        T_smooth[:3, :3] = R_smooth
        T_smooth[:3, 3] = t_smooth

        poses_smooth.append(T_smooth)

    return poses_smooth
