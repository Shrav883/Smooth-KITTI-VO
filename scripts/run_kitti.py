# scripts/run_kitti.py
import os
import sys
import argparse
import numpy as np


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
SRC_ROOT = os.path.join(PROJECT_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from vo.smoothing import smooth_trajectory_simple


from vo.io_kitti import load_config, load_kitti_sequence
from vo.feature import create_orb_detector, detect_and_describe, match_descriptors
from vo.geometry import se3_identity, build_se3, estimate_motion_from_matches
from vo.viz import plot_trajectory_2d


def run_vo(frames, K: np.ndarray, max_frames: int = None):
    """
    Very simple monocular VO:
    - ORB features
    - Match between consecutive frames
    - Essential matrix + recoverPose
    - Pose chaining
    """
    if max_frames is not None:
        frames = frames[:max_frames]

    print(f"[INFO] Running VO on {len(frames)} frames")

    orb = create_orb_detector()

    # Detect features in first frame
    first_frame = frames[0]
    kp_prev, des_prev = detect_and_describe(orb, first_frame.image)
    first_frame.keypoints = kp_prev
    first_frame.descriptors = des_prev

    # Initialize global pose list
    poses = []
    T_curr = se3_identity()
    poses.append(T_curr.copy())

    for i in range(1, len(frames)):
        frame = frames[i]

        # Detect features in current frame
        kp_curr, des_curr = detect_and_describe(orb, frame.image)
        frame.keypoints = kp_curr
        frame.descriptors = des_curr

        # Match descriptors
        matches = match_descriptors(des_prev, des_curr, ratio=0.75)
        print(f"[DEBUG] Frame {i-1}->{i}: {len(matches)} matches")

        if len(matches) < 8:
            print(f"[WARN] Not enough matches between {i-1} and {i}, copying pose")
            poses.append(T_curr.copy())
            # Do not update kp_prev/des_prev, or do a soft update
            continue

        # Estimate relative motion
        R, t, mask_pose = estimate_motion_from_matches(
            kp_prev, kp_curr, matches, K
        )

        if R is None:
            print(f"[WARN] Motion estimation failed for {i-1}->{i}, copying pose")
            poses.append(T_curr.copy())
        else:
            # Build relative transform (from frame i-1 to i)
            T_rel = build_se3(R, t)

            # Chain global pose: T_i = T_{i-1} * T_rel
            T_curr = T_curr @ T_rel
            poses.append(T_curr.copy())

        # Update previous frame features
        kp_prev, des_prev = kp_curr, des_curr

    return poses


def main():
    parser = argparse.ArgumentParser(description="Run KITTI VO pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(PROJECT_ROOT, "configs", "kitti_07.yaml"),
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    frames, cam = load_kitti_sequence(cfg)
    K = cam.K()

    max_frames = cfg.get("vo", {}).get("max_frames", None)

    poses = run_vo(frames, K, max_frames=max_frames)
    
    # Save raw trajectory
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    traj_path = os.path.join(results_dir, "traj_est.txt")
    with open(traj_path, "w") as f_out:
        for T in poses:
            line = " ".join([f"{v:.6f}" for v in T.reshape(-1)])
            f_out.write(line + "\n")
    print(f"[INFO] Saved traj_est to {traj_path}")

    fig_dir = os.path.join(results_dir, "figs")
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, "traj_vo_raw.png")
    plot_trajectory_2d(poses, title="Raw VO Trajectory", out_path=fig_path)

    # --- Smoothing ---
    s_cfg = cfg.get("smoothing", {})
    if s_cfg.get("enable", False):
        alpha = s_cfg.get("alpha", 0.3)
        print(f"[INFO] Running SE3 exponential smoothing (alpha={alpha})...")
        poses_smooth = smooth_trajectory_simple(poses, alpha=alpha)

        # Save smoothed trajectory
        traj_smooth_path = os.path.join(results_dir, "traj_smooth.txt")
        with open(traj_smooth_path, "w") as f_out:
            for T in poses_smooth:
                line = " ".join([f"{v:.6f}" for v in T.reshape(-1)])
                f_out.write(line + "\n")
        print(f"[INFO] Saved traj_smooth to {traj_smooth_path}")

        fig_path_smooth = os.path.join(fig_dir, "traj_vo_smoothing_0.1.png")
        plot_trajectory_2d(
            poses_smooth,
            title="Smoothed VO Trajectory",
            out_path=fig_path_smooth,
        )


    # Save estimated trajectory
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    traj_path = os.path.join(results_dir, "traj_est.txt")
    with open(traj_path, "w") as f_out:
        for T in poses:
            line = " ".join([f"{v:.6f}" for v in T.reshape(-1)])
            f_out.write(line + "\n")
    print(f"[INFO] Saved traj_est to {traj_path}")

    # Plot
    fig_dir = os.path.join(results_dir, "figs")
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, "traj_vo_raw.png")
    plot_trajectory_2d(poses, title="Raw VO Trajectory", out_path=fig_path)


if __name__ == "__main__":
    main()
