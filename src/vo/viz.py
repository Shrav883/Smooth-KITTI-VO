# src/vo/viz.py
import os
from typing import List
import numpy as np
import matplotlib.pyplot as plt


def plot_trajectory_2d(poses: List[np.ndarray],
                       title: str = "Trajectory",
                       out_path: str = None) -> None:
    """
    Plot a simple 2D top-down trajectory using X-Z plane.
    poses: list of 4x4 SE(3) matrices.
    """
    if len(poses) == 0:
        print("[WARN] No poses to plot.")
        return

    xs = []
    zs = []
    for T in poses:
        t = T[:3, 3]
        xs.append(t[0])
        zs.append(t[2])

    plt.figure()
    plt.plot(xs, zs, marker='.')
    plt.xlabel("X [m]")
    plt.ylabel("Z [m]")
    plt.title(title)
    plt.axis('equal')
    plt.grid(True)

    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"[INFO] Saved trajectory plot to {out_path}")
    else:
        plt.show()
