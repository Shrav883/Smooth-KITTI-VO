# src/vo/io_kitti.py
import os
from typing import List, Tuple
import cv2
import yaml
import numpy as np

from .frame import Frame
from .camera import PinholeCamera


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def make_camera_from_config(cfg: dict) -> PinholeCamera:
    cam_cfg = cfg["camera"]
    return PinholeCamera(
        fx=cam_cfg["fx"],
        fy=cam_cfg["fy"],
        cx=cam_cfg["cx"],
        cy=cam_cfg["cy"],
    )


def load_kitti_sequence(cfg: dict) -> Tuple[List[Frame], PinholeCamera]:
    """
    Load KITTI images for the given sequence into Frame objects.
    """
    data_root = cfg["data_root"]
    image_dir_rel = cfg["image_dir"]
    image_dir = os.path.join(data_root, image_dir_rel)

    cam = make_camera_from_config(cfg)
    K = cam.K()

    # KITTI images are indexed 000000.png, 000001.png, ...
    image_files = sorted([
        f for f in os.listdir(image_dir)
        if f.endswith(".png") or f.endswith(".jpg")
    ])

    frames: List[Frame] = []
    for idx, fname in enumerate(image_files):
        img_path = os.path.join(image_dir, fname)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[WARN] Failed to read {img_path}")
            continue
        frame = Frame(idx=idx, image=img, timestamp=float(idx), K=K)
        frames.append(frame)

    print(f"[INFO] Loaded {len(frames)} frames from {image_dir}")
    return frames, cam
