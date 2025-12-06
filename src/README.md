# Smooth-KITTI-VO
### Lightweight Monocular Visual Odometry with Simple Motion Smoothing

Smooth-KITTI-VO is a modular visual odometry system implemented in Python for the KITTI Odometry dataset.  
The system extracts ORB features, matches them across frames, estimates camera motion using the Essential matrix, and builds a global camera trajectory. A lightweight motion smoother is applied to reduce jitter and produce a cleaner trajectory.

This project was developed for CS 4331 — Computer Vision (Fall 2025).

---

# 📂 Project Structure

```
Final_Project_CS4331/
│
├── src/
│   └── vo/
│       ├── __init__.py
│       ├── camera.py
│       ├── frame.py
│       ├── feature.py          # ORB keypoints + descriptor matching
│       ├── geometry.py         # Essential matrix + pose building
│       ├── smoothing.py        # Simple rotation + translation smoothing
│       ├── io_kitti.py         # KITTI loader + calibration reader
│       └── viz.py              # 2D trajectory plotting
│
├── scripts/
│   └── run_kitti.py            # Pipeline orchestrator
│
├── configs/
│   └── kitti_07.yaml           # Config for KITTI sequence 07
│
├── results/
│   ├── traj_est.txt
│   ├── traj_smooth.txt
│   └── figs/
│       ├── traj_vo_raw.png
│       └── traj_vo_smoothed.png
│
└── README.md
```

---

# 🛠 Installation

### 1. Create and activate a virtual environment

```bash
python -m venv kitti_vo_env
kitti_vo_env\Scripts\activate   # Windows
```

### 2. Install dependencies

```bash
pip install numpy opencv-python matplotlib pyyaml scipy
```

---

# 📥 Preparing the KITTI Dataset

Download KITTI Odometry sequence 07 from:

https://www.cvlibs.net/datasets/kitti/eval_odometry.php

Place the folder like this:

```
Final_Project_CS4331/
    07/
        image_0/
        calib.txt
```

Your YAML config should reference it:

```yaml
data_root: "C:/Users/shrav/Desktop/Final_Project_CS4331"
image_dir: "07/image_0"
calib_file: "07/calib.txt"
```

---

# ▶ Running the System

From the project root:

```bash
python scripts/run_kitti.py --config configs/kitti_07.yaml
```

This will:

1. Load the images + calibration  
2. Detect ORB features  
3. Match descriptors  
4. Estimate motion using the Essential matrix  
5. Chain camera poses  
6. Apply simple motion smoothing  
7. Save and plot results  

---

# 📈 Outputs

### Trajectories
- `results/traj_est.txt` — raw estimated poses  
- `results/traj_smooth.txt` — smoothed poses  

### Plots
- `results/figs/traj_vo_raw.png`  
- `results/figs/traj_vo_smoothed.png`  

### Example raw vs smoothed trajectories for sequence 07:

```markdown
Raw Trajectory, alpha = 1.0 

![Raw Trajectory](results/figs/traj_vo_raw.png)

Smoothed Trajectories

alpha = 0.7

![alpha = 0.7](results/figs/traj_vo_smoothed_0.7.png)

alpha = 0.5

![alpha = 0.5](results/figs/traj_vo_smoothed_0.5.png)

alpha = 0.3

![alpha = 0.3](results/figs/traj_vo_smoothed_alpha_0.3.png)
```
---

# 🤖 Motion Smoothing (Simple, No Advanced Math)

This project uses a very straightforward smoothing method:

### Translation smoothing:
\[
\tilde{t}_i = (1 - \alpha)t_{i-1} + \alpha t_i
\]

### Rotation smoothing:
- Blend rotation matrices  
- Re-orthonormalize using SVD to keep them valid  

This reduces jitter without requiring Lie algebra, SE(3) math, bundle adjustment, or pose graph optimization.

---

# ⚙ YAML Parameters

```yaml
smoothing:
  enable: true
  alpha: 0.3     # Lower = smoother, Higher = closer to raw
```

---
## References

1. ORB-SLAM3
C. Campos, J. Montiel, J. Tardós, and J. Mur-Artal, “ORB-SLAM3: An accurate open-source library for visual, visual–inertial, and multi-map SLAM,” IEEE Transactions on Robotics, vol. 37, no. 6, pp. 1874–1890, Dec. 2021.

2. NICE-SLAM
Z. Liu, M. Zhang, Y. Dai, S. Hong, L. Agapito, and T. Chen,
“NICE-SLAM: Neural implicit scalable encoding for SLAM,”
in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Jun. 2022, pp. 12786–12796.

3. Shadows Can Be Dangerous
L. Krähenbühl, M. R. S. Lyu, and F. A. Guerrero,
“Shadows can be dangerous: Stealthy and robust adversarial attacks on monocular depth estimation,”
in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), Jun. 2021, pp. 1531–1541.

4. KITTI Odometry Dataset
A. Geiger, P. Lenz, and R. Urtasun,
“Are we ready for autonomous driving? The KITTI vision benchmark suite,”
in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2012, pp. 3354–3361.
