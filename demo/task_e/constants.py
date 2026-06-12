"""
Scene constants for ATEC 2026 Task E.
All positions confirmed from debug output on 2026-06-09.
"""
import numpy as np

# ── Detection mode ────────────────────────────────────────────────────────────
# "sim_state" : ground-truth from env.scene (best for competition simulator)
# "depth"     : depth segmentation (sim, no env needed)
# "real"      : YOLOv8 COCO (real-world deployment)
DETECTION_MODE = "sim_state"

# ── Object classes ────────────────────────────────────────────────────────────
OBJECT_CLASSES = ["banana", "mustard bottle", "sugar box"]
YOLO_CONF      = 0.10   # lower threshold for synthetic images

# ── Scene geometry (all in world metres, confirmed from debug) ────────────────
ROBOT_BASE = np.array([1.4043, 0.0000, 0.8266])
EE_HOME    = np.array([1.2128, 0.0000, 1.0517])
BASKET_POS = np.array([1.0800, -0.3000, 0.9066])

# Gripper: open = [0,0] action, close = [0.07,-0.07] action
GRIPPER_OPEN  = np.array([0.00,  0.00])
GRIPPER_CLOSE = np.array([0.07, -0.07])

# Home obs joint positions (at action=0)
HOME_JOINTS = np.array([0.0, -1.2, 1.5, 0.0, -1.2, 0.0, -0.035, 0.035])

# Horizontal reach and height at home
HOME_REACH  = 0.1915   # sqrt((1.2128-1.4043)^2) in XY
HOME_HEIGHT = 0.2251   # EE_HOME_z - ROBOT_BASE_z

# ── Camera intrinsics (approximate, 480×640 video_rgb) ───────────────────────
CAM_FX = 480.0
CAM_FY = 480.0
CAM_CX = 320.0
CAM_CY = 240.0