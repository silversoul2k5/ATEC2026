"""Task E demo-collection constants.
"""

from atec_rl_lab.tasks.task_e.env_cfg import (
    BASKET_CENTER_X, BASKET_CENTER_Y,
    TABLE_CENTER_X, TABLE_CENTER_Y, TABLE_TOP_Z, TABLE_HALF_X,
    BASKET_EXCL_HALF_X, BASKET_EXCL_HALF_Y,
)

__all__ = [
    "BASKET_CENTER_X", "BASKET_CENTER_Y",
    "TABLE_CENTER_X", "TABLE_CENTER_Y", "TABLE_TOP_Z", "TABLE_HALF_X",
    "BASKET_EXCL_HALF_X", "BASKET_EXCL_HALF_Y",
    # robot
    "EE_BODY_NAME", "ARM_JOINT_NAMES", "GRIPPER_JOINT_NAMES",
    "GRIPPER_OPEN_POS", "GRIPPER_CLOSE_POS", "ACTION_SCALE",
    # state machine
    "STEPS", "STATE_ORDER", "MIN_STATE_STEPS",
    # geometry
    "PRE_GRASP_CLEARANCE", "GRASP_Z_OFFSET",
    "CARRY_Z", "BASKET_HOVER_HEIGHT", "PLACE_HEIGHT",
    "RETRACT_POS_X", "RETRACT_POS_Y",
    "DEFAULT_PLACE_QUAT_W",
    # success check
    "BASKET_IN_X", "BASKET_IN_Y",
    # spawn regions
    "OBJ_SPAWN_X_MIN", "OBJ_SPAWN_X_MAX", "OBJ_SPAWN_Z", "OBJ_SPAWN_Y_BANDS",
    "OBJ_HALF_EXTENTS", "OBJ_BBOX_MARGIN",
    # camera
    "CAM_POS", "CAM_ROT", "CAM_H", "CAM_W",
    # actuator
    "ACT_STIFFNESS", "ACT_DAMPING", "ACT_EFFORT_LIMIT", "ACT_VEL_LIMIT",
    # warm-up
    "WARMUP_STEPS", "SETTLE_STEPS",
    # grasp geometry
    "OBJECT_TYPES_BY_INDEX", "GRASP_POSE_OFFSETS", "DEFAULT_GRASP_POSE_OFFSET",
    "MAX_VISUAL_SERVO_OFFSET", "IK_MAX_JOINT_DELTA", "IK_CARRY_MAX_JOINT_DELTA",
]

# ------------------------------------------------------------------ #
# Robot
# ------------------------------------------------------------------ #
EE_BODY_NAME        = "gripper_base"
ARM_JOINT_NAMES     = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINT_NAMES = ["joint7", "joint8"]
GRIPPER_OPEN_POS    = [0.035, -0.035]   # joint7, joint8
GRIPPER_CLOSE_POS   = [-0.015,  0.015]

# Must match ActionsCfg: scale=0.5, use_default_offset=True
#   env_action = (joint_target - default_joint_pos) / ACTION_SCALE
ACTION_SCALE = 0.5

# ------------------------------------------------------------------ #
# State-machine
# ------------------------------------------------------------------ #
STEPS: dict[str, int] = {
    "INIT":          60,
    "OBSERVE":       80,
    "REFINE":        50,
    "PRE_GRASP":     60,
    "REACH":         60,
    "CLOSE":         35,
    "VERIFY_GRASP":  20,
    "LIFT":          75,
    "TRANSPORT":    150,   # increased: direct swing from above object to above basket
    "PRE_DROP":      60,   # hover precisely above basket opening before descent
    "PLACE":         60,
    "OPEN":          35,
    "LIFT_RETRACT":  50,
    "RETRACT":       60,
}
# SAFE_WAYPOINT removed: unnecessary retract that forced a large diagonal swing
STATE_ORDER = [
    "INIT", "OBSERVE", "REFINE", "PRE_GRASP", "REACH", "CLOSE",
    "VERIFY_GRASP", "LIFT", "TRANSPORT", "PRE_DROP",
    "PLACE", "OPEN", "LIFT_RETRACT", "RETRACT",
]

# A state may finish early after the arm has converged, but never before this
# dwell time. STEPS remains the hard timeout for every state.
MIN_STATE_STEPS: dict[str, int] = {
    "INIT": 15,
    "OBSERVE": 20,
    "REFINE": 20,
    "PRE_GRASP": 15,
    "REACH": 20,
    "CLOSE": 25,
    "VERIFY_GRASP": 10,
    "LIFT": 20,
    "TRANSPORT": 40,   # must converge above basket before staged descent
    "PRE_DROP": 20,    # dwell at hover height to stabilize
    "PLACE": 20,
    "OPEN": 25,
    "LIFT_RETRACT": 15,
    "RETRACT": 15,
}

# ------------------------------------------------------------------ #
# Geometry
# ------------------------------------------------------------------ #
PRE_GRASP_CLEARANCE = 0.12   # metres above object before descent
GRASP_Z_OFFSET      = 0.09   # metres: gripper approach height above object centre

CARRY_Z             = TABLE_TOP_Z + 0.40   # safe carry height (above all table objects)
BASKET_HOVER_HEIGHT = TABLE_TOP_Z + 0.28   # hover above basket rim before descent
PLACE_HEIGHT        = TABLE_TOP_Z + 0.15   # release height inside basket

RETRACT_POS_X = TABLE_CENTER_X + TABLE_HALF_X - 0.05
RETRACT_POS_Y = TABLE_CENTER_Y
DEFAULT_PLACE_QUAT_W = [0.0, 1.0, 0.0, 0.0]   # top-down orientation (w,x,y,z)

# ------------------------------------------------------------------ #
# Object spawn regions
#
#   object_1  Y ∈ [0.21, 0.28]   (top band)
#   object_2  Y ∈ [0.12, 0.19]   (middle band)
#   object_3  Y ∈ [0.03, 0.10]   (bottom band, closest to basket)
# ------------------------------------------------------------------ #
OBJ_SPAWN_X_MIN = TABLE_CENTER_X - 0.10
OBJ_SPAWN_X_MAX = TABLE_CENTER_X + 0.10
OBJ_SPAWN_Z     = TABLE_TOP_Z + 0.03

# Per-object Y-bands: {object_idx: (y_min, y_max)}
OBJ_SPAWN_Y_BANDS = {
    1: (TABLE_CENTER_Y + 0.20, TABLE_CENTER_Y + 0.25),
    2: (TABLE_CENTER_Y + 0.12, TABLE_CENTER_Y + 0.19),
    3: (TABLE_CENTER_Y + 0.03, TABLE_CENTER_Y + 0.10),
}

# Per-object 2-D bounding-box half-extents (metres, world XY plane, scale=1).
# Used for AABB overlap rejection during randomisation.
OBJ_HALF_EXTENTS: dict[int, tuple[float, float]] = {
    1: (0.050, 0.044),   # Sugar box   (half_x, half_y)
    2: (0.050, 0.030),   # Mustard bottle
    3: (0.100, 0.040),   # Banana
}
OBJ_BBOX_MARGIN = 0.015  # extra clearance between object bounding boxes

# ------------------------------------------------------------------ #
# Success / basket bounds
# ------------------------------------------------------------------ #
BASKET_IN_X = 0.20   # ± metres in X around BASKET_CENTER_X
BASKET_IN_Y = 0.11   # ± metres in Y around BASKET_CENTER_Y

# ------------------------------------------------------------------ #
# Camera (for --save_video / --save_images)
# ------------------------------------------------------------------ #
CAM_H, CAM_W = 480, 640
CAM_POS = (TABLE_CENTER_X - 1.2, TABLE_CENTER_Y, TABLE_TOP_Z + 0.8)
CAM_ROT = (0.957, 0.0, 0.290, 0.0)   # ~34° around +Y → looks forward-down

# ------------------------------------------------------------------ #
# Actuator overrides for data collection (high stiffness for fast tracking)
# ------------------------------------------------------------------ #
ACT_STIFFNESS    = 800.0
ACT_DAMPING      = 80.0
ACT_EFFORT_LIMIT = 100.0
ACT_VEL_LIMIT    = 100.0

# ------------------------------------------------------------------ #
# Warm-up / settle steps before recording starts
# ------------------------------------------------------------------ #
WARMUP_STEPS = 150
SETTLE_STEPS = 30

# ------------------------------------------------------------------ #
# Object-Specific Grasp Geometry
#
# The scene identity is fixed by Task E: object_1 is the sugar box,
# object_2 is the mustard bottle, and object_3 is the banana.
#
# GRASP_POSE_OFFSETS are world-frame offsets from the rigid-object origin to
# the desired gripper-base pose. They include the tool-length clearance.
# Positive X moves the target back toward the fixed Piper base and corrects
# the observed forward overshoot for bottle and box.
# ------------------------------------------------------------------ #
OBJECT_TYPES_BY_INDEX = {
    1: "box",
    2: "bottle",
    3: "banana",
}

GRASP_POSE_OFFSETS = {
    "bottle": {
        "x": GRASP_Z_OFFSET + 0.08,  # side grasp, approach from robot side; increased offset for overshoot
        "y": 0.0,
        "z": 0.04,                   # target the bottle body above the table
    },
    "box": {
        "x": 0.04,  # increased to 0.04 for forward overshoot correction
        "y": 0.0,
        "z": GRASP_Z_OFFSET,
    },
    "banana": {
        "x": 0.0,
        "y": 0.0,
        "z": GRASP_Z_OFFSET,
    },
}

DEFAULT_GRASP_POSE_OFFSET = {"x": 0.0, "y": 0.0, "z": GRASP_Z_OFFSET}
MAX_VISUAL_SERVO_OFFSET = 0.04

# The official demo collector already uses 0.2 rad/step. 0.1 is a conservative
# speed-up over the runner's previous 0.05 rad/step clamp.
IK_MAX_JOINT_DELTA = 0.10
IK_CARRY_MAX_JOINT_DELTA = 0.06
