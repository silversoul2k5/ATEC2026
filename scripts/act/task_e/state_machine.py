"""Pick-place state machine and grasp-quaternion solver for Task E."""

import math
import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix

from .config import (
    STEPS, STATE_ORDER,
    CARRY_Z, BASKET_HOVER_HEIGHT, PLACE_HEIGHT,
    RETRACT_POS_X, RETRACT_POS_Y,
    PRE_GRASP_CLEARANCE, GRASP_Z_OFFSET,
    BASKET_CENTER_X, BASKET_CENTER_Y,
    DEFAULT_PLACE_QUAT_W,
    OBJECT_TYPES_BY_INDEX,
    GRASP_POSE_OFFSETS, DEFAULT_GRASP_POSE_OFFSET,
    MAX_VISUAL_SERVO_OFFSET,
)


def _build_grasp_matrix(long_axis: torch.Tensor, grip_z: torch.Tensor) -> torch.Tensor:
    """Build a right-handed gripper rotation matrix given the object's long axis.

    The Piper gripper jaw opens along its LOCAL Y axis, so local Y must be
    perpendicular to the object's long axis.

    Frame layout (columns of R_grip):
      col 0 (local X) = align_dir  ∥ long_axis
      col 1 (local Y) = jaw_dir    ⊥ long_axis  ← jaw opening direction
      col 2 (local Z) = grip_z     pointing down

    Right-hand check: col0 × col1 = align_dir × jaw_dir = grip_z ✓
    """
    jaw_dir   = torch.linalg.cross(long_axis, grip_z)   # ⊥ long_axis, in XY plane
    jaw_dir   = jaw_dir / jaw_dir.norm().clamp(min=1e-6)
    align_dir = torch.linalg.cross(jaw_dir, grip_z)     # ∥ long_axis
    align_dir = align_dir / align_dir.norm().clamp(min=1e-6)
    return torch.stack([align_dir, jaw_dir, grip_z], dim=1)   # (3, 3)


def _normalise_quat(obj_quat_w: torch.Tensor, device: str) -> torch.Tensor:
    """Return a finite unit quaternion, falling back to the default pose."""
    q = obj_quat_w.to(device=device, dtype=torch.float32)
    norm = q.norm()
    if not torch.isfinite(q).all() or not torch.isfinite(norm) or norm.item() < 1e-6:
        return torch.tensor(DEFAULT_PLACE_QUAT_W, dtype=torch.float32, device=device)
    return q / norm


def compute_bottle_side_grasp(obj_quat_w: torch.Tensor, device: str) -> torch.Tensor:
    """Side grasp for an upright bottle — horizontal approach from the robot's +X side.

    grip_z = [-1, 0, 0]:  gripper Z points TOWARD the bottle (horizontal approach).
    long_axis = bottle's tall axis ≈ world Z: gripper X aligns along the bottle height,
    so the jaws open perpendicular to the bottle's circumference.

    PRE_GRASP already adds +X clearance, so the gripper starts behind the bottle
    and slides in horizontally to the grasp point.
    """
    obj_quat_w = _normalise_quat(obj_quat_w, device)
    R_obj = matrix_from_quat(obj_quat_w.unsqueeze(0)).squeeze(0)

    # Find the object column-axis most aligned with world Z — that is the bottle's tall axis.
    world_z = torch.tensor([0.0, 0.0, 1.0], device=device)
    best_ax = world_z.clone()
    best_dot = -2.0
    for col in range(3):
        ax = torch.tensor(
            [R_obj[0, col].item(), R_obj[1, col].item(), R_obj[2, col].item()],
            device=device,
        )
        ax_norm = ax.norm().clamp(min=1e-6)
        ax = ax / ax_norm
        dot = float((ax * world_z).sum().abs())
        if dot > best_dot:
            best_dot = dot
            best_ax = ax

    # Ensure tall axis points upward
    if best_ax[2] < 0:
        best_ax = -best_ax

    # Horizontal approach from robot's +X side — gripper Z points in -X direction
    grip_z = torch.tensor([-1.0, 0.0, 0.0], device=device)
    return quat_from_matrix(
        _build_grasp_matrix(best_ax, grip_z).unsqueeze(0)
    ).squeeze(0)


def compute_object_grasp_quat(obj_quat_w: torch.Tensor, device: str, obj_type: str = "unknown") -> torch.Tensor:
    """Dispatch to object-specific grasp strategy based on type.

    Parameters
    ----------
    obj_quat_w : (4,) tensor
    device : str
    obj_type : str, "banana", "bottle", "box", or "unknown"

    Returns
    -------
    grasp_quat : (4,) tensor
    """
    if obj_type == "bottle":
        return compute_bottle_side_grasp(obj_quat_w, device)
    return _compute_horizontal_object_grasp(obj_quat_w, device)


def compute_grasp_quat(obj_quat_w: torch.Tensor, device: str) -> torch.Tensor:
    """Compute the default top-down grasp for an unknown object."""
    return _compute_horizontal_object_grasp(obj_quat_w, device)


def _compute_horizontal_object_grasp(obj_quat_w: torch.Tensor, device: str) -> torch.Tensor:
    """Compute a top-down grasp quaternion for horizontal objects.

    Finds the object axis most aligned with the world XY-plane (the long axis),
    builds a gripper frame where the jaw (local Y) is perpendicular to that axis,
    then picks the candidate orientation closest to the default top-down pose.

    Parameters
    ----------
    obj_quat_w : (4,) tensor, (w, x, y, z)
    device     : torch device string

    Returns
    -------
    grasp_quat : (4,) tensor, (w, x, y, z)
    """
    obj_quat_w   = _normalise_quat(obj_quat_w, device)
    R_obj        = matrix_from_quat(obj_quat_w.unsqueeze(0)).squeeze(0)   # (3, 3)
    grip_z       = torch.tensor([0.0, 0.0, -1.0], device=device)
    default_quat = torch.tensor(DEFAULT_PLACE_QUAT_W, dtype=torch.float32, device=device)

    # Project each object column-axis onto XY plane; keep the most horizontal one(s)
    norms, axes_xy = [], []
    for col in range(3):
        ax = torch.tensor([R_obj[0, col].item(), R_obj[1, col].item(), 0.0], device=device)
        norms.append(ax.norm().item())
        axes_xy.append(ax)

    best_norm  = max(norms)
    candidates = [
        axes_xy[c] / max(norms[c], 1e-6)
        for c in range(3)
        if norms[c] >= best_norm - 1e-3
    ]

    # Among candidates, pick the one whose grasp frame is closest to the default orientation
    best_cos  = -2.0
    long_axis = candidates[0]
    for cand in candidates:
        q_cand  = quat_from_matrix(_build_grasp_matrix(cand, grip_z).unsqueeze(0)).squeeze(0)
        cos_sim = torch.abs((q_cand * default_quat).sum()).item()
        if cos_sim > best_cos:
            best_cos  = cos_sim
            long_axis = cand

    R_grip = _build_grasp_matrix(long_axis, grip_z)                  # (3, 3)
    return quat_from_matrix(R_grip.unsqueeze(0)).squeeze(0)           # (4,) w,x,y,z


class PickPlaceStateMachine:
    """Finite state machine that sequences pick-and-place for multiple objects.

    States (in order): INIT → PRE_GRASP → REACH → CLOSE → LIFT →
                       TRANSPORT → PLACE → OPEN → RETRACT → (next object or done)
    """

    def __init__(self, object_indices: list[int], device: str):
        self._obj_indices = object_indices
        self._device      = device
        self._grasp_quat_cache: dict[int, torch.Tensor] = {}
        self._obj_types: dict[int, str] = dict(OBJECT_TYPES_BY_INDEX)
        self.reset()

    def reset(self) -> None:
        self._ptr             = 0
        self._state_idx       = 0
        self._count           = 0
        self.done             = False
        self._cached_obj_pos: torch.Tensor | None = None
        self._grasp_quat_cache.clear()
        self._refinement_xy: dict[int, torch.Tensor] = {}
        self._basket_pos = torch.tensor(
            [BASKET_CENTER_X, BASKET_CENTER_Y, 0.0],
            dtype=torch.float32,
            device=self._device,
        )

    def set_object_type(self, obj_idx: int, obj_type: str) -> None:
        """Register object type (banana, bottle, box) for grasp strategy."""
        self._obj_types[obj_idx] = obj_type

    def set_grasp_quat(self, obj_idx: int, obj_quat_w: torch.Tensor) -> None:
        """Pre-compute and cache the grasp quaternion for one object.

        Uses object type if available to select optimal strategy.
        """
        obj_type = self._obj_types.get(obj_idx, "unknown")
        self._grasp_quat_cache[obj_idx] = compute_object_grasp_quat(
            obj_quat_w, self._device, obj_type
        )

    def set_basket_position(self, basket_pos_w: torch.Tensor) -> None:
        """Update the world-frame basket target used by every drop state."""
        if basket_pos_w.shape[-1] >= 2 and torch.isfinite(basket_pos_w[:2]).all():
            self._basket_pos[:2] = basket_pos_w[:2].to(self._device)

    def add_refinement_offset(self, obj_idx: int, delta_xy: torch.Tensor) -> None:
        """Accumulate a bounded EE-camera XY correction for one object."""
        if delta_xy.shape[-1] < 2 or not torch.isfinite(delta_xy[:2]).all():
            return
        current = self._refinement_xy.get(
            obj_idx, torch.zeros(2, dtype=torch.float32, device=self._device)
        )
        self._refinement_xy[obj_idx] = torch.clamp(
            current + delta_xy[:2].to(self._device),
            -MAX_VISUAL_SERVO_OFFSET,
            MAX_VISUAL_SERVO_OFFSET,
        )

    def apply_pca_yaw_from_image(self, obj_idx: int, image_pca_angle_rad: float) -> None:
        """Set grasp quaternion yaw from EE-camera PCA principal axis.

        image_pca_angle_rad is arctan2(axis_y, axis_x) in image pixel coords
        (image_x = horizontal right, image_y = vertical down).

        Camera-to-world mapping (top-down, camera 90° rotated — see visual_servo fallback):
          image_x  →  world +Y
          image_y  →  world +X
          world_angle_from_X = π/2 - image_angle

        The grasp quaternion is the default top-down pose rotated by world_angle around
        world Z, aligning the gripper jaw (local Y) perpendicular to the long axis.
        Jaw is symmetric, so angle is normalised to [-π/2, π/2].
        Bottles use a fixed horizontal approach and are not updated here.
        """
        if self._obj_types.get(obj_idx, "unknown") == "bottle":
            return

        world_angle = math.pi / 2.0 - float(image_pca_angle_rad)
        # Jaw symmetry: [-π/2, π/2] is sufficient
        world_angle = (world_angle + math.pi / 2) % math.pi - math.pi / 2

        half = world_angle / 2.0
        c, s_val = math.cos(half), math.sin(half)
        q_z = torch.tensor([c, 0.0, 0.0, s_val], dtype=torch.float32, device=self._device)
        q_default = torch.tensor(DEFAULT_PLACE_QUAT_W, dtype=torch.float32, device=self._device)

        # q_new = q_z * q_default  (world Z rotation applied before default top-down)
        w1, x1, y1, z1 = q_z[0], q_z[1], q_z[2], q_z[3]
        w2, x2, y2, z2 = q_default[0], q_default[1], q_default[2], q_default[3]
        q_new = torch.tensor([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        ], dtype=torch.float32, device=self._device)
        q_new = q_new / q_new.norm().clamp(min=1e-6)
        self._grasp_quat_cache[obj_idx] = q_new

    def complete_state(self, expected_state: str) -> bool:
        """Finish a converged state early without skipping a later state."""
        if self.done or self.state != expected_state:
            return False
        self._advance_state(expected_state)
        return True

    @property
    def state_count(self) -> int:
        return self._count

    def _get_grasp_pose_offset(self) -> dict:
        """Get the full object-specific gripper-base offset."""
        current_idx = self._obj_indices[min(self._ptr, len(self._obj_indices) - 1)]
        obj_type = self._obj_types.get(current_idx, "unknown")
        return GRASP_POSE_OFFSETS.get(obj_type, DEFAULT_GRASP_POSE_OFFSET)

    def _get_refinement_xy(self) -> torch.Tensor:
        current_idx = self._obj_indices[min(self._ptr, len(self._obj_indices) - 1)]
        return self._refinement_xy.get(
            current_idx, torch.zeros(2, dtype=torch.float32, device=self._device)
        )

    def _grasp_target(self, obj_pos: torch.Tensor) -> torch.Tensor:
        p = obj_pos.clone()
        offset = self._get_grasp_pose_offset()
        p[0] += offset.get("x", 0.0)
        p[1] += offset.get("y", 0.0)
        p[2] += offset.get("z", GRASP_Z_OFFSET)
        p[:2] += self._get_refinement_xy()
        return p

    def _basket_target(self, height: float) -> torch.Tensor:
        p = self._basket_pos.clone()
        p[2] = height
        return p

    def _advance_state(self, completed_state: str) -> None:
        self._count = 0
        if completed_state == "RETRACT":
            self._ptr += 1
            self._cached_obj_pos = None
            if self._ptr >= len(self._obj_indices):
                self.done = True
                return
            self._state_idx = STATE_ORDER.index("OBSERVE")
        else:
            self._state_idx += 1

    def tick(self, obj_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Advance the state machine by one step.

        Parameters
        ----------
        obj_pos : (3,) tensor — current object position in world frame

        Returns
        -------
        ee_pos_des  : (3,) target EE position
        ee_quat_des : (4,) target EE orientation (w,x,y,z)
        gripper_cmd : "open" | "close"
        """
        s = self.state
        d = self._device

        # Freeze the discovered pose while observing, refining, and descending.
        if s == "OBSERVE" and self._count == 0:
            self._cached_obj_pos = obj_pos.clone()
        if s in ("REFINE", "PRE_GRASP", "REACH", "CLOSE", "VERIFY_GRASP") \
                and self._cached_obj_pos is not None:
            obj_pos = self._cached_obj_pos

        ee_pos, gripper = self._get_target_pos_gripper(s, obj_pos, d)
        ee_quat         = self._get_target_quat(s, d)

        self._count += 1
        if self._count >= STEPS[s]:
            self._advance_state(s)

        return ee_pos, ee_quat, gripper

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #

    @property
    def state(self) -> str:
        return STATE_ORDER[self._state_idx]

    @property
    def current_object_key(self) -> str:
        idx = self._obj_indices[min(self._ptr, len(self._obj_indices) - 1)]
        return f"object_{idx}"

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _get_target_pos_gripper(
        self, s: str, obj_pos: torch.Tensor, d: str
    ) -> tuple[torch.Tensor, str]:
        if s == "INIT":
            return torch.tensor([RETRACT_POS_X, RETRACT_POS_Y, CARRY_Z], device=d), "open"
        elif s in ("OBSERVE", "REFINE"):
            p = obj_pos.clone()
            p[:2] += self._get_refinement_xy()
            p[2] = CARRY_Z
            return p, "open"
        elif s == "PRE_GRASP":
            p = self._grasp_target(obj_pos)
            obj_type = self._obj_types.get(
                self._obj_indices[min(self._ptr, len(self._obj_indices) - 1)],
                "unknown",
            )
            if obj_type == "bottle":
                p[0] += PRE_GRASP_CLEARANCE
            else:
                p[2] += PRE_GRASP_CLEARANCE
            return p, "open"
        elif s == "REACH":
            return self._grasp_target(obj_pos), "open"
        elif s == "CLOSE":
            return self._grasp_target(obj_pos), "close"
        elif s == "VERIFY_GRASP":
            return self._grasp_target(obj_pos), "close"
        elif s == "LIFT":
            p = self._grasp_target(obj_pos); p[2] = CARRY_Z
            return p, "close"
        elif s == "TRANSPORT":
            # Approach basket from high above — direct path, no intermediate retract
            return self._basket_target(CARRY_Z), "close"
        elif s == "PRE_DROP":
            # Staged descent: hover at basket rim height before final drop
            return self._basket_target(BASKET_HOVER_HEIGHT), "close"
        elif s == "PLACE":
            return self._basket_target(PLACE_HEIGHT), "close"
        elif s == "OPEN":
            return self._basket_target(PLACE_HEIGHT), "open"
        elif s == "LIFT_RETRACT":
            return self._basket_target(CARRY_Z), "open"
        elif s == "RETRACT":
            return torch.tensor([RETRACT_POS_X, RETRACT_POS_Y, CARRY_Z], device=d), "open"
        else:
            raise ValueError(f"Unknown state: {s}")

    def _get_target_quat(self, s: str, d: str) -> torch.Tensor:
        default_quat = torch.tensor(DEFAULT_PLACE_QUAT_W, dtype=torch.float32, device=d)
        # OBSERVE/REFINE stay top-down so the EE camera sees the whole object.
        # Rotate at PRE_GRASP, before any descent toward the object.
        if s in ("PRE_GRASP", "REACH", "CLOSE", "VERIFY_GRASP", "LIFT"):
            cur_idx = self._obj_indices[min(self._ptr, len(self._obj_indices) - 1)]
            return self._grasp_quat_cache.get(cur_idx, default_quat)
        return default_quat
