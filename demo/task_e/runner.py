"""Task E runner using the official state machine and Cartesian controller."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch

from atec_rl_lab.utils import CartesianController
from demo.task_e.constants import BASKET_POS, DETECTION_MODE
from demo.task_e.detector import build_detector, classify_object_type
from demo.task_e.visual_servo import VisualServoController
from scripts.act.task_e.config import (
    ACTION_SCALE,
    ARM_JOINT_NAMES,
    EE_BODY_NAME,
    GRIPPER_CLOSE_POS,
    GRIPPER_JOINT_NAMES,
    GRIPPER_OPEN_POS,
    IK_CARRY_MAX_JOINT_DELTA,
    IK_MAX_JOINT_DELTA,
    MIN_STATE_STEPS,
    STEPS,
    TABLE_TOP_Z,
)
from scripts.act.task_e.state_machine import PickPlaceStateMachine


def _to_numpy(value) -> Optional[np.ndarray]:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value)


def _quat_to_matrix_wxyz(quat_w: np.ndarray) -> Optional[np.ndarray]:
    q = np.asarray(quat_w, dtype=np.float64).reshape(-1)
    if q.size != 4 or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        return None
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class TaskERunner:
    """Perception-guided pick, carry, and drop controller for Task E."""

    _BASKET_STATES = {"TRANSPORT", "PRE_DROP", "PLACE", "OPEN", "LIFT_RETRACT"}
    _CARRY_STATES = {
        "LIFT", "TRANSPORT", "PRE_DROP", "PLACE"
    }

    def __init__(self):
        self._env = None
        self.detector = build_detector(DETECTION_MODE)
        self.ik_ctrl = None
        self.visual_servo = None
        self.state_machine = None
        self._device = "cuda"
        self._objects_to_pick = [1, 2, 3]
        self._detected_quats: dict[int, torch.Tensor] = {}
        self._basket_pos = BASKET_POS.astype(np.float32).copy()
        self._last_valid_action = np.zeros(8, dtype=np.float32)
        self._last_command_state: Optional[str] = None
        self._first_step = True
        self._frame = 0
        print("[TaskERunner] Initialized state machine, IK, and RGB-D visual servo")

    def get_action_spec(self) -> dict[str, dict[str, Any]] | None:
        return None

    def predicts(self, obs: dict, current_score: float) -> dict:
        if self._env is not None and hasattr(self.detector, "_env"):
            self.detector._env = self._env
        action = self._step(obs)
        return {"action": action.tolist(), "giveup": False}

    def _init_ik_controller(self) -> None:
        if self._env is None or self.ik_ctrl is not None:
            return
        try:
            robot = self._env.unwrapped.scene.articulations["robot"]
            self._device = getattr(self._env, "device", "cuda")
            self.ik_ctrl = CartesianController(
                robot=robot,
                ee_body_name=EE_BODY_NAME,
                arm_joint_names=ARM_JOINT_NAMES,
                num_envs=getattr(self._env, "num_envs", 1),
                device=self._device,
                command_type="pose",
                lambda_val=0.1,
                max_joint_delta=IK_MAX_JOINT_DELTA,
            )
            self.ik_ctrl.reset()
            self._init_visual_servo()
            print(
                f"[TaskERunner] CartesianController initialized "
                f"(device={self._device}, max_joint_delta={IK_MAX_JOINT_DELTA})"
            )
        except Exception as exc:
            print(f"[TaskERunner] Failed to initialize CartesianController: {exc}")

    def _init_visual_servo(self) -> None:
        if self.visual_servo is not None:
            return
        if self._get_ee_camera() is None:
            print("[TaskERunner] EE camera unavailable; REFINE will use pose hold")
            return
        self.visual_servo = VisualServoController(
            camera_resolution=(480, 640),
            target_error_pixels=15.0,
            max_servo_steps=max(1, STEPS["REFINE"] // 5),
            proportional_gain=0.35,
        )
        print("[TaskERunner] RGB-D VisualServoController initialized")

    def _init_state_machine(self) -> None:
        if self.state_machine is None:
            self.state_machine = PickPlaceStateMachine(self._objects_to_pick, self._device)
        else:
            self.state_machine.reset()
        self._detected_quats.clear()
        self._last_command_state = None
        if self.visual_servo is not None:
            self.visual_servo.reset()
        print(f"[TaskERunner] State machine reset for {self._objects_to_pick}")

    def _get_ee_camera(self):
        if self._env is None:
            return None
        scene = self._env.unwrapped.scene
        for attr in ("cameras", "sensors"):
            collection = getattr(scene, attr, None)
            if collection is not None:
                try:
                    if "ee_camera" in collection:
                        return collection["ee_camera"]
                except Exception:
                    pass
        try:
            return scene["ee_camera"]
        except Exception:
            return None

    def _get_basket_position(self) -> np.ndarray:
        if self._env is None:
            return self._basket_pos
        try:
            basket = self._env.unwrapped.scene.rigid_objects["basket"]
            position = basket.data.root_pos_w[0].detach().cpu().numpy()
            if position.shape[0] >= 3 and np.isfinite(position[:3]).all():
                self._basket_pos = position[:3].astype(np.float32).copy()
        except Exception as exc:
            if self._frame % 100 == 0:
                print(f"[NAV] Basket localization fallback: {exc}")
        return self._basket_pos

    def _get_ee_images(self, obs: dict) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        image_group = obs.get("image", {}) if isinstance(obs, dict) else {}
        rgb = _to_numpy(image_group.get("ee_rgb")) if hasattr(image_group, "get") else None
        depth = _to_numpy(image_group.get("ee_depth")) if hasattr(image_group, "get") else None
        if rgb is not None and rgb.ndim == 4:
            rgb = rgb[0]
        if depth is not None and depth.ndim >= 3 and depth.shape[0] == 1:
            depth = depth[0]

        camera = self._get_ee_camera()
        if camera is not None and (rgb is None or depth is None):
            output = getattr(camera.data, "output", {})
            if rgb is None and "rgb" in output:
                rgb = _to_numpy(output["rgb"][0])
            if depth is None and "depth" in output:
                depth = _to_numpy(output["depth"][0])
        return rgb, depth

    def _get_camera_quat(self) -> Optional[np.ndarray]:
        camera = self._get_ee_camera()
        if camera is None:
            return None
        for attr in ("quat_w_ros", "quat_w_world"):
            value = getattr(camera.data, attr, None)
            if value is not None:
                array = _to_numpy(value[0])
                if array is not None and array.size == 4 and np.isfinite(array).all():
                    return array
        return None

    def _safe_pose(
        self, robot, ee_pos_des: torch.Tensor, ee_quat_des: torch.Tensor, state: str
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if not torch.isfinite(ee_pos_des).all() or not torch.isfinite(ee_quat_des).all():
            print(f"[SAFETY] Rejecting non-finite target in {state}")
            return None

        quat_norm = ee_quat_des.norm()
        if not torch.isfinite(quat_norm) or quat_norm.item() < 1e-6:
            print(f"[SAFETY] Rejecting invalid quaternion in {state}")
            return None
        ee_quat_des = ee_quat_des / quat_norm

        root_pos = robot.data.root_pos_w[0]
        reach = torch.linalg.norm(ee_pos_des - root_pos).item()
        z = ee_pos_des[2].item()
        if reach > 0.85 or reach < 0.03 or z < TABLE_TOP_Z + 0.015 or z > TABLE_TOP_Z + 0.85:
            print(
                f"[SAFETY] Rejecting unreachable target in {state}: "
                f"target={ee_pos_des.detach().cpu().numpy().round(3)}, reach={reach:.3f}"
            )
            return None
        return ee_pos_des, ee_quat_des

    def _hold_action(self, robot, gripper_ids, gripper_cmd: str) -> np.ndarray:
        """Hold the arm while preserving the requested gripper state."""
        try:
            full_jpos = robot.data.joint_pos[0].detach().cpu().numpy().copy()
            gripper_target = GRIPPER_CLOSE_POS if gripper_cmd == "close" else GRIPPER_OPEN_POS
            full_jpos[gripper_ids] = np.asarray(gripper_target, dtype=np.float32)
            default_jpos = robot.data.default_joint_pos[0].detach().cpu().numpy()
            action = (full_jpos - default_jpos) / ACTION_SCALE
            if np.isfinite(action).all():
                self._last_valid_action = action.astype(np.float32)
        except Exception:
            pass
        return self._last_valid_action.copy()

    @staticmethod
    def _orientation_error(actual: torch.Tensor, desired: torch.Tensor) -> float:
        actual = actual / actual.norm().clamp(min=1e-6)
        desired = desired / desired.norm().clamp(min=1e-6)
        similarity = torch.abs(torch.sum(actual * desired)).clamp(max=1.0)
        return float(2.0 * torch.acos(similarity).item())

    def _maybe_complete_state(
        self,
        command_state: str,
        ee_pos_des: torch.Tensor,
        ee_quat_des: torch.Tensor,
        obj_pos: torch.Tensor,
        actual_gripper: np.ndarray,
        servo_converged: bool,
        fully_visible: bool,
    ) -> None:
        sm = self.state_machine
        if sm is None or sm.state != command_state:
            return
        if sm.state_count < MIN_STATE_STEPS.get(command_state, 10):
            return

        actual_pos = self.ik_ctrl.ee_pos_w[0]
        actual_quat = self.ik_ctrl.ee_quat_w[0]
        position_error = torch.linalg.norm(actual_pos - ee_pos_des).item()
        orientation_error = self._orientation_error(actual_quat, ee_quat_des)
        finger_gap = float(actual_gripper[0] - actual_gripper[1])

        if command_state == "REFINE":
            if servo_converged and fully_visible:
                sm.complete_state(command_state)
            return
        if command_state == "CLOSE":
            if finger_gap < 0.065:
                sm.complete_state(command_state)
            return
        if command_state == "VERIFY_GRASP":
            object_distance = torch.linalg.norm(actual_pos - obj_pos).item()
            verified = object_distance < 0.18 and finger_gap < 0.065
            if verified:
                print(
                    f"[GRASP] verified object distance={object_distance:.3f}m "
                    f"finger_gap={finger_gap:.3f}m"
                )
                sm.complete_state(command_state)
            return
        if command_state == "OPEN":
            if finger_gap > 0.055:
                sm.complete_state(command_state)
            return

        position_tol = 0.018 if command_state == "REACH" else 0.030
        orientation_tol = 0.22 if command_state in {"PRE_GRASP", "REACH"} else 0.40
        if position_error < position_tol and orientation_error < orientation_tol:
            sm.complete_state(command_state)

    def _log_navigation(self, robot, command_state: str, target: torch.Tensor) -> None:
        if command_state not in self._BASKET_STATES or self._frame % 15:
            return
        root_pos_w = robot.data.root_pos_w[0].detach().cpu().numpy()
        ee_pos_w = self.ik_ctrl.ee_pos_w[0].detach().cpu().numpy() if self.ik_ctrl is not None else root_pos_w
        target_np = target.detach().cpu().numpy()
        basket_w = self._basket_pos
        ee_to_basket = basket_w - ee_pos_w
        ee_to_target = target_np - ee_pos_w
        # The sign flip between world and base frame is EXPECTED: robot base is
        # oriented 180deg around Z (facing -world_X toward table).
        # IK ctrl uses world-frame targets directly via subtract_frame_transforms.
        print(
            f"[NAV] {command_state} "
            f"basket_w=[{basket_w[0]:.3f},{basket_w[1]:.3f},{basket_w[2]:.3f}] "
            f"ee_w=[{ee_pos_w[0]:.3f},{ee_pos_w[1]:.3f},{ee_pos_w[2]:.3f}] "
            f"ee->basket=[{ee_to_basket[0]:.3f},{ee_to_basket[1]:.3f}] "
            f"ee->target=[{ee_to_target[0]:.3f},{ee_to_target[1]:.3f},{ee_to_target[2]:.3f}]"
        )

    def _step(self, obs: dict) -> np.ndarray:
        self._frame += 1
        if self._first_step:
            self._first_step = False
            if self._env is None:
                return self._last_valid_action.copy()
            self._init_ik_controller()
            self._init_state_machine()

        if self.state_machine is None or self.ik_ctrl is None or self._env is None:
            return self._last_valid_action.copy()

        robot = self._env.unwrapped.scene.articulations["robot"]
        arm_ids = robot.find_joints(ARM_JOINT_NAMES)[0]
        gripper_ids = robot.find_joints(GRIPPER_JOINT_NAMES)[0]

        if self.state_machine.done:
            return self._hold_action(robot, gripper_ids, "open")

        for detection in self.detector.detect(obs):
            if "quat_w" not in detection or not detection.get("name", "").startswith("object_"):
                continue
            obj_idx = int(detection["name"].split("_")[1])
            if obj_idx not in self._objects_to_pick:
                continue
            obj_type = detection.get("type", classify_object_type(detection["name"]))
            self.state_machine.set_object_type(obj_idx, obj_type)
            if obj_idx not in self._detected_quats:
                self._detected_quats[obj_idx] = torch.as_tensor(
                    detection["quat_w"], dtype=torch.float32, device=self._device
                )

        current_obj_idx = self.state_machine._obj_indices[
            min(self.state_machine._ptr, len(self.state_machine._obj_indices) - 1)
        ]
        if (
            current_obj_idx in self._detected_quats
            and current_obj_idx not in self.state_machine._grasp_quat_cache
        ):
            self.state_machine.set_grasp_quat(
                current_obj_idx, self._detected_quats[current_obj_idx]
            )

        try:
            obj_pos = self._env.unwrapped.scene.rigid_objects[
                self.state_machine.current_object_key
            ].data.root_pos_w[0].clone()
        except Exception as exc:
            print(f"[SAFETY] Object pose unavailable: {exc}")
            return self._hold_action(robot, gripper_ids, "close")
        if not torch.isfinite(obj_pos).all():
            print("[SAFETY] Non-finite object pose; holding current command")
            return self._hold_action(robot, gripper_ids, "close")

        basket_pos = self._get_basket_position()
        self.state_machine.set_basket_position(
            torch.as_tensor(basket_pos, dtype=torch.float32, device=self._device)
        )

        command_state = self.state_machine.state
        if command_state != self._last_command_state:
            print(f"[SM] {self._last_command_state or 'START'} -> {command_state}")
            if command_state == "REFINE" and self.visual_servo is not None:
                self.visual_servo.reset()
            self._last_command_state = command_state

        ee_pos_des, ee_quat_des, gripper_cmd = self.state_machine.tick(obj_pos)

        servo_converged = False
        fully_visible = False
        if (
            command_state == "REFINE"
            and self.visual_servo is not None
            and self.state_machine.state_count % 5 == 1
        ):
            rgb, depth = self._get_ee_images(obs)
            if rgb is not None:
                servo_converged, error_m, correction_w, fully_visible = self.visual_servo.step(
                    rgb, depth, self._get_camera_quat()
                )
                if correction_w is not None:
                    self.state_machine.add_refinement_offset(
                        current_obj_idx,
                        torch.as_tensor(correction_w[:2], dtype=torch.float32, device=self._device),
                    )
                # PCA yaw: update grasp quaternion after servo has stabilized.
                # Waits for step >= 20 so the EE is close to the centering pose
                # before reading the principal axis angle.
                if (
                    fully_visible
                    and self.state_machine.state_count >= 20
                ):
                    self.state_machine.apply_pca_yaw_from_image(
                        current_obj_idx,
                        float(self.visual_servo.last_principal_angle),
                    )
                if self.state_machine.state_count % 10 == 0:
                    print(
                        f"[REFINE] error={error_m:.4f}m visible={fully_visible} "
                        f"pca_angle={self.visual_servo.last_principal_angle:.3f}rad"
                    )

        safe_pose = self._safe_pose(robot, ee_pos_des, ee_quat_des, command_state)
        if safe_pose is None:
            return self._hold_action(robot, gripper_ids, gripper_cmd)
        ee_pos_des, ee_quat_des = safe_pose
        self.ik_ctrl.max_joint_delta = (
            IK_CARRY_MAX_JOINT_DELTA
            if command_state in self._CARRY_STATES
            else IK_MAX_JOINT_DELTA
        )

        try:
            arm_jpos_des = self.ik_ctrl.compute(
                ee_pos_des.unsqueeze(0), ee_quat_des.unsqueeze(0)
            )[0]
        except Exception as exc:
            print(f"[SAFETY] IK exception in {command_state}: {exc}")
            return self._hold_action(robot, gripper_ids, gripper_cmd)
        if not torch.isfinite(arm_jpos_des).all():
            print(f"[SAFETY] IK produced non-finite joints in {command_state}")
            return self._hold_action(robot, gripper_ids, gripper_cmd)

        gripper_jpos = np.asarray(
            GRIPPER_CLOSE_POS if gripper_cmd == "close" else GRIPPER_OPEN_POS,
            dtype=np.float32,
        )
        full_jpos = robot.data.joint_pos[0].detach().cpu().numpy().copy()
        full_jpos[arm_ids] = arm_jpos_des.detach().cpu().numpy()
        full_jpos[gripper_ids] = gripper_jpos
        default_jpos = robot.data.default_joint_pos[0].detach().cpu().numpy()
        action = (full_jpos - default_jpos) / ACTION_SCALE
        if not np.isfinite(action).all():
            print(f"[SAFETY] Non-finite action in {command_state}")
            return self._hold_action(robot, gripper_ids, gripper_cmd)

        actual_gripper = robot.data.joint_pos[0, gripper_ids].detach().cpu().numpy()
        finger_gap = float(actual_gripper[0] - actual_gripper[1])
        if command_state in self._CARRY_STATES and finger_gap > 0.068:
            print(f"[GRASP] warning: gripper nearly open during {command_state}, gap={finger_gap:.3f}")

        self._maybe_complete_state(
            command_state,
            ee_pos_des,
            ee_quat_des,
            obj_pos,
            actual_gripper,
            servo_converged,
            fully_visible,
        )
        self._log_navigation(robot, command_state, ee_pos_des)

        if self._frame % 30 == 0:
            actual_pos = self.ik_ctrl.ee_pos_w[0].detach().cpu().numpy()
            position_error = np.linalg.norm(actual_pos - ee_pos_des.detach().cpu().numpy())
            print(
                f"[SM] state={command_state} object=object_{current_obj_idx} "
                f"target={ee_pos_des.detach().cpu().numpy().round(3)} "
                f"ee_error={position_error:.3f} gripper={gripper_cmd}"
            )

        self._last_valid_action = action.astype(np.float32)
        return self._last_valid_action.copy()
