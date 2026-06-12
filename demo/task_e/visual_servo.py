"""Lightweight RGB-D visual servoing for the Task E end-effector camera."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _quat_to_matrix_wxyz(quat_w: np.ndarray) -> Optional[np.ndarray]:
    """Convert a finite wxyz quaternion to a 3x3 rotation matrix."""
    q = np.asarray(quat_w, dtype=np.float64).reshape(-1)
    if q.size != 4 or not np.isfinite(q).all():
        return None
    norm = np.linalg.norm(q)
    if norm < 1e-8:
        return None
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class VisualServoController:
    """Center the observed object before the wrist rotates and descends."""

    def __init__(
        self,
        camera_resolution: Tuple[int, int] = (480, 640),
        focal_length_pixels: float = 458.0,
        target_error_pixels: float = 15.0,
        max_servo_steps: int = 30,
        proportional_gain: float = 0.35,
        max_correction_m: float = 0.015,
    ):
        self.cam_h, self.cam_w = camera_resolution
        self.image_center = np.array([self.cam_w / 2.0, self.cam_h / 2.0])
        self.focal_length_pixels = focal_length_pixels
        self.target_error_px = target_error_pixels
        self.max_steps = max_servo_steps
        self.k_p = proportional_gain
        self.max_correction_m = max_correction_m
        self.step_count = 0
        self.last_fully_visible = False
        self.last_principal_angle = 0.0
        self._last_depth_m = 0.35

    def reset(self) -> None:
        self.step_count = 0
        self.last_fully_visible = False
        self.last_principal_angle = 0.0

    @staticmethod
    def _squeeze_image(value: np.ndarray | None) -> Optional[np.ndarray]:
        if value is None:
            return None
        array = np.asarray(value)
        if array.ndim >= 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        return array

    def _depth_mask(self, depth: np.ndarray) -> Optional[np.ndarray]:
        """Select the closest central RGB-D component, excluding gripper edges."""
        depth = self._squeeze_image(depth)
        if depth is None or depth.ndim != 2:
            return None

        valid = np.isfinite(depth) & (depth > 0.05) & (depth < 2.0)
        y0, y1 = int(0.12 * self.cam_h), int(0.88 * self.cam_h)
        x0, x1 = int(0.12 * self.cam_w), int(0.88 * self.cam_w)
        central = np.zeros_like(valid)
        central[y0:y1, x0:x1] = True
        samples = depth[valid & central]
        if samples.size < 100:
            return None

        near_depth = float(np.percentile(samples, 5.0))
        table_depth = float(np.median(samples))
        if table_depth - near_depth < 0.03:
            return None
        near_limit = near_depth + 0.35 * (table_depth - near_depth)
        mask = valid & central & (depth <= near_limit)
        if int(mask.sum()) < 60:
            return None
        return mask

    def _colour_mask(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Fallback for runs where EE depth is unavailable."""
        image = self._squeeze_image(image)
        if image is None or image.ndim != 3 or image.shape[-1] < 3:
            return None
        rgb = image[..., :3].astype(np.float32)
        chroma = rgb.max(axis=2) - rgb.min(axis=2)
        threshold = max(float(np.percentile(chroma, 85.0)), 12.0)
        mask = chroma >= threshold
        margin_y, margin_x = int(0.12 * self.cam_h), int(0.12 * self.cam_w)
        mask[:margin_y] = False
        mask[-margin_y:] = False
        mask[:, :margin_x] = False
        mask[:, -margin_x:] = False
        return mask if int(mask.sum()) >= 60 else None

    def detect_object_in_image(
        self, image: np.ndarray, depth: np.ndarray | None = None
    ) -> Optional[np.ndarray]:
        """Return the RGB-D foreground centroid and update visibility/PCA data."""
        mask = self._depth_mask(depth) if depth is not None else None
        if mask is None:
            mask = self._colour_mask(image)
        if mask is None:
            self.last_fully_visible = False
            return None

        ys, xs = np.where(mask)
        center = np.array([float(xs.mean()), float(ys.mean())])
        edge_x, edge_y = 0.04 * self.cam_w, 0.04 * self.cam_h
        self.last_fully_visible = (
            xs.min() > edge_x
            and xs.max() < self.cam_w - edge_x
            and ys.min() > edge_y
            and ys.max() < self.cam_h - edge_y
        )

        centered = np.column_stack((xs - xs.mean(), ys - ys.mean()))
        covariance = centered.T @ centered
        _, vectors = np.linalg.eigh(covariance)
        axis = vectors[:, -1]
        self.last_principal_angle = float(np.arctan2(axis[1], axis[0]))

        depth_array = self._squeeze_image(depth)
        if depth_array is not None and depth_array.ndim == 2:
            selected = depth_array[mask]
            selected = selected[np.isfinite(selected)]
            if selected.size:
                self._last_depth_m = float(np.median(selected))
        return center

    def _world_correction(
        self, pixel_error: np.ndarray, camera_quat_w: np.ndarray | None
    ) -> np.ndarray:
        scale = self._last_depth_m / max(self.focal_length_pixels, 1.0)
        camera_xy = self.k_p * pixel_error * scale
        camera_xy = np.clip(camera_xy, -self.max_correction_m, self.max_correction_m)

        # ROS optical frame: +X right, +Y down, +Z forward.
        correction_camera = np.array([camera_xy[0], camera_xy[1], 0.0])
        rotation = _quat_to_matrix_wxyz(camera_quat_w) if camera_quat_w is not None else None
        if rotation is not None:
            correction_world = rotation @ correction_camera
        else:
            # The Task E observation pose is top-down with the camera rotated 90 deg.
            correction_world = np.array([camera_xy[1], camera_xy[0], 0.0])
        correction_world[2] = 0.0
        return correction_world.astype(np.float32)

    def step(
        self,
        ee_camera_image: np.ndarray,
        ee_depth_image: np.ndarray | None = None,
        camera_quat_w: np.ndarray | None = None,
    ) -> Tuple[bool, float, Optional[np.ndarray], bool]:
        """Run one RGB-D servo iteration.

        Returns ``(converged, error_m, world_correction, fully_visible)``.
        """
        self.step_count += 1
        obj_pixel = self.detect_object_in_image(ee_camera_image, ee_depth_image)
        if obj_pixel is None:
            return False, float("inf"), None, False

        pixel_error = obj_pixel - self.image_center
        pixel_error_mag = float(np.linalg.norm(pixel_error))
        error_m = pixel_error_mag * self._last_depth_m / max(self.focal_length_pixels, 1.0)
        converged = self.last_fully_visible and pixel_error_mag < self.target_error_px
        if converged or self.step_count >= self.max_steps:
            return True, error_m, None, self.last_fully_visible

        return (
            False,
            error_m,
            self._world_correction(pixel_error, camera_quat_w),
            self.last_fully_visible,
        )

    def get_status(self) -> dict:
        return {
            "step_count": self.step_count,
            "max_steps": self.max_steps,
            "fully_visible": self.last_fully_visible,
            "principal_angle_rad": self.last_principal_angle,
        }
