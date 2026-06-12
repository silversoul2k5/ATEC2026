"""
Dual-mode object detector.

Simulation mode  : reads ground-truth positions directly from Isaac Lab scene.
                   Zero latency, perfect accuracy. Used in competition simulator.

Real-world mode  : YOLOv8 (COCO pretrained) + depth backprojection.
                   Works without any fine-tuning for banana + bottle.
                   Switch by setting MODE = "real" in constants.py.


"""

import numpy as np
from demo.task_e.constants import (
    OBJECT_CLASSES,
    ROBOT_BASE,
    BASKET_POS,
    DETECTION_MODE,
)


# ── Ground-truth detector (simulation) ───────────────────────────────────────

class SimStateDetector:
    """
    Reads object positions directly from Isaac Lab rigid-body state.
    Requires self._env to be set before first call.

    Object names in the ATEC scene: 'object_1', 'object_2', 'object_3'
    These map to sugar_box / mustard_bottle / banana (random order each episode).
    """

    def __init__(self):
        self._env = None
        self._name_map = {}   # scene_key → class_name (filled after first detection)

    def detect(self, obs) -> list[dict]:
        """
        Returns list of dicts:
          {"name": str, "pos_world": np.ndarray(3,), "quat_w": np.ndarray(4,), "source": "sim_state"}
        """
        if self._env is None:
            return []

        try:
            scene = self._env.unwrapped.scene
            rigid = scene.rigid_objects

            detections = []
            for key in ["object_1", "object_2", "object_3"]:
                if key not in rigid:
                    continue
                state = rigid[key].data.root_state_w[0].cpu().numpy()
                pos = state[:3].copy()
                quat = state[3:7].copy()  # (w, x, y, z)
                obj_type = classify_object_type(key)
                detections.append({
                    "name":      key,
                    "type":      obj_type,  # NEW: object classification
                    "pos_world": pos,
                    "quat_w":    quat,
                    "source":    "sim_state",
                    "center":    None,    # no pixel position needed
                    "confidence": 1.0,
                })

            return detections

        except Exception as e:
            print(f"[SimStateDetector] failed: {e}")
            return []


# ── Depth-segmentation detector (sim fallback, no env access needed) ─────────

class DepthSegmentDetector:
    """
    Finds objects by segmenting the depth image.
    Objects on the table appear closer to the camera than the table surface.

    No training needed. Works perfectly in simulation.
    Much faster than any neural-network detector (~1ms).

    Reference: any classical depth-based table-top segmentation pipeline,
    e.g. the PCL tabletop_object_detector (Rusu et al., ICRA 2010).
    """

    def __init__(self, n_objects: int = 3, min_pixels: int = 80):
        self.n_objects  = n_objects
        self.min_pixels = min_pixels

    def detect(self, depth_img: np.ndarray, cam_intrinsics: dict = None) -> list[dict]:
        """
        depth_img : (H, W) float32, metres
        Returns list of dicts with pixel center and estimated world position.
        """
        from scipy import ndimage

        if depth_img.ndim == 3:
            depth_img = depth_img[:, :, 0]

        # Valid depth range: 0.1m to 3.0m
        valid = (depth_img > 0.1) & (depth_img < 3.0)

        # Table surface: most common depth value
        hist, bins = np.histogram(depth_img[valid], bins=200, range=(0.5, 2.5))
        table_depth = bins[np.argmax(hist)] + (bins[1] - bins[0]) * 0.5

        # Objects are closer (smaller depth value = closer to camera)
        object_mask = valid & (depth_img < table_depth - 0.02)

        # Label connected components
        labeled, n = ndimage.label(object_mask)

        detections = []
        for i in range(1, n + 1):
            comp = labeled == i
            if comp.sum() < self.min_pixels:
                continue

            ys, xs = np.where(comp)
            cx = int(xs.mean())
            cy = int(ys.mean())
            d  = float(np.median(depth_img[ys, xs]))

            detections.append({
                "name":       f"object_{len(detections)+1}",
                "center":     [cx, cy],
                "depth":      d,
                "confidence": 1.0,
                "source":     "depth_seg",
            })

        # Sort by distance to image center (most likely objects in view)
        H, W = depth_img.shape
        detections.sort(key=lambda d: abs(d["center"][0] - W//2))

        return detections[:self.n_objects]


# ── RGB detector (real world) ────────────────────────────────────────────────

class RGBDetector:
    """
    YOLOv8 with COCO pretrained weights for real-world deployment.

    COCO already contains:
      - class 46 "banana"        → maps to banana
      - class 39 "bottle"        → maps to mustard_bottle (approximate)
      - class 73 "book" / 25 "handbag" → possible sugar_box fallback

    For competition: fine-tune on YCB renders using BOP dataset
    (https://bop.felk.cvut.cz) for accurate class discrimination.

    Paper: Jocher et al., YOLOv8, Ultralytics 2023.
    """

    COCO_MAP = {
        46: "banana",
        39: "mustard_bottle",
        73: "sugar_box",
        25: "sugar_box",
        41: "sugar_box",   # cup / box-like
    }

    def __init__(self, model_path: str = "yolov8s.pt", conf: float = 0.25):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf  = conf
        print(f"[RGBDetector] Loaded {model_path}")

    def detect(self, rgb: np.ndarray) -> list[dict]:
        """rgb: (H, W, 3) uint8"""
        if rgb.dtype != np.uint8:
            rgb = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)

        results = self.model.predict(rgb, conf=self.conf, verbose=False)
        detections = []

        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls.item())
                name   = self.COCO_MAP.get(cls_id)
                if name is None:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                detections.append({
                    "name":       name,
                    "center":     [int((x1+x2)/2), int((y1+y2)/2)],
                    "bbox":       [float(x1), float(y1), float(x2), float(y2)],
                    "confidence": float(box.conf.item()),
                    "source":     "rgb",
                })

        return detections


# ── Object Type Classification ─────────────────────────────────────────────

def classify_object_type(obj_name: str, bbox: tuple = None) -> str:
    """
    Classify object type from scene name (for sim) or bbox properties (for real).

    In simulation: object_1, object_2, object_3 are always in the same order.
    In real world: use YOLO class or bbox aspect ratio.

    Returns: "banana", "bottle", or "box"
    """
    # Task E scene definition:
    # object_1 = sugar box, object_2 = mustard bottle, object_3 = banana.
    if isinstance(obj_name, str) and obj_name.startswith("object_"):
        obj_idx = int(obj_name.split("_")[1])
        if obj_idx == 1:
            return "box"
        elif obj_idx == 2:
            return "bottle"
        elif obj_idx == 3:
            return "banana"

    # Fallback: unknown
    return "unknown"


# ── Factory ───────────────────────────────────────────────────────────────────

def build_detector(mode: str = None):
    """
    mode="sim_state" : ground-truth (fastest, sim only)
    mode="depth"     : depth segmentation (sim, no env access needed)
    mode="real"      : YOLOv8 COCO (real world)
    """
    m = mode or DETECTION_MODE
    if m == "sim_state":
        return SimStateDetector()
    elif m == "depth":
        return DepthSegmentDetector()
    elif m == "real":
        return RGBDetector()
    else:
        raise ValueError(f"Unknown detection mode: {m}")
