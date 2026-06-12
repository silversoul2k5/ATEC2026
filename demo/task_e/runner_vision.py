import numpy as np

from demo.task_e.detector import ObjectDetector
from demo.task_e.tracker import ObjectTracker


def _to_numpy(x):

    if x is None:
        return None

    if hasattr(x, "cpu"):
        return x.detach().cpu().numpy()

    return np.asarray(x)


class TaskEVisionRunner:

    def __init__(self):

        self.detector = ObjectDetector()
        self.tracker = ObjectTracker()

        self.frame = 0

    def get_action_spec(self):
        return None

    def predicts(self, obs, current_score):

        self.frame += 1

        img_dict = obs["image"]

        if self.frame % 30 == 0:

            rgb = _to_numpy(
                img_dict["video_rgb"]
            )[0]

            detections = self.detector.detect(rgb)

            self.tracker.update(detections)

            print("\n========== YOLO ==========")

            if len(detections) == 0:
                print("NO DETECTIONS")

            for d in detections:

                print(
                    d["name"],
                    d["center"],
                    f"{d['confidence']:.2f}"
                )

            print("==========================\n")

        return {
            "action": [0.0] * 8,
            "giveup": False,
        }