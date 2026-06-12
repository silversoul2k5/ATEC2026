"""
Task D runner — Obstacle Traversal (B2Piper).
Stub: replace with trained RL locomotion + obstacle detection.
"""
import numpy as np

class TaskDRunner:
    def get_action_spec(self):
        return None

    def predicts(self, obs, current_score):
        prop = obs.get("proprioception", [])
        n_act = max(len(prop), 20)
        return {"action": [0.0] * n_act, "giveup": False}
