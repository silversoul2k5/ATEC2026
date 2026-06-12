"""
Task A runner — Off-road Navigation (B2Piper).
Stub: replace with trained RL locomotion policy.
"""
import numpy as np

class TaskARunner:
    def get_action_spec(self):
        return None

    def predicts(self, obs, current_score):
        prop = obs.get("proprioception", [])
        n_act = max(len(prop), 20)  # B2Piper = 20 DoF
        return {"action": [0.0] * n_act, "giveup": False}
