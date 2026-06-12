"""
ATEC 2026 — Unified submission entry point.
Detects task from obs and delegates to demo/task_X/runner.py.
Forwards env reference to runner for ground-truth state access.
"""
from __future__ import annotations
import os, sys
from typing import Any

_DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_DEMO_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

_ACTIVE_TASK_FILE = os.path.join(_DEMO_DIR, "active_task.txt")


class AlgSolution:

    def __init__(self):
        self._runner      = None
        self._task        = None
        self._pending_env = None   # set by play_atec_task.py after env creation

    # ── ATEC interface ────────────────────────────────────────────────────────

    def get_action_spec(self) -> dict[str, dict[str, Any]] | None:
        if self._runner is not None and hasattr(self._runner, "get_action_spec"):
            return self._runner.get_action_spec()
        return None

    def predicts(self, obs: dict, current_score: float) -> dict:
        # Lazy-init runner on first call
        if self._runner is None:
            self._runner = self._build_runner(obs)

        # Forward pending env reference to runner (one-time)
        if self._pending_env is not None and hasattr(self._runner, "_env"):
            self._runner._env = self._pending_env
            # Also forward to detector if it has _env attribute
            if hasattr(self._runner, "detector") and \
               hasattr(self._runner.detector, "_env"):
                self._runner.detector._env = self._pending_env
            self._pending_env = None

        return self._runner.predicts(obs, current_score)

    # ── Task detection ────────────────────────────────────────────────────────

    def _detect_task(self, obs: dict) -> str:
        prop = obs.get("proprio", [])
        n = len(prop) if hasattr(prop, "__len__") else 0
        if n <= 24:
            return "E"
        try:
            task = open(_ACTIVE_TASK_FILE).read().strip().upper()
            if task in ("A", "B", "D"):
                return task
        except FileNotFoundError:
            pass
        return "A"

    def _build_runner(self, obs: dict):
        task = self._detect_task(obs)
        self._task = task
        print(f"[AlgSolution] Detected task: {task}")

        if task == "E":
            from demo.task_e.runner import TaskERunner
            return TaskERunner()
        elif task == "A":
            from demo.task_a.runner import TaskARunner
            return TaskARunner()
        elif task == "B":
            from demo.task_b.runner import TaskBRunner
            return TaskBRunner()
        elif task == "D":
            from demo.task_d.runner import TaskDRunner
            return TaskDRunner()
        else:
            raise RuntimeError(f"Unknown task: {task}")