"""
Linear normalizer — maps observations and actions to [-1, 1].

Fitted once from the demo dataset statistics and serialised with the checkpoint.
"""

import torch
import numpy as np
from typing import Dict, Optional


class LinearNormalizer:
    """
    Per-key min-max normalizer.  Maps each key's data from its natural
    range to [-1, 1] using:

        x_norm = 2 * (x - min) / (max - min) - 1

    Works on both numpy arrays and torch tensors.
    """

    def __init__(self):
        self.stats: Dict[str, Dict[str, torch.Tensor]] = {}

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, data: Dict[str, np.ndarray], keys: Optional[list] = None) -> None:
        """
        Compute statistics from data arrays.
        data: {key: np.ndarray of shape [N, dim]}
        """
        if keys is None:
            keys = list(data.keys())
        for key in keys:
            arr = np.asarray(data[key], dtype=np.float32)
            mn  = arr.min(axis=0)
            mx  = arr.max(axis=0)
            # Guard against zero-range features (constant joints etc.)
            scale = np.where(mx - mn < 1e-6, np.ones_like(mn), mx - mn)
            self.stats[key] = {
                "min":   torch.tensor(mn,    dtype=torch.float32),
                "max":   torch.tensor(mx,    dtype=torch.float32),
                "scale": torch.tensor(scale, dtype=torch.float32),
            }

    # ------------------------------------------------------------------
    # Normalization / unnormalization
    # ------------------------------------------------------------------

    def normalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        s = self.stats[key]
        mn    = s["min"].to(x.device)
        scale = s["scale"].to(x.device)
        return 2.0 * (x - mn) / scale - 1.0

    def unnormalize(self, key: str, x: torch.Tensor) -> torch.Tensor:
        s = self.stats[key]
        mn    = s["min"].to(x.device)
        scale = s["scale"].to(x.device)
        return (x + 1.0) / 2.0 * scale + mn

    def normalize_np(self, key: str, x: np.ndarray) -> np.ndarray:
        s  = self.stats[key]
        mn = s["min"].numpy()
        sc = s["scale"].numpy()
        return 2.0 * (x - mn) / sc - 1.0

    def unnormalize_np(self, key: str, x: np.ndarray) -> np.ndarray:
        s  = self.stats[key]
        mn = s["min"].numpy()
        sc = s["scale"].numpy()
        return (x + 1.0) / 2.0 * sc + mn

    def is_fitted(self, key: str) -> bool:
        return key in self.stats

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            k: {sk: sv.cpu() for sk, sv in v.items()}
            for k, v in self.stats.items()
        }

    def load_state_dict(self, sd: dict) -> None:
        self.stats = {
            k: {sk: sv.clone() for sk, sv in v.items()}
            for k, v in sd.items()
        }
