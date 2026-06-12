"""
HDF5-backed dataset for ATEC Task E demonstrations.

Storage format per episode:
  episode_00000/
    proprio    [T, 16]       float32
    head_img   [T, H, W, 4] uint8   (stored compressed)
    ee_img     [T, H, W, 4] uint8
    actions    [T, 8]        float32

Lazy-loads from HDF5 (no full-dataset RAM preload).
Fits comfortably in 16 GB RAM even for large datasets.
"""

import os
import numpy as np
import torch
import h5py
import cv2
from torch.utils.data import Dataset


class TaskEDemoDataset(Dataset):
    """
    Samples (obs_horizon, action_horizon) windows from recorded demos.

    For each sample:
      obs_t   : obs window  [t - T_obs + 1 ... t]     (padded at episode start)
      action_t: action window [t ... t + T_act - 1]   (padded at episode end)
    """

    def __init__(
        self,
        hdf5_path:     str,
        obs_horizon:   int = 2,
        action_horizon: int = 16,
        img_size:      int = 96,
    ):
        assert os.path.exists(hdf5_path), f"Dataset not found: {hdf5_path}"

        self.hdf5_path     = hdf5_path
        self.obs_horizon   = obs_horizon
        self.act_horizon   = action_horizon
        self.img_size      = img_size

        # Build flat index of (episode_key, timestep, ep_length)
        self.index: list[tuple[str, int, int]] = []
        with h5py.File(hdf5_path, "r") as f:
            for ep_key in sorted(f.keys()):
                T = f[ep_key]["actions"].shape[0]
                for t in range(T):
                    self.index.append((ep_key, t, T))

        print(f"[Dataset] {len(self.index):,} samples from {hdf5_path}")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        ep_key, t, T = self.index[idx]

        with h5py.File(self.hdf5_path, "r") as f:
            ep = f[ep_key]

            # Observation window indices (clamped at episode boundaries)
            obs_idx = [max(0, t - (self.obs_horizon - 1 - i)) for i in range(self.obs_horizon)]

            # Action window indices (clamp last action for padding)
            act_idx = [min(t + i, T - 1) for i in range(self.act_horizon)]

            proprios  = np.stack([ep["proprio"][i]   for i in obs_idx]).astype(np.float32)
            actions   = np.stack([ep["actions"][i]   for i in act_idx]).astype(np.float32)
            head_imgs = np.stack([self._proc(ep["head_img"][i]) for i in obs_idx])
            ee_imgs   = np.stack([self._proc(ep["ee_img"][i])   for i in obs_idx])

        return {
            "proprio":  torch.from_numpy(proprios),    # [T_obs, 16]
            "head_img": torch.from_numpy(head_imgs),   # [T_obs, 4, H, W]
            "ee_img":   torch.from_numpy(ee_imgs),
            "action":   torch.from_numpy(actions),     # [T_act, 8]
        }

    def _proc(self, img: np.ndarray) -> np.ndarray:
        """[H_orig, W_orig, 4] uint8 → [4, img_size, img_size] float32."""
        rgb   = cv2.resize(img[:, :, :3], (self.img_size, self.img_size)).astype(np.float32) / 255.0
        depth_raw = img[:, :, 3].astype(np.float32) if img.shape[2] >= 4 else np.zeros(img.shape[:2], np.float32)
        depth = np.clip(
            cv2.resize(depth_raw, (self.img_size, self.img_size)) / 3.0, 0.0, 1.0
        )[:, :, None]
        out4  = np.concatenate([rgb, depth], axis=2)   # [H, W, 4]
        return out4.transpose(2, 0, 1)                  # [4, H, W]

    def compute_stats(self) -> dict[str, np.ndarray]:
        """Collect proprio and action arrays for normalizer fitting."""
        proprios, actions = [], []
        with h5py.File(self.hdf5_path, "r") as f:
            for ep_key in sorted(f.keys()):
                proprios.append(f[ep_key]["proprio"][:])
                actions.append(f[ep_key]["actions"][:])
        return {
            "proprio": np.concatenate(proprios, axis=0),
            "action":  np.concatenate(actions,  axis=0),
        }
