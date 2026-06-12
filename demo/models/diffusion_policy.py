"""
Diffusion Policy — ConvNet1D variant (Chi et al., RSS 2023).

Chosen over ACT (competition baseline) because diffusion models naturally
handle multimodal grasp distributions — critical when the same object can
be grasped from multiple valid orientations.

Architecture summary:
  ┌─────────────────────────────────────────────────────────┐
  │  Observation encoding                                    │
  │  head_img [B,T_obs,4,H,W] ──┐                          │
  │                              ├─ ResNetEncoder ─┐         │
  │  ee_img   [B,T_obs,4,H,W] ──┘                 ├─ obs   │
  │  proprio  [B,T_obs,16]    ── ProprioEncoder ───┘  proj  │
  └─────────────────────────────────────────────────────────┘
              ↓ obs_cond [B, 512]
  ┌─────────────────────────────────────────────────────────┐
  │  ConvNet1D UNet noise predictor                          │
  │  noisy_action [B, T_a, 8] + timestep [B] → noise [B,T_a,8] │
  └─────────────────────────────────────────────────────────┘
              ↓ DDIM 10-step reverse process
  ┌─────────────────────────────────────────────────────────┐
  │  action_chunk [B, action_horizon, 8]  (normalized)       │
  └─────────────────────────────────────────────────────────┘

Hardware: RTX 3080 16GB
  Training  (batch=128, fp16): ~7 GB VRAM, ~45 min/epoch
  Inference (batch=1):         ~100 ms per action chunk (10 DDIM steps)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vision_encoder import ResNetEncoder, ProprioEncoder
from .noise_scheduler import DDPMScheduler, DDIMScheduler


# ──────────────────────────────────────────────────────────────────────────────
# Utility layers
# ──────────────────────────────────────────────────────────────────────────────

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal diffusion-step embedding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = math.log(10_000) / (half - 1)
        freq = torch.exp(torch.arange(half, device=t.device) * -freq)
        emb  = t.float().unsqueeze(1) * freq.unsqueeze(0)  # [B, half]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)    # [B, dim]


class Conv1dBlock(nn.Module):
    """Conv1d → GroupNorm → Mish, the basic building block."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 5, n_groups: int = 8):
        super().__init__()
        # GroupNorm requires out_ch % n_groups == 0
        if out_ch % n_groups != 0:
            n_groups = 1
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, k, padding=k // 2),
            nn.GroupNorm(n_groups, out_ch),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FiLMResBlock1d(nn.Module):
    """
    Residual 1D ConvNet block with FiLM conditioning.
    cond → (scale, bias) applied to intermediate feature map.
    """

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, k: int = 5, n_groups: int = 8):
        super().__init__()
        self.conv1 = Conv1dBlock(in_ch,  out_ch, k, n_groups)
        self.conv2 = Conv1dBlock(out_ch, out_ch, k, n_groups)

        # FiLM: predict per-channel scale and bias from conditioning
        self.film  = nn.Linear(cond_dim, out_ch * 2)

        # Residual projection when in_ch ≠ out_ch
        self.skip  = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x:    [B, in_ch,  T]
        cond: [B, cond_dim]
        """
        h = self.conv1(x)

        # FiLM modulation
        film          = self.film(cond)                    # [B, out_ch * 2]
        scale, bias   = film.chunk(2, dim=-1)              # [B, out_ch] each
        h             = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)

        h = self.conv2(h)
        return h + self.skip(x)


# ──────────────────────────────────────────────────────────────────────────────
# 1D UNet noise predictor
# ──────────────────────────────────────────────────────────────────────────────

class ConvNet1DNoisePredictor(nn.Module):
    """
    Temporal 1D UNet for noise prediction.

    down_dims = [256, 512, 1024] with RTX 3080 16GB.
    Reduce to [128, 256, 512] if VRAM is tight during long training runs.
    """

    def __init__(
        self,
        action_dim:          int,
        obs_cond_dim:        int,
        down_dims:           list,
        step_emb_dim:        int = 256,
        kernel_size:         int = 5,
        n_groups:            int = 8,
    ):
        super().__init__()

        # ── Time embedding ──────────────────────────────────────────────
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(step_emb_dim),
            nn.Linear(step_emb_dim, step_emb_dim * 4),
            nn.Mish(),
            nn.Linear(step_emb_dim * 4, step_emb_dim),
        )
        cond_dim = obs_cond_dim + step_emb_dim  # full conditioning vector

        # ── Encoder ─────────────────────────────────────────────────────
        # channel dims: [action_dim, down_dims[0], down_dims[1], ...]
        enc_dims = [action_dim] + list(down_dims)
        self.encoder = nn.ModuleList([
            FiLMResBlock1d(enc_dims[i], enc_dims[i + 1], cond_dim, kernel_size, n_groups)
            for i in range(len(enc_dims) - 1)
        ])

        # ── Bottleneck ──────────────────────────────────────────────────
        self.mid = FiLMResBlock1d(down_dims[-1], down_dims[-1], cond_dim, kernel_size, n_groups)

        # ── Decoder ─────────────────────────────────────────────────────
        # Each decoder block receives: current activations + encoder skip (concat)
        # skip[i] comes from encoder[-(i+2)] (all enc outputs except the deepest)
        # dec[0]: in = down_dims[-1] + down_dims[-2], out = down_dims[-2]
        # dec[1]: in = down_dims[-2] + down_dims[-3], out = down_dims[-3]  ...
        self.decoder = nn.ModuleList()
        n = len(down_dims)
        for i in range(n - 1):
            in_ch  = down_dims[-(i + 1)] + down_dims[-(i + 2)]
            out_ch = down_dims[-(i + 2)]
            self.decoder.append(
                FiLMResBlock1d(in_ch, out_ch, cond_dim, kernel_size, n_groups)
            )

        # ── Output projection ───────────────────────────────────────────
        self.out_proj = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size, n_groups),
            nn.Conv1d(down_dims[0], action_dim, 1),
        )

    def forward(
        self,
        noisy_action: torch.Tensor,   # [B, T_a, action_dim]
        timestep:     torch.Tensor,   # [B]
        obs_cond:     torch.Tensor,   # [B, obs_cond_dim]
    ) -> torch.Tensor:
        """Returns predicted noise [B, T_a, action_dim]."""

        # Build conditioning vector
        t_emb = self.time_emb(timestep)              # [B, step_emb_dim]
        cond  = torch.cat([obs_cond, t_emb], dim=-1) # [B, cond_dim]

        # Channels-first for Conv1d: [B, T_a, C] → [B, C, T_a]
        x = noisy_action.transpose(1, 2)

        # Encoder — collect skip connections
        skips = []
        for block in self.encoder:
            x = block(x, cond)
            skips.append(x)

        # Bottleneck
        x = self.mid(x, cond)

        # Decoder — fuse with reversed encoder skips (excluding deepest)
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            x = torch.cat([x, skip], dim=1)
            x = block(x, cond)

        x = self.out_proj(x)  # [B, action_dim, T_a]
        return x.transpose(1, 2)  # [B, T_a, action_dim]


# ──────────────────────────────────────────────────────────────────────────────
# Full Diffusion Policy
# ──────────────────────────────────────────────────────────────────────────────

class DiffusionPolicyConvNet(nn.Module):
    """
    Full Diffusion Policy (ConvNet1D) for ATEC Task E.

    Key hyper-parameters (defaults tuned for RTX 3080 16GB):
      obs_horizon    = 2    (2 obs steps as context)
      action_horizon = 16   (predict 16 steps ahead)
      exec_horizon   = 8    (execute 8 before replanning)
      n_infer_steps  = 10   (DDIM denoising steps)
      down_dims      = [256, 512, 1024]
    """

    def __init__(
        self,
        obs_dim:                int  = 24,
        action_dim:             int  = 8,
        obs_horizon:            int  = 2,
        action_horizon:         int  = 16,
        visual_feature_dim:     int  = 256,
        proprio_feature_dim:    int  = 64,
        obs_cond_proj_dim:      int  = 512,
        down_dims:              list = None,
        step_emb_dim:           int  = 256,
        n_diffusion_steps_train: int = 100,
        n_diffusion_steps_infer: int = 10,
        pretrained_encoder:     bool = True,
    ):
        super().__init__()
        if down_dims is None:
            down_dims = [256, 512, 1024]

        self.obs_horizon    = obs_horizon
        self.action_horizon = action_horizon
        self.action_dim     = action_dim

        # ── Encoders (shared weights across cameras and time steps) ──────
        self.img_encoder    = ResNetEncoder(out_dim=visual_feature_dim,   pretrained=pretrained_encoder)
        self.proprio_encoder = ProprioEncoder(in_dim=obs_dim, out_dim=proprio_feature_dim)

        # single-step obs dim: 2 cameras + proprio
        single_obs_dim = visual_feature_dim * 2 + proprio_feature_dim  # 576
        raw_cond_dim   = single_obs_dim * obs_horizon                   # 1152

        # Project to a compact conditioning vector
        self.obs_proj = nn.Sequential(
            nn.Linear(raw_cond_dim, obs_cond_proj_dim * 2),
            nn.Mish(),
            nn.Linear(obs_cond_proj_dim * 2, obs_cond_proj_dim),
            nn.LayerNorm(obs_cond_proj_dim),
        )

        # ── Noise predictor (UNet1D) ──────────────────────────────────────
        self.noise_pred = ConvNet1DNoisePredictor(
            action_dim=action_dim,
            obs_cond_dim=obs_cond_proj_dim,
            down_dims=down_dims,
            step_emb_dim=step_emb_dim,
        )

        # ── Noise schedulers ─────────────────────────────────────────────
        self.ddpm = DDPMScheduler(num_train_timesteps=n_diffusion_steps_train)
        self.ddim = DDIMScheduler(
            num_train_timesteps=n_diffusion_steps_train,
            num_infer_timesteps=n_diffusion_steps_infer,
        )

    # ------------------------------------------------------------------

    def _encode_obs(self, obs: dict) -> torch.Tensor:
        """
        Encode all observation timesteps into a single conditioning vector.

        obs keys:
          'proprio'  : [B, T_obs, proprio_dim]
          'head_img' : [B, T_obs, 4, H, W]
          'ee_img'   : [B, T_obs, 4, H, W]

        Returns: [B, obs_cond_proj_dim]
        """
        B, T = obs["proprio"].shape[:2]
        feats = []

        for t in range(T):
            head_f  = self.img_encoder(obs["head_img"][:, t])    # [B, vis_feat]
            ee_f    = self.img_encoder(obs["ee_img"][:, t])       # [B, vis_feat]
            prop_f  = self.proprio_encoder(obs["proprio"][:, t])  # [B, prop_feat]
            feats.append(torch.cat([head_f, ee_f, prop_f], dim=-1))

        return self.obs_proj(torch.cat(feats, dim=-1))  # [B, cond_dim]

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def compute_loss(self, obs: dict, actions: torch.Tensor) -> torch.Tensor:
        """
        DDPM training loss (predict-noise objective).

        obs:     encoded observation dict (normalised)
        actions: [B, action_horizon, action_dim]  (normalised to [-1,1])
        """
        B      = actions.shape[0]
        device = actions.device

        obs_cond = self._encode_obs(obs)
        timestep = self.ddpm.sample_timesteps(B).to(device)
        noise    = torch.randn_like(actions)
        noisy_a  = self.ddpm.add_noise(actions, noise, timestep)

        pred_noise = self.noise_pred(noisy_a, timestep, obs_cond)
        return F.mse_loss(pred_noise, noise)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_action(self, obs: dict) -> torch.Tensor:
        """
        DDIM inference → action chunk.

        Returns: [B, action_horizon, action_dim]  (still normalised — caller unnormalises)
        """
        device   = next(self.parameters()).device
        B        = obs["proprio"].shape[0]
        obs_cond = self._encode_obs(obs)

        # Start from pure Gaussian noise
        x = torch.randn(B, self.action_horizon, self.action_dim, device=device)

        x = self.ddim.sample(
            noise_predictor=lambda a, t, c: self.noise_pred(a, t, c),
            noisy_action=x,
            obs_cond=obs_cond,
            device=device,
        )
        return x
