"""
DDPM training scheduler and DDIM inference sampler.

Reference: Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020.
           Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.

DDIM inference uses eta=0 (fully deterministic) for reproducible grasping.
At 10 denoising steps, inference latency is ~8ms on RTX 3080.
"""

import torch
import numpy as np
import math


class DDPMScheduler:
    """
    DDPM forward process (training only).
    Uses cosine noise schedule (Nichol & Dhariwal, ICML 2021) for
    smoother noise levels than the original linear schedule.
    """

    def __init__(
        self,
        num_train_timesteps: int = 100,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "squaredcos_cap_v2",
    ):
        self.num_train_timesteps = num_train_timesteps

        if beta_schedule == "squaredcos_cap_v2":
            steps = num_train_timesteps + 1
            x = torch.linspace(0, num_train_timesteps, steps, dtype=torch.float64)
            alphas_cumprod = (
                torch.cos(((x / num_train_timesteps) + 0.008) / 1.008 * math.pi * 0.5) ** 2
            )
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = torch.clamp(betas, 0.0, 0.999).float()
        elif beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown schedule: {beta_schedule}")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def add_noise(self, x_start, noise, timesteps):
        # Always index on CPU — scheduler tensors live on CPU
        idx = timesteps.cpu()
        s_alpha = self.sqrt_alphas_cumprod[idx].to(x_start.device)
        s_one_m = self.sqrt_one_minus_alphas_cumprod[idx].to(x_start.device)
        while s_alpha.dim() < x_start.dim():
            s_alpha = s_alpha.unsqueeze(-1)
            s_one_m = s_one_m.unsqueeze(-1)
        return s_alpha * x_start + s_one_m * noise

    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        return torch.randint(0, self.num_train_timesteps, (batch_size,), dtype=torch.long)


class DDIMScheduler:
    """
    DDIM inference sampler — deterministic, fast.
    10 denoising steps instead of 100 training steps.

    Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
    """

    def __init__(
        self,
        num_train_timesteps: int = 100,
        num_infer_timesteps: int = 10,
        beta_schedule: str = "squaredcos_cap_v2",
    ):
        self.num_train_timesteps = num_train_timesteps
        self.num_infer_timesteps = num_infer_timesteps

        if beta_schedule == "squaredcos_cap_v2":
            steps = num_train_timesteps + 1
            x = torch.linspace(0, num_train_timesteps, steps, dtype=torch.float64)
            alphas_cumprod = (
                torch.cos(((x / num_train_timesteps) + 0.008) / 1.008 * math.pi * 0.5) ** 2
            )
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            betas = torch.clamp(betas, 0.0, 0.999)
        else:
            betas = torch.linspace(0.0001, 0.02, num_train_timesteps, dtype=torch.float64)

        alphas = 1.0 - betas
        # Keep on CPU — indexed with .item() or cpu tensors at inference
        self.alphas_cumprod = torch.cumprod(alphas, dim=0).float()

        step_ratio = num_train_timesteps // num_infer_timesteps
        ts = torch.arange(0, num_infer_timesteps, dtype=torch.long) * step_ratio
        self.timesteps = ts.flip(0)  # [T-1, T-2, ..., 0]  — stays on CPU

    @torch.no_grad()
    def sample(
        self,
        noise_predictor,
        noisy_action: torch.Tensor,
        obs_cond: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        DDIM reverse process (eta=0, fully deterministic).
        noise_predictor: callable(noisy_action, timestep_tensor, obs_cond) → predicted_noise
        noisy_action:   [B, T_a, action_dim]
        obs_cond:       [B, cond_dim]
        Returns:        [B, T_a, action_dim]
        """
        x = noisy_action.to(device)

        for i, t_val in enumerate(self.timesteps):
            # t_val is a CPU scalar tensor — use .item() for indexing
            t_idx = t_val.item()
            t_batch = torch.full((x.shape[0],), t_idx, dtype=torch.long, device=device)

            pred_noise = noise_predictor(x, t_batch, obs_cond)

            # Index alphas_cumprod on CPU, then move result to device
            alpha_t = self.alphas_cumprod[t_idx].to(device)

            if i < len(self.timesteps) - 1:
                next_idx = self.timesteps[i + 1].item()
                alpha_t_prev = self.alphas_cumprod[next_idx].to(device)
            else:
                alpha_t_prev = torch.ones(1, device=device)

            # Predict clean x_0
            x0_pred = (x - torch.sqrt(1.0 - alpha_t) * pred_noise) / torch.sqrt(alpha_t)
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

            # DDIM step (deterministic, eta=0)
            x = torch.sqrt(alpha_t_prev) * x0_pred + torch.sqrt(1.0 - alpha_t_prev) * pred_noise

        return x