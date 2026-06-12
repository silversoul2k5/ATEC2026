"""
Diffusion Policy training script — ATEC Task E.

Features:
  • Mixed-precision (fp16)   — halves VRAM; RTX 3080 trains at ~7 GB
  • EMA model weights        — better generalisation than final checkpoint
  • Cosine LR schedule       — smooth annealing over 300 epochs
  • TensorBoard logging       — loss curves + per-epoch summaries
  • Automatic best checkpoint selection (by val loss)

Recommended run:
    python training/train_diffusion.py

Typical timing on RTX 3080, batch=128, 300 epochs, 40K samples:
    ~45 min/epoch  →  ~9 hours total for 300 epochs
    Reduce n_epochs to 100 for a fast first check (~3 hours)

Reference:
    Chi et al., "Diffusion Policy: Visuomotor Policy Learning via
    Action Diffusion", RSS 2023.
"""

from __future__ import annotations

import os
import sys
# Ensure repo root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import time
import shutil
import argparse
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, random_split

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from demo.models.diffusion_policy import DiffusionPolicyConvNet
from demo.models.normalizer import LinearNormalizer
from training.task_e.dataset import TaskEDemoDataset

# ── Try to import TensorBoard (optional) ──────────────────────────────────────
try:
    from torch.utils.tensorboard import SummaryWriter
    _TB = True
except ImportError:
    _TB = False


# ──────────────────────────────────────────────────────────────────────────────
# EMA
# ──────────────────────────────────────────────────────────────────────────────

class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = deepcopy(model).eval()
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)


# ──────────────────────────────────────────────────────────────────────────────
# Config (edit here or pass via argparse)
# ──────────────────────────────────────────────────────────────────────────────

DEFAULTS = dict(
    hdf5_path          = "training/data/task_e_demos.h5",
    checkpoint_dir     = "demo/checkpoints",
    log_dir            = "training/logs",

    # Model
    obs_horizon        = 2,
    action_horizon     = 16,
    img_size           = 96,
    visual_feature_dim = 256,
    proprio_feature_dim= 64,
    obs_cond_proj_dim  = 512,
    down_dims          = [256, 512, 1024],  # reduce to [128,256,512] if OOM
    n_train_steps      = 100,
    n_infer_steps      = 10,
    pretrained_encoder = True,

    # Training  (RTX 3080 16GB)
    batch_size   = 128,
    num_workers  = 4,       # keep ≤4 for 16 GB RAM
    lr           = 1e-4,
    weight_decay = 1e-6,
    grad_clip    = 1.0,
    n_epochs     = 300,
    val_split    = 0.1,
    save_every   = 50,
    ema_decay    = 0.9999,
    fp16         = True,
    seed         = 42,
)


# ──────────────────────────────────────────────────────────────────────────────
def build_model(cfg: dict) -> DiffusionPolicyConvNet:
    return DiffusionPolicyConvNet(
        obs_dim=24,
        action_dim=8,
        obs_horizon=cfg["obs_horizon"],
        action_horizon=cfg["action_horizon"],
        visual_feature_dim=cfg["visual_feature_dim"],
        proprio_feature_dim=cfg["proprio_feature_dim"],
        obs_cond_proj_dim=cfg["obs_cond_proj_dim"],
        down_dims=cfg["down_dims"],
        n_diffusion_steps_train=cfg["n_train_steps"],
        n_diffusion_steps_infer=cfg["n_infer_steps"],
        pretrained_encoder=cfg["pretrained_encoder"],
    )


def run_epoch(
    policy: DiffusionPolicyConvNet,
    loader: DataLoader,
    normalizer: LinearNormalizer,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    cfg: dict,
    train: bool,
    ema: EMA | None = None,
) -> float:
    policy.train(train)
    losses = []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            obs = {
                "proprio":  normalizer.normalize("proprio", batch["proprio"].to(device)),
                "head_img": batch["head_img"].to(device),
                "ee_img":   batch["ee_img"].to(device),
            }
            actions = normalizer.normalize("action", batch["action"].to(device))

            if train:
                optimizer.zero_grad(set_to_none=True)
                with autocast(enabled=cfg["fp16"]):
                    loss = policy.compute_loss(obs, actions)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(policy)
            else:
                with autocast(enabled=cfg["fp16"]):
                    loss = policy.compute_loss(obs, actions)

            losses.append(loss.item())

    return float(np.mean(losses))


# ──────────────────────────────────────────────────────────────────────────────
def train(cfg: dict) -> None:
    os.makedirs(cfg["checkpoint_dir"], exist_ok=True)
    os.makedirs(cfg["log_dir"],        exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 65)
    print("ATEC 2026 Task E — Diffusion Policy Training")
    print(f"  Device   : {device}")
    print(f"  Batch    : {cfg['batch_size']}  fp16={cfg['fp16']}")
    print(f"  Epochs   : {cfg['n_epochs']}")
    print(f"  UNet dims: {cfg['down_dims']}")
    print("=" * 65)

    # ── Dataset ──────────────────────────────────────────────────────────
    print("\n[1/4] Dataset")
    dataset = TaskEDemoDataset(
        cfg["hdf5_path"],
        obs_horizon=cfg["obs_horizon"],
        action_horizon=cfg["action_horizon"],
        img_size=cfg["img_size"],
    )

    stats      = dataset.compute_stats()
    normalizer = LinearNormalizer()
    normalizer.fit(stats, keys=["proprio", "action"])

    val_n  = max(1, int(len(dataset) * cfg["val_split"]))
    trn_n  = len(dataset) - val_n
    trn_ds, val_ds = random_split(
        dataset, [trn_n, val_n],
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )
    dl_kw  = dict(num_workers=cfg["num_workers"], pin_memory=True, persistent_workers=cfg["num_workers"] > 0)
    trn_ld = DataLoader(trn_ds, batch_size=cfg["batch_size"], shuffle=True,  drop_last=True, **dl_kw)
    val_ld = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, **dl_kw)
    print(f"  Train={len(trn_ds):,}  Val={len(val_ds):,}")

    # ── Model ─────────────────────────────────────────────────────────────
    print("\n[2/4] Model")
    policy = build_model(cfg).to(device)
    ema    = EMA(policy, decay=cfg["ema_decay"])
    params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"  Trainable params: {params / 1e6:.1f} M")

    # ── Optimiser ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["n_epochs"], eta_min=1e-6)
    scaler    = GradScaler(enabled=cfg["fp16"])

    # ── TensorBoard ───────────────────────────────────────────────────────
    writer = SummaryWriter(cfg["log_dir"]) if _TB else None

    # ── Training loop ─────────────────────────────────────────────────────
    # ── Resume from checkpoint if it exists ──────────────────────────────────────
    start_epoch = 1
    best_val    = float("inf")
    _resume_path = os.path.join(cfg["checkpoint_dir"], "task_e_dp_best.ckpt")
    if os.path.exists(_resume_path):
        print(f"\n  Resuming from {_resume_path}")
        _ckpt = torch.load(_resume_path, map_location=device, weights_only=False)
        policy.load_state_dict(_ckpt["policy_state_dict"])
        ema.model.load_state_dict(_ckpt["policy_state_dict"])
        normalizer.load_state_dict(_ckpt["normalizer_state_dict"])
        optimizer.load_state_dict(_ckpt["optimizer_state_dict"])
        start_epoch = _ckpt["epoch"] + 1
        best_val    = _ckpt["val_loss"]
        for _ in range(_ckpt["epoch"]):
            scheduler.step()
        print(f"  Resumed epoch {_ckpt['epoch']}  val={best_val:.4f}  → continuing from epoch {start_epoch}")

    print("\n[3/4] Training …")
    log_path = os.path.join(cfg["log_dir"], "train.log")

    for epoch in range(1, cfg["n_epochs"] + 1):
        t0       = time.time()
        trn_loss = run_epoch(policy, trn_ld, normalizer, optimizer, scaler, device, cfg, train=True, ema=ema)
        val_loss = run_epoch(ema.model, val_ld, normalizer, optimizer, scaler, device, cfg, train=False)
        scheduler.step()
        dt = time.time() - t0

        lr_now = scheduler.get_last_lr()[0]
        line   = (f"Ep {epoch:4d}/{cfg['n_epochs']}  "
                  f"trn={trn_loss:.4f}  val={val_loss:.4f}  "
                  f"lr={lr_now:.2e}  {dt:.0f}s")
        print(line)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

        if writer:
            writer.add_scalar("loss/train", trn_loss, epoch)
            writer.add_scalar("loss/val",   val_loss, epoch)
            writer.add_scalar("lr",         lr_now,   epoch)

        # ── Save checkpoint ───────────────────────────────────────────────
        is_best     = val_loss < best_val
        save_period = epoch % cfg["save_every"] == 0

        if is_best or save_period:
            ckpt = {
                "epoch":                  epoch,
                "policy_state_dict":      ema.model.state_dict(),
                "normalizer_state_dict":  normalizer.state_dict(),
                "optimizer_state_dict":   optimizer.state_dict(),
                "train_loss":             trn_loss,
                "val_loss":               val_loss,
                "config":                 cfg,
            }
            name = "task_e_dp_best.ckpt" if is_best else f"task_e_dp_ep{epoch:04d}.ckpt"
            path = os.path.join(cfg["checkpoint_dir"], name)
            torch.save(ckpt, path)
            if is_best:
                best_val = val_loss
                print(f"  ★ New best val={best_val:.4f}  → {path}")

    # ── Finalise ──────────────────────────────────────────────────────────
    best_src = os.path.join(cfg["checkpoint_dir"], "task_e_dp_best.ckpt")
    best_dst = os.path.join(cfg["checkpoint_dir"], "task_e_dp.ckpt")
    if os.path.exists(best_src):
        shutil.copy(best_src, best_dst)
        print(f"\n[4/4] Best checkpoint → {best_dst}")
    print(f"  Best val loss: {best_val:.4f}")

    if writer:
        writer.close()


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5",        default=DEFAULTS["hdf5_path"])
    parser.add_argument("--ckpt_dir",    default=DEFAULTS["checkpoint_dir"])
    parser.add_argument("--n_epochs",    type=int,   default=DEFAULTS["n_epochs"])
    parser.add_argument("--batch_size",  type=int,   default=DEFAULTS["batch_size"])
    parser.add_argument("--lr",          type=float, default=DEFAULTS["lr"])
    parser.add_argument("--img_size",    type=int,   default=DEFAULTS["img_size"])
    parser.add_argument("--no_fp16",     action="store_true")
    parser.add_argument("--small",       action="store_true",
                        help="Use [128,256,512] UNet dims (less VRAM)")
    args = parser.parse_args()

    cfg = dict(DEFAULTS)
    cfg.update({
        "hdf5_path":       args.hdf5,
        "checkpoint_dir":  args.ckpt_dir,
        "n_epochs":        args.n_epochs,
        "batch_size":      args.batch_size,
        "lr":              args.lr,
        "img_size":        args.img_size,
        "fp16":            not args.no_fp16,
    })
    if args.small:
        cfg["down_dims"] = [128, 256, 512]
        print("[train] Using small UNet [128,256,512]")

    train(cfg)
