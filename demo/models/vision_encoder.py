"""
Visual encoder for ATEC Task E.

Architecture: pretrained ResNet-18 for RGB + lightweight depth branch.
Two cameras (head / eye-in-hand) share encoder weights to reduce params.

Tuned for RTX 3080 — ResNet-18 forward pass: ~2ms per batch at 96×96.
"""

import torch
import torch.nn as nn
import torchvision.models as tvm


class DepthBranch(nn.Module):
    """
    Lightweight CNN for processing depth channel independently.
    Separate from RGB because ImageNet pretraining is meaningless for depth.
    """

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(64, out_dim)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """depth: [B, 1, H, W] → [B, out_dim]"""
        x = self.net(depth).flatten(1)
        return self.proj(x)


class ResNetEncoder(nn.Module):
    """
    Dual-branch encoder: pretrained ResNet-18 for RGB + depth CNN.
    Fuses features with a linear projection.

    Two cameras (head, ee) share weights — cuts total param count in half
    vs two separate encoders.
    """

    def __init__(self, out_dim: int = 256, pretrained: bool = True, depth_dim: int = 64):
        super().__init__()

        # RGB branch — pretrained ResNet-18, strip classification head
        resnet = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT if pretrained else None)
        self.rgb_net = nn.Sequential(*list(resnet.children())[:-1])  # → [B, 512, 1, 1]
        rgb_feat_dim = 512

        # Depth branch
        self.depth_net = DepthBranch(out_dim=depth_dim)

        # Final projection: (rgb + depth) → out_dim
        self.proj = nn.Sequential(
            nn.Linear(rgb_feat_dim + depth_dim, out_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim * 2, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        img: [B, 4, H, W]  (channels: RGB=0:3, depth=3)
        Returns: [B, out_dim]
        """
        rgb   = img[:, :3]   # [B, 3, H, W]
        depth = img[:, 3:4]  # [B, 1, H, W]

        rgb_feat   = self.rgb_net(rgb).flatten(1)  # [B, 512]
        depth_feat = self.depth_net(depth)          # [B, depth_dim]

        return self.proj(torch.cat([rgb_feat, depth_feat], dim=1))  # [B, out_dim]


class ProprioEncoder(nn.Module):
    """Small MLP to encode proprioceptive state."""

    def __init__(self, in_dim: int = 16, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Mish(),
            nn.Linear(128, out_dim),
            nn.Mish(),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
