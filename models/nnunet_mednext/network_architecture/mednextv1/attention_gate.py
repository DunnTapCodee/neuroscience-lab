"""Lightweight 2D/3D Attention Gate (Oktay et al., 2018) for MedNeXt skip connections."""
from __future__ import annotations

import torch
import torch.nn as nn


class AttentionGate(nn.Module):
    """Spatial attention gate using decoder gating signal to filter encoder skip features.

    Computes:
        alpha = sigmoid(psi(relu(W_x(x) + W_g(g))))
        out   = x * alpha

    Accepts ``dummy_tensor=None`` for compatibility with PyTorch
    ``torch.utils.checkpoint.checkpoint`` in MedNeXt-M/L.
    """

    def __init__(
        self,
        in_channels: int,
        inter_channels: int | None = None,
        reduction: int = 2,
        dim: str = "3d",
    ):
        super().__init__()
        if dim not in ("2d", "3d"):
            raise ValueError(f"dim must be '2d' or '3d', got {dim!r}")
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if reduction < 1:
            raise ValueError(f"reduction must be >= 1, got {reduction}")

        if inter_channels is None:
            inter_channels = max(1, in_channels // reduction)
        if inter_channels < 1:
            raise ValueError(f"inter_channels must be >= 1, got {inter_channels}")

        conv = nn.Conv3d if dim == "3d" else nn.Conv2d

        self.in_channels = in_channels
        self.inter_channels = inter_channels
        self.dim = dim

        self.W_x = conv(in_channels, inter_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.W_g = conv(in_channels, inter_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.psi = conv(inter_channels, 1, kernel_size=1, stride=1, padding=0, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, g: torch.Tensor, dummy_tensor=None) -> torch.Tensor:
        q = self.relu(self.W_x(x) + self.W_g(g))
        alpha = self.sigmoid(self.psi(q))
        return x * alpha
