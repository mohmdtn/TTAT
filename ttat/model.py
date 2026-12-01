"""
model.py — Slimmable Multi-Granularity Vision Transformer backbone for TTAT.

Architecture summary
---------------------
A single transformer ENCODER (blocks, norm, head) is shared across three
tokenization granularities (patch sizes). Each granularity has its own:
  - patch embedding (Conv2d with kernel=stride=patch_size)
  - positional embedding (bicubically interpolated from a shared base grid,
    following the standard ViT/DeiT flexible-resolution recipe)
  - CLS token is shared across granularities.

At training time all granularities are forwarded and backpropagated jointly
("sandwich rule", as in slimmable networks / Once-for-All), so the shared
encoder learns representations that are meaningful regardless of which
granularity produced the token sequence.

At test time (see ttat/controller.py) NO gradients are computed; the
Granularity Controller only chooses how to combine/select the branches.
"""

from __future__ import annotations

import math
from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    """Splits an image into non-overlapping patches of `patch_size` and
    linearly projects each patch into `embed_dim`."""

    def __init__(self, img_size: int, patch_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        assert img_size % patch_size == 0, (
            f"img_size ({img_size}) must be divisible by patch_size ({patch_size})"
        )
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, N, D)
        x = self.proj(x)                      # (B, D, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)       # (B, N, D)
        return x


class DropPath(nn.Module):
    """Stochastic Depth (Huang et al., 2016), as used in DeiT/ViT training
    recipes. Randomly zeroes an entire residual branch (per-sample) during
    training with probability `drop_prob`, scaling the surviving branches
    by 1/(1-drop_prob) to keep the expected value unchanged. This is one of
    the single most effective regularizers for training ViTs on small
    datasets (CIFAR-scale) without which they overfit badly — exactly the
    plateau-then-flat pattern seen once train loss collapses toward zero
    while val accuracy stops improving."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # per-sample, broadcast over rest
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize: 0 or 1
        return x.div(keep_prob) * random_tensor


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]        # each (B, heads, N, head_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0,
                 drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, attn_drop=drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop=drop)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


def interpolate_pos_embed(pos_embed: torch.Tensor, base_grid: int, new_grid: int) -> torch.Tensor:
    """Bicubically interpolates a (1, 1+base_grid**2, D) positional embedding
    (CLS + patch tokens) to a new grid size, following the standard ViT
    flexible-resolution recipe (e.g. DeiT, timm `resize_pos_embed`)."""
    if base_grid == new_grid:
        return pos_embed
    cls_pos, patch_pos = pos_embed[:, :1], pos_embed[:, 1:]
    D = patch_pos.shape[-1]
    patch_pos = patch_pos.reshape(1, base_grid, base_grid, D).permute(0, 3, 1, 2)
    patch_pos = F.interpolate(patch_pos, size=(new_grid, new_grid), mode="bicubic", align_corners=False)
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, new_grid * new_grid, D)
    return torch.cat([cls_pos, patch_pos], dim=1)


class SlimmableMultiGranularityViT(nn.Module):
    """
    A ViT whose tokenization granularity is switchable at both train and
    test time. The transformer encoder (blocks + norm + head) is fully
    SHARED across granularities; only patch embedding and positional
    embedding are granularity-specific.

    Parameters
    ----------
    img_size : input resolution (square images assumed)
    patch_sizes : list of patch sizes, e.g. [8, 16, 32]
    num_classes : number of output classes
    embed_dim, depth, num_heads, mlp_ratio : standard ViT hyperparameters
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_sizes: List[int] = (8, 16, 32),
        in_chans: int = 3,
        num_classes: int = 100,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        self.patch_sizes = list(patch_sizes)
        self.img_size = img_size
        self.embed_dim = embed_dim

        # One patch-embedding branch per granularity.
        self.patch_embeds = nn.ModuleDict(
            {str(p): PatchEmbed(img_size, p, in_chans, embed_dim) for p in self.patch_sizes}
        )

        # Shared CLS token.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Base positional embedding is defined at the *finest* granularity's
        # grid size, and interpolated down for coarser granularities. This
        # keeps a single learnable positional-embedding tensor shared across
        # branches (interpolation, not separate parameters, aligns the
        # positional space, which matters for the shared encoder).
        finest_patch = min(self.patch_sizes)
        self.base_grid = img_size // finest_patch
        num_patches_base = self.base_grid ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches_base + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(drop_rate)

        # Shared transformer encoder. Stochastic depth uses a linearly
        # increasing drop-path probability across layers (0 at the input,
        # drop_path_rate at the output) — the standard DeiT/ViT recipe,
        # since later layers benefit from stronger regularization while
        # earlier layers should stay more reliable.
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio, drop=drop_rate, drop_path=dpr[i])
             for i in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward_one_granularity(self, x: torch.Tensor, patch_size: int) -> torch.Tensor:
        """Forward pass through a single granularity branch. Returns logits."""
        assert patch_size in self.patch_sizes, f"Unknown patch size {patch_size}"
        pe = self.patch_embeds[str(patch_size)]
        tokens = pe(x)                                  # (B, N, D)
        B, N, D = tokens.shape

        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)         # (B, 1+N, D)

        grid = pe.grid_size
        pos = interpolate_pos_embed(self.pos_embed, self.base_grid, grid)
        tokens = tokens + pos
        tokens = self.pos_drop(tokens)

        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)

        cls_out = tokens[:, 0]
        logits = self.head(cls_out)
        return logits

    def forward_all_granularities(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        """Runs every granularity branch. Used during training (sandwich
        rule) and during test-time domain-shift signal estimation."""
        return {p: self.forward_one_granularity(x, p) for p in self.patch_sizes}

    def forward(self, x: torch.Tensor, patch_size: int = None) -> torch.Tensor:
        """Default forward: if patch_size is given, run only that branch;
        otherwise run the finest granularity (used as a plain-ViT baseline)."""
        if patch_size is None:
            patch_size = min(self.patch_sizes)
        return self.forward_one_granularity(x, patch_size)
