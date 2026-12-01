"""Vision Encoder: ConvStem -> optional SpatialBlock(s) -> RMSNorm -> Pool (mean | linear | rope_linear)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from grpong.modules.blocks import RMSNorm, RoPE2D, SwiGLU


class ConvStem(nn.Module):
    """Strided 3x3 Conv2d + SiLU stem mapping (N, C_0, 64, 64) -> (N, G*G, C_last)."""

    def __init__(self, channels: list[int]) -> None:
        super().__init__()
        assert len(channels) >= 2, f"channels needs at least [in, out], got {channels}"
        layers: list[nn.Module] = []
        for c_in, c_out in zip(channels[:-1], channels[1:]):
            layers.append(nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1))
            layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(2).transpose(1, 2)


class SpatialBlock(nn.Module):
    """Pre-Norm 2D Self-Attention (RoPE2D) + SwiGLU on the spatial grid."""

    def __init__(self, d_model: int, n_heads: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, 2 * d_model, dropout=dropout)

    def forward(self, x: torch.Tensor, rope: RoPE2D, grid_h: int, grid_w: int) -> torch.Tensor:
        N, L, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(N, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = rope(q, grid_h, grid_w)
        k = rope(k, grid_h, grid_w)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(N, L, D))
        x = x + self.ffn(self.norm2(x))
        return x


class LinearPool(nn.Module):
    """Compress spatial tokens -> 1 frame vector via learned softmax attention pooling."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        weights = self.score(x).softmax(dim=1)
        return (weights * x).sum(dim=1)


class RoPE2DLinearPool(nn.Module):
    """Compress spatial tokens -> 1 frame vector via RoPE2D-rotated attention pooling."""

    def __init__(self, d_model: int, base: float = 100.0, grid_size: int = 8) -> None:
        super().__init__()
        self.rope = RoPE2D(d_model, base=base, grid_size=grid_size)
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        x_rot = self.rope(x, grid_h, grid_w)
        weights = self.score(x_rot).softmax(dim=1)
        return (weights * x_rot).sum(dim=1)


class VisionEncoder(nn.Module):
    """Encode raw RGB frames (B, T, 3, 64, 64) -> frame embeddings (B, T, d_model)."""

    def __init__(
        self,
        channels: list[int],
        rope_base: float = 100.0,
        n_layers: int = 0,
        n_heads: int = 2,
        pool_type: str = "rope_linear",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert pool_type in ("mean", "linear", "rope_linear"), f"Unknown pool_type: {pool_type}"
        self.d_model = channels[-1]
        self.grid_size = 64 // (2 ** (len(channels) - 1))
        self.pool_type = pool_type
        self.stem = ConvStem(channels)
        self.blocks = nn.ModuleList([SpatialBlock(self.d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.rope_attn = RoPE2D(self.d_model // n_heads, base=rope_base, grid_size=self.grid_size) if n_layers > 0 else None
        self.norm = RMSNorm(self.d_model)
        if pool_type == "linear":
            self.pool: nn.Module | None = LinearPool(self.d_model)
        elif pool_type == "rope_linear":
            self.pool = RoPE2DLinearPool(self.d_model, base=rope_base, grid_size=self.grid_size)
        else:
            self.pool = None

    def encode_frames(self, frames_flat: torch.Tensor) -> torch.Tensor:
        """Encode (N, 3, 64, 64) -> (N, d_model)."""
        x = self.stem(frames_flat)
        if self.rope_attn is not None:
            for blk in self.blocks:
                x = blk(x, self.rope_attn, self.grid_size, self.grid_size)
        x = self.norm(x)
        if self.pool is None:
            return x.mean(dim=1)
        return self.pool(x, self.grid_size, self.grid_size)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = frames.shape
        embs = self.encode_frames(frames.reshape(B * T, C, H, W))
        return embs.reshape(B, T, self.d_model)
