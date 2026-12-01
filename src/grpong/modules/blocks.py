"""Core textbook Transformer building blocks: RMSNorm, RoPE (1D), RoPE2D (axial), and fused SwiGLU."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs (x_{2i}, x_{2i+1}) using (cos, sin) of shape (S, D // 2)."""
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class RMSNorm(nn.RMSNorm):
    """RMSNorm that matches weight dtype to input dtype so bf16-mixed dispatches the fused kernel."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight is None or self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


class RoPE(nn.Module):
    """1D Rotary Position Embedding (RoFormer) with cached cos/sin tables."""

    inv_freq: torch.Tensor
    cos_cache: torch.Tensor
    sin_cache: torch.Tensor

    def __init__(self, dim: int, base: float = 10000.0, max_seq_len: int = 2048) -> None:
        super().__init__()
        assert dim % 2 == 0, f"dim must be even, got {dim}"
        half = dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cache", torch.empty(0), persistent=False)
        self.register_buffer("sin_cache", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        pos = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        angles = torch.outer(pos, self.inv_freq)
        self.cos_cache = angles.cos()
        self.sin_cache = angles.sin()

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Apply 1D RoPE along the sequence dim (-2) of x: (..., S, D) -> (..., S, D)."""
        need = offset + x.shape[-2]
        if need > self.cos_cache.shape[0]:
            self._build_cache(max(need, self.cos_cache.shape[0] * 2))
        return _rotate_pairs(x, self.cos_cache[offset:need], self.sin_cache[offset:need])


class RoPE2D(nn.Module):
    """2D Axial Rotary Position Embedding with cached grid tables."""

    inv_freq: torch.Tensor
    cos_cache: torch.Tensor
    sin_cache: torch.Tensor

    def __init__(self, dim: int, base: float = 100.0, grid_size: int = 8) -> None:
        super().__init__()
        assert dim % 4 == 0, f"dim must be divisible by 4, got {dim}"
        quarter = dim // 4
        inv_freq = 1.0 / (base ** (torch.arange(0, quarter, dtype=torch.float32) / quarter))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_grid: tuple[int, int] = (0, 0)
        self.register_buffer("cos_cache", torch.empty(0), persistent=False)
        self.register_buffer("sin_cache", torch.empty(0), persistent=False)
        self._build_cache(grid_size, grid_size)

    def _build_cache(self, grid_h: int, grid_w: int) -> None:
        dev, dtype = self.inv_freq.device, self.inv_freq.dtype
        y = torch.arange(grid_h, device=dev, dtype=dtype)
        x = torch.arange(grid_w, device=dev, dtype=dtype)
        fy = torch.outer(y, self.inv_freq)[:, None, :].expand(grid_h, grid_w, -1)
        fx = torch.outer(x, self.inv_freq)[None, :, :].expand(grid_h, grid_w, -1)
        angles = torch.cat((fy, fx), dim=-1).reshape(grid_h * grid_w, -1)
        self.cos_cache = angles.cos()
        self.sin_cache = angles.sin()
        self._cached_grid = (grid_h, grid_w)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        """Apply 2D axial RoPE to spatial tokens (..., grid_h * grid_w, D)."""
        if (grid_h, grid_w) != self._cached_grid:
            self._build_cache(grid_h, grid_w)
        return _rotate_pairs(x, self.cos_cache, self.sin_cache)


class SwiGLU(nn.Module):
    """Fused Gated Feed-Forward Network: W_down(SiLU(gate) * up)."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))
