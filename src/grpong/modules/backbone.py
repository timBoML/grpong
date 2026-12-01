"""Causal Temporal Backbone with 1s sliding window (W=24), <BOS> sink, and streaming KVCache."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from grpong.modules.blocks import RMSNorm, RoPE, SwiGLU


def sliding_window_mask(T: int, window_size: int = 24, device: torch.device | None = None) -> torch.Tensor:
    """Boolean SDPA mask (T+1, T+1): causal, <BOS> (col 0) always visible, last W frames visible."""
    idx = torch.arange(T + 1, device=device)
    row, col = idx[:, None], idx[None, :]
    return (col <= row) & ((col == 0) | ((row - col) < window_size))


@dataclass
class KVCache:
    """Pre-allocated ring-buffer KV cache: slot 0 = <BOS> sink, slots 1..W = rolling window."""

    k_buf: list[torch.Tensor]
    v_buf: list[torch.Tensor]
    window_size: int
    pos: int = 1

    def select(self, keep_idx: torch.Tensor) -> None:
        """Compact batch dimension in-place as parallel rollout episodes finish."""
        for i in range(len(self.k_buf)):
            self.k_buf[i] = self.k_buf[i][keep_idx]
            self.v_buf[i] = self.v_buf[i][keep_idx]


class CausalBlock(nn.Module):
    """Pre-Norm Causal Attention (1D RoPE) + SwiGLU supporting parallel forward() and streaming step()."""

    def __init__(self, d_model: int = 32, n_heads: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, 2 * d_model, dropout=dropout)

    def _project_qkv(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = h.shape
        qkv = self.qkv(h).reshape(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return qkv.unbind(0)

    def forward(self, x: torch.Tensor, rope: RoPE, attn_mask: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        q, k, v = self._project_qkv(self.norm1(x))
        q = rope(q)
        k = rope(k)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, S, D))
        x = x + self.ffn(self.norm2(x))
        return x

    def step_bos(
        self, x: torch.Tensor, rope: RoPE, window_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prefill <BOS> at pos=0 and allocate (B, H, 1 + window_size, head_dim) ring buffers."""
        B, _, D = x.shape
        q, k, v = self._project_qkv(self.norm1(x))
        q = rope(q, offset=0)
        k = rope(k, offset=0)

        k_buf = torch.empty((B, self.n_heads, 1 + window_size, self.head_dim), device=k.device, dtype=k.dtype)
        v_buf = torch.empty_like(k_buf)
        k_buf[:, :, 0:1, :] = k
        v_buf[:, :, 0:1, :] = v

        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, 1, D))
        x = x + self.ffn(self.norm2(x))
        return x, k_buf, v_buf

    def step(
        self,
        x: torch.Tensor,
        rope: RoPE,
        offset: int,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        write_slot: int,
        valid_len: int,
    ) -> torch.Tensor:
        """Single-frame streaming step (B, 1, D) updating ring buffer in-place."""
        B, _, D = x.shape
        q, k, v = self._project_qkv(self.norm1(x))
        q = rope(q, offset=offset)
        k = rope(k, offset=offset)

        k_buf[:, :, write_slot : write_slot + 1, :] = k
        v_buf[:, :, write_slot : write_slot + 1, :] = v

        k_view = k_buf[:, :, :valid_len, :]
        v_view = v_buf[:, :, :valid_len, :]
        attn = F.scaled_dot_product_attention(q, k_view, v_view)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, 1, D))
        x = x + self.ffn(self.norm2(x))
        return x


class CausalBackbone(nn.Module):
    """Causal Transformer over frame embeddings z: (B, T, D) -> (B, T, D)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        window_size: int,
        dropout: float,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.window_size = window_size
        self.bos = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.rope = RoPE(d_model // n_heads, base=rope_base)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, T, _ = z.shape
        x = torch.cat((self.bos.expand(B, 1, -1), z), dim=1)
        mask = sliding_window_mask(T, self.window_size, device=z.device)
        for blk in self.blocks:
            x = blk(x, self.rope, mask)
        return self.norm(x)[:, 1:]

    def init_cache(self, batch_size: int, device: torch.device) -> KVCache:
        x = self.bos.expand(batch_size, 1, -1).to(device)
        k_bufs, v_bufs = [], []
        for blk in self.blocks:
            x, kb, vb = blk.step_bos(x, self.rope, self.window_size)
            k_bufs.append(kb)
            v_bufs.append(vb)
        return KVCache(k_buf=k_bufs, v_buf=v_bufs, window_size=self.window_size, pos=1)

    def step(self, z_t: torch.Tensor, cache: KVCache) -> torch.Tensor:
        x = z_t.unsqueeze(1)
        write_slot = 1 + ((cache.pos - 1) % cache.window_size)
        valid_len = min(1 + cache.pos, 1 + cache.window_size)
        for i, blk in enumerate(self.blocks):
            x = blk.step(x, self.rope, cache.pos, cache.k_buf[i], cache.v_buf[i], write_slot, valid_len)
        cache.pos += 1
        return self.norm(x).squeeze(1)
