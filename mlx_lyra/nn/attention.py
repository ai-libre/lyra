"""Multi-head attention for MLX. Pure function -- no state mutation."""
from __future__ import annotations

import math

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:
    from mlx_lyra.nn import _mock as nn
    import numpy as mx


class MultiHeadAttention(nn.Module):
    """Standard multi-head attention with optional QK normalization."""

    def __init__(self, dim: int, num_heads: int = 8, qk_norm: bool = False) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.qk_norm = nn.RMSNorm(self.head_dim) if qk_norm else None

    def __call__(self, x: mx.array) -> mx.array:
        B, L, D = x.shape
        qkv = self.qkv(x)  # (B, L, 3*D)
        qkv = qkv.reshape(B, L, 3, self.num_heads, self.head_dim)
        qkv = mx.transpose(qkv, (2, 0, 3, 1, 4))  # (3, B, H, L, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.qk_norm is not None:
            q = self.qk_norm(q)
            k = self.qk_norm(k)

        # Use MLX fast attention when available, else manual path
        try:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        except AttributeError:
            # Fallback: manual scaled dot-product attention (works with numpy mock)
            attn = (q * self.scale) @ mx.transpose(k, (0, 1, 2, 3))  # need last-two-dim transpose
            # Manual last-two-dim transpose for numpy compat
            k_t = k
            ndim = len(k.shape)
            perm = list(range(ndim - 2)) + [ndim - 1, ndim - 2]
            if hasattr(mx, 'transpose'):
                k_t = mx.transpose(k, tuple(perm))
            else:
                k_t = k.transpose(*perm)
            scores = (q * self.scale) @ k_t
            # softmax over last axis
            if hasattr(mx, 'softmax'):
                attn_weights = mx.softmax(scores, axis=-1)
            else:
                # numpy softmax
                e = mx.exp(scores - scores.max(axis=-1, keepdims=True))
                attn_weights = e / e.sum(axis=-1, keepdims=True)
            out = attn_weights @ v

        out = mx.transpose(out, (0, 2, 1, 3)).reshape(B, L, D)
        return self.proj(out)


class Mlp(nn.Module):
    """Two-layer MLP with GELU activation."""

    def __init__(self, dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.act = nn.GELU()

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(self.act(self.fc1(x)))


class AttentionBlock(nn.Module):
    """Pre-norm transformer block: Norm -> Attn -> Residual -> Norm -> MLP -> Residual."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qk_norm: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, qk_norm)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
