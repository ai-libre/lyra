"""Mamba2 selective state space model for MLX.

Pure-function SSM with linear complexity in sequence length.
Ported from the PyTorch Mamba2 implementation used in Lyra's
7-Mamba-1-Attention encoder pattern.

No Triton kernels — the selective scan is implemented as a pure
sequential scan that MLX can compile. For short sequences this is
fine; for long sequences MLX's lazy evaluation + compilation handles
the rest.
"""
from __future__ import annotations

import math
from typing import Tuple

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:
    from mlx_lyra.nn import _mock as nn
    import numpy as mx


# ---------------------------------------------------------------------------
# Core selective scan — pure function, no state mutation
# ---------------------------------------------------------------------------

def selective_scan(
    x: mx.array,
    dt: mx.array,
    A: mx.array,
    D: mx.array,
) -> mx.array:
    """Selective SSM scan (discrete-time).

    Parameters
    ----------
    x : (B, L, D_inner)
        Input sequence projected into the inner (expanded) dimension.
    dt : (B, L, n_heads)
        Per-step time-delta (after softplus).
    A : (n_heads,)
        Continuous-time diagonal state matrix (negative, log-space was handled
        by the caller: ``A = -exp(A_log)``).
    D : (n_heads,)
        Skip-connection scalar per head.

    Returns
    -------
    y : (B, L, D_inner)
        Output sequence, same shape as *x*.

    The scan computes, for each head independently:

        dA_t = exp(A * dt_t)          # discrete-time A
        h_t  = dA_t * h_{t-1} + x_t  # hidden state update
        y_t  = h_t + D * x_t          # output with skip connection
    """
    B, L, D_inner = x.shape
    n_heads = dt.shape[-1]
    head_dim = D_inner // n_heads

    # Reshape x into (B, L, n_heads, head_dim)
    x_heads = x.reshape(B, L, n_heads, head_dim)

    # dt: (B, L, n_heads) -> (B, L, n_heads, 1) for broadcasting
    dt_expanded = dt.reshape(B, L, n_heads, 1)

    # A: (n_heads,) -> (1, 1, n_heads, 1) for broadcasting
    A_expanded = A.reshape(1, 1, n_heads, 1)

    # Discrete-time A: dA = exp(A * dt), shape (B, L, n_heads, 1)
    dA = mx.exp(A_expanded * dt_expanded)

    # Sequential scan over L
    # h: (B, n_heads, head_dim) — hidden state
    h = mx.zeros((B, n_heads, head_dim), dtype=x.dtype)

    outputs = []
    for t in range(L):
        x_t = x_heads[:, t, :, :]     # (B, n_heads, head_dim)
        dA_t = dA[:, t, :, :]          # (B, n_heads, 1)
        h = dA_t * h + x_t            # (B, n_heads, head_dim)
        outputs.append(h)

    # Stack: (L, B, n_heads, head_dim) -> (B, L, n_heads, head_dim)
    y_heads = mx.stack(outputs, axis=0)
    # Handle numpy vs mlx: numpy stack gives (L, B, nh, hd)
    if hasattr(y_heads, 'swapaxes'):
        y_heads = y_heads.swapaxes(0, 1)
    else:
        y_heads = mx.transpose(y_heads, (1, 0, 2, 3))

    # D skip connection: D is (n_heads,) -> (1, 1, n_heads, 1)
    D_expanded = D.reshape(1, 1, n_heads, 1)
    y_heads = y_heads + D_expanded * x_heads

    # Flatten heads back: (B, L, n_heads, head_dim) -> (B, L, D_inner)
    y = y_heads.reshape(B, L, D_inner)
    return y


# ---------------------------------------------------------------------------
# SiLU / Swish activation (inline for numpy compat)
# ---------------------------------------------------------------------------

def _silu(x: mx.array) -> mx.array:
    """Sigmoid Linear Unit: x * sigmoid(x)."""
    return x * (1.0 / (1.0 + mx.exp(-x)))


def _softplus(x: mx.array) -> mx.array:
    """Softplus: log(1 + exp(x))."""
    return mx.log(1.0 + mx.exp(x))


# ---------------------------------------------------------------------------
# Mamba2 inner SSM module
# ---------------------------------------------------------------------------

class Mamba2Inner(nn.Module):
    """Inner Mamba2 SSM: in_proj -> conv1d -> SSM scan -> gated output.

    This is a simplified single-scan variant suitable for MLX.
    The original uses fused Triton kernels; here we decompose into
    pure operations that MLX can JIT-compile.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 128,
        d_conv: int = 4,
        expand: int = 2,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.d_conv = d_conv
        self.n_heads = n_heads
        self.head_dim = self.d_inner // n_heads

        assert self.d_inner % n_heads == 0, (
            f"d_inner ({self.d_inner}) must be divisible by n_heads ({n_heads})"
        )

        # in_proj: maps d_model -> 2 * d_inner (for x_ssm and gate z)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Depthwise causal conv1d on the SSM branch
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=True,
            groups=self.d_inner,
            padding=d_conv - 1,
        )

        # dt projection: d_inner -> n_heads (time-step per head)
        self.dt_proj = nn.Linear(self.d_inner, n_heads, bias=True)

        # A parameter (log-space, learned) — continuous-time diagonal
        # Initialize A in log-space: uniform in [log(1), log(16)]
        import numpy as _np
        A_log = _np.random.uniform(
            math.log(1.0), math.log(16.0), (n_heads,)
        ).astype(_np.float32)
        self.A_log = A_log  # stored as array, used as -exp(A_log)

        # D: skip connection per head
        self.D = _np.ones(n_heads, dtype=_np.float32)

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Output normalization (RMSNorm on inner dim before projection)
        self.norm = nn.RMSNorm(self.d_inner)

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass.

        Parameters
        ----------
        x : (B, L, d_model)
            Input hidden states.

        Returns
        -------
        out : (B, L, d_model)
            Output hidden states, same shape.
        """
        B, L, _ = x.shape

        # Project: (B, L, d_model) -> (B, L, 2 * d_inner)
        xz = self.in_proj(x)

        # Split into SSM input and gate
        x_ssm = xz[..., :self.d_inner]          # (B, L, d_inner)
        z = xz[..., self.d_inner:]               # (B, L, d_inner)

        # Causal conv1d: transpose to (B, d_inner, L) for conv
        x_conv = x_ssm
        ndim = len(x_conv.shape)
        if hasattr(mx, 'transpose'):
            x_conv = mx.transpose(x_conv, (0, 2, 1))
        else:
            x_conv = x_conv.transpose(0, 2, 1)

        x_conv = self.conv1d(x_conv)

        # Causal: truncate to original length (conv was padded on right)
        x_conv = x_conv[..., :L]

        # Back to (B, L, d_inner)
        if hasattr(mx, 'transpose'):
            x_conv = mx.transpose(x_conv, (0, 2, 1))
        else:
            x_conv = x_conv.transpose(0, 2, 1)

        # Apply SiLU activation after conv
        x_conv = _silu(x_conv)

        # Compute dt (time-step): (B, L, d_inner) -> (B, L, n_heads)
        dt = _softplus(self.dt_proj(x_conv))

        # Continuous A -> negative exponential
        A_arr = self.A_log
        if hasattr(A_arr, 'dtype'):
            A = -mx.exp(A_arr)
        else:
            A = -mx.exp(mx.array(A_arr))

        D = self.D
        if not hasattr(D, 'shape') or not hasattr(D, 'dtype'):
            D = mx.array(D)

        # Selective scan
        y = selective_scan(x_conv, dt, A, D)

        # Gated output: y * silu(z)
        y = y * _silu(z)

        # Normalize before output projection
        y = self.norm(y)

        # Project back to d_model
        return self.out_proj(y)


# ---------------------------------------------------------------------------
# Full Mamba2 block with pre-norm residual
# ---------------------------------------------------------------------------

class Mamba2Block(nn.Module):
    """Pre-norm Mamba2 block: Norm -> Mamba2 SSM -> Residual.

    Drop-in replacement for an attention block in the
    7-Mamba-1-Attention encoder pattern.

    Parameters
    ----------
    d_model : int
        Model dimension.
    d_state : int
        SSM hidden state dimension per head.
    d_conv : int
        Causal convolution kernel size.
    expand : int
        Inner expansion factor (d_inner = d_model * expand).
    n_heads : int
        Number of SSM heads (controls dt/A/D granularity).
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 128,
        d_conv: int = 4,
        expand: int = 2,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.mamba = Mamba2Inner(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            n_heads=n_heads,
        )

    def __call__(self, x: mx.array) -> mx.array:
        """x: (B, L, D) -> (B, L, D). Pre-norm residual."""
        return x + self.mamba(self.norm(x))
