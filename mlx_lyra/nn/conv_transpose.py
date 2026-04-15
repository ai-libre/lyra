"""Transposed 3D convolution for MLX.

MLX lacks native ConvTranspose3d, so we implement it via
upsample (repeat/interleave) followed by convolution.

Two variants:
- ``ConvTranspose3d``: basic nearest-neighbor upsample + conv
- ``FactorizedConvTranspose3d``: factored temporal + spatial stages
  with intermediate normalization, matching the Lyra architecture
  for asymmetric stride [1, 8, 8].
"""
from __future__ import annotations

import math

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:
    from mlx_lyra.nn import _mock as nn
    import numpy as mx

import numpy as _np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _upsample_nearest_3d(
    x: mx.array,
    stride: tuple[int, int, int],
) -> mx.array:
    """Nearest-neighbor upsample for 3D (temporal + spatial).

    Parameters
    ----------
    x : (B, C, T, H, W)
        Input in NCTHW format.
    stride : (st, sh, sw)
        Upsample factors for temporal, height, width.

    Returns
    -------
    out : (B, C, T*st, H*sh, W*sw)
    """
    st, sh, sw = stride
    B, C, T, H, W = x.shape

    # Temporal upsample: repeat along T axis
    if st > 1:
        # (B, C, T, H, W) -> (B, C, T, 1, H, W) -> (B, C, T, st, H, W)
        # -> (B, C, T*st, H, W)
        x = x.reshape(B, C, T, 1, H, W)
        if hasattr(mx, 'broadcast_to'):
            x = mx.broadcast_to(x, (B, C, T, st, H, W))
        else:
            x = _np.broadcast_to(x, (B, C, T, st, H, W))
        x = x.reshape(B, C, T * st, H, W)

    # Height upsample
    if sh > 1:
        T_new = x.shape[2]
        x = x.reshape(B, C, T_new, H, 1, W)
        if hasattr(mx, 'broadcast_to'):
            x = mx.broadcast_to(x, (B, C, T_new, H, sh, W))
        else:
            x = _np.broadcast_to(x, (B, C, T_new, H, sh, W))
        x = x.reshape(B, C, T_new, H * sh, W)

    # Width upsample
    if sw > 1:
        T_new = x.shape[2]
        H_new = x.shape[3]
        x = x.reshape(B, C, T_new, H_new, W, 1)
        if hasattr(mx, 'broadcast_to'):
            x = mx.broadcast_to(x, (B, C, T_new, H_new, W, sw))
        else:
            x = _np.broadcast_to(x, (B, C, T_new, H_new, W, sw))
        x = x.reshape(B, C, T_new, H_new, W * sw)

    return x


def _conv3d_linear(
    x: mx.array,
    weight: mx.array,
    bias: mx.array | None,
    kernel_size: tuple[int, int, int],
) -> mx.array:
    """3D convolution via sliding-window + linear.

    A simple implementation for small kernels. The convolution is
    performed with 'same' padding (zero-pad to keep spatial dims).

    Parameters
    ----------
    x : (B, C_in, T, H, W)
    weight : (C_out, C_in * kt * kh * kw)
    bias : (C_out,) or None
    kernel_size : (kt, kh, kw)

    Returns
    -------
    out : (B, C_out, T, H, W)
    """
    B, C_in, T, H, W = x.shape
    kt, kh, kw = kernel_size

    # Pad: (kt//2, kh//2, kw//2) on each side
    pt, ph, pw = kt // 2, kh // 2, kw // 2

    if pt > 0 or ph > 0 or pw > 0:
        if hasattr(mx, 'pad'):
            # MLX pad
            x = mx.pad(x, [(0, 0), (0, 0), (pt, pt), (ph, ph), (pw, pw)])
        else:
            # numpy pad
            x = _np.pad(x, [(0, 0), (0, 0), (pt, pt), (ph, ph), (pw, pw)],
                        mode='constant', constant_values=0)

    # Extract patches and apply linear
    # For each output position, gather a (C_in, kt, kh, kw) neighborhood
    # and dot with weight.
    T_pad, H_pad, W_pad = x.shape[2], x.shape[3], x.shape[4]
    C_out = weight.shape[0]

    # Collect patches: (B, T, H, W, C_in * kt * kh * kw)
    patches = []
    for dt in range(kt):
        for dh in range(kh):
            for dw in range(kw):
                patch = x[:, :, dt:dt + T, dh:dh + H, dw:dw + W]
                patches.append(patch)

    # Stack along a new axis, then reshape
    # Each patch is (B, C_in, T, H, W)
    # We want (B, T, H, W, C_in * kt * kh * kw)
    patch_list = []
    for p in patches:
        # (B, C_in, T, H, W) -> (B, T, H, W, C_in)
        if hasattr(mx, 'transpose'):
            p = mx.transpose(p, (0, 2, 3, 4, 1))
        else:
            p = p.transpose(0, 2, 3, 4, 1)
        patch_list.append(p)

    # Concatenate along last dim: (B, T, H, W, C_in * kt * kh * kw)
    if hasattr(mx, 'concatenate'):
        x_patches = mx.concatenate(patch_list, axis=-1)
    else:
        x_patches = _np.concatenate(patch_list, axis=-1)

    # Linear: (B, T, H, W, C_in*kt*kh*kw) @ weight.T -> (B, T, H, W, C_out)
    out = x_patches @ weight.T
    if bias is not None:
        out = out + bias

    # Back to (B, C_out, T, H, W)
    if hasattr(mx, 'transpose'):
        out = mx.transpose(out, (0, 4, 1, 2, 3))
    else:
        out = out.transpose(0, 4, 1, 2, 3)

    return out


# ---------------------------------------------------------------------------
# ConvTranspose3d — basic: upsample + conv
# ---------------------------------------------------------------------------

class ConvTranspose3d(nn.Module):
    """Transposed 3D convolution via nearest-neighbor upsample + conv.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : tuple[int, int, int]
        Convolution kernel size (applied after upsampling).
    stride : tuple[int, int, int]
        Upsample factor for (temporal, height, width).
    bias : bool
        Whether to include a bias term.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int, int] = (3, 3, 3),
        stride: tuple[int, int, int] = (1, 2, 2),
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride

        kt, kh, kw = kernel_size
        fan_in = in_channels * kt * kh * kw
        scale = 1.0 / math.sqrt(fan_in)

        # Weight: (out_channels, in_channels * kt * kh * kw)
        self.weight = _np.random.uniform(
            -scale, scale, (out_channels, fan_in)
        ).astype(_np.float32)

        if bias:
            self.bias_param = _np.zeros(out_channels, dtype=_np.float32)
        else:
            self.bias_param = None

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass.

        Parameters
        ----------
        x : (B, C_in, T, H, W)
            Input tensor in NCTHW format.

        Returns
        -------
        out : (B, C_out, T*st, H*sh, W*sw)
            Upsampled and convolved output.
        """
        # Upsample via nearest-neighbor
        x = _upsample_nearest_3d(x, self.stride)

        # Convert weight/bias to match array type
        w = self.weight
        b = self.bias_param

        # Apply 3D convolution (same padding)
        return _conv3d_linear(x, w, b, self.kernel_size)


# ---------------------------------------------------------------------------
# FactorizedConvTranspose3d — temporal then spatial, with normalization
# ---------------------------------------------------------------------------

class FactorizedConvTranspose3d(nn.Module):
    """Factorized transposed 3D convolution: temporal then spatial stages.

    Decomposes a single large transposed convolution into:
    1. Channel reduction (Linear: in_channels -> mid_channels)
    2. Temporal upsample (if stride_t > 1): upsample + conv3d(kt, 1, 1)
    3. Spatial upsample: upsample + conv3d(1, kh, kw)
    4. Final channel mapping (Linear: mid_channels -> out_channels)

    With intermediate RMSNorm for stability.

    This matches the Lyra architecture for asymmetric stride like
    ``[1, 8, 8]``: temporal=1x (no temporal upsample), spatial=8x.
    The spatial 8x is factored into two 2x stages plus a final 2x.

    Parameters
    ----------
    in_channels : int
        Input channels (e.g. encoder hidden dim).
    out_channels : int
        Output channels (e.g. 12 for raw Gaussian params).
    mid_channels : int
        Intermediate channel count. Default: in_channels // 2.
    stride : tuple[int, int, int]
        Overall upsample factor, e.g. ``(1, 8, 8)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: int | None = None,
        stride: tuple[int, int, int] = (1, 8, 8),
    ) -> None:
        super().__init__()
        mid_channels = mid_channels or in_channels // 2
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mid_channels = mid_channels
        self.stride = stride

        st, sh, sw = stride

        # Stage 0: channel reduction
        self.channel_down = nn.Linear(in_channels, mid_channels, bias=False)
        self.norm0 = nn.RMSNorm(mid_channels)

        # Build spatial upsample stages by factoring sh and sw into
        # a sequence of 2x steps.
        self.spatial_stages = []
        self._spatial_stride_factors = []
        remaining_h = sh
        remaining_w = sw
        stage_idx = 0

        while remaining_h > 1 or remaining_w > 1:
            factor_h = min(2, remaining_h)
            factor_w = min(2, remaining_w)
            self._spatial_stride_factors.append((factor_h, factor_w))

            conv = ConvTranspose3d(
                in_channels=mid_channels,
                out_channels=mid_channels,
                kernel_size=(1, 3, 3),
                stride=(1, factor_h, factor_w),
                bias=True,
            )
            norm = nn.RMSNorm(mid_channels)
            # Register as named attributes for parameter tracking
            setattr(self, f"spatial_conv_{stage_idx}", conv)
            setattr(self, f"spatial_norm_{stage_idx}", norm)
            self.spatial_stages.append((conv, norm))

            remaining_h //= factor_h
            remaining_w //= factor_w
            stage_idx += 1

        # Temporal upsample (if needed)
        self.temporal_conv = None
        self.temporal_norm = None
        if st > 1:
            self.temporal_conv = ConvTranspose3d(
                in_channels=mid_channels,
                out_channels=mid_channels,
                kernel_size=(3, 1, 1),
                stride=(st, 1, 1),
                bias=True,
            )
            self.temporal_norm = nn.RMSNorm(mid_channels)

        # Final channel mapping
        self.channel_up = nn.Linear(mid_channels, out_channels, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass.

        Parameters
        ----------
        x : (B, C_in, T, H, W)
            Input tensor in NCTHW format.

        Returns
        -------
        out : (B, C_out, T*st, H*sh, W*sw)
            Upsampled output.
        """
        B, C, T, H, W = x.shape

        # Channel reduction: work in (B, T, H, W, C) for the linear
        if hasattr(mx, 'transpose'):
            x = mx.transpose(x, (0, 2, 3, 4, 1))  # (B, T, H, W, C)
        else:
            x = x.transpose(0, 2, 3, 4, 1)

        x = self.channel_down(x)
        x = self.norm0(x)

        # Back to (B, mid_C, T, H, W)
        if hasattr(mx, 'transpose'):
            x = mx.transpose(x, (0, 4, 1, 2, 3))
        else:
            x = x.transpose(0, 4, 1, 2, 3)

        # Temporal upsample
        if self.temporal_conv is not None:
            x = self.temporal_conv(x)
            # Norm in channel-last format
            if hasattr(mx, 'transpose'):
                x = mx.transpose(x, (0, 2, 3, 4, 1))
            else:
                x = x.transpose(0, 2, 3, 4, 1)
            x = self.temporal_norm(x)
            if hasattr(mx, 'transpose'):
                x = mx.transpose(x, (0, 4, 1, 2, 3))
            else:
                x = x.transpose(0, 4, 1, 2, 3)

        # Spatial upsample stages
        for conv, norm in self.spatial_stages:
            x = conv(x)
            # Norm in channel-last format
            if hasattr(mx, 'transpose'):
                x = mx.transpose(x, (0, 2, 3, 4, 1))
            else:
                x = x.transpose(0, 2, 3, 4, 1)
            x = norm(x)
            if hasattr(mx, 'transpose'):
                x = mx.transpose(x, (0, 4, 1, 2, 3))
            else:
                x = x.transpose(0, 4, 1, 2, 3)

        # Final channel mapping: (B, mid_C, T', H', W') -> (B, out_C, T', H', W')
        if hasattr(mx, 'transpose'):
            x = mx.transpose(x, (0, 2, 3, 4, 1))  # (B, T', H', W', mid_C)
        else:
            x = x.transpose(0, 2, 3, 4, 1)

        x = self.channel_up(x)

        if hasattr(mx, 'transpose'):
            x = mx.transpose(x, (0, 4, 1, 2, 3))  # (B, out_C, T', H', W')
        else:
            x = x.transpose(0, 4, 1, 2, 3)

        return x
