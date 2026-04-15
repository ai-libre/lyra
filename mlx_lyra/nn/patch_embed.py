"""3D patch embedding for MLX.

Converts video tensors (B, T, C, H, W) into sequences of patch tokens
(B, T*H'*W', embed_dim) where H'=H/patch_h, W'=W/patch_w.

Since MLX lacks native Conv3d, we implement the patch embedding as a
reshape-then-linear operation: extract non-overlapping 3D patches and
project them through a linear layer. This is mathematically equivalent
to Conv3d with kernel_size=stride=patch_size.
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


class PatchEmbed3D(nn.Module):
    """3D patch embedding: video tensor -> sequence of patch tokens.

    Equivalent to ``nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size,
    stride=patch_size)`` followed by flatten and optional layer norm.

    Parameters
    ----------
    patch_size : tuple[int, int, int]
        (temporal, height, width) patch dimensions. Default ``(1, 2, 2)``:
        no temporal downsampling, 2x spatial downsampling.
    in_chans : int
        Number of input channels.
    embed_dim : int
        Output embedding dimension.
    norm_layer : bool
        If True, apply LayerNorm after projection.
    flatten : bool
        If True (default), flatten spatial dims into sequence:
        ``(B, T', H', W', D) -> (B, T'*H'*W', D)``.
    zero_init : bool
        If True, initialize projection weights and bias to zero
        (used for skip-connection variants where the branch should
        start as identity).
    """

    def __init__(
        self,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        in_chans: int = 3,
        embed_dim: int = 512,
        norm_layer: bool = True,
        flatten: bool = True,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.flatten = flatten

        # The patch volume: number of scalar values per patch
        patch_vol = patch_size[0] * patch_size[1] * patch_size[2] * in_chans
        self.patch_vol = patch_vol

        # Linear projection: patch_vol -> embed_dim
        self.proj = nn.Linear(patch_vol, embed_dim)

        # Optional normalization
        self.norm = nn.LayerNorm(embed_dim) if norm_layer else None

        # Zero init for skip connection variant
        if zero_init:
            self.proj.weight = _np.zeros_like(
                self.proj.weight if isinstance(self.proj.weight, _np.ndarray)
                else _np.zeros((embed_dim, patch_vol), dtype=_np.float32)
            )
            if hasattr(self.proj, 'bias_param') and self.proj.bias_param is not None:
                self.proj.bias_param = _np.zeros_like(self.proj.bias_param)

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass.

        Parameters
        ----------
        x : (B, T, C, H, W)
            Video tensor.  Note: we keep NCHW internally and transpose
            at boundaries.

        Returns
        -------
        tokens : (B, T'*H'*W', embed_dim)  if flatten=True
                 (B, T', H', W', embed_dim) if flatten=False
            where T'=T/pt, H'=H/ph, W'=W/pw.
        """
        B, T, C, H, W = x.shape
        pt, ph, pw = self.patch_size

        assert T % pt == 0, f"T={T} not divisible by patch_t={pt}"
        assert H % ph == 0, f"H={H} not divisible by patch_h={ph}"
        assert W % pw == 0, f"W={W} not divisible by patch_w={pw}"
        assert C == self.in_chans, f"Expected {self.in_chans} channels, got {C}"

        T_out = T // pt
        H_out = H // ph
        W_out = W // pw

        # Reshape into non-overlapping patches:
        # (B, T, C, H, W)
        #   -> (B, T_out, pt, C, H_out, ph, W_out, pw)
        #   -> (B, T_out, H_out, W_out, pt, C, ph, pw)
        #   -> (B, T_out, H_out, W_out, pt*C*ph*pw)

        # Step 1: reshape to expose patch dimensions
        # (B, T, C, H, W) -> (B, T_out, pt, C, H_out, ph, W_out, pw)
        x = x.reshape(B, T_out, pt, C, H_out, ph, W_out, pw)

        # Step 2: permute to group spatial patches together
        # (B, T_out, pt, C, H_out, ph, W_out, pw)
        #   -> (B, T_out, H_out, W_out, pt, C, ph, pw)
        if hasattr(mx, 'transpose'):
            x = mx.transpose(x, (0, 1, 4, 6, 2, 3, 5, 7))
        else:
            x = x.transpose(0, 1, 4, 6, 2, 3, 5, 7)

        # Step 3: flatten patch interior
        # (B, T_out, H_out, W_out, pt*C*ph*pw)
        x = x.reshape(B, T_out, H_out, W_out, self.patch_vol)

        # Step 4: linear projection
        # (B, T_out, H_out, W_out, patch_vol) -> (B, T_out, H_out, W_out, embed_dim)
        x = self.proj(x)

        # Step 5: optional flatten
        if self.flatten:
            # (B, T_out, H_out, W_out, embed_dim) -> (B, T_out*H_out*W_out, embed_dim)
            x = x.reshape(B, T_out * H_out * W_out, self.embed_dim)

        # Step 6: optional norm
        if self.norm is not None:
            x = self.norm(x)

        return x
