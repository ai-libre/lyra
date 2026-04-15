"""Tests for neural network modules.

These test the numpy-fallback path since MLX may not be installed.
Focus: correct shapes, finite outputs, determinism.
"""

from __future__ import annotations

import numpy as np
import pytest

from mlx_lyra.nn.activations import gaussian_activations


class TestGaussianActivations:
    """Test the pure-function Gaussian parameter activations."""

    def test_output_shape(self):
        B, N = 1, 64
        raw = np.random.RandomState(42).randn(B, N, 12).astype(np.float32)
        rays_o = np.zeros((B, N, 3), dtype=np.float32)
        rays_d = np.tile([0, 0, -1], (B, N, 1)).astype(np.float32)
        out = gaussian_activations(raw, rays_o, rays_d)
        assert out.shape == (B, N, 14)

    def test_output_finite(self):
        B, N = 1, 64
        raw = np.random.RandomState(42).randn(B, N, 12).astype(np.float32)
        rays_o = np.zeros((B, N, 3), dtype=np.float32)
        rays_d = np.tile([0, 0, -1], (B, N, 1)).astype(np.float32)
        out = gaussian_activations(raw, rays_o, rays_d)
        assert np.isfinite(out).all()

    def test_opacity_range(self):
        B, N = 1, 256
        raw = np.random.RandomState(42).randn(B, N, 12).astype(np.float32) * 5
        rays_o = np.zeros((B, N, 3), dtype=np.float32)
        rays_d = np.tile([0, 0, -1], (B, N, 1)).astype(np.float32)
        out = gaussian_activations(raw, rays_o, rays_d)
        # Layout: pos(3) + quat(4) + opacity(1) + scale(3) + rgb(3)
        opacity = out[..., 7:8]
        assert opacity.min() >= 0.0
        assert opacity.max() <= 1.0

    def test_rgb_range(self):
        B, N = 1, 256
        raw = np.random.RandomState(42).randn(B, N, 12).astype(np.float32) * 5
        rays_o = np.zeros((B, N, 3), dtype=np.float32)
        rays_d = np.tile([0, 0, -1], (B, N, 1)).astype(np.float32)
        out = gaussian_activations(raw, rays_o, rays_d)
        rgb = out[..., 11:14]
        assert rgb.min() >= 0.0
        assert rgb.max() <= 1.0

    def test_quaternion_normalized(self):
        B, N = 1, 256
        raw = np.random.RandomState(42).randn(B, N, 12).astype(np.float32)
        rays_o = np.zeros((B, N, 3), dtype=np.float32)
        rays_d = np.tile([0, 0, -1], (B, N, 1)).astype(np.float32)
        out = gaussian_activations(raw, rays_o, rays_d)
        quats = out[..., 4:8]  # pos(3) + opacity(1) then quat(4)
        # Wait — need to match the layout in guards.py:
        # [0:3] pos, [3:7] quat, [7:8] opacity, [8:11] scale, [11:14] rgb
        quats = out[..., 3:7]
        norms = np.linalg.norm(quats, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=0.02)

    def test_deterministic(self):
        B, N = 1, 64
        raw = np.random.RandomState(42).randn(B, N, 12).astype(np.float32)
        rays_o = np.zeros((B, N, 3), dtype=np.float32)
        rays_d = np.tile([0, 0, -1], (B, N, 1)).astype(np.float32)
        out1 = gaussian_activations(raw, rays_o, rays_d)
        out2 = gaussian_activations(raw, rays_o, rays_d)
        np.testing.assert_array_equal(out1, out2)
