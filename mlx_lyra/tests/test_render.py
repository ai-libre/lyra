"""Tests for the render stage."""

from __future__ import annotations

import numpy as np
import pytest

from mlx_lyra.stages.render import render
from mlx_lyra.guards import guard_render
from mlx_lyra.contracts import ReconOutput


def _make_recon(seed=42, n_gaussians=64) -> ReconOutput:
    rng = np.random.RandomState(seed)
    g = np.zeros((1, n_gaussians, 14), dtype=np.float32)

    # Positions: spread in front of camera
    g[..., 0:3] = rng.randn(1, n_gaussians, 3).astype(np.float32)
    g[..., 2] = np.abs(g[..., 2]) + 1.0  # positive Z (in front of camera)

    # Quaternions: normalized
    raw_q = rng.randn(1, n_gaussians, 4).astype(np.float64)
    g[..., 3:7] = (raw_q / np.linalg.norm(raw_q, axis=-1, keepdims=True)).astype(np.float32)

    # Opacity: [0, 1]
    g[..., 7:8] = rng.rand(1, n_gaussians, 1).astype(np.float32)

    # Scale: positive
    g[..., 8:11] = (np.abs(rng.randn(1, n_gaussians, 3)) + 0.01).astype(np.float32)

    # RGB: [0, 1]
    g[..., 11:14] = rng.rand(1, n_gaussians, 3).astype(np.float32)

    masks = np.ones((1, n_gaussians, 1), dtype=np.float32)
    return ReconOutput(gaussians=g, masks=masks)


class TestRender:
    def test_output_guard_passes(self):
        recon = _make_recon()
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32)
        out = render(recon, cameras, intrinsics, image_size=(32, 32))
        result = guard_render(out)
        assert result.ok, (
            "Violations: " + ", ".join(
                f"{v.check_name}: expected={v.expected}, actual={v.actual}"
                for v in result.violations
            )
        )

    def test_image_shape(self):
        recon = _make_recon()
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32)
        out = render(recon, cameras, intrinsics, image_size=(32, 32))
        assert out.images.shape == (1, 2, 3, 32, 32)

    def test_depth_positive(self):
        recon = _make_recon()
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32)
        out = render(recon, cameras, intrinsics, image_size=(32, 32))
        assert out.depths.min() >= 0.0

    def test_alpha_in_range(self):
        recon = _make_recon()
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32)
        out = render(recon, cameras, intrinsics, image_size=(32, 32))
        assert out.alphas.min() >= 0.0
        assert out.alphas.max() <= 1.0

    def test_images_in_range(self):
        recon = _make_recon()
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32)
        out = render(recon, cameras, intrinsics, image_size=(32, 32))
        assert out.images.min() >= 0.0
        assert out.images.max() <= 1.0

    def test_deterministic(self):
        recon = _make_recon(42)
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32)
        out1 = render(recon, cameras, intrinsics, image_size=(32, 32))
        out2 = render(recon, cameras, intrinsics, image_size=(32, 32))
        np.testing.assert_array_equal(out1.images, out2.images)
