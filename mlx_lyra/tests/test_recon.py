"""Tests for the reconstruction stage."""

from __future__ import annotations

import numpy as np
import pytest

from mlx_lyra.stages.recon import reconstruct
from mlx_lyra.guards import guard_recon
from mlx_lyra.contracts import VideoGenOutput


def _make_video_gen(seed=42) -> VideoGenOutput:
    rng = np.random.RandomState(seed)
    return VideoGenOutput(
        latents=rng.randn(1, 2, 16, 4, 4).astype(np.float32),
        plucker_rays=rng.randn(1, 2, 6, 32, 32).astype(np.float32),
        time_embeddings=rng.randn(1, 2, 3, 32, 32).astype(np.float32),
    )


class TestReconstruct:
    def test_output_guard_passes(self):
        out = reconstruct(_make_video_gen())
        result = guard_recon(out)
        assert result.ok, (
            "Violations: " + ", ".join(
                f"{v.check_name}: expected={v.expected}, actual={v.actual}"
                for v in result.violations
            )
        )

    def test_gaussian_shape(self):
        out = reconstruct(_make_video_gen())
        assert out.gaussians.ndim == 3
        assert out.gaussians.shape[0] == 1  # B
        assert out.gaussians.shape[2] == 14  # 14-dim Gaussians

    def test_gaussians_finite(self):
        out = reconstruct(_make_video_gen())
        assert np.isfinite(out.gaussians).all()

    def test_quaternions_normalized(self):
        out = reconstruct(_make_video_gen())
        quats = out.gaussians[..., 3:7]
        norms = np.linalg.norm(quats, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=0.02)

    def test_opacity_in_range(self):
        out = reconstruct(_make_video_gen())
        opacity = out.gaussians[..., 7:8]
        assert opacity.min() >= 0.0
        assert opacity.max() <= 1.0

    def test_rgb_in_range(self):
        out = reconstruct(_make_video_gen())
        rgb = out.gaussians[..., 11:14]
        assert rgb.min() >= 0.0
        assert rgb.max() <= 1.0

    def test_masks_shape(self):
        out = reconstruct(_make_video_gen())
        assert out.masks.shape == (out.gaussians.shape[0], out.gaussians.shape[1], 1)

    def test_deterministic(self):
        out1 = reconstruct(_make_video_gen(42))
        out2 = reconstruct(_make_video_gen(42))
        np.testing.assert_array_equal(out1.gaussians, out2.gaussians)
