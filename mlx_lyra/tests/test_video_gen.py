"""Tests for the video generation stage."""

from __future__ import annotations

import numpy as np
import pytest

from mlx_lyra.stages.video_gen import generate_video, compute_plucker_rays
from mlx_lyra.guards import guard_video_gen
from mlx_lyra.contracts import IngestOutput


def _make_ingest(seed=42) -> IngestOutput:
    rng = np.random.RandomState(seed)
    return IngestOutput(
        images=rng.rand(1, 2, 3, 32, 32).astype(np.float32),
        cameras_c2w=np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1)),
        intrinsics=np.full((1, 2, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32),
        image_size=(32, 32),
    )


class TestVideoGen:
    def test_output_guard_passes(self):
        out = generate_video(_make_ingest())
        result = guard_video_gen(out)
        assert result.ok, f"Violations: {result.violations}"

    def test_latent_shape(self):
        out = generate_video(_make_ingest())
        # B=1, VT=2 views, C_lat=16, H_lat=H/8=4, W_lat=W/8=4
        assert out.latents.shape[0] == 1
        assert out.latents.shape[1] == 2   # V views
        assert out.latents.shape[2] == 16  # latent channels
        assert out.latents.ndim == 5

    def test_plucker_shape(self):
        out = generate_video(_make_ingest())
        assert out.plucker_rays.shape[2] == 6  # 6D Plucker

    def test_time_embedding_shape(self):
        out = generate_video(_make_ingest())
        assert out.time_embeddings.shape[2] == 3  # 3 channels

    def test_deterministic(self):
        out1 = generate_video(_make_ingest(42))
        out2 = generate_video(_make_ingest(42))
        np.testing.assert_array_equal(out1.latents, out2.latents)

    def test_plucker_rays_finite(self):
        out = generate_video(_make_ingest())
        assert np.isfinite(out.plucker_rays).all()


class TestPluckerRays:
    def test_plucker_shape(self):
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32)
        rays = compute_plucker_rays(cameras, intrinsics, 32, 32)
        assert rays.shape == (1, 2, 6, 32, 32)

    def test_plucker_finite(self):
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32)
        rays = compute_plucker_rays(cameras, intrinsics, 32, 32)
        assert np.isfinite(rays).all()
