"""Tests for the ingest stage."""

from __future__ import annotations

import numpy as np
import pytest

from mlx_lyra.stages.ingest import ingest
from mlx_lyra.guards import guard_ingest


class TestIngest:
    def test_float_images_passthrough(self):
        """Float32 images in [0,1] pass through without modification."""
        images = np.random.RandomState(42).rand(1, 2, 3, 32, 32).astype(np.float32)
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), 500.0, dtype=np.float32)
        out = ingest(images=images, cameras_c2w=cameras, intrinsics=intrinsics)
        np.testing.assert_array_equal(out.images, images)

    def test_uint8_images_normalized(self):
        """uint8 images are normalized to [0,1] float32."""
        images = np.random.RandomState(42).randint(0, 256, (1, 2, 3, 32, 32)).astype(np.uint8)
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), 500.0, dtype=np.float32)
        out = ingest(images=images, cameras_c2w=cameras, intrinsics=intrinsics)
        assert out.images.dtype == np.float32
        assert out.images.min() >= 0.0
        assert out.images.max() <= 1.0

    def test_guard_passes_on_valid(self):
        images = np.random.RandomState(42).rand(1, 2, 3, 32, 32).astype(np.float32)
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), 500.0, dtype=np.float32)
        out = ingest(images=images, cameras_c2w=cameras, intrinsics=intrinsics)
        result = guard_ingest(out)
        assert result.ok, f"Violations: {result.violations}"

    def test_no_input_raises(self):
        with pytest.raises(ValueError):
            ingest()

    def test_image_size_stored(self):
        images = np.random.RandomState(42).rand(1, 2, 3, 64, 64).astype(np.float32)
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), 500.0, dtype=np.float32)
        out = ingest(images=images, cameras_c2w=cameras, intrinsics=intrinsics, image_size=(64, 64))
        assert out.image_size == (64, 64)
