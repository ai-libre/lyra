"""Deterministic synthetic fixtures for every pipeline stage.

All data is generated with numpy (seed=42) so the test-suite does **not**
require MLX to be installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from mlx_lyra.contracts import (
    IngestOutput,
    ReconOutput,
    RenderOutput,
    VideoGenOutput,
)

# ---------------------------------------------------------------------------
# Shared constants — kept small for fast tests.
# ---------------------------------------------------------------------------
B = 1
V = 2
C = 3
H = 32
W = 32
VT = 2
C_LAT = 16
H_LAT = 4
W_LAT = 4
N = 64
GAUSS_DIM = 14


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def synthetic_ingest() -> IngestOutput:
    """Deterministic :class:`IngestOutput` with valid contracts."""
    rng = np.random.RandomState(42)

    images = rng.rand(B, V, C, H, W).astype(np.float32)

    # Build simple camera-to-world matrices (identity-ish).
    cameras_c2w = np.tile(
        np.eye(4, dtype=np.float32), (B, V, 1, 1),
    )
    # Give a small translation so the cameras are not identical.
    cameras_c2w[:, 1, 0, 3] = 0.5

    intrinsics = np.array(
        [[[500.0, 500.0, 16.0, 16.0], [500.0, 500.0, 16.0, 16.0]]],
        dtype=np.float32,
    )  # (1, 2, 4) — all positive

    return IngestOutput(
        images=images,
        cameras_c2w=cameras_c2w,
        intrinsics=intrinsics,
        image_size=(H, W),
    )


@pytest.fixture()
def synthetic_video_gen() -> VideoGenOutput:
    """Deterministic :class:`VideoGenOutput` with valid contracts."""
    rng = np.random.RandomState(42)

    latents = rng.randn(B, VT, C_LAT, H_LAT, W_LAT).astype(np.float32)
    plucker_rays = rng.randn(B, VT, 6, H, W).astype(np.float32)
    time_embeddings = rng.randn(B, VT, 3, H, W).astype(np.float32)

    return VideoGenOutput(
        latents=latents,
        plucker_rays=plucker_rays,
        time_embeddings=time_embeddings,
    )


@pytest.fixture()
def synthetic_recon() -> ReconOutput:
    """Deterministic :class:`ReconOutput` with valid contracts.

    The 14-dim Gaussian layout is::

        positions (3) | quaternion (4) | scale (3) | opacity (1) | rgb (3)
    """
    rng = np.random.RandomState(42)

    gaussians = np.zeros((B, N, GAUSS_DIM), dtype=np.float32)

    # Positions — unbounded.
    gaussians[..., 0:3] = rng.randn(B, N, 3).astype(np.float32)

    # Quaternions — unit length.
    raw_q = rng.randn(B, N, 4).astype(np.float64)
    norms = np.linalg.norm(raw_q, axis=-1, keepdims=True)
    gaussians[..., 3:7] = (raw_q / norms).astype(np.float32)

    # Scales — arbitrary positive.
    gaussians[..., 7:10] = np.abs(rng.randn(B, N, 3)).astype(np.float32) + 0.01

    # Wait — per the guard layout the 14-dim vector is:
    #   positions(3) + quaternion(4) + scale(3) + opacity(1) + rgb(3)
    # Index 7 is scale start. Let's redo with explicit slicing.
    #
    # Actually, looking at the guard code:
    #   quaternions = g[..., 3:7]   -> 4 dims  ✓
    #   opacity     = g[..., 7:8]   -> 1 dim   <- overlaps with scale above!
    #
    # The guard uses indices [3:7]=quat, [7:8]=opacity, [11:14]=rgb.
    # So the implied layout is:
    #   [0:3]  positions  (3)
    #   [3:7]  quaternion (4)
    #   [7:8]  opacity    (1)
    #   [8:11] scale      (3)
    #   [11:14] rgb       (3)
    # Total = 3+4+1+3+3 = 14  ✓
    #
    # Re-assign with the correct layout.
    gaussians = np.zeros((B, N, GAUSS_DIM), dtype=np.float32)

    # Positions (0:3) — unbounded.
    gaussians[..., 0:3] = rng.randn(B, N, 3).astype(np.float32)

    # Quaternions (3:7) — unit length.
    raw_q = rng.randn(B, N, 4).astype(np.float64)
    norms = np.linalg.norm(raw_q, axis=-1, keepdims=True)
    gaussians[..., 3:7] = (raw_q / norms).astype(np.float32)

    # Opacity (7:8) — in [0, 1].
    gaussians[..., 7:8] = rng.rand(B, N, 1).astype(np.float32)

    # Scale (8:11) — arbitrary positive.
    gaussians[..., 8:11] = (np.abs(rng.randn(B, N, 3)) + 0.01).astype(np.float32)

    # RGB (11:14) — in [0, 1].
    gaussians[..., 11:14] = rng.rand(B, N, 3).astype(np.float32)

    # Masks — binary-ish float in [0, 1].
    masks = rng.rand(B, N, 1).astype(np.float32)

    return ReconOutput(
        gaussians=gaussians,
        masks=masks,
    )


@pytest.fixture()
def synthetic_render() -> RenderOutput:
    """Deterministic :class:`RenderOutput` with valid contracts."""
    rng = np.random.RandomState(42)

    images = rng.rand(B, V, 3, H, W).astype(np.float32)
    depths = np.abs(rng.randn(B, V, 1, H, W)).astype(np.float32) + 0.01
    alphas = rng.rand(B, V, 1, H, W).astype(np.float32)

    return RenderOutput(
        images=images,
        depths=depths,
        alphas=alphas,
    )


@pytest.fixture()
def frozen_shape_snapshot() -> dict[str, dict[str, tuple[int, ...]]]:
    """Expected shapes for each stage — useful for regression snapshots.

    Returns a nested dict: ``stage_name -> field_name -> expected_shape``.
    """
    return {
        "ingest": {
            "images": (B, V, C, H, W),
            "cameras_c2w": (B, V, 4, 4),
            "intrinsics": (B, V, 4),
        },
        "video_gen": {
            "latents": (B, VT, C_LAT, H_LAT, W_LAT),
            "plucker_rays": (B, VT, 6, H, W),
            "time_embeddings": (B, VT, 3, H, W),
        },
        "recon": {
            "gaussians": (B, N, GAUSS_DIM),
            "masks": (B, N, 1),
        },
        "render": {
            "images": (B, V, 3, H, W),
            "depths": (B, V, 1, H, W),
            "alphas": (B, V, 1, H, W),
        },
    }
