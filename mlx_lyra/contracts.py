from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Compatibility layer: prefer MLX arrays when available, fall back to numpy.
# ---------------------------------------------------------------------------
try:
    import mlx.core as mx

    array_type = mx.array
except ImportError:
    mx = None
    array_type = np.ndarray

ArrayLike = Any  # mx.array or np.ndarray


# ---------------------------------------------------------------------------
# Stage outputs — frozen dataclasses that cross pipeline boundaries.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class IngestOutput:
    """Raw images + camera parameters coming out of the ingest stage."""

    images: ArrayLike          # (B, V, C, H, W) float32 [0, 1]
    cameras_c2w: ArrayLike     # (B, V, 4, 4)
    intrinsics: ArrayLike      # (B, V, 4) — [fx, fy, cx, cy]
    image_size: tuple[int, int]


@dataclass(frozen=True)
class VideoGenOutput:
    """Latent video representation produced by the video generation stage."""

    latents: ArrayLike         # (B, VT, C_lat, H_lat, W_lat)
    plucker_rays: ArrayLike    # (B, VT, 6, H, W)
    time_embeddings: ArrayLike  # (B, VT, 3, H, W)


@dataclass(frozen=True)
class ReconOutput:
    """3-D Gaussian reconstruction output."""

    gaussians: ArrayLike       # (B, N, 14)
    masks: ArrayLike           # (B, N, 1)


@dataclass(frozen=True)
class RenderOutput:
    """Rendered images, depths and alpha masks."""

    images: ArrayLike          # (B, V, 3, H, W)
    depths: ArrayLike          # (B, V, 1, H, W)
    alphas: ArrayLike          # (B, V, 1, H, W)


# ---------------------------------------------------------------------------
# Contract checking result types.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Violation:
    """A single contract violation."""

    stage: str
    check_name: str
    expected: str
    actual: str
    timestamp: float


@dataclass(frozen=True)
class ContractResult:
    """Aggregated result of all contract checks for a stage."""

    ok: bool
    violations: tuple[Violation, ...]

    @staticmethod
    def from_checks(
        checks: list[tuple[bool, str, str, str]],
        stage: str = "",
    ) -> ContractResult:
        import time

        violations = tuple(
            Violation(
                stage=stage,
                check_name=name,
                expected=exp,
                actual=act,
                timestamp=time.time(),
            )
            for passed, name, exp, act in checks
            if not passed
        )
        return ContractResult(ok=len(violations) == 0, violations=violations)


# ---------------------------------------------------------------------------
# Full pipeline result envelope.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PipelineResult:
    """End-to-end pipeline result with all intermediate outputs and guards."""

    ingest: IngestOutput | None
    video_gen: VideoGenOutput | None
    recon: ReconOutput | None
    render: RenderOutput | None
    guard_results: dict[str, ContractResult]
    green: bool
