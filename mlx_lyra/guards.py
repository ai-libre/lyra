"""Pure predicate functions that enforce pipeline contracts.

Every guard is a pure function: it inspects an output dataclass and returns a
``ContractResult``.  All array work uses **numpy** so the test-suite runs on
any platform without MLX installed.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from mlx_lyra.contracts import (
    ContractResult,
    IngestOutput,
    ReconOutput,
    RenderOutput,
    VideoGenOutput,
)

# Re-export the compat shim so callers can check at import time.
try:
    import mlx.core as mx
except ImportError:
    mx = None

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

Check = Tuple[bool, str, str, str]  # (passed, name, expected, actual)


def _to_numpy(arr: Any) -> np.ndarray:
    """Convert *arr* (mx.array **or** np.ndarray) to a plain numpy array."""
    if isinstance(arr, np.ndarray):
        return arr
    # MLX arrays expose ``__array__`` / ``numpy()``
    if mx is not None and isinstance(arr, mx.array):
        return np.array(arr)
    # Last resort — try the buffer protocol.
    return np.asarray(arr)


def check_shape(arr: Any, pattern: str) -> Check:
    """Verify that *arr* has the right number of dimensions.

    *pattern* is a space-separated string of symbolic names, e.g.
    ``"B V C H W"`` requires ``ndim == 5``.  We do **not** enforce concrete
    sizes — just dimensionality.
    """
    expected_ndim = len(pattern.split())
    a = _to_numpy(arr)
    passed = a.ndim == expected_ndim
    return (
        passed,
        f"shape({pattern})",
        f"ndim={expected_ndim}",
        f"ndim={a.ndim} shape={a.shape}",
    )


def check_dtype_float(arr: Any) -> Check:
    """Check the array dtype is float32 or float16."""
    a = _to_numpy(arr)
    passed = a.dtype in (np.float32, np.float16)
    return (
        passed,
        "dtype_float",
        "float32 or float16",
        str(a.dtype),
    )


def check_range(arr: Any, lo: float, hi: float) -> Check:
    """All values must lie in [lo, hi]."""
    a = _to_numpy(arr)
    mn, mx_val = float(a.min()), float(a.max())
    passed = mn >= lo and mx_val <= hi
    return (
        passed,
        f"range[{lo},{hi}]",
        f"[{lo}, {hi}]",
        f"[{mn}, {mx_val}]",
    )


def check_finite(arr: Any) -> Check:
    """No NaN or Inf values."""
    a = _to_numpy(arr)
    passed = bool(np.isfinite(a).all())
    return (
        passed,
        "finite",
        "all finite",
        f"has_nan={np.isnan(a).any()}, has_inf={np.isinf(a).any()}",
    )


def check_positive(arr: Any) -> Check:
    """All values > 0."""
    a = _to_numpy(arr)
    mn = float(a.min())
    passed = mn > 0
    return (
        passed,
        "positive",
        "> 0",
        f"min={mn}",
    )


def check_quaternion_normalized(arr: Any) -> Check:
    """L2 norm along the last dimension should be in [0.99, 1.01]."""
    a = _to_numpy(arr).astype(np.float64)
    norms = np.linalg.norm(a, axis=-1)
    lo, hi = float(norms.min()), float(norms.max())
    passed = lo >= 0.99 and hi <= 1.01
    return (
        passed,
        "quaternion_normalized",
        "L2 norm in [0.99, 1.01]",
        f"norm range=[{lo}, {hi}]",
    )


# ---------------------------------------------------------------------------
# Stage guards
# ---------------------------------------------------------------------------

def guard_ingest(output: IngestOutput) -> ContractResult:
    """Validate the :class:`IngestOutput` contract."""
    checks: list[Check] = [
        # images — (B, V, C, H, W) float in [0, 1]
        check_shape(output.images, "B V C H W"),
        check_dtype_float(output.images),
        check_range(output.images, 0.0, 1.0),
        check_finite(output.images),
        # cameras_c2w — (B, V, 4, 4)
        check_shape(output.cameras_c2w, "B V R1 R2"),
        check_dtype_float(output.cameras_c2w),
        check_finite(output.cameras_c2w),
        # intrinsics — (B, V, 4)
        check_shape(output.intrinsics, "B V K"),
        check_dtype_float(output.intrinsics),
        check_finite(output.intrinsics),
        check_positive(output.intrinsics),
    ]
    return ContractResult.from_checks(checks, stage="ingest")


def guard_video_gen(output: VideoGenOutput) -> ContractResult:
    """Validate the :class:`VideoGenOutput` contract."""
    checks: list[Check] = [
        # latents — (B, VT, C_lat, H_lat, W_lat)
        check_shape(output.latents, "B VT C_lat H_lat W_lat"),
        check_dtype_float(output.latents),
        check_finite(output.latents),
        # plucker_rays — (B, VT, 6, H, W)
        check_shape(output.plucker_rays, "B VT Six H W"),
        check_dtype_float(output.plucker_rays),
        check_finite(output.plucker_rays),
        # time_embeddings — (B, VT, 3, H, W)
        check_shape(output.time_embeddings, "B VT Three H W"),
        check_dtype_float(output.time_embeddings),
        check_finite(output.time_embeddings),
    ]
    return ContractResult.from_checks(checks, stage="video_gen")


def guard_recon(output: ReconOutput) -> ContractResult:
    """Validate the :class:`ReconOutput` contract.

    The 14-dim Gaussian representation is:
      positions (3) + quaternion (4) + scale (3) + opacity (1) + rgb (3) = 14
    """
    checks: list[Check] = [
        # gaussians — (B, N, 14)
        check_shape(output.gaussians, "B N D"),
        check_dtype_float(output.gaussians),
        check_finite(output.gaussians),
    ]

    # Per-attribute checks on the 14-dim vector.
    g = _to_numpy(output.gaussians)
    if g.ndim == 3 and g.shape[-1] == 14:
        # Dimension layout: [pos(3), quat(4), scale(3), opacity(1), rgb(3)]
        quaternions = g[..., 3:7]
        opacity = g[..., 7:8]
        rgb = g[..., 11:14]

        checks.append(check_quaternion_normalized(quaternions))
        checks.append(check_range(opacity, 0.0, 1.0))
        checks.append(check_range(rgb, 0.0, 1.0))

    # masks — (B, N, 1)
    checks.extend([
        check_shape(output.masks, "B N One"),
        check_dtype_float(output.masks),
        check_finite(output.masks),
        check_range(output.masks, 0.0, 1.0),
    ])

    return ContractResult.from_checks(checks, stage="recon")


def guard_render(output: RenderOutput) -> ContractResult:
    """Validate the :class:`RenderOutput` contract."""
    checks: list[Check] = [
        # images — (B, V, 3, H, W)
        check_shape(output.images, "B V C H W"),
        check_dtype_float(output.images),
        check_range(output.images, 0.0, 1.0),
        check_finite(output.images),
        # depths — (B, V, 1, H, W)
        check_shape(output.depths, "B V One H W"),
        check_dtype_float(output.depths),
        check_finite(output.depths),
        # alphas — (B, V, 1, H, W)
        check_shape(output.alphas, "B V One H W"),
        check_dtype_float(output.alphas),
        check_range(output.alphas, 0.0, 1.0),
        check_finite(output.alphas),
    ]
    return ContractResult.from_checks(checks, stage="render")
