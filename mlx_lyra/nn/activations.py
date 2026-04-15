"""Pure-function activations for converting raw network output to Gaussian parameters.

All functions are deterministic, side-effect free, and work with both
``mlx.core`` arrays and plain ``numpy`` arrays.

The Gaussian parameter layout matches the Lyra contract:
    [position(3), opacity(1), scale(3), rotation(4), rgb(3)] = 14 dims

Note on the guard layout in ``guards.py``:
    [position(3), quaternion(4), scale(3), opacity(1), rgb(3)]
    We follow the guard layout: indices [0:3]=pos, [3:7]=quat, [7:8]=opacity,
    [8:11]=scale, [11:14]=rgb.
"""
from __future__ import annotations

from typing import Any

try:
    import mlx.core as mx
except ImportError:
    import numpy as mx

ArrayLike = Any  # mx.array or np.ndarray


# ---------------------------------------------------------------------------
# Primitive activations — pure functions
# ---------------------------------------------------------------------------

def _sigmoid(x: ArrayLike) -> ArrayLike:
    """Numerically stable sigmoid."""
    return 1.0 / (1.0 + mx.exp(-x))


def _lerp(a: float, b: float, t: ArrayLike) -> ArrayLike:
    """Linear interpolation: a + (b - a) * t."""
    return a + (b - a) * t


def _l2_normalize(x: ArrayLike, axis: int = -1, eps: float = 1e-8) -> ArrayLike:
    """L2 normalize along the given axis."""
    if hasattr(mx, 'sqrt'):
        norm = mx.sqrt(mx.sum(x * x, axis=axis, keepdims=True) + eps)
    else:
        # numpy path
        norm = mx.sqrt(mx.sum(x * x, axis=axis, keepdims=True) + eps)
    return x / norm


def _clamp(x: ArrayLike, lo: float, hi: float) -> ArrayLike:
    """Clamp values to [lo, hi]."""
    if hasattr(mx, 'clip'):
        return mx.clip(x, lo, hi)
    else:
        return mx.clip(x, lo, hi)


# ---------------------------------------------------------------------------
# Main activation function
# ---------------------------------------------------------------------------

def gaussian_activations(
    raw: ArrayLike,
    rays_o: ArrayLike,
    rays_d: ArrayLike,
    near: float = 0.5,
    far: float = 100.0,
) -> ArrayLike:
    """Convert raw 12-dim network output to 14-dim Gaussian parameters.

    Parameters
    ----------
    raw : (B, N, 12)
        Raw network output per Gaussian. Channel layout:
        [distance(1), scale(3), rotation(4), rgb(3), opacity(1)]
    rays_o : (B, N, 3)
        Ray origins for each Gaussian.
    rays_d : (B, N, 3)
        Ray directions for each Gaussian (need not be unit-length;
        the depth is applied along the direction as-is).
    near : float
        Near plane distance for depth activation.
    far : float
        Far plane distance for depth activation.

    Returns
    -------
    gaussians : (B, N, 14)
        Activated Gaussian parameters. Layout matches the guard contract:
        [position(3), quaternion(4), opacity(1), scale(3), rgb(3)]

    Pure function. No side effects. Deterministic.
    """
    # -----------------------------------------------------------------
    # Unpack raw channels
    # -----------------------------------------------------------------
    distance_raw = raw[..., 0:1]     # (B, N, 1)
    scale_raw = raw[..., 1:4]        # (B, N, 3)
    rotation_raw = raw[..., 4:8]     # (B, N, 4)
    rgb_raw = raw[..., 8:11]         # (B, N, 3)
    opacity_raw = raw[..., 11:12]    # (B, N, 1)

    # -----------------------------------------------------------------
    # Distance -> depth -> position
    # -----------------------------------------------------------------
    # sigmoid maps (-inf, inf) -> (0, 1), then lerp to [near, far]
    depth = _lerp(near, far, _sigmoid(distance_raw))  # (B, N, 1)

    # position = ray_origin + ray_direction * depth
    position = rays_o + rays_d * depth  # (B, N, 3)

    # -----------------------------------------------------------------
    # Opacity -> sigmoid
    # -----------------------------------------------------------------
    opacity = _sigmoid(opacity_raw)  # (B, N, 1)

    # -----------------------------------------------------------------
    # Scale -> exp, clamped to [-9, 0.01] in log-space
    # -----------------------------------------------------------------
    scale_log = _clamp(scale_raw, -9.0, 0.01)
    scale = mx.exp(scale_log)  # (B, N, 3)

    # -----------------------------------------------------------------
    # Rotation -> L2 normalize to unit quaternion
    # -----------------------------------------------------------------
    rotation = _l2_normalize(rotation_raw, axis=-1)  # (B, N, 4)

    # -----------------------------------------------------------------
    # RGB -> tanh * 0.5 + 0.5  (maps to [0, 1])
    # -----------------------------------------------------------------
    rgb = mx.tanh(rgb_raw) * 0.5 + 0.5  # (B, N, 3)

    # -----------------------------------------------------------------
    # Assemble output: [pos(3), quat(4), opacity(1), scale(3), rgb(3)]
    # This matches the guard layout in guards.py.
    # -----------------------------------------------------------------
    if hasattr(mx, 'concatenate'):
        gaussians = mx.concatenate(
            [position, rotation, opacity, scale, rgb],
            axis=-1,
        )
    else:
        import numpy as np
        gaussians = np.concatenate(
            [position, rotation, opacity, scale, rgb],
            axis=-1,
        )

    return gaussians


# ---------------------------------------------------------------------------
# Individual activation helpers (exported for unit testing)
# ---------------------------------------------------------------------------

def activate_distance(distance_raw: ArrayLike, near: float = 0.5, far: float = 100.0) -> ArrayLike:
    """distance_raw -> sigmoid -> lerp(near, far) -> depth."""
    return _lerp(near, far, _sigmoid(distance_raw))


def activate_opacity(opacity_raw: ArrayLike) -> ArrayLike:
    """opacity_raw -> sigmoid -> [0, 1]."""
    return _sigmoid(opacity_raw)


def activate_scale(scale_raw: ArrayLike) -> ArrayLike:
    """scale_raw -> clamp(-9, 0.01) -> exp."""
    return mx.exp(_clamp(scale_raw, -9.0, 0.01))


def activate_rotation(rotation_raw: ArrayLike) -> ArrayLike:
    """rotation_raw -> L2 normalize."""
    return _l2_normalize(rotation_raw, axis=-1)


def activate_rgb(rgb_raw: ArrayLike) -> ArrayLike:
    """rgb_raw -> tanh * 0.5 + 0.5 -> [0, 1]."""
    return mx.tanh(rgb_raw) * 0.5 + 0.5
