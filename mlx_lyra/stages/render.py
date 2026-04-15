"""Render stage: render Gaussians from viewpoints.
Pure function: ReconOutput + cameras -> RenderOutput."""
from __future__ import annotations

import numpy as np
from mlx_lyra.contracts import ReconOutput, RenderOutput


# ---------------------------------------------------------------------------
# Helpers: Gaussian splatting math
# ---------------------------------------------------------------------------

def _quaternion_to_rotation(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to 3x3 rotation matrix.

    q: (..., 4) -> R: (..., 3, 3)
    """
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    # Pre-compute products
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    R = np.zeros(q.shape[:-1] + (3, 3), dtype=q.dtype)
    R[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[..., 0, 1] = 2.0 * (xy - wz)
    R[..., 0, 2] = 2.0 * (xz + wy)
    R[..., 1, 0] = 2.0 * (xy + wz)
    R[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[..., 1, 2] = 2.0 * (yz - wx)
    R[..., 2, 0] = 2.0 * (xz - wy)
    R[..., 2, 1] = 2.0 * (yz + wx)
    R[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def _build_covariance_3d(scales: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Build 3D covariance matrices from scales and rotation quaternions.

    scales: (N, 3) — positive scale factors
    rotations: (N, 4) — unit quaternions (w, x, y, z)
    Returns: (N, 3, 3) covariance matrices  Sigma = R @ S @ S^T @ R^T
    """
    R = _quaternion_to_rotation(rotations)  # (N, 3, 3)
    # S is diagonal: (N, 3, 3)
    S = np.zeros((scales.shape[0], 3, 3), dtype=scales.dtype)
    S[:, 0, 0] = scales[:, 0]
    S[:, 1, 1] = scales[:, 1]
    S[:, 2, 2] = scales[:, 2]
    # Sigma = R @ S @ S^T @ R^T = (R @ S) @ (R @ S)^T
    RS = R @ S  # (N, 3, 3)
    return RS @ np.swapaxes(RS, -2, -1)  # (N, 3, 3)


def _project_gaussians(
    means_3d: np.ndarray,       # (N, 3)
    covariance_3d: np.ndarray,  # (N, 3, 3)
    opacities: np.ndarray,      # (N, 1)
    rgb: np.ndarray,            # (N, 3)
    c2w: np.ndarray,            # (4, 4) camera-to-world
    fx: float, fy: float, cx: float, cy: float,
    H: int, W: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D Gaussians into 2D for a single view.

    Returns:
        means_2d: (N, 2) pixel coordinates
        cov_2d: (N, 2, 2) 2D covariance matrices
        depths: (N,) depth values
        opacities: (N, 1) opacity values
        rgb: (N, 3) color values
        valid: (N,) boolean mask for Gaussians in front of camera
    """
    # World-to-camera: invert c2w
    R_c2w = c2w[:3, :3]  # (3, 3)
    t_c2w = c2w[:3, 3]   # (3,)
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ t_c2w

    # Transform means to camera space
    means_cam = (R_w2c @ means_3d.T).T + t_w2c  # (N, 3)
    depths = means_cam[:, 2]  # z-depth

    # Valid: must be in front of camera
    valid = depths > 0.01

    # Project to pixel coordinates (perspective division)
    # Avoid division by zero
    z_safe = np.maximum(depths, 0.01)
    means_2d = np.zeros((means_3d.shape[0], 2), dtype=np.float32)
    means_2d[:, 0] = fx * means_cam[:, 0] / z_safe + cx
    means_2d[:, 1] = fy * means_cam[:, 1] / z_safe + cy

    # Project 3D covariance to 2D: Sigma_2d = J @ W @ Sigma_3d @ W^T @ J^T
    # where W = R_w2c (rotation part) and J is the Jacobian of perspective projection
    # J = [[fx/z, 0, -fx*x/z^2], [0, fy/z, -fy*y/z^2]]
    N = means_3d.shape[0]
    cov_2d = np.zeros((N, 2, 2), dtype=np.float32)

    for i in range(N):
        if not valid[i]:
            continue
        z = z_safe[i]
        x_c = means_cam[i, 0]
        y_c = means_cam[i, 1]

        J = np.array([
            [fx / z, 0.0, -fx * x_c / (z * z)],
            [0.0, fy / z, -fy * y_c / (z * z)],
        ], dtype=np.float32)  # (2, 3)

        # Transform 3D covariance to camera space then project
        cov_cam = R_w2c @ covariance_3d[i] @ R_w2c.T  # (3, 3)
        cov_2d[i] = J @ cov_cam @ J.T  # (2, 2)

        # Add a small regularization for numerical stability
        cov_2d[i, 0, 0] += 0.3
        cov_2d[i, 1, 1] += 0.3

    return means_2d, cov_2d, depths, opacities, rgb, valid


def _gaussian_2d_value(
    px: np.ndarray,    # (M, 2) pixel coordinates to evaluate
    mean: np.ndarray,  # (2,) Gaussian center
    cov: np.ndarray,   # (2, 2) covariance
) -> np.ndarray:
    """Evaluate 2D Gaussian at given pixel positions.

    Returns unnormalized Gaussian weight for each pixel in (M,).
    """
    diff = px - mean  # (M, 2)
    # Invert 2x2 covariance
    det = cov[0, 0] * cov[1, 1] - cov[0, 1] * cov[1, 0]
    if det < 1e-10:
        return np.zeros(px.shape[0], dtype=np.float32)
    inv_cov = np.array([
        [cov[1, 1], -cov[0, 1]],
        [-cov[1, 0], cov[0, 0]],
    ], dtype=np.float32) / det
    # Mahalanobis distance: diff @ inv_cov @ diff^T per pixel
    mahal = np.sum(diff @ inv_cov * diff, axis=-1)  # (M,)
    return np.exp(-0.5 * mahal)


def _render_single_view(
    means_3d: np.ndarray,   # (N, 3)
    cov_3d: np.ndarray,     # (N, 3, 3)
    opacities: np.ndarray,  # (N, 1)
    rgb: np.ndarray,        # (N, 3)
    masks: np.ndarray,      # (N, 1)
    c2w: np.ndarray,        # (4, 4)
    fx: float, fy: float, cx: float, cy: float,
    H: int, W: int,
    block_size: int = 4,
    radius_pixels: float = 64.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a single view using alpha compositing.

    Returns:
        image: (3, H, W)
        depth: (1, H, W)
        alpha: (1, H, W)
    """
    N = means_3d.shape[0]

    # Project all Gaussians to 2D
    means_2d, cov_2d, depths, opac, colors, valid = _project_gaussians(
        means_3d, cov_3d, opacities, rgb, c2w, fx, fy, cx, cy, H, W,
    )

    # Apply masks: zero out invalid Gaussians
    valid = valid & (masks[:, 0] > 0.5)

    # Sort by depth (front-to-back)
    sort_idx = np.argsort(depths)

    # Pre-filter: keep only valid Gaussians with projected centers roughly on screen
    keep = []
    for idx in sort_idx:
        if not valid[idx]:
            continue
        mx_2d, my_2d = means_2d[idx]
        if mx_2d < -radius_pixels or mx_2d > W + radius_pixels:
            continue
        if my_2d < -radius_pixels or my_2d > H + radius_pixels:
            continue
        keep.append(idx)
    keep = np.array(keep, dtype=np.int64) if len(keep) > 0 else np.array([], dtype=np.int64)

    # Initialize output buffers
    image = np.zeros((3, H, W), dtype=np.float32)
    depth = np.zeros((1, H, W), dtype=np.float32)
    alpha = np.zeros((1, H, W), dtype=np.float32)
    transmittance = np.ones((H, W), dtype=np.float32)

    if len(keep) == 0:
        return image, depth, alpha

    # Process in blocks for efficiency
    bH = max(H // block_size, 1)
    bW = max(W // block_size, 1)

    for gi_pos in range(len(keep)):
        gi = keep[gi_pos]
        g_mean = means_2d[gi]    # (2,)
        g_cov = cov_2d[gi]       # (2, 2)
        g_opacity = float(opac[gi, 0])
        g_rgb = colors[gi]       # (3,)
        g_depth = float(depths[gi])

        # Determine bounding box in pixel space
        # Use eigenvalues of covariance to estimate extent
        trace = g_cov[0, 0] + g_cov[1, 1]
        det = g_cov[0, 0] * g_cov[1, 1] - g_cov[0, 1] * g_cov[1, 0]
        det = max(det, 1e-10)
        # Rough radius: 3 sigma along major axis
        # max eigenvalue <= trace (since both eigenvalues are positive)
        extent = 3.0 * np.sqrt(max(trace, 0.1))
        extent = min(extent, radius_pixels)

        x_min = max(int(g_mean[0] - extent), 0)
        x_max = min(int(g_mean[0] + extent) + 1, W)
        y_min = max(int(g_mean[1] - extent), 0)
        y_max = min(int(g_mean[1] + extent) + 1, H)

        if x_min >= x_max or y_min >= y_max:
            continue

        # Use block-center sampling for efficiency
        # Sample at block_size intervals
        ys = np.arange(y_min, y_max, block_size, dtype=np.float32) + block_size * 0.5
        xs = np.arange(x_min, x_max, block_size, dtype=np.float32) + block_size * 0.5
        if len(ys) == 0 or len(xs) == 0:
            continue

        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        pixels = np.stack([xx.ravel(), yy.ravel()], axis=-1)  # (M, 2)

        weights = _gaussian_2d_value(pixels, g_mean, g_cov)  # (M,)
        weights = weights * g_opacity

        # Write block values back to full-res image
        idx = 0
        for iy, py in enumerate(ys):
            for ix, px in enumerate(xs):
                w = weights[idx]
                idx += 1
                if w < 1e-6:
                    continue

                # Block pixel range
                py_int = int(py - block_size * 0.5)
                px_int = int(px - block_size * 0.5)
                by0 = max(py_int, 0)
                by1 = min(py_int + block_size, H)
                bx0 = max(px_int, 0)
                bx1 = min(px_int + block_size, W)

                if by0 >= by1 or bx0 >= bx1:
                    continue

                T = transmittance[by0:by1, bx0:bx1]  # (bh, bw)
                contrib = T * w  # (bh, bw)

                for c in range(3):
                    image[c, by0:by1, bx0:bx1] += contrib * g_rgb[c]
                depth[0, by0:by1, bx0:bx1] += contrib * g_depth
                alpha[0, by0:by1, bx0:bx1] += contrib

                # Update transmittance
                transmittance[by0:by1, bx0:bx1] *= (1.0 - w)

    # Normalize depth by alpha where alpha > 0
    depth_mask = alpha[0] > 1e-6
    depth[0, depth_mask] = depth[0, depth_mask] / alpha[0, depth_mask]

    # Clamp outputs
    image = np.clip(image, 0.0, 1.0)
    alpha = np.clip(alpha, 0.0, 1.0)

    return image, depth, alpha


# ---------------------------------------------------------------------------
# Main render function
# ---------------------------------------------------------------------------

def render(
    recon_output: ReconOutput,
    cameras_c2w: np.ndarray,   # (B, V, 4, 4)
    intrinsics: np.ndarray,    # (B, V, 4) [fx, fy, cx, cy]
    image_size: tuple[int, int] = (256, 256),
) -> RenderOutput:
    """Render Gaussians from given viewpoints using alpha compositing.

    Software rasterizer in pure numpy. Uses block-based evaluation
    for efficiency. Correct but not fast -- Metal version comes later.
    """
    gaussians = np.asarray(recon_output.gaussians, dtype=np.float32)  # (B, N, 14)
    masks = np.asarray(recon_output.masks, dtype=np.float32)          # (B, N, 1)
    cameras = np.asarray(cameras_c2w, dtype=np.float32)               # (B, V, 4, 4)
    intr = np.asarray(intrinsics, dtype=np.float32)                   # (B, V, 4)

    B = gaussians.shape[0]
    V = cameras.shape[1]
    H, W = image_size

    # Parse Gaussian attributes (layout from contracts / guards):
    #   [0:3]   positions
    #   [3:7]   quaternion (w, x, y, z)
    #   [7:8]   opacity
    #   [8:11]  scale
    #   [11:14] rgb
    positions = gaussians[..., 0:3]    # (B, N, 3)
    quats = gaussians[..., 3:7]        # (B, N, 4)
    opacities = gaussians[..., 7:8]    # (B, N, 1)
    scales = gaussians[..., 8:11]      # (B, N, 3)
    rgb = gaussians[..., 11:14]        # (B, N, 3)

    # Output buffers
    all_images = np.zeros((B, V, 3, H, W), dtype=np.float32)
    all_depths = np.zeros((B, V, 1, H, W), dtype=np.float32)
    all_alphas = np.zeros((B, V, 1, H, W), dtype=np.float32)

    for b in range(B):
        # Build 3D covariance matrices for this batch
        cov_3d = _build_covariance_3d(scales[b], quats[b])  # (N, 3, 3)

        for v in range(V):
            c2w = cameras[b, v]
            fx, fy, cx, cy = intr[b, v]

            img, dep, alp = _render_single_view(
                means_3d=positions[b],
                cov_3d=cov_3d,
                opacities=opacities[b],
                rgb=rgb[b],
                masks=masks[b],
                c2w=c2w,
                fx=float(fx), fy=float(fy),
                cx=float(cx), cy=float(cy),
                H=H, W=W,
                block_size=4,
                radius_pixels=64.0,
            )
            all_images[b, v] = img
            all_depths[b, v] = dep
            all_alphas[b, v] = alp

    return RenderOutput(
        images=all_images,
        depths=all_depths,
        alphas=all_alphas,
    )
