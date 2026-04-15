"""Video generation stage: encode images to latents, compute rays.
Pure function: IngestOutput -> VideoGenOutput."""
from __future__ import annotations

import numpy as np
from mlx_lyra.contracts import IngestOutput, VideoGenOutput


def _average_pool_2d(x: np.ndarray, factor: int) -> np.ndarray:
    """Average-pool the last two spatial dims by *factor*.

    Input: (..., H, W)  ->  Output: (..., H//factor, W//factor)
    """
    leading = x.shape[:-2]
    H, W = x.shape[-2], x.shape[-1]
    H_out = H // factor
    W_out = W // factor
    # Crop to exact multiple
    x = x[..., :H_out * factor, :W_out * factor]
    # Reshape and mean
    x = x.reshape(*leading, H_out, factor, W_out, factor)
    return x.mean(axis=(-3, -1))  # mean over the two factor dims


def compute_plucker_rays(
    cameras_c2w: np.ndarray,
    intrinsics: np.ndarray,
    H: int,
    W: int,
) -> np.ndarray:
    """Compute Plucker ray coordinates for each pixel.

    Parameters
    ----------
    cameras_c2w : (B, V, 4, 4) camera-to-world transforms
    intrinsics  : (B, V, 4) with [fx, fy, cx, cy]
    H, W        : image height and width

    Returns
    -------
    plucker : (B, V, 6, H, W) float32
        First 3 channels: normalised ray direction in world space.
        Last 3 channels: cross(origin, direction).
    """
    B, V = cameras_c2w.shape[:2]

    # Build pixel grid — (H, W) each
    u = np.arange(W, dtype=np.float32) + 0.5  # pixel centres
    v = np.arange(H, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(u, v, indexing="xy")  # both (H, W)

    plucker = np.zeros((B, V, 6, H, W), dtype=np.float32)

    for b in range(B):
        for vi in range(V):
            fx, fy, cx, cy = intrinsics[b, vi]
            R = cameras_c2w[b, vi, :3, :3]     # (3, 3) rotation
            t = cameras_c2w[b, vi, :3, 3]      # (3,)   translation = world-space origin

            # Ray directions in camera space: K_inv @ [u, v, 1]^T
            dx = (uu - cx) / fx   # (H, W)
            dy = (vv - cy) / fy   # (H, W)
            dz = np.ones_like(dx) # (H, W)

            # Stack to (3, H*W) and rotate to world space
            dirs_cam = np.stack([dx, dy, dz], axis=0).reshape(3, -1)  # (3, H*W)
            dirs_world = R @ dirs_cam  # (3, H*W)

            # Normalise each direction
            norms = np.linalg.norm(dirs_world, axis=0, keepdims=True)  # (1, H*W)
            norms = np.maximum(norms, 1e-8)
            dirs_world = dirs_world / norms  # (3, H*W)

            # Origin broadcast — (3, H*W)
            origin = t[:, np.newaxis].repeat(H * W, axis=1)  # (3, H*W)

            # Plucker moment: cross(origin, direction) — per-ray
            moment = np.cross(origin, dirs_world, axis=0)  # (3, H*W)

            # Concatenate direction and moment -> (6, H*W) -> (6, H, W)
            ray6 = np.concatenate([dirs_world, moment], axis=0).reshape(6, H, W)
            plucker[b, vi] = ray6

    return plucker


def _compute_time_embeddings(num_frames: int, H: int, W: int) -> np.ndarray:
    """Positional time embeddings — (1, VT, 3, H, W).

    Three channels per frame: normalised t, sin(t*pi), cos(t*pi).
    The embedding is spatially constant (broadcast over H, W).
    """
    if num_frames == 1:
        t_vals = np.array([0.0], dtype=np.float32)
    else:
        t_vals = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)

    # (VT, 3)
    emb = np.stack([
        t_vals,
        np.sin(t_vals * np.pi),
        np.cos(t_vals * np.pi),
    ], axis=-1)

    # Broadcast to (1, VT, 3, H, W)
    emb = emb[np.newaxis, :, :, np.newaxis, np.newaxis]  # (1, VT, 3, 1, 1)
    emb = np.broadcast_to(emb, (1, num_frames, 3, H, W)).copy()
    return emb.astype(np.float32)


def _mock_vae_encode(images: np.ndarray, latent_channels: int = 16, downsample: int = 8) -> np.ndarray:
    """Mock VAE encoder: spatial downsample + channel expansion.

    Input : (B, V, C, H, W)   — C typically 3
    Output: (B, V, C_lat, H//ds, W//ds) — C_lat = latent_channels
    """
    B, V, C, H, W = images.shape
    H_lat = H // downsample
    W_lat = W // downsample

    # Average-pool spatially
    pooled = _average_pool_2d(images, downsample)  # (B, V, C, H_lat, W_lat)

    # Expand channels: tile + learned-ish linear (deterministic pseudo-random projection)
    # Use a fixed seed for reproducibility of the "projection matrix"
    rng = np.random.RandomState(12345)
    proj = rng.randn(C, latent_channels).astype(np.float32) * 0.1  # (C, C_lat)

    # pooled: (B, V, C, H_lat, W_lat) -> reshape for matmul
    pooled_flat = pooled.reshape(B * V, C, H_lat * W_lat)  # (BV, C, HW)
    # proj: (C, C_lat) -> (C_lat, C) for left-mul
    latents_flat = np.einsum("ij,bjk->bik", proj.T, pooled_flat)  # (BV, C_lat, HW)
    latents = latents_flat.reshape(B, V, latent_channels, H_lat, W_lat)

    return latents.astype(np.float32)


def generate_video(ingest_output: IngestOutput, config: dict | None = None) -> VideoGenOutput:
    """Generate video latents from ingest output.

    In full mode: wraps mlx-video Wan2.1/2.2 pipeline.
    In passthrough mode: simple spatial downsampling as mock encoder.
    """
    cfg = config or {}
    latent_channels = cfg.get("latent_channels", 16)
    downsample = cfg.get("downsample", 8)

    images = np.asarray(ingest_output.images, dtype=np.float32)     # (B, V, C, H, W)
    cameras = np.asarray(ingest_output.cameras_c2w, dtype=np.float32)  # (B, V, 4, 4)
    intrinsics = np.asarray(ingest_output.intrinsics, dtype=np.float32)  # (B, V, 4)

    B, V, C, H, W = images.shape

    # ---- 1. Latents via mock VAE encoder ------------------------------------
    latents = _mock_vae_encode(images, latent_channels=latent_channels, downsample=downsample)
    # (B, V, C_lat, H_lat, W_lat)  — V serves as VT (view-time axis)

    # ---- 2. Plucker rays at full resolution ---------------------------------
    plucker_rays = compute_plucker_rays(cameras, intrinsics, H, W)
    # (B, V, 6, H, W)

    # ---- 3. Time embeddings -------------------------------------------------
    time_emb = _compute_time_embeddings(V, H, W)
    # (1, V, 3, H, W) -> broadcast to (B, V, 3, H, W)
    if time_emb.shape[0] < B:
        time_emb = np.broadcast_to(time_emb, (B, V, 3, H, W)).copy()

    return VideoGenOutput(
        latents=latents,
        plucker_rays=plucker_rays,
        time_embeddings=time_emb,
    )
