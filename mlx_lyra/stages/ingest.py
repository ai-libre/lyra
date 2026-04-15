"""Ingest stage: load raw data, normalize, compute camera geometry.
Pure function: raw inputs -> IngestOutput. No side effects."""
from __future__ import annotations

import numpy as np
from pathlib import Path
from mlx_lyra.contracts import IngestOutput


def _load_images_from_dir(image_dir: Path, image_size: tuple[int, int]) -> np.ndarray:
    """Load images from a directory, resize, return (V, C, H, W) float32 [0,1]."""
    from PIL import Image

    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
    paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in extensions
    )
    if len(paths) == 0:
        raise ValueError(f"No images found in {image_dir}")

    h, w = image_size
    frames = []
    for p in paths:
        img = Image.open(p).convert("RGB").resize((w, h), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # (H, W, 3)
        arr = arr.transpose(2, 0, 1)  # (3, H, W)
        frames.append(arr)
    return np.stack(frames, axis=0)  # (V, C, H, W)


def _normalize_images(images: np.ndarray) -> np.ndarray:
    """Ensure images are float32 in [0, 1].

    Accepts shapes:
      - (B, V, C, H, W) already in the right layout
      - (B, V, H, W, C) channels-last — transpose to channels-first
    Integer dtypes are divided by 255.
    """
    arr = np.asarray(images)

    # Convert integer images to float
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    elif arr.dtype != np.float32:
        arr = arr.astype(np.float32)

    # Validate dimensionality
    if arr.ndim == 4:
        # (V, C, H, W) — add batch dim
        arr = arr[np.newaxis]
    elif arr.ndim == 3:
        # (C, H, W) — single image, add batch + view
        arr = arr[np.newaxis, np.newaxis]

    if arr.ndim != 5:
        raise ValueError(
            f"Images must be 3-5 dimensional, got ndim={arr.ndim} shape={arr.shape}"
        )

    # If channels-last (B, V, H, W, C) with C in {1, 3, 4}, transpose
    if arr.shape[-1] in (1, 3, 4) and arr.shape[2] not in (1, 3, 4):
        arr = arr.transpose(0, 1, 4, 2, 3)

    # Clamp to [0, 1] in case of floating point issues
    arr = np.clip(arr, 0.0, 1.0)

    return arr


def _validate_cameras(cameras_c2w: np.ndarray) -> np.ndarray:
    """Validate camera-to-world matrices are proper 4x4 transforms."""
    arr = np.asarray(cameras_c2w, dtype=np.float32)

    if arr.ndim == 2:
        # Single (4, 4) matrix
        arr = arr[np.newaxis, np.newaxis]
    elif arr.ndim == 3:
        # (V, 4, 4) — add batch dim
        arr = arr[np.newaxis]

    if arr.ndim != 4 or arr.shape[-2:] != (4, 4):
        raise ValueError(
            f"cameras_c2w must be (..., 4, 4), got shape={arr.shape}"
        )

    # Validate last row is [0, 0, 0, 1]
    last_rows = arr[..., 3, :]
    expected = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    if not np.allclose(last_rows, expected, atol=1e-5):
        raise ValueError(
            "Camera matrices must have last row [0, 0, 0, 1]. "
            f"Got last rows with max deviation {np.abs(last_rows - expected).max():.6f}"
        )

    return arr


def _validate_intrinsics(intrinsics: np.ndarray, num_views: int) -> np.ndarray:
    """Validate intrinsics array — (B, V, 4) with [fx, fy, cx, cy]."""
    arr = np.asarray(intrinsics, dtype=np.float32)

    if arr.ndim == 1:
        # (4,) — single shared intrinsic, tile across views
        if arr.shape[0] != 4:
            raise ValueError(f"Intrinsics must have 4 elements [fx,fy,cx,cy], got {arr.shape[0]}")
        arr = np.tile(arr[np.newaxis, np.newaxis], (1, num_views, 1))
    elif arr.ndim == 2:
        # (V, 4) — add batch
        arr = arr[np.newaxis]

    if arr.ndim != 3 or arr.shape[-1] != 4:
        raise ValueError(f"Intrinsics must be (..., 4), got shape={arr.shape}")

    if np.any(arr <= 0):
        raise ValueError("All intrinsic values must be positive")

    return arr


def ingest(
    images: np.ndarray | None = None,
    cameras_c2w: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    image_dir: str | Path | None = None,
    image_size: tuple[int, int] = (256, 256),
) -> IngestOutput:
    """Load and normalize input data into IngestOutput.

    Accepts either pre-loaded numpy arrays or a directory path.
    Images are normalized to [0, 1] float32.
    Cameras are validated as proper 4x4 transforms.
    """
    # ---- Load images --------------------------------------------------------
    if images is not None:
        img_arr = _normalize_images(images)
    elif image_dir is not None:
        dir_path = Path(image_dir)
        if not dir_path.is_dir():
            raise ValueError(f"image_dir does not exist: {dir_path}")
        loaded = _load_images_from_dir(dir_path, image_size)  # (V, C, H, W)
        img_arr = loaded[np.newaxis]  # (1, V, C, H, W)
    else:
        raise ValueError(
            "Must provide either `images` (numpy array) or `image_dir` (path)"
        )

    B, V = img_arr.shape[:2]
    _, _, C, H, W = img_arr.shape

    # ---- Cameras ------------------------------------------------------------
    if cameras_c2w is not None:
        cam_arr = _validate_cameras(cameras_c2w)
    else:
        # Default: identity cameras with small offset along X for each view
        cam_arr = np.tile(np.eye(4, dtype=np.float32), (B, V, 1, 1))
        for v in range(V):
            cam_arr[:, v, 0, 3] = v * 0.5  # offset each view

    # Make sure camera batch/view dims match images
    if cam_arr.shape[0] == 1 and B > 1:
        cam_arr = np.tile(cam_arr, (B, 1, 1, 1))
    if cam_arr.shape[1] == 1 and V > 1:
        cam_arr = np.tile(cam_arr, (1, V, 1, 1))

    # ---- Intrinsics ---------------------------------------------------------
    if intrinsics is not None:
        intr_arr = _validate_intrinsics(intrinsics, V)
    else:
        # Default intrinsics: focal length = image_width, principal point at center
        fx = float(W)
        fy = float(W)
        cx = float(W) / 2.0
        cy = float(H) / 2.0
        intr_arr = np.array(
            [[[fx, fy, cx, cy]]], dtype=np.float32
        )
        intr_arr = np.tile(intr_arr, (B, V, 1))

    # Make sure intrinsics batch/view dims match
    if intr_arr.shape[0] == 1 and B > 1:
        intr_arr = np.tile(intr_arr, (B, 1, 1))
    if intr_arr.shape[1] == 1 and V > 1:
        intr_arr = np.tile(intr_arr, (1, V, 1))

    # Update image_size to match actual loaded dimensions
    actual_size = (H, W)

    return IngestOutput(
        images=img_arr,
        cameras_c2w=cam_arr,
        intrinsics=intr_arr,
        image_size=actual_size,
    )
