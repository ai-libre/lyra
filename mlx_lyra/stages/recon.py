"""Reconstruction stage: transform video latents into 3D Gaussians.
Pure function: VideoGenOutput -> ReconOutput."""
from __future__ import annotations

import numpy as np
from mlx_lyra.contracts import VideoGenOutput, ReconOutput


# ---------------------------------------------------------------------------
# Helpers: lightweight numpy-only transformer primitives
# ---------------------------------------------------------------------------

def _layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Layer normalization over the last dimension."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


def _gelu(x: np.ndarray) -> np.ndarray:
    """GELU activation (approximate)."""
    return 0.5 * x * (1.0 + np.tanh(
        np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)
    ))


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """Linear projection: x @ W^T + b."""
    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out


def _init_linear(rng: np.random.RandomState, in_dim: int, out_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Kaiming-uniform init for a linear layer, returns (weight, bias)."""
    scale = 1.0 / np.sqrt(in_dim)
    w = rng.uniform(-scale, scale, (out_dim, in_dim)).astype(np.float32)
    b = np.zeros(out_dim, dtype=np.float32)
    return w, b


def _simplified_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    """Scaled dot-product attention in pure numpy.

    q, k, v: (B, H, L, D_head)
    Returns: (B, H, L, D_head)
    """
    # scores: (B, H, L, L)
    scores = (q @ np.swapaxes(k, -2, -1)) * scale
    # softmax over last axis
    scores_max = scores.max(axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / (exp_scores.sum(axis=-1, keepdims=True) + 1e-9)
    return attn_weights @ v


def _transformer_block(
    x: np.ndarray,
    params: dict,
) -> np.ndarray:
    """Single pre-norm transformer block.

    Norm -> QKV -> Attention -> Residual -> Norm -> MLP -> Residual.
    """
    embed_dim = x.shape[-1]
    num_heads = params["num_heads"]
    head_dim = embed_dim // num_heads

    # --- Self-attention ---
    h = _layer_norm(x)
    qkv = _linear(h, params["qkv_w"], params["qkv_b"])  # (B, L, 3*D)
    B, L, _ = qkv.shape
    qkv = qkv.reshape(B, L, 3, num_heads, head_dim)
    qkv = qkv.transpose(2, 0, 3, 1, 4)  # (3, B, H, L, D_head)
    q, k, v = qkv[0], qkv[1], qkv[2]

    scale = head_dim ** -0.5
    attn_out = _simplified_attention(q, k, v, scale)  # (B, H, L, D_head)
    attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, L, embed_dim)  # (B, L, D)
    attn_out = _linear(attn_out, params["proj_w"], params["proj_b"])
    x = x + attn_out

    # --- MLP ---
    h = _layer_norm(x)
    mlp_h = _linear(h, params["mlp_fc1_w"], params["mlp_fc1_b"])
    mlp_h = _gelu(mlp_h)
    mlp_h = _linear(mlp_h, params["mlp_fc2_w"], params["mlp_fc2_b"])
    x = x + mlp_h

    return x


def _init_block_params(
    rng: np.random.RandomState,
    embed_dim: int,
    num_heads: int,
    mlp_ratio: float = 4.0,
) -> dict:
    """Initialize parameters for one transformer block."""
    hidden_dim = int(embed_dim * mlp_ratio)
    qkv_w, qkv_b = _init_linear(rng, embed_dim, embed_dim * 3)
    proj_w, proj_b = _init_linear(rng, embed_dim, embed_dim)
    fc1_w, fc1_b = _init_linear(rng, embed_dim, hidden_dim)
    fc2_w, fc2_b = _init_linear(rng, hidden_dim, embed_dim)
    return {
        "num_heads": num_heads,
        "qkv_w": qkv_w, "qkv_b": qkv_b,
        "proj_w": proj_w, "proj_b": proj_b,
        "mlp_fc1_w": fc1_w, "mlp_fc1_b": fc1_b,
        "mlp_fc2_w": fc2_w, "mlp_fc2_b": fc2_b,
    }


# ---------------------------------------------------------------------------
# Gaussian activation: raw (B, N, 14) -> activated (B, N, 14)
# ---------------------------------------------------------------------------

def _gaussian_activations(raw: np.ndarray) -> np.ndarray:
    """Apply per-attribute activations to the 14-dim Gaussian representation.

    Layout (matching guards.py):
      [0:3]   positions   -- unbounded (identity)
      [3:7]   quaternion  -- L2-normalised
      [7:8]   opacity     -- sigmoid -> [0, 1]
      [8:11]  scale       -- exp (positive)
      [11:14] rgb         -- sigmoid -> [0, 1]
    """
    out = raw.copy()

    # Quaternion: normalize to unit length
    q = out[..., 3:7].astype(np.float64)
    q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q_norm = np.maximum(q_norm, 1e-8)
    out[..., 3:7] = (q / q_norm).astype(np.float32)

    # Opacity: sigmoid
    o = out[..., 7:8]
    out[..., 7:8] = 1.0 / (1.0 + np.exp(-np.clip(o, -20, 20)))

    # Scale: softplus to keep positive (more stable than raw exp)
    s = out[..., 8:11]
    out[..., 8:11] = np.log1p(np.exp(np.clip(s, -20, 20)))

    # RGB: sigmoid
    c = out[..., 11:14]
    out[..., 11:14] = 1.0 / (1.0 + np.exp(-np.clip(c, -20, 20)))

    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Patch embedding / un-embedding
# ---------------------------------------------------------------------------

def _patch_embed(x: np.ndarray, patch_h: int, patch_w: int) -> np.ndarray:
    """Convert (B, VT, C, H, W) to patch tokens (B, VT*H'*W', patch_dim).

    H' = H // patch_h,  W' = W // patch_w,  patch_dim = C * patch_h * patch_w.
    """
    B, VT, C, H, W = x.shape
    H_p = H // patch_h
    W_p = W // patch_w
    # Crop to exact patch multiples
    x = x[..., :H_p * patch_h, :W_p * patch_w]
    # (B, VT, C, H_p, patch_h, W_p, patch_w)
    x = x.reshape(B, VT, C, H_p, patch_h, W_p, patch_w)
    # (B, VT, H_p, W_p, C, patch_h, patch_w)
    x = x.transpose(0, 1, 3, 5, 2, 4, 6)
    # (B, VT*H_p*W_p, C*patch_h*patch_w)
    patch_dim = C * patch_h * patch_w
    x = x.reshape(B, VT * H_p * W_p, patch_dim)
    return x


def _patch_unembed(
    tokens: np.ndarray,
    VT: int, H_p: int, W_p: int, C_out: int, patch_h: int, patch_w: int,
) -> np.ndarray:
    """Reverse of patch embedding: (B, VT*H'*W', C_out*ph*pw) -> (B, VT, C_out, H, W)."""
    B = tokens.shape[0]
    tokens = tokens.reshape(B, VT, H_p, W_p, C_out, patch_h, patch_w)
    # (B, VT, C_out, H_p, patch_h, W_p, patch_w)
    tokens = tokens.transpose(0, 1, 4, 2, 5, 3, 6)
    # (B, VT, C_out, H, W)
    tokens = tokens.reshape(B, VT, C_out, H_p * patch_h, W_p * patch_w)
    return tokens


# ---------------------------------------------------------------------------
# Main reconstruct function
# ---------------------------------------------------------------------------

def reconstruct(video_output: VideoGenOutput, config: dict | None = None) -> ReconOutput:
    """Reconstruct 3D Gaussians from video latents.

    Simplified inference-only version:
    1. Patch embed latents, plucker rays, and time embeddings
    2. Project and sum embeddings
    3. Run through N transformer blocks
    4. Un-patch and decode to Gaussian parameters
    5. Apply Gaussian activations
    """
    cfg = config or {}
    num_blocks = cfg.get("num_blocks", 4)
    num_heads = cfg.get("num_heads", 4)
    mlp_ratio = cfg.get("mlp_ratio", 4.0)
    patch_h = cfg.get("patch_h", 2)
    patch_w = cfg.get("patch_w", 2)
    seed = cfg.get("seed", 77)

    rng = np.random.RandomState(seed)

    latents = np.asarray(video_output.latents, dtype=np.float32)       # (B, VT, C_lat, H_lat, W_lat)
    plucker = np.asarray(video_output.plucker_rays, dtype=np.float32)  # (B, VT, 6, H, W)
    time_emb = np.asarray(video_output.time_embeddings, dtype=np.float32)  # (B, VT, 3, H, W)

    B, VT, C_lat, H_lat, W_lat = latents.shape
    _, _, _, H_ray, W_ray = plucker.shape

    # ---- 1. Patch embed latents ------------------------------------------------
    latent_patch_dim = C_lat * patch_h * patch_w
    embed_dim = cfg.get("embed_dim", latent_patch_dim)
    H_p = H_lat // patch_h
    W_p = W_lat // patch_w
    num_patches = VT * H_p * W_p

    latent_tokens = _patch_embed(latents, patch_h, patch_w)  # (B, num_patches, latent_patch_dim)

    # Project latent tokens to embed_dim
    proj_lat_w, proj_lat_b = _init_linear(rng, latent_patch_dim, embed_dim)
    tokens = _linear(latent_tokens, proj_lat_w, proj_lat_b)  # (B, num_patches, embed_dim)

    # ---- 2. Plucker embedding --------------------------------------------------
    # Downsample plucker rays to latent spatial resolution
    plucker_ds = np.zeros((B, VT, 6, H_lat, W_lat), dtype=np.float32)
    for c in range(6):
        # Simple bilinear-style downsampling: average pool
        channel = plucker[:, :, c:c+1, :, :]  # (B, VT, 1, H_ray, W_ray)
        # Pool to latent size
        h_factor = H_ray // H_lat
        w_factor = W_ray // W_lat
        ch = channel[..., :H_lat * h_factor, :W_lat * w_factor]
        ch = ch.reshape(B, VT, 1, H_lat, h_factor, W_lat, w_factor)
        plucker_ds[:, :, c:c+1, :, :] = ch.mean(axis=(-3, -1))

    plucker_patch_dim = 6 * patch_h * patch_w
    plucker_tokens = _patch_embed(plucker_ds, patch_h, patch_w)  # (B, num_patches, plucker_patch_dim)
    proj_plk_w, proj_plk_b = _init_linear(rng, plucker_patch_dim, embed_dim)
    tokens = tokens + _linear(plucker_tokens, proj_plk_w, proj_plk_b)

    # ---- 3. Time embedding -----------------------------------------------------
    # Downsample time embeddings to latent spatial resolution
    time_ds = np.zeros((B, VT, 3, H_lat, W_lat), dtype=np.float32)
    for c in range(3):
        channel = time_emb[:, :, c:c+1, :, :]
        h_factor = H_ray // H_lat
        w_factor = W_ray // W_lat
        ch = channel[..., :H_lat * h_factor, :W_lat * w_factor]
        ch = ch.reshape(B, VT, 1, H_lat, h_factor, W_lat, w_factor)
        time_ds[:, :, c:c+1, :, :] = ch.mean(axis=(-3, -1))

    time_patch_dim = 3 * patch_h * patch_w
    time_tokens = _patch_embed(time_ds, patch_h, patch_w)  # (B, num_patches, time_patch_dim)
    proj_time_w, proj_time_b = _init_linear(rng, time_patch_dim, embed_dim)
    tokens = tokens + _linear(time_tokens, proj_time_w, proj_time_b)

    # ---- 4. Positional embedding (learned, init random) ------------------------
    pos_emb = rng.randn(1, num_patches, embed_dim).astype(np.float32) * 0.02
    tokens = tokens + pos_emb

    # ---- 5. Transformer blocks -------------------------------------------------
    block_params_list = [
        _init_block_params(rng, embed_dim, num_heads, mlp_ratio)
        for _ in range(num_blocks)
    ]
    for block_params in block_params_list:
        tokens = _transformer_block(tokens, block_params)

    # Final layer norm
    tokens = _layer_norm(tokens)

    # ---- 6. Decode to Gaussian parameters --------------------------------------
    # Project tokens to 14 dims per Gaussian (one Gaussian per patch token)
    gauss_dim = 14
    proj_out_w, proj_out_b = _init_linear(rng, embed_dim, gauss_dim)
    raw_gaussians = _linear(tokens, proj_out_w, proj_out_b)  # (B, num_patches, 14)

    # ---- 7. Apply Gaussian activations -----------------------------------------
    gaussians = _gaussian_activations(raw_gaussians)  # (B, N, 14)

    # ---- 8. Masks (all ones — every Gaussian is valid) -------------------------
    N = gaussians.shape[1]
    masks = np.ones((B, N, 1), dtype=np.float32)

    return ReconOutput(
        gaussians=gaussians,
        masks=masks,
    )
