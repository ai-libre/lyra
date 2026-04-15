# Lyra MLX — Ultraspec

> "Data flows through pipelines. Functions transform. Nothing mutates.
> If it breaks, the supervisor restarts it. If it's slow, the pipeline splits."
> — Written in the spirit of José Valim

---

## 1. Philosophy

This port follows three laws:

1. **Immutability** — Every stage receives frozen input and returns new output. No in-place
   tensor mutation. No shared mutable state. Data flows forward or not at all.

2. **Pipelines** — The system is a directed acyclic graph of pure transformations.
   Each stage is a function: `Input → Output`. Composition via `|>` (pipe) semantics.
   Stages are independently testable, replaceable, and measurable.

3. **Supervision** — Every pipeline stage has a feedback loop. If a stage produces output
   that violates its contract (shape, dtype, range, NaN), the supervisor catches it
   at the boundary — not downstream. Fail fast, fail loud, fail at the gate.

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        LYRA MLX PIPELINE                            │
│                                                                     │
│  ┌──────────┐    ┌──────────────┐    ┌────────────┐    ┌────────┐  │
│  │  Ingest   │───▶│  Video Gen   │───▶│  LatentRecon│───▶│ Render │  │
│  │  Stage    │    │  Stage       │    │  Stage      │    │ Stage  │  │
│  └────┬─────┘    └──────┬───────┘    └──────┬──────┘    └───┬────┘  │
│       │                 │                    │               │       │
│  ┌────▼─────┐    ┌──────▼───────┐    ┌──────▼──────┐  ┌────▼────┐  │
│  │ Contract  │    │  Contract    │    │  Contract   │  │Contract │  │
│  │ Guard     │    │  Guard       │    │  Guard      │  │ Guard   │  │
│  └──────────┘    └──────────────┘    └─────────────┘  └─────────┘  │
│                                                                     │
│  ════════════════════ FEEDBACK LOOP ═══════════════════════════════  │
│  Each guard produces: {:ok, result} | {:error, violation}           │
│  Violations are IMMUTABLE snapshots — never patched, always rerun   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. Data Contracts (Immutable Structs)

Every inter-stage boundary is a frozen dataclass. No optional fields that
"might be there." If a stage needs it, the contract demands it.

```python
@dataclass(frozen=True)
class IngestOutput:
    """Output of the Ingest stage. Immutable."""
    images: mx.array          # (B, V, C, H, W) float32 normalized [0,1]
    cameras_c2w: mx.array     # (B, V, 4, 4) camera-to-world
    intrinsics: mx.array      # (B, V, 4) [fx, fy, cx, cy]
    image_size: tuple[int, int]  # (H, W)

@dataclass(frozen=True)
class VideoGenOutput:
    """Output of the Video Generation stage. Immutable."""
    latents: mx.array         # (B, VT, C_lat, H_lat, W_lat) video latents
    plucker_rays: mx.array    # (B, VT, 6, H, W) ray coordinates
    time_embeddings: mx.array # (B, VT, 3, H, W) temporal context

@dataclass(frozen=True)
class ReconOutput:
    """Output of the LatentRecon stage. Immutable."""
    gaussians: mx.array       # (B, N, 14) — pos(3) + opacity(1) + scale(3) + rot(4) + rgb(3)
    masks: mx.array           # (B, N, 1) pruning mask

@dataclass(frozen=True)
class RenderOutput:
    """Output of the Render stage. Immutable."""
    images: mx.array          # (B, V, 3, H, W) rendered RGB
    depths: mx.array          # (B, V, 1, H, W) rendered depth
    alphas: mx.array          # (B, V, 1, H, W) rendered alpha
```

---

## 4. Pipeline Stages

### 4.1 Ingest Stage

**Responsibility:** Load raw data, normalize, compute camera geometry.
**Pure function:** `ingest(raw_path, config) → IngestOutput`

```
raw files → read images → normalize [0,1] → compute intrinsics → IngestOutput
```

No side effects. No file handles kept open. Load, transform, return, done.

### 4.2 Video Generation Stage (MLX-Video / Wan2.1)

**Responsibility:** Generate multi-view video latents from input.
**Pure function:** `generate_video(ingest: IngestOutput, config) → VideoGenOutput`

This stage wraps `mlx-video`'s Wan2.1/2.2 pipeline. We do NOT fork or patch
mlx-video — we compose around it.

```
IngestOutput.images
  |> encode via 3D VAE → latents
  |> compute plucker rays from cameras (pure math, no GPU state)
  |> encode time embeddings
  |> freeze into VideoGenOutput
```

**Key design decision:** The VAE encoder is treated as a pure function.
Same input always produces same output (deterministic mode, fixed seed).

### 4.3 LatentRecon Stage (Transformer → Gaussians)

**Responsibility:** Transform video latents into 3D Gaussian representation.
**Pure function:** `reconstruct(video: VideoGenOutput, config) → ReconOutput`

This is the core ported model. Architecture:

```
video.latents
  |> patch_embed_3d(patch_size=[1, 2, 2])        → (B, THW, 512)
  |> add plucker_embed(video.plucker_rays)        → (B, THW, 512)
  |> add time_embed(video.time_embeddings)        → (B, THW, 512)
  |> reshape_multiview_to_batch                   → (BV, T, 512)
  |> encoder_blocks × 16 (7 Mamba2 + 1 Attn)     → (BV, T, 512)
  |> layer_norm                                   → (BV, T, 512)
  |> reshape_batch_to_multiview                   → (B, VT, 512)
  |> transpose_conv_decode(upsample=[1, 8, 8])    → (B, 12, T', H', W')
  |> gaussian_processing (activations)             → (B, N, 14)
  |> optional pruning                              → (B, N', 14)
  |> freeze into ReconOutput
```

**Gaussian parameter activations (pure functions):**
- `distance → sigmoid → lerp(near, far)` → depth
- `position = ray_origin + ray_dir * depth`
- `opacity → sigmoid`
- `scale → exp, clamp(-9, 0.01)`
- `rotation → normalize quaternion`
- `rgb → tanh * 0.5 + 0.5`

### 4.4 Render Stage (3D Gaussian Splatting)

**Responsibility:** Render Gaussians from novel viewpoints.
**Pure function:** `render(recon: ReconOutput, cameras, config) → RenderOutput`

```
recon.gaussians
  |> split attributes: means(3), opacity(1), scales(3), rotations(4), rgbs(3)
  |> for each viewpoint:
  |>   project gaussians → 2D screen space (Metal kernel)
  |>   sort by depth
  |>   alpha-composite front-to-back
  |>   produce: rgb image + depth map + alpha mask
  |> stack views → freeze into RenderOutput
```

**Metal kernel:** The gsplat CUDA rasterizer is replaced with a Metal compute
shader. Same algorithm (tile-based rasterization), different backend.

---

## 5. Feedback Loop (Immutable Test Contracts)

> "A test that can be edited after failure is not a test — it's a wish."

### 5.1 Contract Guards

Every pipeline boundary has a guard. Guards are pure predicates:

```python
def guard_ingest(output: IngestOutput) -> ContractResult:
    """Returns Ok or Violation. Never mutates. Never fixes."""
    checks = [
        check_shape(output.images, "B V C H W"),
        check_dtype(output.images, mx.float32),
        check_range(output.images, 0.0, 1.0),
        check_shape(output.cameras_c2w, "B V 4 4"),
        check_finite(output.cameras_c2w),
        check_shape(output.intrinsics, "B V 4"),
        check_positive(output.intrinsics),
    ]
    return ContractResult.from_checks(checks)

def guard_video_gen(output: VideoGenOutput) -> ContractResult:
    checks = [
        check_shape(output.latents, "B VT C H W"),
        check_finite(output.latents),
        check_shape(output.plucker_rays, "B VT 6 H W"),
        check_finite(output.plucker_rays),
        check_shape(output.time_embeddings, "B VT 3 H W"),
    ]
    return ContractResult.from_checks(checks)

def guard_recon(output: ReconOutput) -> ContractResult:
    checks = [
        check_shape(output.gaussians, "B N 14"),
        check_finite(output.gaussians),
        check_quaternion_normalized(output.gaussians[:, :, 7:11]),
        check_range(output.gaussians[:, :, 3:4], 0.0, 1.0),  # opacity
        check_range(output.gaussians[:, :, 11:14], 0.0, 1.0), # rgb
    ]
    return ContractResult.from_checks(checks)

def guard_render(output: RenderOutput) -> ContractResult:
    checks = [
        check_shape(output.images, "B V 3 H W"),
        check_range(output.images, 0.0, 1.0),
        check_shape(output.depths, "B V 1 H W"),
        check_positive(output.depths),
        check_shape(output.alphas, "B V 1 H W"),
        check_range(output.alphas, 0.0, 1.0),
    ]
    return ContractResult.from_checks(checks)
```

### 5.2 Immutable Feedback Loop

The feedback loop is NOT "run tests, fix, rerun." It is:

```
1. Stage produces output
2. Guard checks output against frozen contract
3. Result is {:ok, output} or {:error, Violation}
4. Violation is an IMMUTABLE SNAPSHOT:
   - What failed (which check)
   - The actual values (frozen copy)
   - The expected contract
   - Timestamp
5. Violations accumulate — they are NEVER deleted or edited
6. Fix means: change the STAGE code, rerun the FULL pipeline
7. New run produces new snapshot — old violation stays for audit
```

```python
@dataclass(frozen=True)
class Violation:
    stage: str
    check_name: str
    expected: str
    actual: str
    tensor_snapshot: bytes  # serialized mx.array slice
    timestamp: float

@dataclass(frozen=True)
class ContractResult:
    ok: bool
    violations: tuple[Violation, ...]  # tuple, not list — immutable

    @staticmethod
    def from_checks(checks: list[tuple[bool, str, str, str]]) -> "ContractResult":
        violations = tuple(
            Violation(stage="", check_name=name, expected=exp, actual=act,
                      tensor_snapshot=b"", timestamp=0.0)
            for passed, name, exp, act in checks if not passed
        )
        return ContractResult(ok=len(violations) == 0, violations=violations)
```

### 5.3 Self-Loop Green Check

The pipeline runs a **self-validation loop** on startup and after every change:

```
def self_check(config) -> bool:
    """Run full pipeline with synthetic data. All guards must pass."""
    # Deterministic synthetic input — same every time
    synthetic = make_synthetic_input(seed=42)

    result = run_pipeline(synthetic, config)

    for stage_name, guard_result in result.guard_results.items():
        if not guard_result.ok:
            log_violations(stage_name, guard_result.violations)
            return False

    # Shape regression: compare against frozen snapshot
    if not shapes_match_snapshot(result, FROZEN_SHAPE_SNAPSHOT):
        return False

    return True  # GREEN
```

---

## 6. Module Map

```
lyra/
├── .ai/
│   └── ultraspec.md              # This document
├── mlx_lyra/                     # All new MLX code lives here
│   ├── __init__.py
│   ├── pipeline.py               # Top-level pipeline orchestrator
│   ├── contracts.py              # Frozen dataclasses (§3)
│   ├── guards.py                 # Contract guards (§5.1)
│   ├── stages/
│   │   ├── __init__.py
│   │   ├── ingest.py             # §4.1 — load & normalize
│   │   ├── video_gen.py          # §4.2 — mlx-video wrapper
│   │   ├── recon.py              # §4.3 — LatentRecon transformer
│   │   └── render.py             # §4.4 — Metal gaussian splatting
│   ├── nn/
│   │   ├── __init__.py
│   │   ├── attention.py          # Multi-head attention (MLX native)
│   │   ├── mamba2.py             # Mamba2 SSM block (MLX port)
│   │   ├── patch_embed.py        # 3D patch embedding
│   │   ├── conv_transpose.py     # Factorized transpose conv
│   │   └── activations.py        # Gaussian param activations
│   ├── rendering/
│   │   ├── __init__.py
│   │   ├── gaussian.py           # Gaussian splatting renderer
│   │   └── metal/
│   │       └── rasterize.metal   # Metal compute shader
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py           # Shared fixtures, synthetic data
│       ├── test_contracts.py     # Contract guard tests
│       ├── test_ingest.py        # Ingest stage tests
│       ├── test_video_gen.py     # Video gen stage tests
│       ├── test_recon.py         # LatentRecon tests
│       ├── test_render.py        # Render stage tests
│       ├── test_pipeline.py      # Full pipeline integration
│       ├── test_nn.py            # Neural network module tests
│       └── snapshots/
│           └── shapes.json       # Frozen shape snapshots
```

---

## 7. PyTorch → MLX Translation Rules

These are mechanical, deterministic translations. No creativity needed.

| PyTorch | MLX | Notes |
|---------|-----|-------|
| `torch.Tensor` | `mx.array` | Core type |
| `nn.Module` + `forward()` | `nn.Module` + `__call__()` | Method name change |
| `nn.Linear(in, out)` | `nn.Linear(in, out)` | Same API |
| `nn.Conv3d(in, out, k)` | Custom `Conv3d` | MLX has Conv1d/2d, 3D needs manual |
| `nn.ConvTranspose3d` | Custom `ConvTranspose3d` | Same — manual implementation |
| `nn.LayerNorm` | `nn.LayerNorm` | Same API |
| `nn.RMSNorm` | `nn.RMSNorm` | Same API |
| `nn.GELU` | `nn.GELU` | Same API |
| `nn.MultiheadAttention` | `nn.MultiHeadAttention` | Slight name diff |
| `F.scaled_dot_product_attention` | `mx.fast.scaled_dot_product_attention` | Namespace diff |
| `tensor.to(device)` | _(remove)_ | Unified memory |
| `tensor.cuda()` | _(remove)_ | Unified memory |
| `model.train()` / `model.eval()` | Manual flag | No mode toggle |
| NCHW format | NHWC format | Conv layers need transpose |
| `torch.no_grad()` | `mx.no_grad()` | Same semantics |
| `flash_attn` | `mx.fast.scaled_dot_product_attention` | Built-in |
| `einops.rearrange` | `mx.transpose` + `mx.reshape` | Manual decompose |
| `torch.utils.checkpoint` | _(not needed)_ | Lazy eval handles it |

### Weight Conversion Rules

```python
WEIGHT_TRANSPOSE_RULES = {
    "Conv2d":   lambda w: w.transpose(0, 2, 3, 1),   # OIHW → OHWI
    "Conv3d":   lambda w: w.transpose(0, 2, 3, 4, 1), # OIDHW → ODHWI
    "Linear":   lambda w: w,                           # No change
    "Embedding": lambda w: w,                          # No change
}
```

---

## 8. Mamba2 on MLX

The 7-Mamba-1-Attention pattern is preserved. Mamba2 on MLX:

```python
class Mamba2Block(nn.Module):
    """Selective state space model. Linear complexity in sequence length."""

    def __init__(self, d_model: int, d_state: int = 128, d_conv: int = 4,
                 expand: int = 2, n_heads: int = 8):
        super().__init__()
        self.d_inner = d_model * expand
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = None  # Causal conv via manual scan
        self.dt_proj = nn.Linear(self.d_inner, n_heads, bias=True)
        self.A = mx.zeros((n_heads,))  # Log-space diagonal
        self.D = mx.zeros((n_heads,))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm = nn.RMSNorm(self.d_inner)

    def __call__(self, x: mx.array) -> mx.array:
        """x: (B, L, D) → (B, L, D). Pure function on frozen weights."""
        residual = x
        xz = self.in_proj(self.norm(x))
        x_ssm, z = mx.split(xz, 2, axis=-1)
        # SSM scan (selective, not recurrent — parallelizable)
        dt = nn.softplus(self.dt_proj(x_ssm))
        A = -mx.exp(self.A)
        y = selective_scan(x_ssm, dt, A, self.D)
        y = y * nn.silu(z)
        return self.out_proj(y) + residual
```

---

## 9. Metal Gaussian Rasterizer

The CUDA gsplat kernel becomes a Metal compute shader. Core algorithm stays
identical: tile-based, front-to-back alpha compositing.

```metal
// rasterize.metal — Core tile-based Gaussian rasterization
kernel void rasterize_gaussians(
    device const float3 *means       [[buffer(0)]],
    device const float  *opacities   [[buffer(1)]],
    device const float3 *scales      [[buffer(2)]],
    device const float4 *rotations   [[buffer(3)]],
    device const float3 *colors      [[buffer(4)]],
    device const float4x4 &viewmat   [[buffer(5)]],
    device const float3x3 &K         [[buffer(6)]],
    device float4 *output            [[buffer(7)]],  // RGBA
    device float  *depth_out         [[buffer(8)]],
    constant uint &num_gaussians     [[buffer(9)]],
    constant uint2 &image_size       [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]])
{
    // 1. Project all gaussians to 2D for this tile
    // 2. Sort by depth (bitonic sort in threadgroup memory)
    // 3. Alpha-composite front-to-back
    // 4. Write RGB + depth to output buffers
}
```

---

## 10. Dependency Graph

```
mlx >= 0.24.0          # Core framework
mlx-video >= 0.1.0     # Wan2.1/2.2 video generation (Blaizzy)
numpy >= 1.26           # Array interop
Pillow >= 10.0          # Image I/O
plyfile >= 1.0          # 3D export
pytest >= 8.0           # Test framework
```

No PyTorch. No CUDA. No transformers library. No diffusers.
Apple Silicon native, unified memory, Metal compute.

---

## 11. Execution Order

```
Phase 1: Foundation
  ├── contracts.py       — Define all frozen dataclasses
  ├── guards.py          — Implement all contract guards
  └── tests/conftest.py  — Synthetic data fixtures

Phase 2: Neural Network Layers
  ├── nn/attention.py    — Multi-head attention
  ├── nn/mamba2.py       — Mamba2 SSM block
  ├── nn/patch_embed.py  — 3D patch embedding
  ├── nn/conv_transpose.py — Factorized transpose convolution
  └── nn/activations.py  — Gaussian parameter activations

Phase 3: Pipeline Stages
  ├── stages/ingest.py   — Data loading
  ├── stages/video_gen.py — MLX-video wrapper
  ├── stages/recon.py    — LatentRecon transformer (main port)
  └── stages/render.py   — Metal Gaussian splatting

Phase 4: Orchestration
  ├── pipeline.py        — Compose stages, run guards
  └── rendering/metal/   — Metal shader compilation

Phase 5: Green Light
  └── Full self-check loop → all guards pass → GREEN
```

---

## 12. Non-Goals

- **Not porting Cosmos diffusion training.** We use mlx-video's pretrained Wan2.1/2.2.
- **Not porting DeepSpeed/Megatron.** Single-device Apple Silicon inference only.
- **Not supporting distributed.** One machine, unified memory, that's the point.
- **Not backwards-compatible with PyTorch checkpoints directly.** We provide a
  weight converter script, but the runtime is pure MLX.

---

## 13. Success Criteria

```
GREEN means:
  ✓ All 4 pipeline stages instantiate without error
  ✓ All 4 contract guards pass on synthetic data
  ✓ Shape snapshots match frozen reference
  ✓ No NaN/Inf in any intermediate tensor
  ✓ Gaussian quaternions are unit-normalized (L2 norm ∈ [0.99, 1.01])
  ✓ Rendered images are in [0, 1] range
  ✓ Full pipeline runs end-to-end on CPU (no Metal required for tests)
  ✓ Self-check loop returns True
```

---

_"Make it work. Make it right. Make it flow."_
