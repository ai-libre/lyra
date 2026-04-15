"""Top-level pipeline orchestrator.

Composes all stages, runs guards at every boundary, produces a
:class:`PipelineResult` with immutable violation snapshots.

    run_pipeline(input, config) → PipelineResult

If any guard fails the pipeline halts and ``PipelineResult.green`` is False.
The violations are frozen — never patched, never edited. Fix the stage, rerun.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from mlx_lyra.contracts import (
    ContractResult,
    IngestOutput,
    PipelineResult,
    ReconOutput,
    RenderOutput,
    VideoGenOutput,
)
from mlx_lyra.guards import (
    guard_ingest,
    guard_recon,
    guard_render,
    guard_video_gen,
)
from mlx_lyra.stages.ingest import ingest
from mlx_lyra.stages.video_gen import generate_video
from mlx_lyra.stages.recon import reconstruct
from mlx_lyra.stages.render import render


# ── Default pipeline configuration ──────────────────────────────────────────

DEFAULT_CONFIG: dict[str, Any] = {
    "image_size": (256, 256),
    "embed_dim": 128,
    "num_blocks": 4,
    "num_heads": 4,
    "mlp_ratio": 4.0,
    "patch_size": (1, 2, 2),
    "latent_channels": 16,
    "near": 0.5,
    "far": 100.0,
}


# ── Pipeline runner ─────────────────────────────────────────────────────────

def run_pipeline(
    images: np.ndarray | None = None,
    cameras_c2w: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
) -> PipelineResult:
    """Execute the full Lyra MLX pipeline with contract guards at every stage.

    Returns a :class:`PipelineResult` — always. Never raises on guard failure;
    instead ``result.green`` is ``False`` and ``result.guard_results`` contains
    immutable :class:`Violation` snapshots.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    guard_results: dict[str, ContractResult] = {}

    # ── Stage 1: Ingest ─────────────────────────────────────────────────
    try:
        ingest_out = ingest(
            images=images,
            cameras_c2w=cameras_c2w,
            intrinsics=intrinsics,
            image_size=cfg["image_size"],
        )
    except Exception as exc:
        guard_results["ingest"] = ContractResult(
            ok=False,
            violations=(_violation("ingest", "exception", "no error", str(exc)),),
        )
        return _halt(guard_results, stage="ingest")

    guard_results["ingest"] = guard_ingest(ingest_out)
    if not guard_results["ingest"].ok:
        return _halt(guard_results, stage="ingest", ingest=ingest_out)

    # ── Stage 2: Video Generation ───────────────────────────────────────
    try:
        video_out = generate_video(ingest_out, config=cfg)
    except Exception as exc:
        guard_results["video_gen"] = ContractResult(
            ok=False,
            violations=(_violation("video_gen", "exception", "no error", str(exc)),),
        )
        return _halt(guard_results, stage="video_gen", ingest=ingest_out)

    guard_results["video_gen"] = guard_video_gen(video_out)
    if not guard_results["video_gen"].ok:
        return _halt(guard_results, stage="video_gen", ingest=ingest_out, video_gen=video_out)

    # ── Stage 3: Reconstruction ─────────────────────────────────────────
    try:
        recon_out = reconstruct(video_out, config=cfg)
    except Exception as exc:
        guard_results["recon"] = ContractResult(
            ok=False,
            violations=(_violation("recon", "exception", "no error", str(exc)),),
        )
        return _halt(guard_results, stage="recon", ingest=ingest_out, video_gen=video_out)

    guard_results["recon"] = guard_recon(recon_out)
    if not guard_results["recon"].ok:
        return _halt(
            guard_results, stage="recon",
            ingest=ingest_out, video_gen=video_out, recon=recon_out,
        )

    # ── Stage 4: Render ─────────────────────────────────────────────────
    try:
        render_out = render(
            recon_output=recon_out,
            cameras_c2w=np.asarray(ingest_out.cameras_c2w),
            intrinsics=np.asarray(ingest_out.intrinsics),
            image_size=cfg["image_size"],
        )
    except Exception as exc:
        guard_results["render"] = ContractResult(
            ok=False,
            violations=(_violation("render", "exception", "no error", str(exc)),),
        )
        return _halt(
            guard_results, stage="render",
            ingest=ingest_out, video_gen=video_out, recon=recon_out,
        )

    guard_results["render"] = guard_render(render_out)

    green = all(r.ok for r in guard_results.values())

    return PipelineResult(
        ingest=ingest_out,
        video_gen=video_out,
        recon=recon_out,
        render=render_out,
        guard_results=guard_results,
        green=green,
    )


# ── Self-check (the green loop) ────────────────────────────────────────────

FROZEN_SHAPE_SNAPSHOT_PATH = Path(__file__).parent / "tests" / "snapshots" / "shapes.json"


def make_synthetic_input(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic synthetic data for self-check. Same every time."""
    rng = np.random.RandomState(seed)
    B, V, C, H, W = 1, 2, 3, 32, 32

    images = rng.rand(B, V, C, H, W).astype(np.float32)

    cameras_c2w = np.tile(np.eye(4, dtype=np.float32), (B, V, 1, 1))
    cameras_c2w[:, 1, 0, 3] = 0.5  # offset second camera

    intrinsics = np.full((B, V, 4), [500.0, 500.0, 16.0, 16.0], dtype=np.float32)

    return images, cameras_c2w, intrinsics


def shapes_match_snapshot(result: PipelineResult, snapshot: dict) -> bool:
    """Compare pipeline output shapes against a frozen snapshot."""
    for stage_name, fields in snapshot.items():
        stage_out = getattr(result, stage_name, None)
        if stage_out is None:
            return False
        for field_name, expected_shape in fields.items():
            arr = getattr(stage_out, field_name, None)
            if arr is None:
                return False
            actual_shape = tuple(np.asarray(arr).shape)
            if actual_shape != tuple(expected_shape):
                return False
    return True


def save_shape_snapshot(result: PipelineResult, path: Path | None = None) -> None:
    """Save current shapes as the frozen snapshot."""
    path = path or FROZEN_SHAPE_SNAPSHOT_PATH
    snapshot: dict[str, dict[str, list[int]]] = {}
    for stage_name in ("ingest", "video_gen", "recon", "render"):
        stage_out = getattr(result, stage_name, None)
        if stage_out is None:
            continue
        snapshot[stage_name] = {}
        for field_name in stage_out.__dataclass_fields__:
            val = getattr(stage_out, field_name)
            if hasattr(val, "shape"):
                snapshot[stage_name][field_name] = list(np.asarray(val).shape)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2))


def load_shape_snapshot(path: Path | None = None) -> dict | None:
    """Load the frozen shape snapshot, or None if it doesn't exist."""
    path = path or FROZEN_SHAPE_SNAPSHOT_PATH
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    # Convert lists back to tuples
    return {
        stage: {field: tuple(shape) for field, shape in fields.items()}
        for stage, fields in data.items()
    }


def self_check(config: dict[str, Any] | None = None, save_snapshot: bool = False) -> bool:
    """Run full pipeline with synthetic data. All guards must pass.

    This is the GREEN check. Returns True if everything passes.
    """
    images, cameras_c2w, intrinsics = make_synthetic_input(seed=42)

    result = run_pipeline(
        images=images,
        cameras_c2w=cameras_c2w,
        intrinsics=intrinsics,
        config=config,
    )

    # Check all guards passed
    for stage_name, guard_result in result.guard_results.items():
        if not guard_result.ok:
            print(f"FAIL [{stage_name}]:")
            for v in guard_result.violations:
                print(f"  {v.check_name}: expected={v.expected}, actual={v.actual}")
            return False

    # Save or verify shape snapshot
    if save_snapshot:
        save_shape_snapshot(result)
        print("Shape snapshot saved.")

    snapshot = load_shape_snapshot()
    if snapshot is not None:
        if not shapes_match_snapshot(result, snapshot):
            print("FAIL: Shape regression — output shapes don't match frozen snapshot.")
            return False

    print("GREEN — all guards pass, shapes match snapshot.")
    return True


# ── Helpers ─────────────────────────────────────────────────────────────────

def _violation(stage: str, name: str, expected: str, actual: str):
    from mlx_lyra.contracts import Violation
    return Violation(stage=stage, check_name=name, expected=expected,
                     actual=actual, timestamp=time.time())


def _halt(
    guard_results: dict[str, ContractResult],
    stage: str,
    ingest: IngestOutput | None = None,
    video_gen: VideoGenOutput | None = None,
    recon: ReconOutput | None = None,
    render: RenderOutput | None = None,
) -> PipelineResult:
    """Build a halted PipelineResult."""
    return PipelineResult(
        ingest=ingest,
        video_gen=video_gen,
        recon=recon,
        render=render,
        guard_results=guard_results,
        green=False,
    )


# ── CLI entry point ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    save = "--save-snapshot" in sys.argv
    ok = self_check(save_snapshot=save)
    sys.exit(0 if ok else 1)
