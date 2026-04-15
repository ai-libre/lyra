"""Integration tests for the full pipeline.

These test the complete flow: ingest → video_gen → recon → render
with contract guards at every boundary. The self-check loop must go GREEN.
"""

from __future__ import annotations

import json
import numpy as np
import pytest
from pathlib import Path

from mlx_lyra.pipeline import (
    run_pipeline,
    self_check,
    make_synthetic_input,
    save_shape_snapshot,
    load_shape_snapshot,
    shapes_match_snapshot,
    DEFAULT_CONFIG,
)
from mlx_lyra.contracts import PipelineResult


class TestRunPipeline:
    """Full pipeline integration tests."""

    def test_synthetic_pipeline_is_green(self):
        """The golden path: synthetic data → full pipeline → GREEN."""
        images, cameras_c2w, intrinsics = make_synthetic_input(seed=42)
        result = run_pipeline(
            images=images,
            cameras_c2w=cameras_c2w,
            intrinsics=intrinsics,
        )
        # Every stage must have run
        assert result.ingest is not None
        assert result.video_gen is not None
        assert result.recon is not None
        assert result.render is not None
        # Every guard must pass
        for stage, guard_result in result.guard_results.items():
            assert guard_result.ok, (
                f"Stage '{stage}' failed: "
                + ", ".join(f"{v.check_name}: {v.actual}" for v in guard_result.violations)
            )
        assert result.green

    def test_deterministic_output(self):
        """Same seed → same output. Immutability guarantee."""
        images1, c2w1, intr1 = make_synthetic_input(seed=42)
        images2, c2w2, intr2 = make_synthetic_input(seed=42)

        r1 = run_pipeline(images=images1, cameras_c2w=c2w1, intrinsics=intr1)
        r2 = run_pipeline(images=images2, cameras_c2w=c2w2, intrinsics=intr2)

        assert r1.green and r2.green
        np.testing.assert_array_equal(
            np.asarray(r1.render.images),
            np.asarray(r2.render.images),
        )

    def test_bad_images_halt_at_ingest(self):
        """NaN images should halt at ingest guard."""
        images = np.full((1, 2, 3, 32, 32), float("nan"), dtype=np.float32)
        cameras = np.tile(np.eye(4, dtype=np.float32), (1, 2, 1, 1))
        intrinsics = np.full((1, 2, 4), 500.0, dtype=np.float32)

        result = run_pipeline(images=images, cameras_c2w=cameras, intrinsics=intrinsics)
        assert not result.green
        assert not result.guard_results["ingest"].ok

    def test_pipeline_result_contains_all_guards(self):
        """Even on success, every stage's guard result is recorded."""
        images, c2w, intr = make_synthetic_input(seed=42)
        result = run_pipeline(images=images, cameras_c2w=c2w, intrinsics=intr)
        assert "ingest" in result.guard_results
        assert "video_gen" in result.guard_results
        assert "recon" in result.guard_results
        assert "render" in result.guard_results


class TestSelfCheck:
    """The immutable self-validation loop."""

    def test_self_check_passes(self):
        """self_check() must return True — this IS the green light."""
        assert self_check() is True

    def test_self_check_deterministic(self):
        """Running self_check twice gives same result."""
        assert self_check() is True
        assert self_check() is True


class TestShapeSnapshots:
    """Frozen shape regression tests."""

    def test_save_and_load_snapshot(self, tmp_path):
        images, c2w, intr = make_synthetic_input(seed=42)
        result = run_pipeline(images=images, cameras_c2w=c2w, intrinsics=intr)
        assert result.green

        snap_path = tmp_path / "shapes.json"
        save_shape_snapshot(result, snap_path)

        loaded = load_shape_snapshot(snap_path)
        assert loaded is not None
        assert shapes_match_snapshot(result, loaded)

    def test_snapshot_detects_shape_change(self, tmp_path):
        images, c2w, intr = make_synthetic_input(seed=42)
        result = run_pipeline(images=images, cameras_c2w=c2w, intrinsics=intr)

        # Fake a different snapshot
        fake_snapshot = {
            "render": {"images": (1, 2, 3, 999, 999)},
        }
        assert not shapes_match_snapshot(result, fake_snapshot)

    def test_missing_snapshot_returns_none(self, tmp_path):
        loaded = load_shape_snapshot(tmp_path / "nonexistent.json")
        assert loaded is None


class TestPipelineImmutability:
    """Ensure pipeline outputs are frozen."""

    def test_ingest_output_frozen(self):
        images, c2w, intr = make_synthetic_input(seed=42)
        result = run_pipeline(images=images, cameras_c2w=c2w, intrinsics=intr)
        with pytest.raises(AttributeError):
            result.ingest.images = None  # type: ignore[misc]

    def test_recon_output_frozen(self):
        images, c2w, intr = make_synthetic_input(seed=42)
        result = run_pipeline(images=images, cameras_c2w=c2w, intrinsics=intr)
        with pytest.raises(AttributeError):
            result.recon.gaussians = None  # type: ignore[misc]
