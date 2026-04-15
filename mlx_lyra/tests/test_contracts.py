"""Tests for contract guards — the immutable feedback loop.

Every test here validates that guards correctly accept valid data and reject
invalid data. Guards are pure predicates — they never fix, only judge.
"""

from __future__ import annotations

import numpy as np
import pytest

from mlx_lyra.contracts import ContractResult, IngestOutput, ReconOutput, RenderOutput, VideoGenOutput
from mlx_lyra.guards import (
    guard_ingest,
    guard_recon,
    guard_render,
    guard_video_gen,
    check_shape,
    check_range,
    check_finite,
    check_positive,
    check_quaternion_normalized,
)


# ── Helper check tests ─────────────────────────────────────────────────────

class TestCheckShape:
    def test_correct_ndim(self):
        arr = np.zeros((1, 2, 3, 4, 5))
        passed, *_ = check_shape(arr, "B V C H W")
        assert passed

    def test_wrong_ndim(self):
        arr = np.zeros((1, 2, 3))
        passed, *_ = check_shape(arr, "B V C H W")
        assert not passed


class TestCheckRange:
    def test_in_range(self):
        arr = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        passed, *_ = check_range(arr, 0.0, 1.0)
        assert passed

    def test_below_range(self):
        arr = np.array([-0.1, 0.5], dtype=np.float32)
        passed, *_ = check_range(arr, 0.0, 1.0)
        assert not passed

    def test_above_range(self):
        arr = np.array([0.5, 1.1], dtype=np.float32)
        passed, *_ = check_range(arr, 0.0, 1.0)
        assert not passed


class TestCheckFinite:
    def test_all_finite(self):
        arr = np.array([1.0, 2.0, 3.0])
        passed, *_ = check_finite(arr)
        assert passed

    def test_has_nan(self):
        arr = np.array([1.0, float("nan")])
        passed, *_ = check_finite(arr)
        assert not passed

    def test_has_inf(self):
        arr = np.array([1.0, float("inf")])
        passed, *_ = check_finite(arr)
        assert not passed


class TestCheckPositive:
    def test_all_positive(self):
        arr = np.array([0.1, 1.0, 100.0])
        passed, *_ = check_positive(arr)
        assert passed

    def test_has_zero(self):
        arr = np.array([0.0, 1.0])
        passed, *_ = check_positive(arr)
        assert not passed

    def test_has_negative(self):
        arr = np.array([-1.0, 1.0])
        passed, *_ = check_positive(arr)
        assert not passed


class TestCheckQuaternionNormalized:
    def test_normalized(self):
        q = np.array([[[1, 0, 0, 0], [0, 1, 0, 0]]], dtype=np.float32)
        passed, *_ = check_quaternion_normalized(q)
        assert passed

    def test_not_normalized(self):
        q = np.array([[[2, 0, 0, 0]]], dtype=np.float32)
        passed, *_ = check_quaternion_normalized(q)
        assert not passed


# ── Guard tests on valid synthetic data ─────────────────────────────────────

class TestGuardIngest:
    def test_valid_passes(self, synthetic_ingest):
        result = guard_ingest(synthetic_ingest)
        assert result.ok, f"Violations: {result.violations}"

    def test_wrong_image_range_fails(self, synthetic_ingest):
        bad = IngestOutput(
            images=np.full_like(synthetic_ingest.images, 2.0),
            cameras_c2w=synthetic_ingest.cameras_c2w,
            intrinsics=synthetic_ingest.intrinsics,
            image_size=synthetic_ingest.image_size,
        )
        result = guard_ingest(bad)
        assert not result.ok
        assert any("range" in v.check_name for v in result.violations)

    def test_nan_cameras_fail(self, synthetic_ingest):
        cams = synthetic_ingest.cameras_c2w.copy()
        cams[0, 0, 0, 0] = float("nan")
        bad = IngestOutput(
            images=synthetic_ingest.images,
            cameras_c2w=cams,
            intrinsics=synthetic_ingest.intrinsics,
            image_size=synthetic_ingest.image_size,
        )
        result = guard_ingest(bad)
        assert not result.ok


class TestGuardVideoGen:
    def test_valid_passes(self, synthetic_video_gen):
        result = guard_video_gen(synthetic_video_gen)
        assert result.ok, f"Violations: {result.violations}"

    def test_wrong_shape_fails(self, synthetic_video_gen):
        bad = VideoGenOutput(
            latents=np.zeros((1, 2, 16), dtype=np.float32),  # 3D not 5D
            plucker_rays=synthetic_video_gen.plucker_rays,
            time_embeddings=synthetic_video_gen.time_embeddings,
        )
        result = guard_video_gen(bad)
        assert not result.ok


class TestGuardRecon:
    def test_valid_passes(self, synthetic_recon):
        result = guard_recon(synthetic_recon)
        assert result.ok, f"Violations: {result.violations}"

    def test_unnormalized_quaternions_fail(self, synthetic_recon):
        g = synthetic_recon.gaussians.copy()
        g[..., 3:7] = 5.0  # Not unit norm
        bad = ReconOutput(gaussians=g, masks=synthetic_recon.masks)
        result = guard_recon(bad)
        assert not result.ok
        assert any("quaternion" in v.check_name for v in result.violations)

    def test_opacity_out_of_range_fails(self, synthetic_recon):
        g = synthetic_recon.gaussians.copy()
        g[..., 7:8] = 2.0  # opacity > 1
        bad = ReconOutput(gaussians=g, masks=synthetic_recon.masks)
        result = guard_recon(bad)
        assert not result.ok

    def test_rgb_out_of_range_fails(self, synthetic_recon):
        g = synthetic_recon.gaussians.copy()
        g[..., 11:14] = -0.5  # rgb < 0
        bad = ReconOutput(gaussians=g, masks=synthetic_recon.masks)
        result = guard_recon(bad)
        assert not result.ok


class TestGuardRender:
    def test_valid_passes(self, synthetic_render):
        result = guard_render(synthetic_render)
        assert result.ok, f"Violations: {result.violations}"

    def test_image_out_of_range_fails(self, synthetic_render):
        bad = RenderOutput(
            images=np.full_like(synthetic_render.images, 1.5),
            depths=synthetic_render.depths,
            alphas=synthetic_render.alphas,
        )
        result = guard_render(bad)
        assert not result.ok


# ── ContractResult immutability ─────────────────────────────────────────────

class TestContractResultImmutability:
    def test_from_checks_all_pass(self):
        checks = [
            (True, "a", "ok", "ok"),
            (True, "b", "ok", "ok"),
        ]
        result = ContractResult.from_checks(checks, stage="test")
        assert result.ok
        assert len(result.violations) == 0

    def test_from_checks_some_fail(self):
        checks = [
            (True, "a", "ok", "ok"),
            (False, "b", "expected_x", "got_y"),
        ]
        result = ContractResult.from_checks(checks, stage="test")
        assert not result.ok
        assert len(result.violations) == 1
        assert result.violations[0].check_name == "b"

    def test_violations_are_tuple(self):
        checks = [(False, "x", "a", "b")]
        result = ContractResult.from_checks(checks)
        assert isinstance(result.violations, tuple)

    def test_frozen(self):
        result = ContractResult(ok=True, violations=())
        with pytest.raises(AttributeError):
            result.ok = False  # type: ignore[misc]
