"""Tests for similarity-threshold-based dedup (default values + CLI overrides)."""
from __future__ import annotations

import numpy as np

from video2pptx.config import DedupConfig
from video2pptx.dedup import Representative, dedup
from video2pptx.metrics import phash


def _rep(time: float, gray: np.ndarray) -> Representative:
    return Representative(time=time, frame_bgr=None, gray_small=gray, phash_sig=phash(gray))


def _solid(value: int, shape=(200, 300)) -> np.ndarray:
    return np.full(shape, value, dtype=np.uint8)


def _patterned(seed: int, shape=(200, 300)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, shape, dtype=np.uint8)


def test_default_thresholds_merge_identical():
    """完全相同 → 去重后只剩 1 张（默认阈值）。"""
    g = _patterned(0)
    reps = [_rep(0.0, g), _rep(1.0, g), _rep(2.0, g)]
    kept = dedup(reps, DedupConfig())
    assert len(kept) == 1


def test_default_thresholds_keep_clearly_different():
    """版面明显不同 → 不合并，保留 5 张。"""
    reps = [_rep(float(i), _patterned(10 + i)) for i in range(5)]
    kept = dedup(reps, DedupConfig())
    assert len(kept) == 5


def test_strict_policy_preserves_more_slides_than_normal():
    """同样的一组'模糊相似'图像，strict 应保留更多。"""
    g = _patterned(3)
    g2 = g.copy()
    g2[::20, :] = 255  # small structured perturbation
    reps = [_rep(0.0, g), _rep(1.0, g2)]
    kept_strict = dedup(reps, DedupConfig(policy="strict", sim_ssim=0.99, sim_phash=0.001, sim_hist=0.001))
    kept_loose = dedup(reps, DedupConfig(policy="loose"))
    assert len(kept_strict) >= len(kept_loose)


def test_tightening_phash_threshold_preserves_more_slides():
    """阈值调紧（sim_phash 调小）→ 保留更多 slide。"""
    g = _patterned(5)
    g2 = g.copy()
    # Flip a scattered subset of pixels → small pHash distance but non-zero
    rng = np.random.default_rng(42)
    mask = rng.random(g.shape) < 0.02
    g2[mask] = 255 - g2[mask]
    reps = [_rep(0.0, g), _rep(1.0, g2)]

    cfg_tight = DedupConfig(sim_phash=0.0, sim_ssim=0.9999, sim_hist=0.0)
    cfg_loose = DedupConfig(sim_phash=0.2, sim_ssim=0.5, sim_hist=0.5)

    assert len(dedup(reps, cfg_tight)) >= len(dedup(reps, cfg_loose))


def test_merge_gap_zero_disables_cross_time_merge():
    """--merge-gap-sec 0 → 即使完全相同也不合并。"""
    g = _patterned(7)
    reps = [_rep(0.0, g), _rep(30.0, g)]
    kept = dedup(reps, DedupConfig(merge_gap_sec=0.0))
    assert len(kept) == 2  # gap check forces them apart


def test_merge_gap_large_enables_merge():
    g = _patterned(8)
    reps = [_rep(0.0, g), _rep(600.0, g)]
    kept = dedup(reps, DedupConfig(merge_gap_sec=3600.0))
    assert len(kept) == 1


def test_all_thresholds_have_documented_defaults():
    """Regression guard: ensure default values match the documented contract."""
    c = DedupConfig()
    assert c.sim_phash == 0.025
    assert c.sim_ssim == 0.97
    assert c.sim_hist == 0.05
    assert c.merge_gap_sec == 60.0
    assert c.policy == "normal"
