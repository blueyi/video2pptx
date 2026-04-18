"""Unit tests for low-level image metrics."""
from __future__ import annotations

import numpy as np

from video2pptx.metrics import (
    hist_diff,
    phash,
    phash_distance,
    phash_distance_norm,
    ssim,
)


def _solid(value: int, size=(80, 80)) -> np.ndarray:
    return np.full(size, value, dtype=np.uint8)


def test_hist_diff_identical_is_near_zero():
    a = _solid(128)
    assert hist_diff(a, a) < 1e-6


def test_hist_diff_strongly_different():
    a = _solid(10)
    b = _solid(240)
    assert hist_diff(a, b) > 0.5


def test_phash_identical_distance_zero():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (200, 300), dtype=np.uint8)
    h = phash(img)
    assert phash_distance(h, h) == 0
    assert phash_distance_norm(h, h) == 0.0


def test_phash_small_noise_small_distance():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (200, 300), dtype=np.uint8)
    noisy = np.clip(img.astype(np.int16) + rng.integers(-5, 5, img.shape), 0, 255).astype(np.uint8)
    d = phash_distance_norm(phash(img), phash(noisy))
    assert d < 0.05  # small noise should stay within default sim_phash=0.025 ballpark


def test_phash_different_images_large_distance():
    a = np.zeros((200, 300), dtype=np.uint8)
    b = np.full((200, 300), 255, dtype=np.uint8)
    # Build structured patterns so dhash actually captures differences
    a[:, ::2] = 255
    b[::2, :] = 0
    d = phash_distance_norm(phash(a), phash(b))
    assert d > 0.15


def test_ssim_identical_is_one():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 255, (100, 100), dtype=np.uint8)
    assert ssim(img, img) > 0.999


def test_ssim_different_is_low():
    a = np.zeros((100, 100), dtype=np.uint8)
    b = np.full((100, 100), 255, dtype=np.uint8)
    assert ssim(a, b) < 0.2


def test_ssim_resizes_mismatched_shapes():
    a = np.zeros((100, 100), dtype=np.uint8)
    b = np.zeros((80, 120), dtype=np.uint8)
    # Different shapes but identical content → SSIM should still be ~1 after resize
    val = ssim(a, b)
    assert val > 0.95
