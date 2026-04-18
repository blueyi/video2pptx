"""Tests for frame sampling & preprocessing."""
from __future__ import annotations

import numpy as np

from video2pptx.config import SamplingConfig
from video2pptx.sampling import iter_sampled_frames, preprocess


def test_preprocess_shape_and_mask():
    frame = np.full((480, 854, 3), 200, dtype=np.uint8)
    gray = preprocess(frame, SamplingConfig(resize_width=640, mask_bottom=0.1))
    # width == 640, height ≈ 640 * 480/854 = 359
    assert gray.shape[1] == 640
    assert 350 <= gray.shape[0] <= 370
    # bottom 10% must be zeroed out
    h = gray.shape[0]
    masked_rows = gray[int(h * 0.9):]
    assert masked_rows.max() == 0


def test_preprocess_no_mask_when_zero():
    frame = np.full((100, 200, 3), 128, dtype=np.uint8)
    gray = preprocess(frame, SamplingConfig(resize_width=200, mask_bottom=0.0, gaussian_ksize=0))
    assert gray.min() == gray.max() == 128


def test_iter_sampled_frames_count(make_video):
    # 3 slides × 2s = 6s; fps=10 (source); sample at 2 fps → 12 samples
    path = make_video(
        [((240, 240, 240), "A", ""), ((200, 220, 240), "B", ""), ((180, 180, 220), "C", "")],
        dur_each_sec=2.0,
        name="count",
    )
    frames = list(iter_sampled_frames(str(path), SamplingConfig(fps_sample=2.0)))
    # Allow some slack for codec rounding
    assert 10 <= len(frames) <= 14
    times = [f.time for f in frames]
    assert times == sorted(times)
    assert all(f.gray.ndim == 2 for f in frames)
