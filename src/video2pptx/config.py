"""Configuration dataclasses with sensible defaults.

All thresholds are optional and have documented default values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MergePolicy = Literal["strict", "normal", "loose"]


@dataclass(frozen=True)
class SamplingConfig:
    """Frame sampling & preprocessing parameters."""

    fps_sample: float = 2.0
    """Frames analyzed per second of video. Default: 2.0."""

    resize_width: int = 640
    """Internal comparison resolution (width in px). Output uses original frames."""

    mask_bottom: float = 0.05
    """Fraction of bottom rows masked (progress bar, playback UI). 0..0.2."""

    gaussian_ksize: int = 3
    """Gaussian blur kernel size; reduces encoder noise. Odd integer, 0/1 disables."""


@dataclass(frozen=True)
class SegmentConfig:
    """Slide-segmentation (STABLE/TRANSITION) parameters.

    τ_high values can be overridden; otherwise the 98th percentile of the
    video's own difference distribution is used (adaptive).
    """

    tau_hist_high: float | None = None
    """Override for histogram-difference 'hard change' threshold. None = adaptive (98th pct)."""

    tau_phash_high: float | None = None
    """Override for pHash normalized hamming-distance 'hard change' threshold. None = adaptive."""

    tau_mid_scale: float = 0.4
    """τ_mid = tau_mid_scale * τ_high (used for 'mild change' inside stable state)."""

    k_stable_frames: int | None = None
    """Consecutive stable frames required to close a TRANSITION. None = round(1.0 * fps_sample)."""

    adaptive_percentile: float = 0.98
    """Percentile for auto-threshold selection when not overridden."""

    min_segment_frames: int = 2
    """Drop segments with fewer sampled frames than this (codec-artifact protection). 0 = keep all."""


@dataclass(frozen=True)
class DedupConfig:
    """Two-slide similarity thresholds for global dedup (all optional, with defaults).

    Two representative frames are considered the same slide when the configured
    similarity criteria are satisfied simultaneously (under the chosen policy).
    """

    sim_phash: float = 0.025
    """pHash normalized hamming-distance UPPER bound (≤ is 'similar'). 16x16 → 0.025 ≈ 6 bits."""

    sim_ssim: float = 0.97
    """SSIM LOWER bound (≥ is 'similar'). Range 0..1."""

    sim_hist: float = 0.05
    """Histogram difference UPPER bound used as a cheap pre-filter."""

    merge_gap_sec: float = 60.0
    """Max time gap between two segments eligible for merging. 0 = disable cross-time merge."""

    policy: MergePolicy = "normal"
    """
    strict: phash AND ssim AND hist (all three must pass)
    normal: phash AND ssim              (default)
    loose : phash OR  ssim
    """


__all__ = ["SamplingConfig", "SegmentConfig", "DedupConfig", "MergePolicy"]
