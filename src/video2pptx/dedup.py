"""Global dedup of representative frames using configurable similarity thresholds."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import cv2
import numpy as np

from .config import DedupConfig
from .metrics import hist_diff, phash, phash_distance_norm, ssim


@dataclass
class Representative:
    """A representative frame selected from a segment."""
    time: float              # start-time of the segment
    frame_bgr: np.ndarray    # original resolution BGR frame
    gray_small: np.ndarray   # preprocessed signature image (for similarity checks)
    phash_sig: np.ndarray    # pHash boolean array


def _similar(a: Representative, b: Representative, cfg: DedupConfig) -> bool:
    """Whether two representatives should be considered the same slide."""
    if cfg.merge_gap_sec >= 0 and abs(a.time - b.time) > cfg.merge_gap_sec:
        return False

    d_hist = hist_diff(a.gray_small, b.gray_small)
    d_phash = phash_distance_norm(a.phash_sig, b.phash_sig)
    hist_ok = d_hist <= cfg.sim_hist
    phash_ok = d_phash <= cfg.sim_phash

    # SSIM is the most expensive; compute only when needed
    if cfg.policy == "strict":
        if not (hist_ok and phash_ok):
            return False
        return ssim(a.gray_small, b.gray_small) >= cfg.sim_ssim
    if cfg.policy == "normal":
        # hist is a pre-filter; we still require phash AND ssim
        if not hist_ok:
            return False
        if not phash_ok:
            return False
        return ssim(a.gray_small, b.gray_small) >= cfg.sim_ssim
    if cfg.policy == "loose":
        # phash OR ssim
        if phash_ok:
            return True
        if not hist_ok:
            # even loose requires luminance proximity to avoid crazy merges
            return False
        return ssim(a.gray_small, b.gray_small) >= cfg.sim_ssim
    raise ValueError(f"unknown merge policy: {cfg.policy}")


def dedup(reps: Sequence[Representative], cfg: DedupConfig | None = None
          ) -> List[Representative]:
    """Collapse representatives that are similar-enough according to ``cfg``.

    Order-preserving: the first occurrence wins; later near-duplicates are dropped.
    """
    cfg = cfg or DedupConfig()
    kept: list[Representative] = []
    for r in reps:
        is_dup = any(_similar(r, k, cfg) for k in kept)
        if not is_dup:
            kept.append(r)
    return kept


__all__ = ["Representative", "dedup"]
