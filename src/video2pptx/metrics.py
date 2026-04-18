"""Low-level image metrics: histogram difference, pHash, SSIM.

These functions operate on single-channel uint8 grayscale images.
"""
from __future__ import annotations

import numpy as np
import cv2


def hist_diff(a_gray: np.ndarray, b_gray: np.ndarray, bins: int = 64) -> float:
    """Normalized histogram correlation distance in [0, ~2].

    Returns ``1 - correlation``: 0 means identical luminance distribution, larger means more
    different. Insensitive to small-area changes (mouse, single cursor blink).
    """
    ha = cv2.calcHist([a_gray], [0], None, [bins], [0, 256])
    hb = cv2.calcHist([b_gray], [0], None, [bins], [0, 256])
    cv2.normalize(ha, ha)
    cv2.normalize(hb, hb)
    corr = cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL)
    return float(1.0 - corr)


def phash(gray: np.ndarray, hash_size: int = 16) -> np.ndarray:
    """Simple "difference hash" (adjacent column comparison).

    Returns a flat boolean array of length ``hash_size * hash_size``.
    Cheap, rotation-sensitive, robust to small-scale changes.
    """
    img = cv2.resize(gray, (hash_size + 1, hash_size))
    diff = img[:, 1:] > img[:, :-1]
    return diff.flatten()


def phash_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    """Hamming distance between two pHashes (0..len)."""
    return int(np.count_nonzero(h1 ^ h2))


def phash_distance_norm(h1: np.ndarray, h2: np.ndarray) -> float:
    """Normalized pHash hamming distance in [0, 1]."""
    return phash_distance(h1, h2) / float(h1.size)


def ssim(a_gray: np.ndarray, b_gray: np.ndarray) -> float:
    """Lightweight global SSIM (no skimage dependency).

    Uses a single-window SSIM on the full image (mean/variance/covariance).
    Accurate enough for slide-vs-slide similarity decisions; returns a value in [-1, 1],
    typically in [0, 1] for natural images.

    Images must be the same shape and single-channel. Values are treated as 0..255.
    """
    if a_gray.shape != b_gray.shape:
        h = min(a_gray.shape[0], b_gray.shape[0])
        w = min(a_gray.shape[1], b_gray.shape[1])
        a_gray = cv2.resize(a_gray, (w, h))
        b_gray = cv2.resize(b_gray, (w, h))
    a = a_gray.astype(np.float32)
    b = b_gray.astype(np.float32)
    mu_a = float(a.mean())
    mu_b = float(b.mean())
    va = float(a.var())
    vb = float(b.var())
    cov = float(((a - mu_a) * (b - mu_b)).mean())
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    num = (2 * mu_a * mu_b + C1) * (2 * cov + C2)
    den = (mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2)
    return float(num / den)


__all__ = ["hist_diff", "phash", "phash_distance", "phash_distance_norm", "ssim"]
