"""Frame sampling & preprocessing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

import cv2
import numpy as np

from .config import SamplingConfig


@dataclass
class SampledFrame:
    time: float          # seconds from video start
    frame_idx: int       # original frame index
    frame: np.ndarray    # BGR, original resolution (owned)
    gray: np.ndarray     # preprocessed single-channel uint8 (small)


def iter_sampled_frames(video_path: str, cfg: SamplingConfig | None = None
                        ) -> Iterator[SampledFrame]:
    """Yield preprocessed frames at ``cfg.fps_sample``.

    Decodes with OpenCV; if ``cap.get(CAP_PROP_FPS)`` is missing/zero, falls back to 30.
    """
    cfg = cfg or SamplingConfig()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(int(round(fps / cfg.fps_sample)), 1)
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                gray = preprocess(frame, cfg)
                yield SampledFrame(time=i / fps, frame_idx=i, frame=frame, gray=gray)
            i += 1
    finally:
        cap.release()


def preprocess(frame_bgr: np.ndarray, cfg: SamplingConfig | None = None) -> np.ndarray:
    """Grayscale + resize + bottom-mask + blur. Used as the "signature" image."""
    cfg = cfg or SamplingConfig()
    h, w = frame_bgr.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError("empty frame")
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    new_w = cfg.resize_width
    new_h = max(1, int(round(new_w * h / w)))
    gray = cv2.resize(gray, (new_w, new_h))
    if cfg.gaussian_ksize and cfg.gaussian_ksize >= 3 and cfg.gaussian_ksize % 2 == 1:
        gray = cv2.GaussianBlur(gray, (cfg.gaussian_ksize, cfg.gaussian_ksize), 0)
    if cfg.mask_bottom > 0:
        rows = int(new_h * (1 - min(max(cfg.mask_bottom, 0.0), 0.5)))
        if rows < new_h:
            gray = gray.copy()
            gray[rows:, :] = 0
    return gray


__all__ = ["SampledFrame", "iter_sampled_frames", "preprocess"]
