"""End-to-end pipeline: video -> list[Slide]."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .config import DedupConfig, SamplingConfig, SegmentConfig
from .dedup import Representative, dedup
from .sampling import iter_sampled_frames
from .segmentation import pick_representative, segment_frames


@dataclass
class Slide:
    index: int                # 1-based ordinal in final PPT
    time: float               # segment start time in video (seconds)
    frame_bgr: np.ndarray     # original-resolution frame (for PPT output)


def extract_slides(
    video_path: str | Path,
    fps_sample: float = 2.0,
    sampling: Optional[SamplingConfig] = None,
    segment: Optional[SegmentConfig] = None,
    dedup_cfg: Optional[DedupConfig] = None,
) -> List[Slide]:
    """Full pipeline: sample → segment → pick rep → dedup → list[Slide].

    ``fps_sample`` is a shortcut for ``SamplingConfig(fps_sample=...)``;
    if a ``sampling`` object is also provided, it takes precedence.
    """
    sampling = sampling or SamplingConfig(fps_sample=fps_sample)
    segment = segment or SegmentConfig()
    dedup_cfg = dedup_cfg or DedupConfig()

    frames = list(iter_sampled_frames(str(video_path), sampling))
    if not frames:
        return []

    segments = segment_frames(frames, sampling, segment)
    reps: list[Representative] = []
    for seg in segments:
        if not seg.frames:
            continue
        rep_frame, rep_hash = pick_representative(seg)
        reps.append(
            Representative(
                time=seg.start_time,
                frame_bgr=rep_frame.frame,
                gray_small=rep_frame.gray,
                phash_sig=rep_hash,
            )
        )

    kept = dedup(reps, dedup_cfg)
    return [Slide(index=i + 1, time=r.time, frame_bgr=r.frame_bgr) for i, r in enumerate(kept)]


__all__ = ["Slide", "extract_slides"]
