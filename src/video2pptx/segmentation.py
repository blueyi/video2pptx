"""STABLE/TRANSITION segmentation state machine with debouncing and adaptive thresholds."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

from .config import SamplingConfig, SegmentConfig
from .metrics import hist_diff, phash, phash_distance_norm
from .sampling import SampledFrame


@dataclass
class Segment:
    """A stable slide segment."""

    start_time: float
    end_time: float
    frames: List[SampledFrame] = field(default_factory=list)
    hashes: List[np.ndarray] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


def _compute_diff_series(frames: Sequence[SampledFrame]) -> tuple[list[float], list[float], list[np.ndarray]]:
    hashes = [phash(f.gray) for f in frames]
    d_hist = [0.0]
    d_phash = [0.0]
    for i in range(1, len(frames)):
        d_hist.append(hist_diff(frames[i - 1].gray, frames[i].gray))
        d_phash.append(phash_distance_norm(hashes[i - 1], hashes[i]))
    return d_hist, d_phash, hashes


def _adaptive_threshold(series: Sequence[float], pct: float,
                        floor_value: float, ceiling_value: float) -> float:
    """Robust threshold for bimodal "static vs. transition" difference series.

    Strategy:
    1. Drop zeros (static periods).
    2. If the high-pct (e.g. 98%) falls between floor and ceiling, use `floor_value`
       scaled by the median of the nonzero values (i.e. half of the typical peak).
    3. Otherwise clamp to [floor, ceiling].

    The key insight: a 98th-percentile taken on a bimodal {~0, ~peak} series lands
    right at the peak, which then **fails to fire** on the very same peaks that
    produced it. Halving the median-of-peaks gives a robust cut that fires on all
    true transitions.
    """
    if len(series) <= 1:
        return floor_value
    arr = np.asarray(series, dtype=np.float64)
    arr = arr[arr > 1e-6]
    if arr.size == 0:
        return floor_value
    if arr.size >= 3:
        # Use half of the median of nonzero peaks — robust to any number of true transitions.
        candidate = float(np.median(arr)) * 0.5
    else:
        candidate = float(np.quantile(arr, pct)) * 0.5
    return max(min(candidate, ceiling_value), floor_value)


def segment_frames(
    frames: Sequence[SampledFrame],
    sampling_cfg: SamplingConfig | None = None,
    segment_cfg: SegmentConfig | None = None,
) -> List[Segment]:
    """Segment a list of sampled frames into stable slide segments.

    Returns at least one segment if ``frames`` is non-empty.
    """
    sampling_cfg = sampling_cfg or SamplingConfig()
    segment_cfg = segment_cfg or SegmentConfig()

    n = len(frames)
    if n == 0:
        return []
    if n == 1:
        f = frames[0]
        return [Segment(start_time=f.time, end_time=f.time,
                        frames=[f], hashes=[phash(f.gray)])]

    d_hist, d_phash, hashes = _compute_diff_series(frames)

    tau_hist_high = segment_cfg.tau_hist_high
    if tau_hist_high is None:
        tau_hist_high = _adaptive_threshold(
            d_hist, segment_cfg.adaptive_percentile,
            floor_value=0.12, ceiling_value=0.80,
        )
    tau_phash_high = segment_cfg.tau_phash_high
    if tau_phash_high is None:
        tau_phash_high = _adaptive_threshold(
            d_phash, segment_cfg.adaptive_percentile,
            floor_value=0.03, ceiling_value=0.20,
        )

    tau_mid_scale = segment_cfg.tau_mid_scale
    k_stable = segment_cfg.k_stable_frames
    if k_stable is None:
        k_stable = max(2, int(round(1.0 * sampling_cfg.fps_sample)))

    segments: list[Segment] = []
    cur = Segment(start_time=frames[0].time, end_time=frames[0].time,
                  frames=[frames[0]], hashes=[hashes[0]])
    state = "STABLE"
    transition_buffer: list[tuple[SampledFrame, np.ndarray]] = []
    stable_streak = 0

    for i in range(1, n):
        changed = (d_hist[i] > tau_hist_high) or (d_phash[i] > tau_phash_high)
        mild = (d_hist[i] > tau_hist_high * tau_mid_scale) or (
            d_phash[i] > tau_phash_high * tau_mid_scale
        )

        if state == "STABLE":
            if changed:
                cur.end_time = frames[i - 1].time
                segments.append(cur)
                state = "TRANSITION"
                transition_buffer = [(frames[i], hashes[i])]
                stable_streak = 0
                cur = Segment(start_time=0.0, end_time=0.0)
            else:
                cur.frames.append(frames[i])
                cur.hashes.append(hashes[i])
                cur.end_time = frames[i].time
        else:  # TRANSITION
            transition_buffer.append((frames[i], hashes[i]))
            if not mild:
                stable_streak += 1
                if stable_streak >= k_stable:
                    tail = transition_buffer[-k_stable:]
                    start_frame, _ = tail[0]
                    cur = Segment(start_time=start_frame.time,
                                  end_time=tail[-1][0].time,
                                  frames=[f for f, _ in tail],
                                  hashes=[h for _, h in tail])
                    state = "STABLE"
                    transition_buffer = []
            else:
                stable_streak = 0

    if cur.frames:
        cur.end_time = cur.frames[-1].time
        segments.append(cur)

    # Drop too-short segments (typically caused by codec keyframe artifacts at
    # the very first sample). Keep at least one segment overall.
    min_frames = max(0, segment_cfg.min_segment_frames)
    if min_frames > 1 and len(segments) > 1:
        filtered = [s for s in segments if len(s.frames) >= min_frames]
        if filtered:
            segments = filtered

    return segments


def pick_representative(segment: Segment) -> tuple[SampledFrame, np.ndarray]:
    """Pick the medoid pHash in the last third of the stable window."""
    if not segment.frames:
        raise ValueError("empty segment")
    frames = segment.frames
    hashes = segment.hashes or [phash(f.gray) for f in frames]
    start = max(0, len(frames) * 2 // 3 - 0)  # last 1/3 (at least 1 item)
    tail_frames = frames[start:] or frames
    tail_hashes = hashes[start:] or hashes
    if len(tail_frames) == 1:
        return tail_frames[0], tail_hashes[0]
    H = np.stack(tail_hashes)
    # pairwise hamming distances
    D = (H[:, None, :] ^ H[None, :, :]).sum(axis=-1)
    k = int(np.argmin(D.sum(axis=1)))
    return tail_frames[k], tail_hashes[k]


__all__ = ["Segment", "segment_frames", "pick_representative"]
