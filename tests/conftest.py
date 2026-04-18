"""Shared pytest fixtures: synthetic slide-deck video generator."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pytest

try:
    import cv2
except ImportError as e:  # pragma: no cover
    raise RuntimeError("OpenCV is required for tests") from e


@dataclass
class SyntheticSpec:
    size: Tuple[int, int] = (480, 854)   # (H, W) ~= 480p widescreen
    fps: int = 10
    fourcc: str = "mp4v"
    extension: str = ".mp4"


def _draw_slide(height: int, width: int, bg: Tuple[int, int, int],
                title: str, subtitle: str = "",
                layout_seed: int = 0) -> np.ndarray:
    """Render a synthetic slide that is visually distinct from other layout_seeds.

    Each ``layout_seed`` produces a different block pattern (shape positions,
    sizes and fill intensity), ensuring pHash / SSIM differ substantially
    between slides even when the background color is similar.
    """
    img = np.full((height, width, 3), bg, dtype=np.uint8)

    cv2.putText(img, title, (width // 12, height // 3),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 5, cv2.LINE_AA)
    if subtitle:
        cv2.putText(img, subtitle, (width // 12, height // 3 + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 3, cv2.LINE_AA)

    # Header bar
    cv2.rectangle(img, (0, 0), (width, height // 10), (50, 50, 50), -1)

    rng = np.random.default_rng(1000 + layout_seed)
    n_blocks = 4 + (layout_seed % 3)
    for _ in range(n_blocks):
        x1 = int(rng.integers(width // 10, width - width // 4))
        y1 = int(rng.integers(height // 2, height - height // 6))
        w = int(rng.integers(width // 12, width // 4))
        h = int(rng.integers(height // 20, height // 6))
        color = tuple(int(c) for c in rng.integers(0, 120, 3))
        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), color, -1)

    # Footer number so different slides look different even in thumbnail
    cv2.putText(img, f"[{layout_seed + 1}]", (width - width // 8, height - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3, cv2.LINE_AA)
    return img


def _inject_cursor(img: np.ndarray, frame_idx: int) -> np.ndarray:
    """Tiny moving cursor to simulate noise that must NOT trigger a slide change."""
    img = img.copy()
    h, w = img.shape[:2]
    cx = 30 + (frame_idx * 7) % (w - 60)
    cy = h - 40 - (frame_idx * 3) % 10
    cv2.circle(img, (cx, cy), 5, (250, 250, 250), -1)
    cv2.circle(img, (cx, cy), 5, (0, 0, 0), 1)
    return img


def _write_video(frames: Sequence[np.ndarray], path: Path, spec: SyntheticSpec) -> Path:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*spec.fourcc)
    writer = cv2.VideoWriter(str(path), fourcc, spec.fps, (w, h))
    if not writer.isOpened():  # pragma: no cover - fallback to MJPG/avi
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        path = path.with_suffix(".avi")
        writer = cv2.VideoWriter(str(path), fourcc, spec.fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError("No working VideoWriter backend in this OpenCV build")
    try:
        for f in frames:
            writer.write(f)
    finally:
        writer.release()
    return path


@pytest.fixture(scope="session")
def synth_spec() -> SyntheticSpec:
    return SyntheticSpec()


@pytest.fixture
def tmp_video_dir(tmp_path: Path) -> Path:
    d = tmp_path / "videos"
    d.mkdir()
    return d


def _build_slide_frames(
    spec: SyntheticSpec,
    slide_defs: List[Tuple[Tuple[int, int, int], str, str]],
    dur_each_sec: float,
    with_cursor: bool = False,
) -> list[np.ndarray]:
    h, w = spec.size
    total_per_slide = int(round(spec.fps * dur_each_sec))
    all_frames: list[np.ndarray] = []
    # layout_seed keyed on (bg, title, sub) so repeated definitions produce identical frames
    layout_ids: dict = {}
    def _sid(key):
        if key not in layout_ids:
            layout_ids[key] = len(layout_ids)
        return layout_ids[key]
    for bg, title, sub in slide_defs:
        base = _draw_slide(h, w, bg, title, sub, layout_seed=_sid((bg, title, sub)))
        for k in range(total_per_slide):
            f = _inject_cursor(base, k) if with_cursor else base
            all_frames.append(f)
    return all_frames


@pytest.fixture
def make_video(tmp_video_dir: Path, synth_spec: SyntheticSpec):
    """Factory to synthesize a video file from an abstract slide description.

    Usage:
        path = make_video([(bg, title, sub), ...], dur_each_sec=3.0)
    """
    def _make(slide_defs, dur_each_sec: float = 3.0, name: str = "sample",
              with_cursor: bool = False) -> Path:
        frames = _build_slide_frames(synth_spec, slide_defs, dur_each_sec, with_cursor)
        out = tmp_video_dir / f"{name}{synth_spec.extension}"
        return _write_video(frames, out, synth_spec)
    return _make
