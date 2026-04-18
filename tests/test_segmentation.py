"""Tests for the STABLE/TRANSITION segmentation state machine."""
from __future__ import annotations

from video2pptx.config import SamplingConfig, SegmentConfig
from video2pptx.sampling import iter_sampled_frames
from video2pptx.segmentation import pick_representative, segment_frames


def _segment(path, fps_sample: float = 2.0) -> list:
    frames = list(iter_sampled_frames(str(path), SamplingConfig(fps_sample=fps_sample)))
    return segment_frames(frames, SamplingConfig(fps_sample=fps_sample), SegmentConfig())


def test_single_fixed_picture_yields_one_segment(make_video):
    """视频中只有 1 个固定画面 → 只产出 1 段（= 1 张 slide 的原型）。"""
    path = make_video([((230, 230, 230), "ONLY ONE", "fixed picture")],
                      dur_each_sec=5.0, name="single")
    segs = _segment(path)
    assert len(segs) == 1
    assert segs[0].duration >= 3.5  # 5 seconds-ish


def test_five_changing_pictures_yield_five_segments(make_video):
    """视频中 5 次变换 → 5 段。"""
    slide_defs = [
        ((230, 230, 230), "Slide 1", "intro"),
        ((190, 220, 240), "Slide 2", "body A"),
        ((180, 240, 180), "Slide 3", "body B"),
        ((240, 200, 180), "Slide 4", "body C"),
        ((200, 180, 240), "Slide 5", "outro"),
    ]
    path = make_video(slide_defs, dur_each_sec=3.0, name="five")
    segs = _segment(path)
    assert len(segs) == 5


def test_mouse_cursor_noise_does_not_split(make_video):
    """鼠标小光标在移动，但 slide 不变 → 仍然只有 1 段。"""
    path = make_video([((235, 235, 235), "Steady", "w/ cursor")],
                      dur_each_sec=6.0, name="cursor", with_cursor=True)
    segs = _segment(path)
    assert len(segs) == 1


def test_representative_is_from_last_third(make_video):
    """代表帧取自稳定段的后 1/3。"""
    path = make_video([((230, 230, 230), "SinglePage", "")],
                      dur_each_sec=6.0, name="rep")
    segs = _segment(path)
    assert len(segs) == 1
    rep, _ = pick_representative(segs[0])
    # rep.time should be in the last third of the segment
    seg = segs[0]
    third = seg.start_time + (seg.end_time - seg.start_time) * 2 / 3
    assert rep.time >= third - 0.5  # tolerate 1 sample
