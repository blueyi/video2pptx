"""End-to-end & CLI tests: verify the '1 fixed → 1 slide / 5 changes → 5 slides' contract."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation

from video2pptx import DedupConfig, SamplingConfig, SegmentConfig, build_pptx, extract_slides
from video2pptx.cli import main as cli_main


# ---------- Python API ----------

def test_e2e_one_fixed_frame_yields_one_slide(make_video, tmp_path: Path):
    """视频中只有 1 个固定画面 → 生成的 PPT 中只有 1 张 slides."""
    video = make_video([((235, 235, 235), "Only One", "fixed")],
                       dur_each_sec=5.0, name="e2e-1")
    slides = extract_slides(video, fps_sample=2.0)
    assert len(slides) == 1
    out = build_pptx(slides, tmp_path / "one.pptx")
    prs = Presentation(str(out))
    assert len(prs.slides) == 1


def test_e2e_five_changes_yield_five_slides(make_video, tmp_path: Path):
    """视频中 5 个变换画面 → 生成的 PPT 中有 5 张 slides."""
    slide_defs = [
        ((230, 230, 230), "Slide 1", "intro"),
        ((190, 220, 240), "Slide 2", "body A"),
        ((180, 240, 180), "Slide 3", "body B"),
        ((240, 200, 180), "Slide 4", "body C"),
        ((200, 180, 240), "Slide 5", "outro"),
    ]
    video = make_video(slide_defs, dur_each_sec=3.0, name="e2e-5")
    slides = extract_slides(video, fps_sample=2.0)
    assert len(slides) == 5
    out = build_pptx(slides, tmp_path / "five.pptx")
    prs = Presentation(str(out))
    assert len(prs.slides) == 5
    # Slide times should be monotonically increasing
    times = [s.time for s in slides]
    assert times == sorted(times)


def test_e2e_with_cursor_noise_still_one_slide(make_video):
    video = make_video([((240, 240, 240), "Steady", "")],
                       dur_each_sec=6.0, name="cursor-e2e", with_cursor=True)
    slides = extract_slides(video, fps_sample=2.0)
    assert len(slides) == 1


def test_e2e_dedup_merges_revisit(make_video):
    """若讲者回跳同一张 slide，默认阈值应合并为 1 张。"""
    # slide A (3s) → slide B (3s) → slide A again (3s) → slide B again (3s)
    # With default sim_phash=0.025 + sim_ssim=0.97 + merge_gap_sec=60 they should merge.
    A = ((235, 235, 235), "Topic A", "")
    B = ((180, 220, 240), "Topic B", "")
    video = make_video([A, B, A, B], dur_each_sec=3.0, name="revisit")
    slides = extract_slides(video, fps_sample=2.0)
    assert len(slides) == 2  # A and B


def test_e2e_merge_gap_zero_disables_merging(make_video):
    """--merge-gap-sec 0 禁用跨时间合并 → revisit 场景保留 4 张。"""
    A = ((235, 235, 235), "Topic A", "")
    B = ((180, 220, 240), "Topic B", "")
    video = make_video([A, B, A, B], dur_each_sec=3.0, name="revisit-nomerge")
    slides = extract_slides(
        video, fps_sample=2.0,
        dedup_cfg=DedupConfig(merge_gap_sec=0.0),
    )
    assert len(slides) == 4


# ---------- CLI ----------

def test_cli_analyze_only(make_video, capsys):
    video = make_video(
        [((230, 230, 230), "S1", ""), ((180, 240, 180), "S2", "")],
        dur_each_sec=3.0,
        name="cli-analyze",
    )
    rc = cli_main([str(video), "--analyze-only"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "detected 2 slide" in out


def test_cli_end_to_end(make_video, tmp_path: Path, capsys):
    video = make_video(
        [((230, 230, 230), "S1", ""), ((190, 220, 240), "S2", ""), ((180, 240, 180), "S3", "")],
        dur_each_sec=3.0,
        name="cli-e2e",
    )
    out = tmp_path / "out.pptx"
    rc = cli_main([str(video), "-o", str(out), "--fps", "2"])
    assert rc == 0
    assert out.exists()
    prs = Presentation(str(out))
    assert len(prs.slides) == 3
    # CLI should echo thresholds used
    stdout = capsys.readouterr().out
    assert "sim_phash=0.025" in stdout
    assert "sim_ssim=0.97" in stdout


def test_cli_thresholds_respected(make_video, tmp_path: Path):
    """Passing --merge-gap-sec 0 on a revisit video should keep duplicates."""
    A = ((235, 235, 235), "Topic A", "")
    B = ((180, 220, 240), "Topic B", "")
    video = make_video([A, B, A, B], dur_each_sec=3.0, name="cli-gap")
    out = tmp_path / "gap.pptx"
    rc = cli_main([str(video), "-o", str(out), "--merge-gap-sec", "0"])
    assert rc == 0
    prs = Presentation(str(out))
    assert len(prs.slides) == 4
