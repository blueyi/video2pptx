"""Command-line entry point: ``video2pptx`` / ``python -m video2pptx``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import DedupConfig, SamplingConfig, SegmentConfig
from .pipeline import extract_slides
from .pptx_builder import build_pptx


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="video2pptx",
        description="Reconstruct a PPT (.pptx) from a slide-deck screen recording.",
    )
    ap.add_argument("video", type=Path, help="Input video path")
    ap.add_argument("-o", "--out", type=Path, default=Path("slides.pptx"),
                    help="Output .pptx path (default: slides.pptx)")
    ap.add_argument("--fps", type=float, default=2.0,
                    help="Sampling rate in frames per second (default: 2.0)")
    ap.add_argument("--mask-bottom", type=float, default=0.05,
                    help="Fraction of bottom rows to mask as progress bar (default: 0.05)")

    g = ap.add_argument_group("Similarity thresholds between two slides (optional, with defaults)")
    g.add_argument("--sim-phash", type=float, default=0.025,
                   help="pHash normalized hamming distance UPPER bound (default: 0.025 ≈ 6/256)")
    g.add_argument("--sim-ssim", type=float, default=0.97,
                   help="SSIM LOWER bound (default: 0.97)")
    g.add_argument("--sim-hist", type=float, default=0.05,
                   help="Histogram difference UPPER bound as pre-filter (default: 0.05)")
    g.add_argument("--merge-gap-sec", type=float, default=60.0,
                   help="Max time gap (seconds) between segments eligible for merge "
                        "(default: 60; set 0 to disable cross-time merges)")
    g.add_argument("--merge-policy", choices=["strict", "normal", "loose"], default="normal",
                   help="Merge decision: strict (all), normal (phash AND ssim), "
                        "loose (phash OR ssim) (default: normal)")

    s = ap.add_argument_group("Segmentation (advanced)")
    s.add_argument("--tau-hist-high", type=float, default=None,
                   help="Override adaptive 'hard change' hist threshold")
    s.add_argument("--tau-phash-high", type=float, default=None,
                   help="Override adaptive 'hard change' pHash threshold")
    s.add_argument("--k-stable", type=int, default=None,
                   help="Consecutive stable frames to end a transition (default: ≈ fps)")

    ap.add_argument("--analyze-only", action="store_true",
                    help="Do not write .pptx; only print the detected slide count & timings")
    ap.add_argument("--version", action="version", version=f"video2pptx {__version__}")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    sampling = SamplingConfig(fps_sample=args.fps, mask_bottom=args.mask_bottom)
    segment = SegmentConfig(
        tau_hist_high=args.tau_hist_high,
        tau_phash_high=args.tau_phash_high,
        k_stable_frames=args.k_stable,
    )
    dedup_cfg = DedupConfig(
        sim_phash=args.sim_phash,
        sim_ssim=args.sim_ssim,
        sim_hist=args.sim_hist,
        merge_gap_sec=args.merge_gap_sec,
        policy=args.merge_policy,
    )

    if not args.video.exists():
        print(f"error: video not found: {args.video}", file=sys.stderr)
        return 2

    slides = extract_slides(
        args.video,
        sampling=sampling,
        segment=segment,
        dedup_cfg=dedup_cfg,
    )
    if not slides:
        print("no slides detected (empty video or all frames filtered out)", file=sys.stderr)
        return 1

    if args.analyze_only:
        print(f"detected {len(slides)} slide(s):")
        for s in slides:
            print(f"  #{s.index:03d}  t={s.time:7.2f}s")
        return 0

    out_path = build_pptx(slides, args.out)
    print(
        f"extracted {len(slides)} slide(s) → {out_path} "
        f"(sim_phash={args.sim_phash}, sim_ssim={args.sim_ssim}, "
        f"sim_hist={args.sim_hist}, merge_gap_sec={args.merge_gap_sec}, "
        f"policy={args.merge_policy})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
