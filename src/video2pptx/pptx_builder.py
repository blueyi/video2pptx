"""Build a .pptx from extracted slides."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence
import tempfile

import cv2
from pptx import Presentation
from pptx.util import Emu

from .pipeline import Slide


def _format_time(t: float) -> str:
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def build_pptx(slides: Sequence[Slide], out_path: str | Path) -> Path:
    """Compose a .pptx with one image-slide per Slide.

    The PPT's slide aspect ratio is inferred from the first slide's frame,
    so frames are never stretched.
    """
    if not slides:
        raise ValueError("build_pptx: no slides to write")
    out_path = Path(out_path)

    prs = Presentation()
    h, w = slides[0].frame_bgr.shape[:2]
    base_w = Emu(12192000)  # 13.333 inches (widescreen)
    prs.slide_width = base_w
    prs.slide_height = Emu(int(int(base_w) * h / w))
    blank_layout = prs.slide_layouts[6]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for slide in slides:
            img_path = td_path / f"slide_{slide.index:03d}.png"
            cv2.imwrite(str(img_path), slide.frame_bgr)
            pptx_slide = prs.slides.add_slide(blank_layout)
            pptx_slide.shapes.add_picture(
                str(img_path), 0, 0,
                width=prs.slide_width, height=prs.slide_height,
            )
            notes = pptx_slide.notes_slide.notes_text_frame
            notes.text = f"Extracted from video at {_format_time(slide.time)} (t={slide.time:.2f}s)"
        prs.save(str(out_path))
    return out_path


__all__ = ["build_pptx"]
