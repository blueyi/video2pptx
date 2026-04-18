"""video2pptx — Reconstruct a PPT (.pptx) from a slide-deck screen recording.

Public API:
    - extract_slides(video, ...) -> list[Slide]
    - build_pptx(slides, out_path)
    - DedupConfig, SegmentConfig, SamplingConfig
"""

from .config import DedupConfig, SegmentConfig, SamplingConfig
from .pipeline import extract_slides, Slide
from .pptx_builder import build_pptx

__version__ = "0.1.0"

__all__ = [
    "extract_slides",
    "build_pptx",
    "Slide",
    "DedupConfig",
    "SegmentConfig",
    "SamplingConfig",
    "__version__",
]
