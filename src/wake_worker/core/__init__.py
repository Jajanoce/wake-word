"""The reusable wake-word core: ring buffer, VAD, segmenter, phrase matcher.

Everything here is engine-agnostic and light: importing this package must not
import `onnxruntime` or `faster_whisper`. Only constructing `SileroVad` does, and
the lazy-import test pins that down.
"""

from __future__ import annotations

from .matcher import DEFAULT_ALIASES, DEFAULT_PHRASE, Match, PhraseMatcher
from .ring import RingBuffer
from .segmenter import Segment, SegmenterConfig, VadSegmenter
from .vad import SileroVad, VadModel

__all__ = [
    "DEFAULT_ALIASES",
    "DEFAULT_PHRASE",
    "Match",
    "PhraseMatcher",
    "RingBuffer",
    "Segment",
    "SegmenterConfig",
    "SileroVad",
    "VadModel",
    "VadSegmenter",
]
