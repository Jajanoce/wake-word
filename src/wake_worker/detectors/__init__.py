"""Wake engines behind one small `Detector` seam."""

from __future__ import annotations

from .base import Detection, Detector
from .energy import EnergyDetector
from .kws import KwsDetector

__all__ = ["Detection", "Detector", "EnergyDetector", "KwsDetector"]
