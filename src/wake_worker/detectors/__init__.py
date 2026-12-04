"""Wake engines behind one small `Detector` seam."""

from __future__ import annotations

from .base import Detection, Detector
from .energy import EnergyDetector

__all__ = ["Detection", "Detector", "EnergyDetector"]
