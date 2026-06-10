"""Modular analysis pipeline.

Each Analyzer computes features on a segment's audio and returns a dict that is
merged into the segment's feature set. Filters (optional, none active yet) can
later veto a segment based on those features. This is the extensible backbone
for future criteria (ADSR, rhythm, drum exclusion, ...).
"""
from __future__ import annotations

import math

import numpy as np


class Analyzer:
    name = "base"

    def analyze(self, audio: np.ndarray, sr: int, features: dict) -> dict:
        return {}


class PeakAnalyzer(Analyzer):
    name = "peak"

    def analyze(self, audio, sr, features):
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        return {"peak": peak, "peak_db": 20 * math.log10(peak + 1e-9)}


class Pipeline:
    def __init__(self, analyzers=None, filters=None):
        self.analyzers = analyzers or []
        self.filters = filters or []  # list of (features) -> bool; all must pass

    def run(self, audio, sr, base=None) -> dict:
        features = dict(base or {})
        for a in self.analyzers:
            try:
                features.update(a.analyze(audio, sr, features))
            except Exception:
                pass  # a failing analyzer must not kill the export
        return features

    def accept(self, features: dict) -> bool:
        return all(f(features) for f in self.filters)


def default_pipeline() -> Pipeline:
    return Pipeline(analyzers=[PeakAnalyzer()])
