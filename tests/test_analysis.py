"""Tests for the analysis pipeline."""
import numpy as np

from livesampler.analysis import PeakAnalyzer, default_pipeline


def _sine(freq, sr=48000, dur=0.6):
    t = np.arange(int(sr * dur)) / sr
    y = 0.5 * np.sin(2 * np.pi * freq * t).astype(np.float32)
    return np.stack([y, y], axis=1)


def test_peak_analyzer_reports_peak():
    out = PeakAnalyzer().analyze(_sine(440.0), 48000, {})
    assert 0.49 < out["peak"] <= 0.5
    assert out["peak_db"] < 0.0


def test_pipeline_merges_base_and_peak():
    feats = default_pipeline().run(_sine(440.0), 48000, base={"length_ms": 600.0})
    assert feats["length_ms"] == 600.0
    assert "peak" in feats and "peak_db" in feats


if __name__ == "__main__":
    test_peak_analyzer_reports_peak()
    test_pipeline_merges_base_and_peak()
    print("ok")
