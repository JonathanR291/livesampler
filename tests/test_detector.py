"""Offline sanity test for StreamingDetector.

Synthesizes a click train with a known spacing, feeds it through the detector
in small blocks, and checks that consecutive transient pairs are found with
roughly the expected length.
"""
import numpy as np

from livesampler.detector import StreamingDetector


def make_click_train(sr=48000, spacing_s=0.5, n_clicks=12, seed=0):
    rng = np.random.default_rng(seed)
    total = int(spacing_s * (n_clicks + 1) * sr)
    sig = np.zeros(total, dtype=np.float32)
    burst_len = int(0.01 * sr)
    for k in range(1, n_clicks + 1):
        start = int(k * spacing_s * sr)
        env = np.exp(-np.linspace(0, 6, burst_len))
        sig[start : start + burst_len] += (rng.standard_normal(burst_len) * env).astype(
            np.float32
        )
    return np.stack([sig, sig], axis=1)  # stereo


def test_finds_pairs_with_expected_length():
    sr = 48000
    spacing_s = 0.5
    n_clicks = 12
    audio = make_click_train(sr=sr, spacing_s=spacing_s, n_clicks=n_clicks)

    det = StreamingDetector(sr=sr, channels=2, min_ms=300, max_ms=1500, delta=0.05)

    found = []
    block = 2048
    for i in range(0, audio.shape[0], block):
        found.extend(det.push(audio[i : i + block]))

    assert len(found) >= n_clicks - 4, f"too few segments: {len(found)}"
    lengths = [s.length_ms for s in found]
    expected = spacing_s * 1000
    for ln in lengths:
        assert abs(ln - expected) < 120, f"length off: {ln} (expected ~{expected})"


if __name__ == "__main__":
    test_finds_pairs_with_expected_length()
    print("ok")
