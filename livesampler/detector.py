"""Streaming transient detection and segment extraction.

Pure numpy/librosa logic with no audio I/O, so it can be unit-tested by
pushing synthetic blocks. The engine wraps this with live audio capture.

Core idea: keep a rolling buffer of recent audio, periodically run onset
detection on it, and for every pair of *consecutive* transients whose spacing
falls inside [min_ms, max_ms], emit the slice between them as a candidate
sample.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np
import librosa


@dataclass
class Segment:
    audio: np.ndarray  # (frames, channels) float32
    length_ms: float
    peak: float  # linear 0..1
    start_index: int  # absolute sample index in the stream


class StreamingDetector:
    """Feed audio blocks via ``push``; get back finished candidate segments.

    A transient is "confirmed" only once there is at least ``guard`` worth of
    audio after it, so we never pair the most recent onset before more context
    has arrived. Each adjacent pair of confirmed onsets is evaluated exactly
    once.
    """

    def __init__(self, sr, channels, min_ms, max_ms, delta=0.07, hop=512):
        self.sr = int(sr)
        self.channels = int(channels)
        self.min_ms = float(min_ms)
        self.max_ms = float(max_ms)
        self.delta = float(delta)
        self.hop = int(hop)

        self.min_samp = int(self.min_ms * self.sr / 1000.0)
        self.max_samp = int(self.max_ms * self.sr / 1000.0)

        self.buf = np.zeros((0, self.channels), dtype=np.float32)
        self.buf_start = 0  # absolute index of buf[0]
        self.total = 0  # total samples ever received
        self.onsets: list[int] = []  # absolute sample indices, sorted
        self.processed_left: set[int] = set()
        self.last_detect = 0

        self.guard = int(0.25 * self.sr)
        self.process_every = max(self.hop * 8, int(0.3 * self.sr))
        keep_seconds = max(5.0, (self.max_ms / 1000.0) * 3 + 1.0)
        self.keep_samples = int(keep_seconds * self.sr)
        self.tol = 2 * self.hop  # onset dedupe tolerance

    def push(self, block: np.ndarray) -> list[Segment]:
        block = np.asarray(block, dtype=np.float32)
        if block.ndim == 1:
            block = block[:, None]
        if block.shape[1] != self.channels:
            if block.shape[1] > self.channels:
                block = block[:, : self.channels]
            else:
                block = np.repeat(block[:, :1], self.channels, axis=1)

        self.buf = np.concatenate([self.buf, block], axis=0)
        self.total += block.shape[0]

        found: list[Segment] = []
        if self.total - self.last_detect >= self.process_every:
            self._detect()
            found = self._pair()
            self._trim()
            self.last_detect = self.total
        return found

    def _detect(self):
        if self.buf.shape[0] < self.hop * 4:
            return
        mono = self.buf.mean(axis=1)
        local = librosa.onset.onset_detect(
            y=mono,
            sr=self.sr,
            hop_length=self.hop,
            units="samples",
            backtrack=True,
            delta=self.delta,
        )
        for s in np.asarray(local, dtype=int):
            self._add_onset(self.buf_start + int(s))

    def _add_onset(self, abss: int):
        i = bisect.bisect_left(self.onsets, abss)
        for j in (i - 1, i):
            if 0 <= j < len(self.onsets) and abs(self.onsets[j] - abss) <= self.tol:
                return
        self.onsets.insert(i, abss)

    def _pair(self) -> list[Segment]:
        confirmed = [o for o in self.onsets if o <= self.total - self.guard]
        found: list[Segment] = []
        for a, b in zip(confirmed, confirmed[1:]):
            if a in self.processed_left:
                continue
            self.processed_left.add(a)
            dist = b - a
            if not (self.min_samp <= dist <= self.max_samp):
                continue
            lo = a - self.buf_start
            hi = b - self.buf_start
            if lo < 0 or hi > self.buf.shape[0]:
                continue
            seg = self.buf[lo:hi].copy()
            peak = float(np.max(np.abs(seg))) if seg.size else 0.0
            found.append(
                Segment(
                    audio=seg,
                    length_ms=dist * 1000.0 / self.sr,
                    peak=peak,
                    start_index=a,
                )
            )
        return found

    def _trim(self):
        if self.buf.shape[0] <= self.keep_samples:
            return
        cut = self.buf.shape[0] - self.keep_samples
        self.buf = self.buf[cut:]
        self.buf_start += cut
        self.onsets = [o for o in self.onsets if o >= self.buf_start]
        self.processed_left = {o for o in self.processed_left if o >= self.buf_start}
