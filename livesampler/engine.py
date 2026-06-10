"""Audio capture + analysis engine.

Runs a sounddevice input stream (PortAudio thread) that pushes blocks into a
queue, plus a background analysis thread that runs the StreamingDetector and
writes finished samples to disk. The GUI polls ``get_meter`` and ``found_q``.
"""
from __future__ import annotations

import os
import queue
import shutil
import threading
import datetime

import numpy as np
import soundfile as sf
import sounddevice as sd

from .detector import StreamingDetector, Segment
from .analysis import default_pipeline


def list_input_devices():
    """Return [(index, name, max_input_channels, default_samplerate), ...]."""
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d.get("max_input_channels", 0) > 0:
            out.append(
                (
                    i,
                    d["name"],
                    int(d["max_input_channels"]),
                    float(d["default_samplerate"]),
                )
            )
    return out


def play_file(path):
    data, sr = sf.read(path, dtype="float32")
    sd.stop()
    sd.play(data, sr)


def stop_playback():
    sd.stop()


class AudioEngine:
    WAVE_LEN = 3000

    def __init__(self):
        self._stream = None
        self._thread = None
        self._running = threading.Event()
        self._searching = True
        self._audio_q: queue.Queue = queue.Queue(maxsize=256)
        self.found_q: queue.Queue = queue.Queue()

        self._meter_lock = threading.Lock()
        self._peak = 0.0
        self._wave = np.zeros(self.WAVE_LEN, dtype=np.float32)

        self.count = 0
        self.max_samples = 100
        self.sr = 48000
        self.channels = 2
        self.target_dir = ""
        self.status = "idle"
        self.limit_reached = False
        self.pipeline = default_pipeline()

    # ---- meter (thread-safe getter for the GUI) ----
    def get_meter(self):
        with self._meter_lock:
            return self._peak, self._wave.copy()

    def is_running(self):
        return self._running.is_set()

    # ---- audio callback (PortAudio thread) ----
    def _callback(self, indata, frames, time_info, status):
        block = indata.copy()
        try:
            self._audio_q.put_nowait(block)
        except queue.Full:
            pass  # drop block rather than block the audio thread

        mono = block.mean(axis=1) if block.ndim > 1 else block
        peak = float(np.max(np.abs(block))) if block.size else 0.0
        dec = max(1, mono.shape[0] // 200)
        ds = mono[::dec].astype(np.float32)
        with self._meter_lock:
            self._peak = peak
            n = ds.shape[0]
            if n >= self._wave.shape[0]:
                self._wave = ds[-self._wave.shape[0] :].copy()
            else:
                self._wave = np.concatenate([self._wave[n:], ds])

    def start(self, device, sr, channels, min_ms, max_ms, delta, target_dir,
              max_samples):
        if self._running.is_set():
            return
        self.sr = int(sr)
        self.channels = int(channels)
        self.max_samples = int(max_samples)
        self.target_dir = target_dir
        os.makedirs(target_dir, exist_ok=True)
        self.count = 0
        self._searching = True
        self.limit_reached = False
        self._detector = StreamingDetector(self.sr, self.channels, min_ms, max_ms, delta)

        with self._audio_q.mutex:
            self._audio_q.queue.clear()

        self._running.set()
        self._thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self._thread.start()

        self._stream = sd.InputStream(
            device=device,
            samplerate=self.sr,
            channels=self.channels,
            dtype="float32",
            callback=self._callback,
        )
        self._stream.start()
        self.status = "running"

    def stop(self):
        self._running.clear()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._meter_lock:
            self._peak = 0.0
            self._wave = np.zeros(self.WAVE_LEN, dtype=np.float32)
        self.status = "stopped"

    def _analysis_loop(self):
        while self._running.is_set():
            try:
                block = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if not self._searching:
                continue  # limit reached: keep monitoring, stop searching
            try:
                segments = self._detector.push(block)
            except Exception:
                segments = []
            for seg in segments:
                if self.count >= self.max_samples:
                    self._searching = False
                    self.limit_reached = True
                    break
                self._export(seg)

    def _export(self, seg: Segment):
        now = datetime.datetime.now()
        features = self.pipeline.run(
            seg.audio, self.sr, base={"length_ms": seg.length_ms, "peak": seg.peak}
        )
        if not self.pipeline.accept(features):
            return

        out_dir = os.path.join(self.target_dir, now.strftime("%Y-%m-%d"))
        os.makedirs(out_dir, exist_ok=True)

        ts = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        fname = f"sample_{ts}_{int(round(seg.length_ms))}ms.wav"
        path = os.path.join(out_dir, fname)
        try:
            sf.write(path, seg.audio, self.sr, subtype="PCM_24")
        except Exception:
            return
        self.count += 1
        self.found_q.put(
            {
                "path": path,
                "name": fname,
                "length_ms": seg.length_ms,
                "peak": seg.peak,
                "time": now.strftime("%H:%M:%S"),
                "count": self.count,
            }
        )
        if self.count >= self.max_samples:
            self._searching = False
            self.limit_reached = True

    @staticmethod
    def favorites_path(path: str) -> str:
        """Path of the favorite copy for a given sample (in a sibling
        ``favorites/`` folder inside the same day directory)."""
        day_dir = os.path.dirname(path)
        return os.path.join(day_dir, "favorites", os.path.basename(path))

    def favorite(self, path: str) -> str:
        """Copy a sample into its day's ``favorites/`` subfolder. Returns the
        favorite copy's path."""
        fav = self.favorites_path(path)
        os.makedirs(os.path.dirname(fav), exist_ok=True)
        shutil.copy2(path, fav)
        return fav

    def unfavorite(self, path: str):
        """Remove the favorite copy if it exists."""
        fav = self.favorites_path(path)
        try:
            os.remove(fav)
        except FileNotFoundError:
            pass
