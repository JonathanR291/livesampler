"""PySide6 GUI for the live sampler."""
from __future__ import annotations

import os
import math
from functools import partial

import numpy as np
from PySide6 import QtCore, QtWidgets
import pyqtgraph as pg

from .engine import AudioEngine, list_input_devices, play_file, stop_playback

DEFAULT_DIR = os.path.expanduser("~/Desktop/livesampling/samples")
DEFAULT_MIN_MS = 300
DEFAULT_MAX_MS = 1500
DEFAULT_MAX_SAMPLES = 100
DEFAULT_SENSITIVITY = 80  # slider 1..100


def sensitivity_to_delta(s: int) -> float:
    """Higher sensitivity -> lower onset threshold (delta)."""
    return 0.3 * (1.0 - s / 100.0) + 0.01


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Live Sampler")
        self.resize(900, 700)
        self.engine = AudioEngine()
        self.devices = []
        self._build_ui()
        self._refresh_devices()

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(33)  # ~30 fps
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    # ---- UI construction ----
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        # Device row
        dev_row = QtWidgets.QHBoxLayout()
        dev_row.addWidget(QtWidgets.QLabel("Input:"))
        self.device_combo = QtWidgets.QComboBox()
        self.device_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        dev_row.addWidget(self.device_combo, 1)
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self._refresh_devices)
        dev_row.addWidget(self.refresh_btn)
        self.start_btn = QtWidgets.QPushButton("Start")
        self.start_btn.clicked.connect(self._on_start)
        dev_row.addWidget(self.start_btn)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.clicked.connect(self._on_stop)
        self.stop_btn.setEnabled(False)
        dev_row.addWidget(self.stop_btn)
        root.addLayout(dev_row)

        # Settings row
        settings = QtWidgets.QGroupBox("Settings")
        grid = QtWidgets.QGridLayout(settings)
        self.min_spin = QtWidgets.QSpinBox()
        self.min_spin.setRange(10, 60000)
        self.min_spin.setValue(DEFAULT_MIN_MS)
        self.min_spin.setSuffix(" ms")
        self.max_spin = QtWidgets.QSpinBox()
        self.max_spin.setRange(20, 60000)
        self.max_spin.setValue(DEFAULT_MAX_MS)
        self.max_spin.setSuffix(" ms")
        self.max_count_spin = QtWidgets.QSpinBox()
        self.max_count_spin.setRange(1, 100000)
        self.max_count_spin.setValue(DEFAULT_MAX_SAMPLES)
        self.sens_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sens_slider.setRange(1, 100)
        self.sens_slider.setValue(DEFAULT_SENSITIVITY)
        self.dir_edit = QtWidgets.QLineEdit(DEFAULT_DIR)
        browse = QtWidgets.QPushButton("Browse…")
        browse.clicked.connect(self._browse_dir)

        grid.addWidget(QtWidgets.QLabel("Min length"), 0, 0)
        grid.addWidget(self.min_spin, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Max length"), 0, 2)
        grid.addWidget(self.max_spin, 0, 3)
        grid.addWidget(QtWidgets.QLabel("Max samples"), 0, 4)
        grid.addWidget(self.max_count_spin, 0, 5)
        grid.addWidget(QtWidgets.QLabel("Sensitivity"), 1, 0)
        grid.addWidget(self.sens_slider, 1, 1, 1, 3)
        grid.addWidget(QtWidgets.QLabel("Folder"), 2, 0)
        grid.addWidget(self.dir_edit, 2, 1, 1, 4)
        grid.addWidget(browse, 2, 5)
        root.addWidget(settings)

        # Monitoring: waveform + level meter
        mon_row = QtWidgets.QHBoxLayout()
        self.plot = pg.PlotWidget()
        self.plot.setYRange(-1, 1)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideAxis("bottom")
        self.plot.setMenuEnabled(False)
        self.curve = self.plot.plot(pen=pg.mkPen("#3daee9"))
        mon_row.addWidget(self.plot, 1)
        self.meter = QtWidgets.QProgressBar()
        self.meter.setOrientation(QtCore.Qt.Vertical)
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedWidth(24)
        mon_row.addWidget(self.meter)
        root.addLayout(mon_row, 1)

        # Found samples table
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Time", "Length", "Peak", "File", "", "Fav"]
        )
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        root.addWidget(self.table, 2)

        self.status = self.statusBar()
        self._set_status("Idle")

    # ---- actions ----
    def _refresh_devices(self):
        self.device_combo.clear()
        self.devices = list_input_devices()
        for idx, name, ch, sr in self.devices:
            self.device_combo.addItem(f"[{idx}] {name}  ({ch}ch @ {int(sr)} Hz)")
        # prefer BlackHole if present
        for i, (idx, name, ch, sr) in enumerate(self.devices):
            if "blackhole" in name.lower():
                self.device_combo.setCurrentIndex(i)
                break

    def _browse_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Target folder", self.dir_edit.text() or DEFAULT_DIR
        )
        if d:
            self.dir_edit.setText(d)

    def _on_start(self):
        sel = self.device_combo.currentIndex()
        if sel < 0 or sel >= len(self.devices):
            QtWidgets.QMessageBox.warning(self, "No device", "Select an input device.")
            return
        idx, name, max_ch, sr = self.devices[sel]
        channels = min(2, max_ch)
        if self.min_spin.value() >= self.max_spin.value():
            QtWidgets.QMessageBox.warning(
                self, "Invalid range", "Min length must be smaller than max length."
            )
            return
        delta = sensitivity_to_delta(self.sens_slider.value())
        try:
            self.engine.start(
                device=idx,
                sr=sr,
                channels=channels,
                min_ms=self.min_spin.value(),
                max_ms=self.max_spin.value(),
                delta=delta,
                target_dir=self.dir_edit.text() or DEFAULT_DIR,
                max_samples=self.max_count_spin.value(),
            )
        except Exception as e:  # device open can fail
            QtWidgets.QMessageBox.critical(self, "Start failed", str(e))
            return
        self._set_running(True)

    def _on_stop(self):
        self.engine.stop()
        self._set_running(False)
        self._set_status("Stopped")

    def _set_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.device_combo.setEnabled(not running)
        self.refresh_btn.setEnabled(not running)
        for w in (self.min_spin, self.max_spin, self.max_count_spin,
                  self.sens_slider, self.dir_edit):
            w.setEnabled(not running)

    def _set_status(self, msg: str):
        self.status.showMessage(msg)

    # ---- periodic GUI update ----
    def _tick(self):
        peak, wave = self.engine.get_meter()
        self.curve.setData(wave)
        db = 20 * math.log10(peak + 1e-9)
        self.meter.setValue(int(max(0, min(100, (db + 60) / 60 * 100))))

        added = False
        while True:
            try:
                item = self.engine.found_q.get_nowait()
            except Exception:
                break
            self._add_row(item)
            added = True

        if self.engine.is_running():
            extra = "  —  limit reached (search stopped)" if self.engine.limit_reached else ""
            self._set_status(
                f"Running  ·  {self.engine.count}/{self.engine.max_samples} samples{extra}"
            )
        if added:
            self.table.scrollToBottom()

    def _add_row(self, item):
        r = self.table.rowCount()
        self.table.insertRow(r)
        peak_db = 20 * math.log10(item["peak"] + 1e-9)
        cells = [
            item["time"],
            f"{item['length_ms']:.0f} ms",
            f"{peak_db:.1f} dB",
            item["name"],
        ]
        for c, text in enumerate(cells):
            self.table.setItem(r, c, QtWidgets.QTableWidgetItem(text))
        play = QtWidgets.QPushButton("▶")
        play.clicked.connect(partial(self._play, item["path"]))
        self.table.setCellWidget(r, 4, play)

        fav = QtWidgets.QPushButton("☆")
        fav.setCheckable(True)
        fav.setToolTip("Mark as favorite (copies into favorites/)")
        fav.toggled.connect(partial(self._toggle_favorite, item["path"], fav))
        self.table.setCellWidget(r, 5, fav)

    def _play(self, path):
        try:
            play_file(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Playback failed", str(e))

    def _toggle_favorite(self, path, button, checked):
        try:
            if checked:
                self.engine.favorite(path)
                button.setText("★")
            else:
                self.engine.unfavorite(path)
                button.setText("☆")
        except Exception as e:
            button.blockSignals(True)
            button.setChecked(not checked)
            button.setText("★" if not checked else "☆")
            button.blockSignals(False)
            QtWidgets.QMessageBox.warning(self, "Favorite failed", str(e))

    def closeEvent(self, event):
        stop_playback()
        self.engine.stop()
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = MainWindow()
    win.show()
    app.exec()


if __name__ == "__main__":
    main()
