"""Tests for export folder structure and favorites (no audio device needed)."""
import datetime
import os

import numpy as np

from livesampler.engine import AudioEngine
from livesampler.detector import Segment


def _engine(tmp_path):
    eng = AudioEngine()
    eng.target_dir = str(tmp_path)
    eng.sr = 48000
    eng.max_samples = 100
    eng.count = 0
    return eng


def test_export_lands_in_day_folder(tmp_path):
    eng = _engine(tmp_path)
    seg = Segment(
        audio=np.zeros((4800, 2), dtype=np.float32),
        length_ms=100.0,
        peak=0.5,
        start_index=0,
    )
    eng._export(seg)

    item = eng.found_q.get_nowait()
    day = datetime.date.today().strftime("%Y-%m-%d")
    assert os.path.basename(os.path.dirname(item["path"])) == day
    assert os.path.exists(item["path"])
    assert eng.count == 1


def test_favorite_and_unfavorite(tmp_path):
    eng = _engine(tmp_path)
    seg = Segment(
        audio=np.zeros((4800, 2), dtype=np.float32),
        length_ms=100.0,
        peak=0.5,
        start_index=0,
    )
    eng._export(seg)
    path = eng.found_q.get_nowait()["path"]

    fav = eng.favorite(path)
    assert os.path.exists(fav)
    assert os.path.basename(os.path.dirname(fav)) == "favorites"
    # original still present
    assert os.path.exists(path)

    eng.unfavorite(path)
    assert not os.path.exists(fav)


if __name__ == "__main__":
    import tempfile, pathlib

    for fn in (
        test_export_lands_in_day_folder,
        test_favorite_and_unfavorite,
    ):
        with tempfile.TemporaryDirectory() as d:
            fn(pathlib.Path(d))
    print("ok")
