# Live Sampler (v1)

Listens to a live audio stream, detects transients, and saves the audio
*between consecutive transients* as WAV samples whenever the spacing falls
inside a configurable length window. Built for capturing samples from full
songs played through a loopback device (e.g. Spotify → BlackHole).

## What v1 does

- Pick an input device (BlackHole loopback) in a GUI
- Live monitoring: scrolling waveform + level meter
- Transient detection → every adjacent pair within `[min, max]` ms is saved
- Found samples listed in a table, each with a ▶ play button
- Mark samples as favorites (☆/★) — copies them into a `favorites/` subfolder
- Samples are organized into per-day folders (see below)
- Stops searching automatically once the max sample count is reached
  (monitoring keeps running)

### Folder layout

```
<target folder>/
  2026-06-10/                 # one folder per day
    sample_…_325ms.wav
    favorites/                # favorites are copied here (original stays)
      sample_…_325ms.wav
```

Not yet in v1 (planned): ADSR, drum exclusion, rhythmic structure, per-sample
waveform view.

## macOS audio setup (one-time)

1. Install **BlackHole** (2ch).
2. In **Audio MIDI Setup**, create a **Multi-Output Device** containing both
   BlackHole and your speakers/headphones, so you still hear the audio.
3. Set that Multi-Output Device as the system output, play Spotify.
4. In the app, choose **BlackHole** as the input device.

## Install & run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Test the detection logic (no audio device needed)

```bash
source .venv/bin/activate
python -m pytest tests/ -q   # or: python tests/test_detector.py
```

## Defaults

- Length window: 300–1500 ms
- Target folder: `~/Desktop/livesampling/samples/`
- Max samples: 100
- Output: 24-bit WAV
