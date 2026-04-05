# 🎙️ WhisperDesk — Day 09: Local Speech-to-Text

> **BuildCored Orcas · Day 9 (Moderate) · 60–90 min**
>
> Speak into your mic. Watch your words appear in the terminal. No cloud. No API keys. Fully offline.

---

## What It Does

WhisperDesk records your voice in small chunks, feeds each chunk to OpenAI's Whisper model running **locally on your machine**, and prints the transcribed text to your terminal in near real-time.

```
YOU SPEAK  →  mic captures audio  →  Whisper model reads it  →  text appears in terminal
```

No internet required. Nothing leaves your computer.

---

## Hardware Concept: Latency Budgeting

The key variable is `RECORD_SECONDS` in `day09_whisperdesk.py`.

| RECORD_SECONDS | Response speed | Accuracy |
|:-:|:-:|:-:|
| 2s | Fast | Lower (short phrases cut off) |
| 3s | Balanced ✅ | Good |
| 5s | Slower | Higher (captures full sentences) |
| 8s | Very slow | Best for long dictation |

**Total latency = recording time + model inference time**

On an M4 MacBook Air with the `base` model:
- 3s recording + ~0.5s inference = **~3.5s total**

This is the same tradeoff a firmware engineer makes sizing audio buffers on an embedded device: **bigger buffer = more context = better signal processing, but more delay before output.**

---

## Tech Stack

| Tool | What it does |
|------|--------------|
| `faster-whisper` | Local Whisper AI model (speech → text) |
| `pyaudio` | Captures audio from your microphone |
| `numpy` | Computes RMS for silence detection |
| `wave` | Saves audio chunks as WAV files |
| `threading` | Available for future extension |

---

## Setup (MacBook Air M4)

### One-time setup

```bash
# Clone / download this folder, then:
bash setup.sh
```

The setup script:
1. Creates a virtual environment (`venv`)
2. Installs PortAudio via Homebrew (C library for mic access)
3. Installs PyAudio, NumPy, faster-whisper, mediapipe

### Every time you open a new terminal

```bash
source venv/bin/activate
```

You'll see `(venv)` in your prompt — that means you're inside the virtual environment.

### Run the program

```bash
python day09_whisperdesk.py
```

**First run only:** Whisper downloads the `base` model (~145 MB). This takes 1–3 minutes depending on your connection. After that it's instant.

---

## Granting Microphone Permission (macOS)

macOS blocks microphone access by default.

1. Open **System Settings → Privacy & Security → Microphone**
2. Enable access for **Terminal** (or VS Code / your IDE)
3. If Terminal doesn't appear, run the program first — macOS will prompt you

---

## Tuning Guide

### Transcription is garbled / cutting off words
```python
RECORD_SECONDS = 5  # Increase from 3 to 5
```

### Keyboard / background noise is being transcribed
```python
SILENCE_THRESHOLD = 800  # Increase from 500
```

### Missing quiet speech
```python
SILENCE_THRESHOLD = 200  # Decrease from 500
```

### Very slow transcription
- Close Chrome, Slack, Figma — Whisper needs ~500 MB free RAM
- Make sure you're not on battery saver mode

---

## Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `No microphone found` | System Settings → Sound → Input → select your mic |
| `PyAudio install fails` | Run `brew install portaudio` first |
| `No speech transcribed` | Speak louder, lower `SILENCE_THRESHOLD` to 200 |
| `faster-whisper not installed` | `pip install faster-whisper` (inside venv) |
| `Transcription very slow` | Close heavy apps; increase `beam_size=1` if changed |

---

## Pipeline Architecture

```
MIC (hardware)
  │
  ▼ PyAudio reads 1024 samples at a time
BUFFER (in memory)
  │  collects RECORD_SECONDS worth of frames
  ▼
WAV FILE (temp file on disk)
  │  proper WAV header + raw PCM audio
  ▼
WHISPER MODEL (faster-whisper, running on CPU)
  │  mel spectrogram → encoder → decoder → text tokens
  ▼
TERMINAL OUTPUT
  📝 "Hello, this is what I said."
```

---

## Files

```
day09_whisperdesk/
├── day09_whisperdesk.py   ← main program (heavily commented)
├── setup.sh               ← one-time setup script for Mac M4
└── README.md              ← this file
```

---

## Day 09 — Shipped ✅

- [x] Mic captures audio
- [x] Spoken words appear as text in terminal
- [x] Latency under 10 seconds
- [x] 100% offline
- [x] Silence detection (skips empty chunks)
- [x] Full session transcript printed on exit
- [x] Two backends: faster-whisper + ollama fallback
- [x] README filled in