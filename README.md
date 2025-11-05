# System Audio Transcription (Windows WASAPI Loopback)

Capture only system output audio (speakers/headphones) with WASAPI loopback via `pyaudiowpatch`, gate with WebRTC VAD, and transcribe with `faster-whisper`.

## Quick start

```bash
python -m venv .venv
.venv\\Scripts\\pip install -U pip
.venv\\Scripts\\pip install -r requirements.txt

# Run
.venv\\Scripts\\python main.py
```

## Notes
- Windows only (uses WASAPI loopback).
- Captures speaker/headphone output, not microphone.
- VAD runs at 16 kHz mono PCM16.
