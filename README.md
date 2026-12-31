# SVO App

The best app for shadowing.

Web application for English shadowing, pronunciation practice, vocabulary, and interactive exercises, with pre-generated audio and word-by-word highlighting.

## Features
- Shadowing and pronunciation practice with audio and `.srt` subtitles
- Daily conversations and vocabulary sections
- Interactive games and exercises
- Optional local transcription server (`transcribe_server.py`)

## Project Structure
- `svo.html` — Main web interface
- `svo-content.json` — Content data
- `svo-audio/` — Pre-generated `.mp3` audio and `.srt` files
- `generate_svo_audio.py` — Script to generate audio files
- `transcribe_server.py` — Local transcription server

## How to Run Locally
Open a terminal in the project folder and run:

```powershell
py -m http.server 8000
```

Then open `http://localhost:8000/svo.html` in your browser.

