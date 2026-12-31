#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
transcribe_server.py - optional, 100% offline transcription for the SVO app.

The SVO speech check normally uses the browser's SpeechRecognition (Chrome/Edge, needs internet).
When that is not available or fails, the app records your voice with MediaRecorder and POSTs the
audio to this little server, which transcribes it on your PC with faster-whisper (no cloud).

Setup (Windows PowerShell, inside C:\\svo):
    .\\.venv\\Scripts\\python.exe -m pip install faster-whisper
    .\\.venv\\Scripts\\python.exe transcribe_server.py

The first run downloads the model once (base.en is ~150 MB); after that it works offline.
The server listens only on 127.0.0.1:8765, so nothing leaves your computer.

Endpoints
    GET  /health      -> {"ok": true, "model": "...", "mock": false}
    POST /transcribe  -> body = the recorded audio (webm/ogg/mp4/wav), returns {"text": "..."}

Useful options
    --model small.en      more accurate, slower   (tiny.en | base.en | small.en | medium.en | small ...)
    --device cuda         use an NVIDIA GPU        (default: auto)
    --compute-type int8   (default) or float16 on GPU
    --port 8765           must match the address used by the app (localStorage "svo.asrurl")
    --mock                answer without a model, only to test the connection with the app
"""
import argparse
import json
import mimetypes
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALLOWED_ORIGINS = {"http://localhost:8000", "http://127.0.0.1:8000", "null"}  # "null" = page opened as file://
MODEL = None
MODEL_NAME = ""
MOCK = False
LOCK = threading.Lock()
ARGS = None

EXT_BY_TYPE = {
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mp4": ".mp4",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
}


def load_model(args):
    global MODEL, MODEL_NAME
    MODEL_NAME = args.model
    if args.mock:
        return
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper is not installed. Run:  python -m pip install faster-whisper")
    print("Loading model '%s' (first run downloads it)..." % args.model, flush=True)
    t0 = time.time()
    MODEL = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    print("Model ready in %.1fs." % (time.time() - t0), flush=True)


def transcribe_file(path, language):
    if MOCK:
        return "this is a mock transcription", language, 0.0
    with LOCK:  # one request at a time keeps memory and CPU predictable
        segments, info = MODEL.transcribe(
            path,
            language=language,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
    return text, info.language, float(info.duration)


class Handler(BaseHTTPRequestHandler):
    server_version = "SVOTranscribe/1.0"

    def log_message(self, fmt, *a):
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % a))

    def _origin_ok(self):
        origin = self.headers.get("Origin")
        if origin is None:
            return True  # curl, scripts
        return origin in ALLOWED_ORIGINS or origin in (ARGS.allow_origin or [])

    def _cors(self):
        origin = self.headers.get("Origin")
        if origin and self._origin_ok():
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Max-Age", "600")

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        if not self._origin_ok():
            self._json(403, {"error": "origin not allowed (use --allow-origin)"})
            return
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/health":
            if not self._origin_ok():
                self._json(403, {"error": "origin not allowed"})
                return
            self._json(200, {"ok": True, "model": MODEL_NAME, "mock": MOCK})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] != "/transcribe":
            self._json(404, {"error": "not found"})
            return
        if not self._origin_ok():
            self._json(403, {"error": "origin not allowed (use --allow-origin)"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if n <= 0:
            self._json(400, {"error": "empty body"})
            return
        if n > ARGS.max_mb * 1024 * 1024:
            self._json(413, {"error": "audio too large (max %d MB)" % ARGS.max_mb})
            return
        data = self.rfile.read(n)
        ctype = (self.headers.get("Content-Type") or "audio/webm").split(";")[0].strip().lower()
        ext = EXT_BY_TYPE.get(ctype) or mimetypes.guess_extension(ctype) or ".webm"
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(suffix=ext, prefix="svo_")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            t0 = time.time()
            text, lang, dur = transcribe_file(tmp, ARGS.language)
            self.log_message("transcribed %.1fs of audio in %.1fs -> %r", dur, time.time() - t0, text[:80])
            self._json(200, {"text": text, "language": lang, "duration": dur})
        except Exception as e:  # noqa: BLE001 - report any decoding/model error to the app
            self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass


def main():
    global ARGS, MOCK
    ap = argparse.ArgumentParser(description="Optional offline transcription server for the SVO app.")
    ap.add_argument("--host", default="127.0.0.1", help="keep 127.0.0.1 so only this PC can connect")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="base.en", help="faster-whisper model name or folder")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--compute-type", default="int8", help="int8 | int8_float16 | float16 | float32")
    ap.add_argument("--language", default="en")
    ap.add_argument("--max-mb", type=int, default=25)
    ap.add_argument("--allow-origin", action="append", help="extra page origin allowed to call the server")
    ap.add_argument("--mock", action="store_true", help="no model: returns a fixed text (to test the connection)")
    ARGS = ap.parse_args()
    MOCK = ARGS.mock
    load_model(ARGS)
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    print("SVO transcription server on http://%s:%d  (POST /transcribe, GET /health)%s" %
          (ARGS.host, ARGS.port, "  [MOCK]" if MOCK else ""), flush=True)
    print("Leave this window open while you practice. Ctrl+C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
