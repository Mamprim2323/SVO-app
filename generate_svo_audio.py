#!/usr/bin/env python3
"""
generate_svo_audio.py - pre-generate SVO audio with Edge TTS.

Reads svo-content.json (same IDs used inside svo.html) and writes:

    svo-audio/audio/<id>.mp3     speech
    svo-audio/srt/<id>.srt       subtitles
    svo-audio/manifest.json      index used by svo.html (served over http)
    svo-audio/manifest.js        same index, loaded by svo.html when opened from disk (file://)

Install:   pip install edge-tts mutagen
Run:       python generate_svo_audio.py            (see --help for options)

The script is resumable: items whose text and voice did not change are skipped, so you can
stop it (Ctrl+C) and run it again. Existing manifest entries are always kept: --force only
regenerates the items selected with --only / --ids / --limit (or all of them when none is given).
manifest.backup.json is saved before every run.
"""
import argparse
import asyncio
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

try:
    import edge_tts
except ImportError:  # only required for real synthesis (not for --mock)
    edge_tts = None
try:
    from mutagen.mp3 import MP3
except ImportError:
    MP3 = None

# Voices for phrases/essentials/AI phrases rotate through this pool (deterministic by position).
# New content must be appended at the END of svo-content.json so the voices of existing items never change.
VOICE_POOL = ["en-US-AriaNeural", "en-US-GuyNeural", "en-US-JennyNeural",
              "en-US-AndrewNeural", "en-US-EmmaNeural", "en-US-BrianNeural"]
# Conversation lines use one voice per speaker.
SPEAKER_VOICES = {
    "Anna": "en-US-AriaNeural", "Pete": "en-US-GuyNeural", "Professor Bot": "en-US-RogerNeural",
    "Ms. Weaver": "en-US-JennyNeural", "Jonathan": "en-US-AndrewNeural", "Kelly": "en-GB-SoniaNeural",
    "Dan": "en-US-BrianNeural", "Trudy": "en-US-MichelleNeural", "Amelia": "en-US-EmmaNeural",
    "Kaveh": "en-US-EricNeural", "Penelope": "en-US-AvaNeural", "Kate": "en-US-AvaNeural",
    "Piper": "en-US-MichelleNeural", "Mimi": "en-US-AnaNeural",
}
DEFAULT_VOICE = "en-US-AriaNeural"


# ----------------------------------------------------------------------------- helpers
def fnv1a(text):
    """32-bit FNV-1a over UTF-16 code units. Must match fnv() in svo.html."""
    h = 2166136261
    data = text.encode("utf-16-le")
    for i in range(0, len(data), 2):
        h ^= data[i] | (data[i + 1] << 8)
        h = (h * 16777619) & 0xFFFFFFFF
    return "%08x" % h


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower().replace("\u2019", "'"))


def mp3_duration(data, fallback):
    if MP3 is not None:
        try:
            return float(MP3(io.BytesIO(data)).info.length)
        except Exception:
            pass
    return fallback


def align_tokens(text, bounds, shift=0.0):
    """Maps the TTS word boundaries to the app's display tokens (text.split(" ")).
    Returns [[start, end], ...] in seconds, or None when the words cannot be matched."""
    out, j = [], 0
    for tok in text.split(" "):
        n = norm(tok)
        if not n:  # punctuation only: reuse the previous time
            out.append(list(out[-1]) if out else [shift, shift])
            continue
        acc, start, end = "", None, None
        while j < len(bounds) and len(acc) < len(n):
            b = bounds[j]
            nb = norm(b[2])
            j += 1
            if not nb:
                continue
            if start is None:
                start = b[0]
            end = b[1]
            acc += nb
        if acc != n:
            return None
        out.append([round(start + shift, 3), round(end + shift, 3)])
    return out


def srt_time(t):
    ms = int(round(t * 1000))
    return "%02d:%02d:%02d,%03d" % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)


def build_srt(text, times):
    """Groups words into readable cues (punctuation, 8 words or 3.5 s)."""
    toks = text.split(" ")
    cues, cur = [], []
    for i, tok in enumerate(toks):
        cur.append(i)
        dur = times[i][1] - times[cur[0]][0]
        last = i == len(toks) - 1
        if last or (re.search(r"[.!?;,]$", tok) and len(cur) >= 3) or len(cur) >= 8 or dur > 3.5:
            cues.append(cur)
            cur = []
    lines = []
    for n, c in enumerate(cues, 1):
        lines.append("%d\n%s --> %s\n%s\n" % (n, srt_time(times[c[0]][0]), srt_time(times[c[-1]][1] + 0.05),
                                              " ".join(toks[k] for k in c)))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- synthesis
async def synth_edge(text, voice, rate, retries=3):
    last = None
    for attempt in range(retries):
        try:
            try:
                com = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
            except TypeError:  # older edge-tts (6.x) has no 'boundary' argument and already sends word boundaries
                com = edge_tts.Communicate(text, voice, rate=rate)
            audio, bounds = bytearray(), []
            async for chunk in com.stream():
                if chunk["type"] == "audio":
                    audio += chunk["data"]
                elif chunk["type"] == "WordBoundary":
                    bounds.append((chunk["offset"] / 1e7, (chunk["offset"] + chunk["duration"]) / 1e7, chunk["text"]))
            if not audio:
                raise RuntimeError("no audio received")
            return bytes(audio), bounds
        except Exception as exc:  # network hiccups, throttling...
            last = exc
            await asyncio.sleep(1.5 * (attempt + 1))
    raise last


async def synth_mock(text, voice, rate):
    """Offline test mode: silent MP3 + evenly spaced fake word boundaries (needs ffmpeg)."""
    words = text.split()
    dur = max(0.8, 0.38 * len(words) + 0.2)
    data = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                           "-t", "%.2f" % dur, "-b:a", "32k", "-f", "mp3", "-"],
                          capture_output=True, check=True).stdout
    return data, [(i * 0.38 + 0.05, (i + 1) * 0.38, w) for i, w in enumerate(words)]


def pick_voice(item, index, args, valid):
    def ok(v):
        return v if (not valid or v in valid) else DEFAULT_VOICE
    if args.voice:
        return [ok(args.voice)]
    if item.get("voice"):  # explicit voice stored in svo-content.json
        return [ok(item["voice"])]
    if item["kind"] == "vocab":  # the word and its 3 sentences share one voice
        return [ok(VOICE_POOL[int(fnv1a(item["group"]), 16) % len(VOICE_POOL)])]
    if item["kind"] in ("conversation", "ai-conversation"):
        # a voice written on the line (parts[].voice) wins; the original lessons use the per-speaker table
        return [ok(p.get("voice") or SPEAKER_VOICES.get(p["speaker"], DEFAULT_VOICE)) for p in item.get("parts") or [{"speaker": ""}]]
    return [ok(VOICE_POOL[index % len(VOICE_POOL)])]


async def render_item(item, voices, args, synth):
    """Returns (mp3 bytes, srt text, word times or None, duration seconds)."""
    parts = item.get("parts") if item["kind"] in ("conversation", "ai-conversation") and item.get("parts") else None
    texts = [p["text"] for p in parts] if parts else [item["text"]]
    if len(voices) == 1 and len(texts) > 1:
        voices = voices * len(texts)
    audio_all, times_all, offset = b"", [], 0.0
    ok_times = True
    for text, voice in zip(texts, voices):
        data, bounds = await synth(text, voice, item.get("rate") or args.rate)   # an item may carry its own rate (slower for beginners)
        dur = mp3_duration(data, (bounds[-1][1] + 0.2) if bounds else 1.0)
        t = align_tokens(text, bounds, offset)
        if t is None:
            ok_times = False
        else:
            times_all += t
        audio_all += data
        offset += dur
    full = item["text"]
    if ok_times and len(times_all) == len(full.split(" ")):
        return audio_all, build_srt(full, times_all), times_all, mp3_duration(audio_all, offset)
    # could not map words: still ship a single-cue subtitle so the file exists
    total = mp3_duration(audio_all, offset)
    srt = "1\n%s --> %s\n%s\n" % (srt_time(0), srt_time(total), full)
    return audio_all, srt, None, total


# ----------------------------------------------------------------------------- main
def write_manifest(out_dir, manifest):
    os.makedirs(out_dir, exist_ok=True)
    text = json.dumps(manifest, ensure_ascii=False, indent=1)
    for name, body in (("manifest.json", text), ("manifest.js", "window.SVO_MANIFEST=" + text + ";\n")):
        tmp = os.path.join(out_dir, name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.replace(tmp, os.path.join(out_dir, name))


async def main_async(args):
    here = os.path.dirname(os.path.abspath(__file__))
    content_path = args.content or os.path.join(here, "svo-content.json")
    out_dir = args.out or os.path.join(here, "svo-audio")
    with open(content_path, encoding="utf-8") as fh:
        items = json.load(fh)["items"]
    aliases = {"ai-phrases": "ai-phrase", "ai-convs": "ai-conversation", "ai-conversations": "ai-conversation",
               "ws": "wordsearch", "caca-palavras": "wordsearch", "wc": "wordchain", "word-chain": "wordchain",
               "iniciantes": "beginner"}
    kinds = {aliases.get(k.strip(), k.strip()) for k in args.only.split(",")} if args.only else None
    if kinds and "ai" in kinds:  # --only ai = AI phrases + AI conversations
        kinds |= {"ai-phrase", "ai-conversation"}
    if kinds and "career" in kinds:  # --only career = interview phrases, questions, model answers (whole and sentence by sentence) and the two interviews
        kinds |= {"career-phrase", "career-question", "career-answer", "career-answer-part", "career-conversation"}
    if kinds and "beginner" in kinds:  # --only beginner = Iniciantes: explanations (pt-BR), words, phrases and the basic shadowing phrases
        kinds |= {"begin-explain", "begin-word", "begin-phrase", "begin-shadow"}
    if kinds and "games" in kinds:  # --only games = word search terms + SVO Drop sentences + Word Chain words
        kinds |= {"wordsearch", "drop", "wordchain"}
    wanted = {i.strip() for i in args.ids.split(",")} if args.ids else None
    def selected(it):
        # --only accepts kinds (phrase, essential, conversation, vocab) and the essential groups (travel, work, daily)
        return (not kinds or it["kind"] in kinds or (it["kind"] == "essential" and it.get("group") in kinds))
    todo = [(n, it) for n, it in enumerate(items) if selected(it) and (not wanted or it["id"] in wanted)]
    if args.limit:
        todo = todo[:args.limit]

    synth = synth_mock if args.mock else synth_edge
    valid = None
    if not args.mock:
        if edge_tts is None:
            sys.exit("edge-tts is not installed. Run: pip install edge-tts mutagen")
        try:
            valid = {v["ShortName"] for v in await edge_tts.list_voices()}
        except Exception as exc:
            print("(could not validate voices: %s)" % exc)
    os.makedirs(os.path.join(out_dir, "audio"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "srt"), exist_ok=True)

    mpath = os.path.join(out_dir, "manifest.json")
    manifest = {"version": 1, "base": os.path.basename(out_dir.rstrip("/\\")) + "/", "items": {}}
    if os.path.exists(mpath):
        try:
            shutil.copy2(mpath, os.path.join(out_dir, "manifest.backup.json"))  # safety copy of the previous manifest
        except Exception:
            pass
        try:
            with open(mpath, encoding="utf-8") as fh:
                old = json.load(fh)
            if isinstance(old.get("items"), dict):
                manifest["items"] = old["items"]
        except Exception:
            pass
    manifest["generated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["engine"] = "mock" if args.mock else "edge-tts"
    manifest["rate"] = args.rate
    prev_pref = False
    if os.path.exists(mpath):
        try:
            with open(mpath, encoding="utf-8") as fh:
                prev_pref = bool(json.load(fh).get("preferTts"))
        except Exception:
            pass
    manifest["preferTts"] = True if args.prefer_tts else (False if args.keep_native else prev_pref)

    sem = asyncio.Semaphore(max(1, args.jobs))
    done = failed = skipped = 0
    failures = []
    total = len(todo)

    async def work(pos, n, item):
        nonlocal done, failed, skipped
        voices = pick_voice(item, n, args, valid)
        rate = item.get("rate") or args.rate
        sig = fnv1a(item["text"])
        prev = manifest["items"].get(item["id"])
        mp3 = os.path.join(out_dir, "audio", item["id"] + ".mp3")
        srt = os.path.join(out_dir, "srt", item["id"] + ".srt")
        if (prev and not args.force and prev.get("h") == sig and prev.get("voice") == "+".join(voices)
                and prev.get("rate") == rate and os.path.exists(mp3) and os.path.exists(srt)):
            skipped += 1
            return
        async with sem:
            try:
                data, srt_text, times, dur = await render_item(item, voices, args, synth)
            except Exception as exc:
                failed += 1
                failures.append((item["id"], str(exc)))
                print("[%d/%d] %s  FAILED: %s" % (pos, total, item["id"], exc))
                return
        with open(mp3, "wb") as fh:
            fh.write(data)
        with open(srt, "w", encoding="utf-8") as fh:
            fh.write(srt_text)
        entry = {"text": item["text"], "h": sig, "audio": "audio/%s.mp3" % item["id"], "srt": "srt/%s.srt" % item["id"],
                 "voice": "+".join(voices), "rate": rate, "duration": round(dur, 2)}
        if times:
            entry["w"] = times
        manifest["items"][item["id"]] = entry
        done += 1
        print("[%d/%d] %s  ok  (%.1fs, %s)" % (pos, total, item["id"], dur, "+".join(voices)))
        if done % 10 == 0:
            write_manifest(out_dir, manifest)

    await asyncio.gather(*(work(i + 1, n, it) for i, (n, it) in enumerate(todo)))
    write_manifest(out_dir, manifest)
    print("\nDone: %d generated, %d skipped (already up to date), %d failed." % (done, skipped, failed))
    print("Manifest: %s (%d entries)" % (mpath, len(manifest["items"])))
    if failures:
        print("Failed ids (run the script again to retry):", ", ".join(f[0] for f in failures))
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser(description="Pre-generate SVO audio (.mp3), subtitles (.srt) and manifest.json with Edge TTS.")
    ap.add_argument("--content", help="path to svo-content.json (default: next to this script)")
    ap.add_argument("--out", help="output folder (default: svo-audio next to this script)")
    ap.add_argument("--only", help="comma list: phrase,essential,conversation,vocab,ai-phrases,ai-convs,wordsearch (ws),drop,wordchain (wc),career,beginner (iniciantes)  or an essential group: daily,travel,work  (ai = ai-phrases + ai-convs, games = wordsearch + drop)")
    ap.add_argument("--ids", help="comma list of ids to (re)generate, e.g. es-travel-01,cv1-001")
    ap.add_argument("--limit", type=int, help="generate only the first N items (good for a quick test)")
    ap.add_argument("--voice", help="force one voice for everything, e.g. en-US-AriaNeural")
    ap.add_argument("--rate", default="-5%", help='speaking rate, e.g. "-10%%" or "+0%%" (default -5%%)')
    ap.add_argument("--jobs", type=int, default=3, help="parallel requests (default 3)")
    ap.add_argument("--force", action="store_true", help="regenerate the selected items even if they are up to date (other manifest entries are kept)")
    ap.add_argument("--prefer-tts", action="store_true",
                    help="make the app use these files even for lines that already have a human recording")
    ap.add_argument("--keep-native", action="store_true", help="make the app keep human recordings when they exist (default)")
    ap.add_argument("--list-voices", action="store_true", help="print the English voices available and exit")
    ap.add_argument("--mock", action="store_true", help="offline test: silent mp3 files, no internet needed (requires ffmpeg)")
    args = ap.parse_args()
    if args.list_voices:
        if edge_tts is None:
            sys.exit("edge-tts is not installed. Run: pip install edge-tts mutagen")
        voices = asyncio.run(edge_tts.list_voices())
        for v in sorted(voices, key=lambda x: x["ShortName"]):
            if v["Locale"].startswith("en-"):
                print("%-28s %-7s %s" % (v["ShortName"], v["Gender"], v["Locale"]))
        return 0
    started = time.time()
    code = asyncio.run(main_async(args))
    print("Time: %.0fs" % (time.time() - started))
    return code


if __name__ == "__main__":
    sys.exit(main())
