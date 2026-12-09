import asyncio
import base64
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"
CACHE_DIR = BASE_DIR / "cache"
TEMP_DIR = BASE_DIR / "temp"
KEYS_FILE = BASE_DIR / "gemini_keys.txt"

for d in (UPLOADS_DIR, OUTPUTS_DIR, STATIC_DIR, CACHE_DIR, TEMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Keep all caches and temp files strictly on D: drive
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
os.environ["HF_HOME"] = str(CACHE_DIR / "huggingface")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "huggingface")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")

app = FastAPI(title="Video Dubbing Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS: Dict[str, dict] = {}
_WHISPER_MODEL = None

LANG_CONFIG = {
    "hi": {"name": "Hindi", "male": "hi-IN-MadhurNeural", "female": "hi-IN-SwaraNeural"},
    "en": {"name": "English", "male": "en-US-ChristopherNeural", "female": "en-US-JennyNeural"},
    "ur": {"name": "Urdu", "male": "ur-PK-AsadNeural", "female": "ur-PK-UzmaNeural"},
    "ta": {"name": "Tamil", "male": "ta-IN-ValluvarNeural", "female": "ta-IN-PallaviNeural"},
    "te": {"name": "Telugu", "male": "te-IN-MohanNeural", "female": "te-IN-ShrutiNeural"},
    "bn": {"name": "Bengali", "male": "bn-IN-BashkarNeural", "female": "bn-IN-TanishaaNeural"},
    "mr": {"name": "Marathi", "male": "mr-IN-ManoharNeural", "female": "mr-IN-AarohiNeural"},
    "es": {"name": "Spanish", "male": "es-ES-AlvaroNeural", "female": "es-ES-ElviraNeural"},
    "fr": {"name": "French", "male": "fr-FR-HenriNeural", "female": "fr-FR-DeniseNeural"},
    "ar": {"name": "Arabic", "male": "ar-SA-HamedNeural", "female": "ar-SA-ZariyahNeural"},
    "ja": {"name": "Japanese", "male": "ja-JP-KeitaNeural", "female": "ja-JP-NanamiNeural"},
    "ko": {"name": "Korean", "male": "ko-KR-InJoonNeural", "female": "ko-KR-SunHiNeural"},
    "pt": {"name": "Portuguese", "male": "pt-BR-AntonioNeural", "female": "pt-BR-FranciscaNeural"},
    "de": {"name": "German", "male": "de-DE-ConradNeural", "female": "de-DE-KatjaNeural"},
}


def get_gemini_keys() -> List[str]:
    keys: List[str] = []
    env_keys = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY") or ""
    for part in re.split(r"[\s,;]+", env_keys.strip()):
        if part and part not in keys:
            keys.append(part)
    if KEYS_FILE.exists():
        for line in KEYS_FILE.read_text(encoding="utf-8").splitlines():
            k = line.strip()
            if k and not k.startswith("#") and k not in keys:
                keys.append(k)
    return keys


def get_whisper_model():
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel

        model_dir = CACHE_DIR / "whisper"
        model_dir.mkdir(parents=True, exist_ok=True)
        _WHISPER_MODEL = WhisperModel("tiny", device="cpu", compute_type="int8", download_root=str(model_dir))
    return _WHISPER_MODEL


class StartDubRequest(BaseModel):
    upload_id: str
    target_lang: str = "hi"
    voice_gender: str = "male"  # male | female
    voice_engine: str = "gemini"  # gemini | edge
    bg_mode: str = "keep"  # keep | remove
    burn_subtitles: bool = False


def probe_media(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height",
        "-of", "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout or "{}")
    duration = float(data.get("format", {}).get("duration") or 0)
    width, height, has_audio = 1280, 720, False
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            width = int(s.get("width") or 1280)
            height = int(s.get("height") or 720)
        elif s.get("codec_type") == "audio":
            has_audio = True
    return {"duration": duration, "width": width, "height": height, "has_audio": has_audio}


def translate_segments_batch(segments: List[dict], target_lang: str, keys: List[str]) -> List[str]:
    """Translate timed speech segments using Gemini (natural dubbing) or Google Translate fallback."""
    lang_name = LANG_CONFIG.get(target_lang, {}).get("name", "Hindi")
    texts = [s["text"].strip() for s in segments]
    if not texts:
        return []

    if keys:
        prompt = (
            f"Translate each numbered line naturally into spoken {lang_name} suitable for video dubbing "
            f"(keep roughly similar speaking length, preserve emotion, return ONLY a JSON array of strings in exact order):\n"
            + json.dumps(texts, ensure_ascii=False)
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        for key in keys:
            try:
                req = urllib.request.Request(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": key},
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                raw_txt = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(raw_txt)
                if isinstance(parsed, list) and len(parsed) == len(texts):
                    return [str(x).strip() for x in parsed]
            except Exception:
                continue

    # Free Google Translate fallback
    out: List[str] = []
    for t in texts:
        try:
            qs = urllib.parse.urlencode({"client": "gtx", "sl": "auto", "tl": target_lang, "dt": "t", "q": t})
            req = urllib.request.Request(
                f"https://translate.googleapis.com/translate_a/single?{qs}",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                arr = json.loads(resp.read().decode("utf-8"))
            translated = "".join(chunk[0] for chunk in arr[0] if chunk and chunk[0])
            out.append(translated.strip() or t)
        except Exception:
            out.append(t)
    return out


def tts_gemini_segment(text: str, target_lang: str, gender: str, keys: List[str], key_idx_ref: List[int], out_wav: Path) -> bool:
    if not keys:
        return False
    voice_name = "Kore" if gender == "female" else "Charon"
    lang_name = LANG_CONFIG.get(target_lang, {}).get("name", "Hindi")
    prompt = (
        f"Read the line aloud in {lang_name} as a natural, clear video narrator. "
        f"Keep a steady, expressive pace:\n{text}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}},
        },
    }

    for offset in range(len(keys)):
        k = keys[(key_idx_ref[0] + offset) % len(keys)]
        for model in ("gemini-2.5-flash-preview-tts", "gemini-2.5-pro-preview-tts"):
            try:
                req = urllib.request.Request(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": k},
                )
                with urllib.request.urlopen(req, timeout=45) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                pcm = b""
                for part in data["candidates"][0]["content"]["parts"]:
                    if part.get("inlineData") and part["inlineData"].get("data"):
                        pcm = base64.b64decode(part["inlineData"]["data"])
                        break
                if pcm:
                    key_idx_ref[0] = (key_idx_ref[0] + offset + 1) % len(keys)
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error",
                            "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
                            "-af", "silenceremove=start_periods=1:start_threshold=-45dB",
                            "-ar", "48000", "-ac", "2",
                            str(out_wav),
                        ],
                        input=pcm,
                        check=True,
                        timeout=25,
                    )
                    return out_wav.exists() and out_wav.stat().st_size > 100
            except Exception:
                continue
    return False


def tts_google_fallback(text: str, target_lang: str, out_mp3: Path):
    """Unlimited free Google Translate TTS fallback if speech.platform.bing.com is unreachable."""
    chunks = [text[i : i + 180] for i in range(0, len(text), 180)] or [text]
    with open(out_mp3, "wb") as f:
        for ch in chunks:
            qs = urllib.parse.urlencode({"ie": "UTF-8", "client": "tw-ob", "tl": target_lang, "q": ch})
            req = urllib.request.Request(
                f"https://translate.google.com/translate_tts?{qs}",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                f.write(resp.read())


def tts_edge_segment(text: str, target_lang: str, gender: str, out_wav: Path):
    import edge_tts

    cfg = LANG_CONFIG.get(target_lang, LANG_CONFIG["en"])
    voice = cfg["female"] if gender == "female" else cfg["male"]
    tmp_mp3 = out_wav.with_suffix(".mp3")

    async def _run():
        await edge_tts.Communicate(text, voice, rate="+5%").save(str(tmp_mp3))

    last_err = None
    ok = False
    for attempt in range(3):
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(_run())
            if tmp_mp3.exists() and tmp_mp3.stat().st_size > 100:
                ok = True
                break
        except Exception as exc:
            last_err = exc
            time.sleep(1.2 * (attempt + 1))
        finally:
            loop.close()

    if not ok:
        try:
            tts_google_fallback(text, target_lang, tmp_mp3)
            ok = tmp_mp3.exists() and tmp_mp3.stat().st_size > 100
        except Exception:
            raise RuntimeError(last_err or "All TTS engines failed to connect.")

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(tmp_mp3),
            "-af", "silenceremove=start_periods=1:start_threshold=-45dB",
            "-ar", "48000", "-ac", "2",
            str(out_wav),
        ],
        check=True,
        timeout=25,
    )
    if tmp_mp3.exists():
        tmp_mp3.unlink()


def process_dub_job_sync(job_id: str, src_path: Path, req: StartDubRequest):
    job = JOBS[job_id]
    work_dir = TEMP_DIR / f"dub_{job_id}"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_filename = f"dubbed_{job_id}.mp4"
    out_path = OUTPUTS_DIR / out_filename

    try:
        # Stage 1: Reading the sound
        job.update({"stage": 1, "progress": 10, "message": "Reading the sound of your video..."})
        meta = probe_media(src_path)
        duration = max(1.0, meta["duration"])
        if not meta["has_audio"]:
            raise RuntimeError("Uploaded video has no audio track to translate.")

        src_wav_16k = work_dir / "src_16k.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src_path), "-vn", "-ac", "1", "-ar", "16000", str(src_wav_16k)],
            check=True,
            timeout=120,
        )
        job.update({"progress": 25, "duration": round(duration, 2)})

        # Stage 2: Listening and translating
        job.update({"stage": 2, "progress": 32, "message": "Listening to speech & transcribing..."})
        model = get_whisper_model()
        raw_segs, info = model.transcribe(str(src_wav_16k), vad_filter=True)
        segments = []
        for s in raw_segs:
            txt = s.text.strip()
            if txt:
                segments.append({"start": float(s.start), "end": float(s.end), "text": txt})

        if not segments:
            raise RuntimeError("No spoken dialogue was detected in this video.")

        job.update({"progress": 48, "message": f"Translating {len(segments)} spoken line(s)..."})
        keys = get_gemini_keys()
        translated = translate_segments_batch(segments, req.target_lang, keys)
        for seg, tr in zip(segments, translated):
            seg["translated"] = tr
        job["segments"] = segments[:15]

        # Stage 3: Making the new voice
        job.update({"stage": 3, "progress": 55, "message": "Making the new dubbed voice..."})
        seg_files: List[tuple] = []
        key_idx_ref = [0]
        total_segs = len(segments)

        for idx, seg in enumerate(segments):
            seg_wav = work_dir / f"seg_{idx:03d}.wav"
            used_gemini = False
            if req.voice_engine == "gemini" and keys:
                used_gemini = tts_gemini_segment(seg["translated"], req.target_lang, req.voice_gender, keys, key_idx_ref, seg_wav)
            if not used_gemini:
                tts_edge_segment(seg["translated"], req.target_lang, req.voice_gender, seg_wav)

            # Time-fit dubbed line gently so it stays synced to original window
            slot = max(0.8, (segments[idx + 1]["start"] - seg["start"] - 0.1) if idx + 1 < total_segs else (duration - seg["start"]))
            seg_dur = probe_media(seg_wav)["duration"] or 1.0
            if seg_dur > slot and seg_dur / slot <= 1.35:
                tempo = min(1.35, seg_dur / slot)
                fitted = work_dir / f"seg_{idx:03d}_fit.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(seg_wav), "-af", f"atempo={tempo:.3f}", str(fitted)],
                    check=True,
                )
                seg_wav = fitted

            seg_files.append((seg["start"], seg_wav))
            pct = 55 + int(((idx + 1) / total_segs) * 25)
            job.update({"progress": pct, "message": f"Making new voice ({idx + 1}/{total_segs})..."})

        # Stage 4: Making your video
        job.update({"stage": 4, "progress": 84, "message": "Mixing new voice & making your video..."})
        voice_track = work_dir / "voice_full.wav"

        # Place each dubbed segment at its exact timestamp using FFmpeg adelay + amix
        if len(seg_files) == 1:
            st_ms = max(0, int(seg_files[0][0] * 1000))
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(seg_files[0][1]),
                    "-af", f"adelay={st_ms}|{st_ms},apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}",
                    "-ar", "48000", "-ac", "2", str(voice_track),
                ],
                check=True,
            )
        else:
            inputs = []
            f_parts = []
            labels = []
            for i, (st, fpath) in enumerate(seg_files):
                inputs.extend(["-i", str(fpath)])
                ms = max(0, int(st * 1000))
                f_parts.append(f"[{i}:a]adelay={ms}|{ms}[d{i}]")
                labels.append(f"[d{i}]")
            f_parts.append(
                f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0,apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}[vout]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", *inputs,
                    "-filter_complex", ";".join(f_parts), "-map", "[vout]",
                    "-ar", "48000", "-ac", "2", str(voice_track),
                ],
                check=True,
                timeout=120,
            )

        final_audio = work_dir / "final_audio.wav"
        if req.bg_mode == "keep":
            # Keep soft background sound ducked cleanly under the new dubbed voice
            bg_filter = (
                f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,volume=0.22,apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}[bg];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[vo_sc][vo_mix];"
                "[bg][vo_sc]sidechaincompress=threshold=0.015:ratio=6:attack=60:release=400[bg_d];"
                "[bg_d][vo_mix]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(src_path), "-i", str(voice_track),
                    "-filter_complex", bg_filter, "-map", "[aout]",
                    "-ar", "48000", "-ac", "2", str(final_audio),
                ],
                check=True,
                timeout=120,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(voice_track),
                    "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
                    "-ar", "48000", "-ac", "2", str(final_audio),
                ],
                check=True,
                timeout=60,
            )

        job.update({"progress": 94, "message": "Rendering final MP4..."})
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", str(src_path), "-i", str(final_audio),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-shortest", "-movflags", "+faststart",
                str(out_path),
            ],
            check=True,
            timeout=180,
        )

        size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
        job.update({
            "stage": 4,
            "status": "done",
            "progress": 100,
            "message": f"Dubbed video ready! ({size_mb} MB)",
            "download_url": f"/media/dub/{out_filename}",
            "size_mb": size_mb,
        })
    except Exception as exc:
        job.update({"status": "error", "message": f"Dubbing failed: {exc}"})
    finally:
        # Clean up temp folder
        for p in sorted(work_dir.glob("*"), reverse=True):
            try:
                p.unlink()
            except Exception:
                pass
        try:
            work_dir.rmdir()
        except Exception:
            pass


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/api/keys/status")
async def keys_status():
    keys = get_gemini_keys()
    return {
        "count": len(keys),
        "approx_calls": len(keys) * 15,
    }


@app.post("/api/keys")
async def save_keys(request: Request):
    body = await request.json()
    raw = (body.get("keys") or "").strip()
    cleaned = [k.strip() for k in re.split(r"[\s,;]+", raw) if k.strip()]
    KEYS_FILE.write_text("\n".join(cleaned), encoding="utf-8")
    keys = get_gemini_keys()
    return {
        "count": len(keys),
        "approx_calls": len(keys) * 15,
        "message": f"Saved {len(keys)} Gemini key(s).",
    }


@app.post("/api/dub/upload")
async def upload_video(request: Request):
    raw_name = request.headers.get("x-filename", "video.mp4")
    safe_name = Path(raw_name).name
    ext = Path(safe_name).suffix.lower() or ".mp4"
    upload_id = uuid.uuid4().hex[:10]
    dest = UPLOADS_DIR / f"{upload_id}{ext}"

    with open(dest, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)

    if not dest.exists() or dest.stat().st_size < 1000:
        raise HTTPException(status_code=400, detail="Uploaded file was empty.")

    meta = probe_media(dest)
    return {
        "upload_id": upload_id,
        "filename": safe_name,
        "file_path": str(dest),
        "duration": round(meta["duration"], 2),
        "size_mb": round(dest.stat().st_size / (1024 * 1024), 2),
    }


@app.post("/api/dub/start")
async def start_dub(req: StartDubRequest):
    matches = list(UPLOADS_DIR.glob(f"{req.upload_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Uploaded video not found.")
    src_path = matches[0]

    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "processing",
        "stage": 1,
        "progress": 5,
        "message": "Reading the sound of your video...",
        "target_lang": req.target_lang,
        "created_at": time.time(),
    }
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, process_dub_job_sync, job_id, src_path, req)
    return {"job_id": job_id}


@app.get("/api/dub/jobs/{job_id}")
async def get_dub_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/media/dub/{filename}")
async def media_dub(filename: str, request: Request, download: int = 0):
    safe_name = Path(filename).name
    path = OUTPUTS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dubbed file not found")

    headers = {"Accept-Ranges": "bytes"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'
    return FileResponse(path=str(path), media_type="video/mp4", headers=headers)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8001"))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    uvicorn.run(app, host=host, port=port)
