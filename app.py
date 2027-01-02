import asyncio
import base64
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import narration_engine
import voice_cloner
import youtube_uploader
import yt_packaging

SERVER_START_TIME = time.time()

BASE_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"
CACHE_DIR = BASE_DIR / "cache"
TEMP_DIR = BASE_DIR / "temp"
BGM_DIR = BASE_DIR / "bgm"
KEYS_FILE = BASE_DIR / "gemini_keys.txt"

for d in (UPLOADS_DIR, OUTPUTS_DIR, STATIC_DIR, CACHE_DIR, TEMP_DIR, BGM_DIR):
    d.mkdir(parents=True, exist_ok=True)

BGM_RAW_BASE = "https://raw.githubusercontent.com/surajsingh69/video-dub-studio/main/bgm"
BGM_PRESETS = [
    {"id": "manhwa_action", "name": "Manhwa Action / Fight", "category": "Manhwa", "mood": "Tense rhythmic pulse & battles"},
    {"id": "manhwa_dark", "name": "Manhwa Dungeon / Dark Aura", "category": "Manhwa", "mood": "Eerie dark synth atmosphere"},
    {"id": "story_mystery", "name": "Story Mystery & Secrets", "category": "Storytelling", "mood": "Investigative muted piano"},
    {"id": "story_sad", "name": "Emotional / Sad Flashback", "category": "Storytelling", "mood": "Soft heavy pad & distant piano"},
    {"id": "story_twist", "name": "Plot Twist & Epic Reveal", "category": "Manhwa", "mood": "Rising piano & warm strings"},
    {"id": "story_reflective", "name": "Emotional Storytelling / Past", "category": "Storytelling", "mood": "Nostalgic reflective piano"},
    {"id": "story_suspense", "name": "Thriller & Creepy Suspense", "category": "Storytelling", "mood": "Dark eerie drone underscore"},
    {"id": "story_history", "name": "Lore / Serious History", "category": "Storytelling", "mood": "Dignified slow cello & piano"},
    {"id": "story_lofi", "name": "Chill Recap / Lo-Fi", "category": "Storytelling", "mood": "Mellow lo-fi Rhodes chords"},
    {"id": "story_hopeful", "name": "Happy Ending / Inspiring", "category": "Storytelling", "mood": "Warm uplifting piano & strings"},
]
BGM_PRESET_IDS = {b["id"] for b in BGM_PRESETS}


def resolve_bgm_path(bgm_preset: str, bgm_upload_id: str = "") -> Optional[Path]:
    """Locate selected preset BGM MP3 (fetching lazily from GitHub if missing on cloud) or custom uploaded BGM."""
    if bgm_upload_id:
        matches = list(UPLOADS_DIR.glob(f"bgm_{bgm_upload_id}.*"))
        if matches and matches[0].exists():
            return matches[0]
    preset = (bgm_preset or "").strip()
    if not preset or preset in ("none", "off"):
        return None
    if preset not in BGM_PRESET_IDS:
        return None
    local_mp3 = BGM_DIR / f"{preset}.mp3"
    if local_mp3.exists() and local_mp3.stat().st_size > 1024:
        return local_mp3
    try:
        req = urllib.request.Request(f"{BGM_RAW_BASE}/{preset}.mp3", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if len(data) > 1024:
            local_mp3.write_bytes(data)
            return local_mp3
    except Exception:
        pass
    return None

# Keep all caches and temp files strictly on D: drive
os.environ["TEMP"] = str(TEMP_DIR)
os.environ["TMP"] = str(TEMP_DIR)
os.environ["TMPDIR"] = str(TEMP_DIR)
os.environ["HF_HOME"] = str(CACHE_DIR / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE_DIR / "hf_cache")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch_cache")

app = FastAPI(title="Video Dubbing Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS: Dict[str, dict] = {}
UPLOADS_META: Dict[str, str] = {}
UPLOADS_PATHS: Dict[str, Path] = {}
_WHISPER_MODEL = None
_WHISPER_IS_CUDA = False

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
    "zh": {"name": "Chinese (Mandarin)", "male": "zh-CN-YunxiNeural", "female": "zh-CN-XiaoxiaoNeural"},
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


def get_whisper_model(force_cpu: bool = False):
    global _WHISPER_MODEL, _WHISPER_IS_CUDA
    if force_cpu:
        _WHISPER_MODEL = None
    if _WHISPER_MODEL is None:
        import ctranslate2
        from faster_whisper import WhisperModel

        model_dir = CACHE_DIR / "whisper"
        model_dir.mkdir(parents=True, exist_ok=True)
        has_cuda = False
        if not force_cpu:
            try:
                has_cuda = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                has_cuda = False

        if has_cuda and os.name == "nt":
            import ctypes
            try:
                ctypes.CDLL("cublas64_12.dll")
            except OSError:
                has_cuda = False

        # Use accurate 'small' model on GPU (Kaggle/local GPU), 'base' locally, 'tiny' on CPU cloud if unset
        default_size = "small" if has_cuda else ("tiny" if os.environ.get("PORT") else "base")
        size = os.environ.get("WHISPER_MODEL", default_size)

        device = "cuda" if has_cuda else "cpu"
        compute_type = "float16" if has_cuda else "int8"
        cpu_threads = max(4, os.cpu_count() or 4)
        _WHISPER_IS_CUDA = has_cuda
        try:
            _WHISPER_MODEL = WhisperModel(
                size,
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads,
                download_root=str(model_dir),
            )
        except Exception:
            _WHISPER_IS_CUDA = False
            _WHISPER_MODEL = WhisperModel(
                "tiny",
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
                download_root=str(model_dir),
            )
    return _WHISPER_MODEL


class StartDubRequest(BaseModel):
    upload_id: str
    target_lang: str = "hi"
    voice_gender: str = "male"  # auto | male | female
    voice_engine: str = "edge"  # edge | stickman | chatterbox | kokoro | rvc | gemini
    narration_profile: str = "storytelling"  # storytelling | horror | drama | documentary | explainer | cinematic
    clone_voice_id: str = ""  # "" | "auto" | uploaded voice_id
    bg_mode: str = "keep"  # keep | remove
    burn_subtitles: bool = False
    audio_only: bool = False
    caption_blur: bool = False
    caption_blur_band: str = "bottom"  # bottom | wide | top
    bgm_preset: str = "none"
    bgm_volume: float = 0.22
    bgm_upload_id: str = ""
    expressive_dub: bool = True  # Voice-artist emotion & speaker frequency matching


_FAST_VENC_ARGS: Optional[List[str]] = None
_HAS_RUBBERBAND: Optional[bool] = None


def _has_rubberband() -> bool:
    """Detect whether the runtime FFmpeg build supports formant-preserving librubberband time-scaling."""
    global _HAS_RUBBERBAND
    if _HAS_RUBBERBAND is None:
        try:
            out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=6).stdout
            _HAS_RUBBERBAND = " rubberband " in out
        except Exception:
            _HAS_RUBBERBAND = False
    return _HAS_RUBBERBAND


def _get_fast_video_enc_args() -> List[str]:
    """Use NVENC GPU encoder when available on Kaggle/local NVIDIA GPUs, else multi-core ultrafast libx264."""
    global _FAST_VENC_ARGS
    if _FAST_VENC_ARGS is not None:
        return list(_FAST_VENC_ARGS)
    try:
        enc_out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=6).stdout
        if "h264_nvenc" in enc_out:
            test = subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1",
                    "-c:v", "h264_nvenc", "-preset", "p1", "-f", "null", "-",
                ],
                capture_output=True,
                timeout=8,
            )
            if test.returncode == 0:
                _FAST_VENC_ARGS = ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "24", "-pix_fmt", "yuv420p"]
                return list(_FAST_VENC_ARGS)
    except Exception:
        pass
    _FAST_VENC_ARGS = ["-c:v", "libx264", "-preset", "ultrafast", "-threads", "0", "-crf", "23", "-pix_fmt", "yuv420p"]
    return list(_FAST_VENC_ARGS)


def _caption_blur_filter(band: str) -> str:
    bands = {
        "bottom": (0.78, 0.20),
        "wide": (0.70, 0.28),
        "top": (0.02, 0.18),
    }
    y, h = bands.get(band, (0.78, 0.20))
    return (
        f"[0:v]split[m][c];"
        f"[c]crop=iw:max(16\\,trunc(ih*{h}/2)*2):0:trunc(ih*{y}/2)*2,avgblur=sizeX=16:sizeY=12[b];"
        f"[m][b]overlay=0:trunc(H*{y}/2)*2[vout]"
    )


def probe_media(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height,channels",
        "-of", "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout or "{}")
    duration = float(data.get("format", {}).get("duration") or 0)
    width, height, has_audio, has_video, audio_channels = 1280, 720, False, False, 1
    for s in data.get("streams", []):
        if s.get("codec_type") == "video":
            has_video = True
            width = int(s.get("width") or 1280)
            height = int(s.get("height") or 720)
        elif s.get("codec_type") == "audio":
            has_audio = True
            audio_channels = max(audio_channels, int(s.get("channels") or 1))
    return {
        "duration": duration,
        "width": width,
        "height": height,
        "has_audio": has_audio,
        "has_video": has_video,
        "channels": audio_channels,
    }


_NON_LATIN_LANGS = {"hi", "ur", "ta", "te", "bn", "mr", "ar", "ja", "ko", "zh"}

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def _contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def _google_lang_code(code: str) -> str:
    c = (code or "auto").strip().lower()
    if c == "zh":
        return "zh-CN"
    return c or "auto"


def merge_close_segments(segments: List[dict]) -> List[dict]:
    """Merge fragmented sub-sentence Whisper segments only across tiny micro-pauses so shot sync stays tight."""
    if len(segments) <= 1:
        return segments
    merged: List[dict] = [dict(segments[0])]
    for nxt in segments[1:]:
        prev = merged[-1]
        gap = nxt["start"] - prev["end"]
        comb_dur = nxt["end"] - prev["start"]
        prev_txt = prev["text"].rstrip()
        ends_sentence = prev_txt.endswith((".", "!", "?", "।", "。", "？", "！", "；"))
        if not ends_sentence and gap <= 0.14 and comb_dur <= 5.5 and (len(prev_txt) + len(nxt["text"])) <= 160:
            prev["end"] = nxt["end"]
            joiner = "" if (_contains_cjk(prev_txt[-1:]) and _contains_cjk(nxt["text"].lstrip()[:1])) else " "
            prev["text"] = f"{prev_txt}{joiner}{nxt['text'].lstrip()}".strip()
        else:
            merged.append(dict(nxt))
    return merged


def _needs_retranslation(orig: str, translated: str, target_lang: str) -> bool:
    orig_s = orig.strip()
    tr_s = translated.strip()
    if not tr_s:
        return True
    # Catch short & long identical/untranslated strings (especially compact Chinese sentences like '怎么可能')
    min_same_len = 2 if _contains_cjk(orig_s) else 6
    if target_lang != "en" and len(orig_s) >= min_same_len and tr_s.lower() == orig_s.lower():
        return True
    if target_lang == "en" and len(orig_s) >= 2 and _contains_cjk(orig_s) and _contains_cjk(tr_s):
        return True
    # Catch untranslated Chinese Hanzi in non-Hanzi target languages (hi/en/ko/es/fr/ar/etc.)
    if target_lang not in ("zh", "ja") and _contains_cjk(tr_s):
        cjk_cnt = len(_CJK_RE.findall(tr_s))
        if cjk_cnt >= 2 or (cjk_cnt >= 1 and len(tr_s) <= 8):
            return True
    if target_lang in _NON_LATIN_LANGS and len(orig_s) >= 12:
        latin_chars = sum(1 for ch in tr_s if "a" <= ch.lower() <= "z")
        alpha_chars = sum(1 for ch in tr_s if ch.isalpha())
        if alpha_chars >= 8 and (latin_chars / alpha_chars) > 0.72:
            return True
    return False


_VALID_EMOTIONS = set(narration_engine.ALL_EMOTIONS)


def _infer_line_emotion(orig: str, tr: str, seg: Optional[dict] = None, profile_id: str = "storytelling") -> str:
    """Infer one of 11 narration emotions using context, semantics, and acoustic speaker cues."""
    return narration_engine._infer_context_emotion(tr or orig, orig=orig, seg=seg, profile_id=profile_id)


def translate_segments_batch(
    segments: List[dict],
    target_lang: str,
    keys: List[str],
    profile_id: str = "storytelling",
    source_lang: str = "auto",
) -> List[str]:
    """Translate timed speech segments with contextual 11-emotion tagging & dubbing rhythm."""
    lang_name = LANG_CONFIG.get(target_lang, {}).get("name", "Hindi")
    texts = [s["text"].strip() for s in segments]
    if not texts:
        return []
    g_tl = _google_lang_code(target_lang)
    detected_sl = _google_lang_code(source_lang)

    def _google_translate_one(t: str, sl: str = "") -> str:
        base_sl = _google_lang_code(sl) if sl else (detected_sl if detected_sl != "auto" else "auto")
        # If text contains CJK Hanzi, never guess English as source language
        if _contains_cjk(t) and base_sl in ("en", "auto"):
            base_sl = "zh-CN"
        for attempt in range(3):
            try:
                src_lang = base_sl if attempt == 0 else ("auto" if base_sl != "auto" else ("zh-CN" if _contains_cjk(t) else "auto"))
                qs = urllib.parse.urlencode({"client": "gtx", "sl": src_lang, "tl": g_tl, "dt": "t", "q": t})
                req = urllib.request.Request(
                    f"https://translate.googleapis.com/translate_a/single?{qs}",
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                with urllib.request.urlopen(req, timeout=14) as resp:
                    arr = json.loads(resp.read().decode("utf-8"))
                translated = "".join(c[0] for c in arr[0] if c and c[0]).strip()
                if translated and not _needs_retranslation(t, translated, target_lang):
                    return translated
            except Exception:
                time.sleep(0.35 * (attempt + 1))
        return t

    def _google_translate_chunk(chunk_items: List[tuple]) -> tuple:
        chunk_texts = [t for _, t in chunk_items]
        with ThreadPoolExecutor(max_workers=5) as gpool:
            trs = list(gpool.map(_google_translate_one, chunk_texts))
        emos = [(_infer_line_emotion(t, tr, segments[orig_i], profile_id), False) for (orig_i, t), tr in zip(chunk_items, trs)]
        return trs, emos

    batch_size = 30
    indexed_texts = list(enumerate(texts))
    chunks = [indexed_texts[i : i + batch_size] for i in range(0, len(indexed_texts), batch_size)]
    dead_keys: set = set()
    emo_choices = ", ".join(narration_engine.ALL_EMOTIONS)

    def _translate_one_batch(batch_idx: int, chunk_items: List[tuple]) -> tuple:
        if keys:
            cps = 5.5 if target_lang in ("zh", "ja", "ko") else (13.0 if target_lang in ("hi", "mr", "bn", "ta", "te", "ur", "ar") else 14.5)
            indexed = {
                str(i): {
                    "dur": f"{max(0.4, float(segments[orig_i]['end']) - float(segments[orig_i]['start'])):.1f}s",
                    "max_chars": max(12, int(round(max(0.4, float(segments[orig_i]["end"]) - float(segments[orig_i]["start"])) * cps))),
                    "line": txt,
                }
                for i, (orig_i, txt) in enumerate(chunk_items)
            }
            prompt = (
                f"You are an expert voice-acting & YouTube narration director (profile: {profile_id}). "
                f"Read ALL numbered lines together to grasp the story context. For EVERY entry ('dur', 'max_chars', 'line'):\n"
                f"1. Translate EVERY line accurately from its original language (Chinese/English/Japanese/etc.) into spoken, conversational {lang_name} sounding vivid when told aloud, staying near or under 'max_chars' so pacing feels effortless.\n"
                f"2. Fix obvious transcription typos from context, keep natural breathing punctuation (, ... ? !), never add stage directions like [pause] or *sigh*, and NEVER leave ANY line or Chinese/source characters untranslated.\n"
                f"3. Tag each sentence's context emotion as ONE of: {emo_choices}.\n"
                f"Return ONLY a JSON object mapping \"0\"..\"{len(chunk_items) - 1}\" to {{\"text\": \"...\", \"emotion\": \"...\"}}:\n"
                + json.dumps(indexed, ensure_ascii=False)
            )
            body = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.25},
            }
            n_keys = len(keys)
            for offset in range(n_keys):
                key = keys[(batch_idx + offset) % n_keys]
                if key in dead_keys:
                    continue
                for g_model in (
                    "gemini-3.1-flash-lite-preview",
                    "gemini-flash-latest",
                    "gemini-3-flash-preview",
                ):
                    try:
                        req = urllib.request.Request(
                            f"https://generativelanguage.googleapis.com/v1beta/models/{g_model}:generateContent",
                            data=json.dumps(body).encode("utf-8"),
                            headers={"Content-Type": "application/json", "x-goog-api-key": key},
                        )
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            data = json.loads(resp.read().decode("utf-8"))
                        raw_txt = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                        if raw_txt.startswith("```"):
                            raw_txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_txt, flags=re.DOTALL).strip()
                        parsed = json.loads(raw_txt)
                        if isinstance(parsed, dict):
                            out_trs, out_emos = [], []
                            valid = True
                            for i, (orig_i, orig_t) in enumerate(chunk_items):
                                item = parsed.get(str(i))
                                if isinstance(item, dict):
                                    tval = str(item.get("text") or "").strip()
                                    eval_raw = str(item.get("emotion") or "").strip().lower()
                                else:
                                    tval = str(item or "").strip()
                                    eval_raw = ""
                                if not tval:
                                    valid = False
                                    break
                                norm_e = narration_engine.normalize_emotion(eval_raw, fallback="") if eval_raw else ""
                                from_ai = norm_e in _VALID_EMOTIONS
                                if not from_ai:
                                    norm_e = _infer_line_emotion(orig_t, tval, segments[orig_i], profile_id)
                                out_trs.append(narration_engine.clean_narration_text(tval, lang=target_lang))
                                out_emos.append((norm_e, from_ai))
                            if valid:
                                return out_trs, out_emos
                        elif isinstance(parsed, list) and len(parsed) == len(chunk_items):
                            out_trs = [narration_engine.clean_narration_text(str(x.get("text") if isinstance(x, dict) else x).strip() or orig, lang=target_lang) for x, (_, orig) in zip(parsed, chunk_items)]
                            out_emos = [(_infer_line_emotion(orig, tr, segments[orig_i], profile_id), False) for (orig_i, orig), tr in zip(chunk_items, out_trs)]
                            return out_trs, out_emos
                    except urllib.error.HTTPError as he:
                        if he.code in (401, 403):
                            dead_keys.add(key)
                            break
                        continue
                    except Exception:
                        continue
        return _google_translate_chunk(chunk_items)

    if len(chunks) == 1:
        results, emotions = _translate_one_batch(0, chunks[0])
    else:
        batch_results: Dict[int, tuple] = {}
        with ThreadPoolExecutor(max_workers=min(8, len(chunks))) as pool:
            futs = {pool.submit(_translate_one_batch, i, ch): i for i, ch in enumerate(chunks)}
            for fut in as_completed(futs):
                b_idx = futs[fut]
                batch_results[b_idx] = fut.result()

        results, emotions = [], []
        for i in range(len(chunks)):
            trs_i, emos_i = batch_results[i]
            results.extend(trs_i)
            emotions.extend(emos_i)

    # Verify every line was genuinely translated; retry any missed/untranslated lines
    missed_indices = [
        idx for idx, (orig, tr) in enumerate(zip(texts, results))
        if _needs_retranslation(orig, tr, target_lang)
    ]
    if missed_indices:
        missed_items = [(idx, texts[idx]) for idx in missed_indices]
        # Force individual Google Translate / retry so every single Chinese/foreign line gets translated cleanly
        retried_trs, retried_emos = _translate_one_batch(99, missed_items)
        for idx, cand, cemo in zip(missed_indices, retried_trs, retried_emos):
            if not _needs_retranslation(texts[idx], cand, target_lang):
                results[idx] = cand
                emotions[idx] = cemo
            else:
                gtr = _google_translate_one(texts[idx])
                if not _needs_retranslation(texts[idx], gtr, target_lang):
                    results[idx] = narration_engine.clean_narration_text(gtr, lang=target_lang)
                else:
                    # Strip lingering untranslated CJK spans cleanly if partial translation exists
                    cleaned_gtr = _CJK_RE.sub("", gtr).strip() if target_lang not in ("zh", "ja") else gtr
                    results[idx] = narration_engine.clean_narration_text(cleaned_gtr or gtr, lang=target_lang)
                emotions[idx] = (_infer_line_emotion(texts[idx], results[idx], segments[idx], profile_id), False)

    # Final safety guard: never send raw Chinese/CJK characters to non-CJK Edge Neural voices (prevents NoAudioReceived silent gaps)
    if target_lang not in ("zh", "ja"):
        for idx, tr in enumerate(results):
            if _contains_cjk(tr):
                gtr = _google_translate_one(texts[idx], sl="zh-CN")
                if gtr and not _contains_cjk(gtr):
                    results[idx] = narration_engine.clean_narration_text(gtr, lang=target_lang)
                else:
                    stripped = _CJK_RE.sub("", tr).strip()
                    if stripped:
                        results[idx] = stripped

    for seg, (emo, from_ai) in zip(segments, emotions):
        if seg.get("acoustic_emotion") == "whisper":
            seg["emotion"] = "whispering"
            seg["emotion_from_ai"] = False
        elif emo == "neutral" and seg.get("acoustic_emotion") in _VALID_EMOTIONS:
            seg["emotion"] = seg["acoustic_emotion"]
            seg["emotion_from_ai"] = False
        else:
            seg["emotion"] = narration_engine.normalize_emotion(emo)
            seg["emotion_from_ai"] = bool(from_ai)

    return results


def _voice_artist_af(seg: Optional[dict], base_sr: int = 48000, shift_pitch: bool = False, expressive: bool = True) -> str:
    """Delegate broadcast vocal mastering to narration_engine."""
    plan = (seg or {}).get("tts_plan") if seg else None
    if plan is None and seg:
        plan = narration_engine.compute_tts_plan(
            seg.get("translated") or seg.get("text") or "",
            seg.get("emotion", "neutral"),
            profile_id=seg.get("narration_profile", "storytelling"),
            seg=seg,
        )
    return narration_engine.build_broadcast_voice_af(plan, expressive=expressive)


def tts_gemini_segment(
    text: str,
    target_lang: str,
    gender: str,
    keys: List[str],
    key_idx_ref: List[int],
    out_wav: Path,
    seg: Optional[dict] = None,
    expressive: bool = True,
    dead_keys: Optional[set] = None,
    key_lock: Optional[threading.Lock] = None,
) -> bool:
    if not keys:
        return False
    if dead_keys is not None and len(dead_keys) >= len(keys):
        return False
    emo_norm = narration_engine.normalize_emotion((seg or {}).get("emotion", "neutral"))
    emo_dir = narration_engine._EMOTION_PARAMS.get(emo_norm, narration_engine._EMOTION_PARAMS["neutral"])["dir"]
    if gender == "female":
        voice_name = "Aoede" if emo_norm in ("sadness", "curiosity", "dramatic_emphasis") else ("Leda" if emo_norm == "whispering" else "Kore")
    else:
        voice_name = "Fenrir" if emo_norm in ("anger", "excitement", "surprise", "suspense") else ("Charon" if emo_norm in ("dramatic_emphasis", "sadness", "whispering", "fear", "seriousness") else "Puck")

    lang_name = LANG_CONFIG.get(target_lang, {}).get("name", "Hindi")
    if expressive and seg:
        f0 = float(seg.get("f0_hz") or (210.0 if gender == "female" else 125.0))
        reg = (
            "deep resonant baritone" if gender == "male" and f0 < 112
            else ("bright expressive male" if gender == "male" and f0 > 142
            else ("rich warm female alto" if gender == "female" and f0 < 195
            else ("bright clear female" if gender == "female" and f0 > 225 else "natural balanced")))
        )
        prompt = (
            f"Perform this line in {lang_name} as an elite professional voice-acting dubbing artist.\n"
            f"Acting mood: {emo_dir}.\n"
            f"Vocal pitch register: {reg}.\n"
            f"Match genuine human emotion, natural breaths, and dramatic timing — never read flatly.\n"
            f"Line: {narration_engine.clean_narration_text(text, lang=target_lang)}"
        )
    else:
        prompt = f"Read the line aloud in {lang_name} as a natural, clear video narrator:\n{text}"

    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}},
        },
    }

    af_chain = _voice_artist_af(seg, base_sr=24000, shift_pitch=False, expressive=expressive)
    tried = 0
    n_keys = len(keys)
    start_idx = key_idx_ref[0]
    max_tries = min(n_keys, 6)
    for offset in range(n_keys):
        if tried >= max_tries:
            # Avoid blocking a whole video if all keys are rate-limited; fall back to Edge Neural
            break
        k = keys[(start_idx + offset) % n_keys]
        if dead_keys is not None and k in dead_keys:
            continue
        tried += 1
        try:
            req = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": k},
            )
            with urllib.request.urlopen(req, timeout=26) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            pcm = b""
            for part in data["candidates"][0]["content"]["parts"]:
                if part.get("inlineData") and part["inlineData"].get("data"):
                    pcm = base64.b64decode(part["inlineData"]["data"])
                    break
            if pcm:
                if key_lock:
                    with key_lock:
                        key_idx_ref[0] = (start_idx + offset + 1) % n_keys
                else:
                    key_idx_ref[0] = (start_idx + offset + 1) % n_keys
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error",
                        "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
                        "-af", af_chain,
                        "-ar", "48000", "-ac", "2",
                        str(out_wav),
                    ],
                    input=pcm,
                    check=True,
                    timeout=25,
                )
                return out_wav.exists() and out_wav.stat().st_size > 100
        except urllib.error.HTTPError as he:
            # Only permanently blacklist invalid/no-free-tier keys (401/403/404), NOT rate-limits or slow timeouts
            if dead_keys is not None and he.code in (401, 403, 404):
                if key_lock:
                    with key_lock:
                        dead_keys.add(k)
                else:
                    dead_keys.add(k)
        except Exception:
            pass
        # Advance cursor past failed/timed-out key so subsequent segments start on healthy keys
        if key_lock:
            with key_lock:
                key_idx_ref[0] = (start_idx + offset + 1) % n_keys
        else:
            key_idx_ref[0] = (start_idx + offset + 1) % n_keys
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


def _write_silence_wav(out_wav: Path, dur_s: float = 0.35, sr: int = 48000) -> None:
    n_frames = max(1, int(round(max(0.1, dur_s) * sr)))
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00" * (n_frames * 4))


def tts_edge_segment(
    text: str,
    target_lang: str,
    gender: str,
    out_wav: Path,
    seg: Optional[dict] = None,
    expressive: bool = True,
    target_dur: Optional[float] = None,
    profile_id: str = "storytelling",
):
    cfg = LANG_CONFIG.get(target_lang, LANG_CONFIG["en"])
    voice = cfg["female"] if gender == "female" else cfg["male"]
    plan = (seg or {}).get("tts_plan") if seg else None
    if plan is None:
        plan = narration_engine.compute_tts_plan(
            text or "",
            (seg or {}).get("emotion", "neutral"),
            profile_id=profile_id or (seg or {}).get("narration_profile", "storytelling"),
            seg=seg,
            lang=target_lang,
        )
    narration_engine.synthesize_edge_segment(
        text,
        voice=voice,
        target_lang=target_lang,
        out_wav=out_wav,
        plan=plan,
        expressive=expressive,
        target_dur=target_dur,
    )


def _analyze_segment_acoustics_yin(pcm_bytes: bytes, sr: int) -> dict:
    """Measure speaker gender, median pitch (F0 Hz), pitch expressiveness (std), and RMS loudness."""
    out = {"gender": None, "f0_hz": None, "f0_spread": 16.0, "rms_db": -22.0}
    try:
        import numpy as np
    except ImportError:
        return out

    pcm = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if len(pcm) < 64:
        return out
    rms_all = float(np.sqrt(np.mean(pcm * pcm))) + 1e-8
    out["rms_db"] = 20.0 * float(np.log10(rms_all))

    frame_len = int(0.032 * sr)
    hop = int(0.016 * sr)
    min_lag = max(1, int(sr / 320.0))
    max_lag = int(sr / 75.0)
    if len(pcm) < frame_len + max_lag + 1:
        return out

    taus = np.arange(1, max_lag + 1, dtype=np.float32)
    f0s: List[float] = []

    for start in range(0, len(pcm) - frame_len - max_lag, hop):
        x = pcm[start : start + frame_len]
        rms = float(np.sqrt(np.mean(x * x)))
        if rms < 0.25 * rms_all:
            continue
        win_block = np.lib.stride_tricks.sliding_window_view(
            pcm[start + 1 : start + max_lag + frame_len], frame_len
        )
        diff = win_block - x
        d = np.einsum("ij,ij->i", diff, diff)
        cumsum = np.cumsum(d)
        cmndf = d * taus / np.maximum(cumsum, 1e-8)

        sub = cmndf[min_lag - 1 : max_lag]
        hits = np.where(sub < 0.18)[0]
        if len(hits) > 0:
            idx = int(hits[0]) + (min_lag - 1)
            while idx + 1 < max_lag and cmndf[idx + 1] < cmndf[idx]:
                idx += 1
        else:
            idx = int(np.argmin(sub)) + (min_lag - 1)
            if cmndf[idx] > 0.30:
                continue
        tau = idx + 1
        f0s.append(sr / float(tau))

    if len(f0s) >= 3:
        median_f0 = float(np.median(f0s))
        q75, q25 = float(np.percentile(f0s, 75)), float(np.percentile(f0s, 25))
        out["f0_hz"] = median_f0
        out["f0_spread"] = max(6.0, q75 - q25)
        out["gender"] = "female" if median_f0 >= 162.0 else "male"
    return out


def assign_segment_genders(wav_path: Path, segments: List[dict], voice_gender: str) -> None:
    """Profile each segment's speaker gender, fundamental frequency, loudness & pace from original audio."""
    forced = voice_gender in ("male", "female")
    last_gender = voice_gender if forced else "male"
    rms_list: List[float] = []

    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate() or 16000
            total_frames = wf.getnframes()
            sampwidth = wf.getsampwidth()
            nch = wf.getnchannels()

            for seg in segments:
                s_frame = max(0, min(total_frames, int(seg["start"] * sr)))
                e_frame = max(s_frame, min(total_frames, int(min(seg["end"], seg["start"] + 6.0) * sr)))
                n_frames = e_frame - s_frame
                ac = {"gender": None, "f0_hz": None, "f0_spread": 16.0, "rms_db": -22.0}
                if n_frames > int(0.15 * sr) and nch == 1 and sampwidth == 2:
                    wf.setpos(s_frame)
                    raw = wf.readframes(n_frames)
                    ac = _analyze_segment_acoustics_yin(raw, sr)

                if forced:
                    seg["gender"] = voice_gender
                elif ac["gender"]:
                    last_gender = ac["gender"]
                    seg["gender"] = ac["gender"]
                else:
                    seg["gender"] = last_gender

                seg["f0_hz"] = ac["f0_hz"]
                seg["f0_spread"] = round(ac["f0_spread"], 1)
                seg["rms_db"] = ac["rms_db"]
                rms_list.append(ac["rms_db"])
                seg_dur = max(0.35, float(seg["end"]) - float(seg["start"]))
                seg["pace_wps"] = round(len(seg.get("text", "").split()) / seg_dur, 2)
    except Exception:
        for seg in segments:
            seg["gender"] = voice_gender if forced else seg.get("gender", "male")

    # Compute relative energy (rel_db) vs video median speech volume & voice-frequency delta
    if rms_list:
        sorted_rms = sorted(rms_list)
        med_rms = sorted_rms[len(sorted_rms) // 2]
    else:
        med_rms = -22.0

    for seg in segments:
        rel_db = float(seg.get("rms_db", med_rms)) - med_rms
        seg["rel_db"] = round(max(-8.0, min(6.0, rel_db)), 2)
        base_f0 = 212.0 if seg["gender"] == "female" else 124.0
        f0 = seg.get("f0_hz")
        if f0:
            # Subtle speaker pitch matching (-6..+6 Hz) keeps neural synthesis natural without formant artifacts
            seg["pitch_delta_hz"] = max(-6, min(6, int(round((float(f0) - base_f0) * 0.20))))
        else:
            seg["pitch_delta_hz"] = 0

        if seg["rel_db"] <= -4.5:
            seg["acoustic_emotion"] = "whisper"
        elif seg["rel_db"] >= 2.8 or float(seg.get("f0_spread", 16.0)) >= 34.0:
            seg["acoustic_emotion"] = "excited"
        else:
            seg["acoustic_emotion"] = "neutral"


def write_duck_mask_wav(out_path: Path, total_frames: int, intervals_frames: List[tuple], sr: int = 48000) -> None:
    """Write a streaming stereo 1kHz sidechain gate WAV active during all speech intervals."""
    import math
    import struct

    if not intervals_frames:
        merged: List[tuple] = []
    else:
        sorted_iv = sorted((max(0, s), min(total_frames, e)) for s, e in intervals_frames if e > s)
        merged = []
        for s, e in sorted_iv:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

    # Pre-build a 1-second stereo 1kHz tone chunk (48 samples/cycle -> exact periodic chunk)
    tone_1s = bytearray()
    for i in range(sr):
        val = int(16000 * math.sin(2.0 * math.pi * 1000.0 * i / sr))
        tone_1s.extend(struct.pack("<hh", val, val))
    tone_bytes = bytes(tone_1s)
    silence_1s = b"\x00" * (sr * 4)

    def _write_span(wf, n_frames: int, active: bool):
        src = tone_bytes if active else silence_1s
        while n_frames > 0:
            take = min(n_frames, sr)
            wf.writeframes(src[: take * 4])
            n_frames -= take

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        cursor = 0
        for s, e in merged:
            if s > cursor:
                _write_span(wf, s - cursor, False)
                cursor = s
            if e > cursor:
                _write_span(wf, e - cursor, True)
                cursor = e
        if cursor < total_frames:
            _write_span(wf, total_frames - cursor, False)


def process_dub_job_sync(job_id: str, src_path: Path, req: StartDubRequest):
    job = JOBS[job_id]
    work_dir = TEMP_DIR / f"dub_{job_id}"
    work_dir.mkdir(parents=True, exist_ok=True)
    audio_only = bool(req.audio_only)
    out_filename = f"dubbed_{job_id}.m4a" if audio_only else f"dubbed_{job_id}.mp4"
    out_path = OUTPUTS_DIR / out_filename

    try:
        # Stage 1: Reading the sound
        job.update({"stage": 1, "progress": 10, "message": "Reading the sound of your video..."})
        meta = probe_media(src_path)
        duration = max(1.0, meta["duration"])
        if not meta["has_audio"]:
            raise RuntimeError("Uploaded video has no audio track to translate.")
        if not meta["has_video"]:
            audio_only = True
            out_filename = f"dubbed_{job_id}.m4a"
            out_path = OUTPUTS_DIR / out_filename

        src_wav_16k = work_dir / "src_16k.wav"
        ff_timeout = max(1800, int(duration * 2))
        stt_af = "highpass=f=70,lowpass=f=7600,dynaudnorm=f=150:g=15:p=0.9:m=12"
        if meta.get("channels", 1) >= 2:
            # Asymmetric stereo downmix prevents anti-phase cancellation on stereo/panned vocals
            stt_af = f"pan=mono|c0=0.65*c0+0.35*c1,{stt_af}"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src_path), "-vn", "-af", stt_af, "-ac", "1", "-ar", "16000", str(src_wav_16k)],
            check=True,
            timeout=ff_timeout,
        )
        job.update({"progress": 25, "duration": round(duration, 2)})

        # Stage 2: Listening and translating
        job.update({"stage": 2, "progress": 32, "message": "Listening to speech & transcribing..."})
        model = get_whisper_model()
        try:
            import numpy as np

            with wave.open(str(src_wav_16k), "rb") as wf_in:
                whisper_input = (
                    np.frombuffer(wf_in.readframes(wf_in.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                )
        except Exception:
            whisper_input = str(src_wav_16k)

        detected_src_lang = ["auto"]

        def _run_transcribe(mdl, vad: bool):
            beam = 2 if _WHISPER_IS_CUDA else 1
            raw_s, info = mdl.transcribe(
                whisper_input,
                beam_size=beam,
                best_of=1,
                word_timestamps=True,
                vad_filter=vad,
                vad_parameters={
                    "threshold": 0.24,
                    "min_speech_duration_ms": 90,
                    "min_silence_duration_ms": 260,
                    "speech_pad_ms": 140,
                } if vad else None,
                condition_on_previous_text=False,
                no_speech_threshold=0.88 if vad else 0.92,
                log_prob_threshold=-1.8,
                compression_ratio_threshold=2.8,
            )
            if getattr(info, "language", None):
                detected_src_lang[0] = str(info.language)
            out_segs = []
            last_ui_t = 0.0
            for s in raw_s:
                words = list(getattr(s, "words", None) or [])
                if words:
                    # Split at >=0.45s pauses inside a segment and snap [start, end] to exact spoken word edges
                    cur_words = [words[0]]
                    for w in words[1:]:
                        if (float(w.start) - float(cur_words[-1].end)) >= 0.45:
                            grp_txt = "".join(cw.word for cw in cur_words).strip()
                            if grp_txt:
                                out_segs.append({
                                    "start": float(cur_words[0].start),
                                    "end": float(cur_words[-1].end),
                                    "text": grp_txt,
                                })
                            cur_words = [w]
                        else:
                            cur_words.append(w)
                    grp_txt = "".join(cw.word for cw in cur_words).strip()
                    if grp_txt:
                        out_segs.append({
                            "start": float(cur_words[0].start),
                            "end": float(cur_words[-1].end),
                            "text": grp_txt,
                        })
                else:
                    txt = s.text.strip()
                    if txt:
                        out_segs.append({"start": float(s.start), "end": float(s.end), "text": txt})
                now_t = time.time()
                if now_t - last_ui_t >= 1.0:
                    last_ui_t = now_t
                    pct = 32 + min(15, int((float(s.end) / max(1.0, duration)) * 15))
                    cur_m, cur_s = divmod(int(s.end), 60)
                    tot_m, tot_s = divmod(int(duration), 60)
                    job.update({"progress": pct, "message": f"Listening to speech ({cur_m}:{cur_s:02d} / {tot_m}:{tot_s:02d})..."})
            return out_segs

        try:
            segments = _run_transcribe(model, vad=True)
        except Exception as stt_exc:
            if "cuda" in str(stt_exc).lower() or "cublas" in str(stt_exc).lower():
                model = get_whisper_model(force_cpu=True)
                segments = _run_transcribe(model, vad=True)
            else:
                raise

        if not segments:
            segments = _run_transcribe(model, vad=False)

        if not segments:
            raise RuntimeError("No spoken dialogue was detected in this video.")

        segments = merge_close_segments(segments)
        assign_segment_genders(src_wav_16k, segments, req.voice_gender)

        profile_id = narration_engine.normalize_profile(getattr(req, "narration_profile", "storytelling"))
        job.update({"progress": 48, "message": f"Translating & analyzing emotion for {len(segments)} line(s)..."})
        keys = get_gemini_keys()
        translated = translate_segments_batch(
            segments, req.target_lang, keys, profile_id=profile_id, source_lang=detected_src_lang[0],
        )
        plans = narration_engine.analyze_narration_script(
            translated,
            profile_id=profile_id,
            lang=req.target_lang,
            orig_lines=[s.get("text", "") for s in segments],
            segments_meta=segments,
        )
        for seg, tr, pl in zip(segments, translated, plans):
            seg["translated"] = pl["text"] or tr
            seg["emotion"] = pl["emotion"]
            seg["narration_profile"] = profile_id
            seg["tts_plan"] = pl
        job["segments"] = segments[:15]

        # Stage 3: Prepare optional Voice Cloning / Stickman / Human Narration engine
        engine = (req.voice_engine or "edge").strip().lower()
        clone_voice_id = (getattr(req, "clone_voice_id", "") or "").strip()
        clone_meta = voice_cloner.get_voice(clone_voice_id) if clone_voice_id and clone_voice_id != "auto" else None

        # Auto-pick matching engine if user uploaded & selected a custom voice without changing engine
        if clone_meta and engine in ("edge", "stickman"):
            engine = clone_meta.get("engine_hint") or engine

        auto_refs: Dict[str, Path] = {}
        custom_ref_wav: Optional[Path] = None
        custom_pt_path: Optional[Path] = None

        if clone_meta:
            vdir = Path(clone_meta["_dir"])
            if clone_meta.get("sample_file") and (vdir / clone_meta["sample_file"]).exists():
                custom_ref_wav = vdir / clone_meta["sample_file"]
            if clone_meta.get("kind") == "kokoro_pt" and (vdir / clone_meta.get("model_file", "")).exists():
                custom_pt_path = vdir / clone_meta["model_file"]

        if engine == "chatterbox":
            if req.target_lang not in voice_cloner.CHATTERBOX_LANGS:
                job.update({"stage": 3, "progress": 52, "message": f"Chatterbox cloning doesn't cover '{req.target_lang}' yet — using natural Edge Neural..."})
                engine = "edge"
            else:
                cb_ok = voice_cloner.ensure_chatterbox_installed(
                    progress_cb=lambda m: job.update({"stage": 3, "progress": 51, "message": m})
                )
                if cb_ok and custom_ref_wav is None:
                    job.update({"stage": 3, "progress": 53, "message": "Extracting speaker voices for auto-cloning..."})
                    auto_refs = voice_cloner.extract_auto_speaker_refs(src_wav_16k, segments, work_dir)
                elif not cb_ok:
                    job.update({"stage": 3, "progress": 52, "message": "Chatterbox unavailable on this runtime — using natural Edge Neural..."})
                    engine = "edge"

        use_seq_clone = engine in ("chatterbox", "kokoro", "rvc", "stickman")
        voice_workers = 1 if use_seq_clone else (12 if (engine == "gemini" and keys) else 24)
        mode_label = (
            "Stickman Narration" if engine == "stickman"
            else ("Voice Clone AI" if engine == "chatterbox"
            else ("Custom Model" if engine in ("kokoro", "rvc") else f"{voice_workers}x parallel"))
        )
        job.update({"stage": 3, "progress": 55, "message": f"Making the new dubbed voice ({mode_label})..."})
        key_idx_ref = [0]
        dead_tts_keys: set = set()
        tts_key_lock = threading.Lock()
        total_segs = len(segments)
        seg_results: Dict[int, tuple] = {}
        use_rubberband = _has_rubberband()

        def _wav_dur(wp: Path) -> float:
            try:
                with wave.open(str(wp), "rb") as w:
                    return w.getnframes() / float(w.getframerate() or 48000)
            except Exception:
                return 1.0

        def _atempo_chain(ratio: float) -> str:
            parts = []
            r = ratio
            while r > 2.0:
                parts.append("atempo=2.0")
                r /= 2.0
            while r < 0.5:
                parts.append("atempo=0.5")
                r /= 0.5
            parts.append(f"atempo={r:.4f}")
            return ",".join(parts)

        def _time_scale_filter(ratio: float) -> str:
            # Prefer librubberband with formant preservation for clean natural human timing without metallic grain
            if use_rubberband and 0.72 <= ratio <= 1.65:
                return f"rubberband=tempo={ratio:.4f}:formant=preserved:pitchq=quality"
            return _atempo_chain(ratio)

        def _synth_one(idx: int, seg: dict):
            seg_wav = work_dir / f"seg_{idx:03d}.wav"
            seg_gender = seg.get("gender", "male")
            expressive = bool(getattr(req, "expressive_dub", True))
            orig_dur = max(0.35, float(seg["end"]) - float(seg["start"]))
            hard_slot = max(0.30, (float(segments[idx + 1]["start"]) - float(seg["start"]) - 0.015) if idx + 1 < total_segs else (duration - float(seg["start"])))
            target_dur = min(orig_dur, hard_slot)

            done_tts = False
            if engine == "stickman":
                # Stickman signature: Kokoro (am_michael) for English, Indic Parler (Aman) on GPU for Hindi,
                # cleanly falling back to upgraded Human-Paced Edge Neural Studio (Madhur / Christopher).
                if req.target_lang == "en":
                    done_tts = voice_cloner.tts_kokoro_segment(
                        seg["translated"], req.target_lang, seg_gender, seg_wav, speed=1.0,
                    )
                elif req.target_lang in ("hi", "mr", "bn", "ta", "te", "ur"):
                    done_tts = voice_cloner.tts_indic_parler_segment(
                        seg["translated"], req.target_lang, seg_wav,
                        emotion=seg.get("emotion", "neutral"), speaker="Aman",
                    )
            elif engine == "chatterbox":
                ref_w = custom_ref_wav or auto_refs.get(seg_gender) or auto_refs.get("default")
                if ref_w:
                    done_tts = voice_cloner.tts_chatterbox_segment(
                        seg["translated"], req.target_lang, ref_w, seg_wav,
                        emotion=seg.get("emotion", "neutral"),
                    )
            elif engine == "kokoro":
                done_tts = voice_cloner.tts_kokoro_segment(
                    seg["translated"], req.target_lang, seg_gender, seg_wav, pt_path=custom_pt_path, speed=1.0,
                )
            elif engine == "rvc" and clone_meta:
                base_wav = work_dir / f"seg_{idx:03d}_rvcbase.wav"
                tts_edge_segment(
                    seg["translated"], req.target_lang, seg_gender, base_wav,
                    seg=seg, expressive=expressive, target_dur=target_dur, profile_id=profile_id,
                )
                done_tts = voice_cloner.convert_rvc_pth(base_wav, clone_meta, seg_wav)
                if not done_tts and custom_ref_wav and req.target_lang in voice_cloner.CHATTERBOX_LANGS:
                    done_tts = voice_cloner.tts_chatterbox_segment(
                        seg["translated"], req.target_lang, custom_ref_wav, seg_wav,
                        emotion=seg.get("emotion", "neutral"),
                    )
                if not done_tts and base_wav.exists():
                    base_wav.replace(seg_wav)
                    done_tts = True
                base_wav.unlink(missing_ok=True)
            elif engine == "gemini" and keys and len(dead_tts_keys) < len(keys):
                done_tts = tts_gemini_segment(
                    seg["translated"], req.target_lang, seg_gender, keys, key_idx_ref, seg_wav,
                    seg=seg, expressive=expressive, dead_keys=dead_tts_keys, key_lock=tts_key_lock,
                )

            if not done_tts:
                tts_edge_segment(
                    seg["translated"], req.target_lang, seg_gender, seg_wav,
                    seg=seg, expressive=expressive, target_dur=target_dur, profile_id=profile_id,
                )

            seg_dur = _wav_dur(seg_wav)

            # Match exact original spoken duration per segment cleanly using formant-preserving rubberband / light tempo
            if seg_dur > target_dur + 0.02:
                tempo = min(2.2, seg_dur / target_dur)
                fitted = work_dir / f"seg_{idx:03d}_fit.wav"
                fade_st = max(0.05, target_dur - 0.015)
                af = f"{_time_scale_filter(tempo)},atrim=0:{target_dur:.4f},afade=t=out:st={fade_st:.4f}:d=0.015"
                try:
                    subprocess.run(
                        ["ffmpeg", "-y", "-v", "error", "-threads", "1", "-i", str(seg_wav), "-af", af, "-ar", "48000", "-ac", "2", str(fitted)],
                        check=True,
                        timeout=30,
                    )
                    seg_wav = fitted
                except Exception:
                    fallback_af = f"{_atempo_chain(tempo)},atrim=0:{target_dur:.4f},afade=t=out:st={fade_st:.4f}:d=0.015"
                    subprocess.run(
                        ["ffmpeg", "-y", "-v", "error", "-threads", "1", "-i", str(seg_wav), "-af", fallback_af, "-ar", "48000", "-ac", "2", str(fitted)],
                        check=True,
                        timeout=30,
                    )
                    seg_wav = fitted
            elif seg_dur < target_dur - 0.06 and seg_dur > 0.25:
                tempo = max(0.88, seg_dur / target_dur)
                if tempo < 0.96:
                    fitted = work_dir / f"seg_{idx:03d}_fit.wav"
                    try:
                        subprocess.run(
                            ["ffmpeg", "-y", "-v", "error", "-threads", "1", "-i", str(seg_wav), "-af", _time_scale_filter(tempo), "-ar", "48000", "-ac", "2", str(fitted)],
                            check=True,
                            timeout=30,
                        )
                        seg_wav = fitted
                    except Exception:
                        pass
            return idx, float(seg["start"]), hard_slot, seg_wav

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=voice_workers) as pool:
            futs = [pool.submit(_synth_one, i, s) for i, s in enumerate(segments)]
            for fut in as_completed(futs):
                i, st, hslot, sw = fut.result()
                seg_results[i] = (st, hslot, sw)
                done_cnt += 1
                pct = 55 + int((done_cnt / total_segs) * 25)
                job.update({"progress": pct, "message": f"Making new voice ({done_cnt}/{total_segs})..."})

        seg_files = [seg_results[i] for i in range(total_segs)]

        # Stage 4: Zero-drift 48kHz PCM timeline locked to exact original segment start/end timestamps
        job.update({"stage": 4, "progress": 84, "message": "Locking voice timeline to video..."})
        voice_track = work_dir / "voice_full.wav"
        sr = 48000
        bytes_per_frame = 4  # stereo 16-bit
        cursor_frames = 0
        total_frames = max(1, int(round(duration * sr)))
        duck_intervals: List[tuple] = [
            (int(max(0.0, seg["start"] - 0.10) * sr), int(min(duration, seg["end"] + 0.12) * sr))
            for seg in segments
        ]

        with wave.open(str(voice_track), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)

            for st, hslot, fpath in seg_files:
                target_frame = min(total_frames, int(round(max(0.0, st) * sr)))
                if target_frame > cursor_frames:
                    gap_frames = target_frame - cursor_frames
                    wf.writeframes(b"\x00" * (gap_frames * bytes_per_frame))
                    cursor_frames = target_frame

                slot_end_frame = min(total_frames, int(round((max(0.0, st) + hslot) * sr)))
                max_seg_frames = max(0, slot_end_frame - cursor_frames)
                if max_seg_frames <= 0:
                    continue

                with wave.open(str(fpath), "rb") as sf_in:
                    pcm_data = sf_in.readframes(sf_in.getnframes())
                n_frames = len(pcm_data) // bytes_per_frame
                if n_frames > max_seg_frames:
                    pcm_data = pcm_data[: max_seg_frames * bytes_per_frame]
                    n_frames = max_seg_frames
                if n_frames > 0:
                    pcm_data = narration_engine._apply_micro_fades_pcm(pcm_data, sr=sr, fade_ms=10)
                    wf.writeframes(pcm_data)
                    duck_intervals.append((cursor_frames, cursor_frames + n_frames))
                    cursor_frames += n_frames

            if cursor_frames < total_frames:
                wf.writeframes(b"\x00" * ((total_frames - cursor_frames) * bytes_per_frame))

        final_audio = work_dir / "final_audio.wav"
        base_norm = "loudnorm=I=-14:TP=-1.5:LRA=11" if duration <= 180 else "alimiter=limit=0.95,volume=1.15"
        norm_af = f"{base_norm},apad=whole_dur={duration:.6f},atrim=0:{duration:.6f}"
        bgm_path = resolve_bgm_path(req.bgm_preset, req.bgm_upload_id)
        bgm_vol = max(0.05, min(0.55, float(req.bgm_volume or 0.22)))
        need_duck = (req.bg_mode == "keep") or (bgm_path is not None)

        if need_duck:
            duck_mask = work_dir / "duck_mask.wav"
            write_duck_mask_wav(duck_mask, max(total_frames, cursor_frames), duck_intervals, sr=sr)

        if bgm_path and req.bg_mode == "keep":
            orig_vol = 0.08  # Lower original BG softly when custom storytelling BGM is active
            bgm_fc = (
                f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"stereotools=mlev=0.02,"
                f"equalizer=f=350:t=q:w=1.0:g=-6,equalizer=f=1000:t=q:w=0.7:g=-10,equalizer=f=2400:t=q:w=0.8:g=-12,"
                f"lowpass=f=3800,highpass=f=90,volume={orig_vol:.3f},"
                f"apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}[bg];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo[vo_mix];"
                f"[2:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{duration:.3f},asplit=2[sc_bg][sc_bgm];"
                f"[3:a]aformat=sample_rates=48000:channel_layouts=stereo,highpass=f=60,volume={bgm_vol:.3f},atrim=0:{duration:.3f}[bgm_raw];"
                "[bg][sc_bg]sidechaincompress=threshold=0.01:ratio=20:attack=15:release=250[bg_d];"
                "[bgm_raw][sc_bgm]sidechaincompress=threshold=0.015:ratio=6:attack=35:release=450[bgm_d];"
                f"[bg_d][bgm_d][vo_mix]amix=inputs=3:duration=first:normalize=0,{norm_af}[aout]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(src_path), "-i", str(voice_track), "-i", str(duck_mask),
                    "-stream_loop", "-1", "-i", str(bgm_path),
                    "-filter_complex", bgm_fc, "-map", "[aout]",
                    "-ar", "48000", "-ac", "2", str(final_audio),
                ],
                check=True,
                timeout=ff_timeout,
            )
        elif bgm_path:
            bgm_fc = (
                f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo[vo_mix];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{duration:.3f}[sc];"
                f"[2:a]aformat=sample_rates=48000:channel_layouts=stereo,highpass=f=60,volume={bgm_vol:.3f},atrim=0:{duration:.3f}[bgm_raw];"
                "[bgm_raw][sc]sidechaincompress=threshold=0.015:ratio=6:attack=35:release=450[bgm_d];"
                f"[bgm_d][vo_mix]amix=inputs=2:duration=first:normalize=0,{norm_af}[aout]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(voice_track), "-i", str(duck_mask),
                    "-stream_loop", "-1", "-i", str(bgm_path),
                    "-filter_complex", bgm_fc, "-map", "[aout]",
                    "-ar", "48000", "-ac", "2", str(final_audio),
                ],
                check=True,
                timeout=ff_timeout,
            )
        elif req.bg_mode == "keep":
            # Strip center vocals, scoop vocal-presence band, and gate-duck all speech spans so original voices don't leak
            bg_filter = (
                f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,"
                f"stereotools=mlev=0.02,"
                f"equalizer=f=350:t=q:w=1.0:g=-6,equalizer=f=1000:t=q:w=0.7:g=-10,equalizer=f=2400:t=q:w=0.8:g=-12,"
                f"lowpass=f=3800,highpass=f=90,volume=0.14,"
                f"apad=whole_dur={duration:.3f},atrim=0:{duration:.3f}[bg];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo[vo_mix];"
                f"[2:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{duration:.3f}[sc];"
                "[bg][sc]sidechaincompress=threshold=0.01:ratio=20:attack=15:release=250[bg_d];"
                f"[bg_d][vo_mix]amix=inputs=2:duration=first:normalize=0,{norm_af}[aout]"
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(src_path), "-i", str(voice_track), "-i", str(duck_mask),
                    "-filter_complex", bg_filter, "-map", "[aout]",
                    "-ar", "48000", "-ac", "2", str(final_audio),
                ],
                check=True,
                timeout=ff_timeout,
            )
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(voice_track),
                    "-af", norm_af,
                    "-ar", "48000", "-ac", "2", str(final_audio),
                ],
                check=True,
                timeout=ff_timeout,
            )

        if audio_only:
            job.update({"progress": 94, "message": "Encoding fast dubbed audio..."})
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(final_audio),
                    "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart",
                    str(out_path),
                ],
                check=True,
                timeout=ff_timeout,
            )
        else:
            job.update({"progress": 94, "message": "Rendering final MP4..."})
            if req.caption_blur:
                blur_fc = _caption_blur_filter(req.caption_blur_band)
                mux_cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(src_path), "-i", str(final_audio),
                    "-filter_complex", blur_fc,
                    "-map", "[vout]", "-map", "1:a:0",
                    *_get_fast_video_enc_args(),
                    "-c:a", "aac", "-b:a", "192k",
                    "-shortest",
                ]
            else:
                mux_cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(src_path), "-i", str(final_audio),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest",
                ]
            if src_path.stat().st_size < 200 * 1024 * 1024:
                mux_cmd.extend(["-movflags", "+faststart"])
            mux_cmd.append(str(out_path))
            _run_ffmpeg_with_progress(
                mux_cmd,
                duration,
                ff_timeout,
                job=job,
                label="Rendering final MP4 (blurring & muxing)" if req.caption_blur else "Rendering final MP4",
                progress_key="progress",
                message_key="message",
                pct_start=88,
                pct_end=97,
            )

        size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
        job["output_path"] = str(out_path)
        job["all_segments"] = segments
        job["duration"] = duration

        job.update({"progress": 97, "message": "Generating YouTube title, description & tags..."})
        lang_name = LANG_CONFIG.get(req.target_lang, {}).get("name", "Hindi")
        orig_name = UPLOADS_META.get(req.upload_id, src_path.name)
        try:
            job["packaging"] = yt_packaging.generate_youtube_packaging(
                segments=segments,
                duration=duration,
                target_lang_name=lang_name,
                original_filename=orig_name,
                gemini_keys=keys,
                video_path=src_path,
            )
        except Exception:
            job["packaging"] = None

        job.update({
            "stage": 4,
            "status": "done",
            "progress": 100,
            "audio_only": audio_only,
            "caption_blur": bool(req.caption_blur),
            "caption_blur_band": req.caption_blur_band,
            "message": f"Dubbed {'audio' if audio_only else 'video'} ready! ({size_mb} MB)",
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


UPLOADS_PENDING: Dict[str, dict] = {}


def _finalize_uploaded_file(upload_id: str, safe_name: str, dest: Path) -> dict:
    if not dest.exists() or dest.stat().st_size < 1000:
        raise HTTPException(status_code=400, detail="Uploaded file was empty.")
    meta = probe_media(dest)
    UPLOADS_META[upload_id] = safe_name
    UPLOADS_PATHS[upload_id] = dest
    return {
        "upload_id": upload_id,
        "filename": safe_name,
        "file_path": str(dest),
        "duration": round(meta["duration"], 2),
        "size_mb": round(dest.stat().st_size / (1024 * 1024), 2),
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

    return _finalize_uploaded_file(upload_id, safe_name, dest)


@app.post("/api/dub/upload/init")
async def upload_init(request: Request):
    body = await request.json()
    safe_name = Path(body.get("filename") or "video.mp4").name
    ext = Path(safe_name).suffix.lower() or ".mp4"
    upload_id = uuid.uuid4().hex[:10]
    part_path = UPLOADS_DIR / f"{upload_id}{ext}.part"
    part_path.write_bytes(b"")
    UPLOADS_PENDING[upload_id] = {
        "filename": safe_name,
        "ext": ext,
        "part_path": part_path,
        "lock": asyncio.Lock(),
    }
    return {"upload_id": upload_id, "chunk_size": 4 * 1024 * 1024}


@app.post("/api/dub/upload/chunk")
async def upload_chunk(request: Request):
    upload_id = (request.headers.get("x-upload-id") or "").strip()
    offset = int(request.headers.get("x-chunk-offset") or "0")
    info = UPLOADS_PENDING.get(upload_id)
    if not info:
        raise HTTPException(status_code=404, detail="Upload session not found or expired.")
    part_path: Path = info["part_path"]
    if not part_path.exists():
        raise HTTPException(status_code=404, detail="Upload temp file missing.")

    payload = await request.body()
    async with info["lock"]:
        with open(part_path, "r+b") as f:
            f.seek(offset)
            f.write(payload)
    return {"ok": True, "offset": offset, "written": len(payload)}


@app.post("/api/dub/upload/finish")
async def upload_finish(request: Request):
    body = await request.json()
    upload_id = (body.get("upload_id") or "").strip()
    info = UPLOADS_PENDING.pop(upload_id, None)
    if not info:
        raise HTTPException(status_code=404, detail="Upload session not found.")
    part_path: Path = info["part_path"]
    dest = UPLOADS_DIR / f"{upload_id}{info['ext']}"
    if part_path.exists():
        part_path.replace(dest)
    return _finalize_uploaded_file(upload_id, info["filename"], dest)


@app.get("/api/bgm/list")
async def list_bgm_presets():
    return {"presets": BGM_PRESETS}


@app.post("/api/bgm/upload")
async def upload_custom_bgm(request: Request):
    raw_name = request.headers.get("X-File-Name", "custom_bgm.mp3")
    safe_ext = Path(urllib.parse.unquote(raw_name)).suffix.lower()
    if safe_ext not in (".mp3", ".wav", ".m4a", ".ogg", ".aac"):
        safe_ext = ".mp3"
    data = await request.body()
    if not data or len(data) < 512:
        raise HTTPException(status_code=400, detail="Empty audio file.")
    if len(data) > 40 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="BGM file must be under 40 MB.")
    bgm_uid = uuid.uuid4().hex[:10]
    dest = UPLOADS_DIR / f"bgm_{bgm_uid}{safe_ext}"
    dest.write_bytes(data)
    return {
        "bgm_upload_id": bgm_uid,
        "filename": Path(urllib.parse.unquote(raw_name)).name,
        "size_kb": round(len(data) / 1024, 1),
    }


@app.get("/media/bgm/{preset_id}")
async def stream_bgm_preset(preset_id: str):
    safe_id = Path(preset_id).stem
    path = resolve_bgm_path(safe_id)
    if not path or not path.exists():
        raise HTTPException(status_code=404, detail="BGM track not found")
    return FileResponse(path=str(path), media_type="audio/mpeg", headers={"Accept-Ranges": "bytes"})


@app.get("/api/voice/list")
async def list_cloned_voices():
    return {
        "voices": voice_cloner.list_voices(),
        "runtime": voice_cloner.check_clone_status(),
    }


@app.post("/api/voice/upload")
async def upload_cloned_voice(request: Request):
    raw_name = urllib.parse.unquote(request.headers.get("X-File-Name", "voice.wav"))
    voice_name = urllib.parse.unquote(request.headers.get("X-Voice-Name", "")).strip()
    gender_hint = request.headers.get("X-Voice-Gender", "auto").strip().lower()
    data = await request.body()
    if len(data) > 260 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Voice model/sample must be under 260 MB.")
    try:
        meta = voice_cloner.save_uploaded_voice(data, raw_name, name=voice_name, gender_hint=gender_hint)
        return meta
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not save voice: {exc}")


@app.delete("/api/voice/{voice_id}")
async def delete_cloned_voice(voice_id: str):
    if not voice_cloner.delete_voice(voice_id):
        raise HTTPException(status_code=404, detail="Saved voice not found.")
    return {"ok": True}


@app.get("/api/narration/profiles")
async def get_narration_profiles():
    return {
        "profiles": narration_engine.list_profiles(),
        "emotions": list(narration_engine.ALL_EMOTIONS),
    }


@app.post("/api/narration/synthesize")
async def synthesize_narration_script_endpoint(request: Request):
    """Synthesize a standalone multi-sentence YouTube narration script with 11-emotion human phrasing."""
    body = await request.json()
    script = (body.get("script") or "").strip()
    if not script:
        raise HTTPException(status_code=400, detail="Script text is required.")
    target_lang = (body.get("target_lang") or "hi").strip().lower()
    gender = "female" if body.get("voice_gender") == "female" else "male"
    profile_id = narration_engine.normalize_profile(body.get("narration_profile", "storytelling"))
    expressive = bool(body.get("expressive_dub", True))
    cfg = LANG_CONFIG.get(target_lang, LANG_CONFIG["en"])
    voice = cfg["female"] if gender == "female" else cfg["male"]
    nar_id = uuid.uuid4().hex[:10]
    out_wav = OUTPUTS_DIR / f"narration_{nar_id}.wav"
    res = narration_engine.synthesize_narration_script(
        script, voice=voice, target_lang=target_lang, out_wav=out_wav, profile_id=profile_id, expressive=expressive,
    )
    res["download_url"] = f"/api/dub/download/narration_{nar_id}.wav"
    return res


@app.post("/api/dub/local")
async def load_local_video(request: Request):
    """Instant 0-second load for local video files on disk without browser upload."""
    body = await request.json()
    p = Path((body.get("file_path") or "").strip().strip('"'))
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail="Local video file not found.")
    upload_id = uuid.uuid4().hex[:10]
    meta = probe_media(p)
    UPLOADS_META[upload_id] = p.name
    UPLOADS_PATHS[upload_id] = p
    return {
        "upload_id": upload_id,
        "filename": p.name,
        "file_path": str(p),
        "duration": round(meta["duration"], 2),
        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
    }


@app.post("/api/dub/start")
async def start_dub(req: StartDubRequest):
    src_path = UPLOADS_PATHS.get(req.upload_id)
    if not src_path or not src_path.exists():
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
        "filename": UPLOADS_META.get(req.upload_id, src_path.name),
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


@app.post("/api/dub/jobs/{job_id}/youtube")
async def regenerate_youtube_packaging(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    segments = job.get("all_segments") or job.get("segments") or []
    if not segments:
        raise HTTPException(status_code=400, detail="Transcript segments not available yet.")
    lang_name = LANG_CONFIG.get(job.get("target_lang", "hi"), {}).get("name", "Hindi")
    duration = float(job.get("duration") or 60.0)
    orig_name = job.get("filename") or "video.mp4"
    loop = asyncio.get_running_loop()
    vid_p = Path(job.get("output_path") or "")
    pkg = await loop.run_in_executor(
        None,
        lambda: yt_packaging.generate_youtube_packaging(
            segments=segments,
            duration=duration,
            target_lang_name=lang_name,
            original_filename=orig_name,
            gemini_keys=get_gemini_keys(),
            video_path=vid_p if vid_p.exists() else None,
        ),
    )
    job["packaging"] = pkg
    return pkg


@app.get("/api/session")
async def session_info():
    is_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists())
    expires_at = float(os.environ.get("SESSION_EXPIRES_AT") or 0)
    remaining_s = max(0, int(expires_at - time.time())) if expires_at > 0 else None
    return {
        "ok": True,
        "uptime_s": int(time.time() - SERVER_START_TIME),
        "is_kaggle": is_kaggle,
        "remaining_s": remaining_s,
    }


@app.post("/api/dub/jobs/{job_id}/attach-video")
async def attach_job_video(job_id: str, request: Request):
    """Attach a browser-remuxed MP4 (uploaded via chunked endpoints) to an audio-only job for editing/YouTube upload."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    body = await request.json()
    upload_id = (body.get("upload_id") or "").strip()
    src_path = UPLOADS_PATHS.get(upload_id)
    if not src_path or not src_path.exists():
        matches = list(UPLOADS_DIR.glob(f"{upload_id}.*"))
        if not matches:
            raise HTTPException(status_code=404, detail="Uploaded video file not found.")
        src_path = matches[0]

    meta = probe_media(src_path)
    if not meta.get("has_video"):
        raise HTTPException(status_code=400, detail="Attached file has no video track.")

    out_filename = f"attached_{job_id}_{uuid.uuid4().hex[:5]}.mp4"
    out_path = OUTPUTS_DIR / out_filename
    src_path.replace(out_path)
    UPLOADS_PATHS[upload_id] = out_path
    size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
    job.update({
        "output_path": str(out_path),
        "audio_only": False,
        "download_url": f"/media/dub/{out_filename}",
        "size_mb": size_mb,
    })
    return {"ok": True, "download_url": job["download_url"], "size_mb": size_mb}


class BlurBox(BaseModel):
    x: float
    y: float
    w: float
    h: float
    strength: int = 18


class CropRect(BaseModel):
    x: float
    y: float
    w: float
    h: float


class VideoEditRequest(BaseModel):
    crop: Optional[CropRect] = None
    blur_boxes: List[BlurBox] = []
    async_edit: bool = False


def _run_ffmpeg_with_progress(
    cmd: List[str],
    duration: float,
    timeout_s: int,
    job: Optional[dict] = None,
    label: str = "Rendering",
    progress_key: str = "edit_progress",
    message_key: str = "edit_message",
    pct_start: int = 2,
    pct_end: int = 99,
) -> None:
    """Run FFmpeg with -progress pipe:1 so the UI displays live encode percentage."""
    if job is None or duration <= 0:
        subprocess.run(cmd, check=True, timeout=timeout_s)
        return
    p_cmd = cmd[:-1] + ["-progress", "pipe:1", "-nostats", cmd[-1]]
    job.update({progress_key: pct_start, message_key: f"{label}... 0%"})
    proc = subprocess.Popen(p_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    start_t = time.time()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if time.time() - start_t > timeout_s:
                proc.kill()
                raise RuntimeError("Video render timed out.")
            line = line.strip()
            if line.startswith("out_time_us="):
                try:
                    us = int(line.split("=", 1)[1])
                    raw_pct = max(0, min(99, int((us / (duration * 1_000_000.0)) * 100)))
                    mapped = pct_start + int((raw_pct / 100.0) * max(1, pct_end - pct_start))
                    job.update({progress_key: mapped, message_key: f"{label}... {raw_pct}%"})
                except Exception:
                    pass
        ret = proc.wait(timeout=15)
        if ret != 0:
            err = (proc.stderr.read() if proc.stderr else "")[-300:]
            raise RuntimeError(err or f"FFmpeg exited with code {ret}")
        job.update({progress_key: pct_end, message_key: f"{label}... 100%"})
    finally:
        if proc.poll() is None:
            proc.kill()


def _apply_video_edit_sync(in_path: Path, out_path: Path, req: VideoEditRequest, job: Optional[dict] = None) -> dict:
    meta = probe_media(in_path)
    if not meta.get("has_video"):
        raise RuntimeError("No video track available to crop or blur.")
    vw = max(16, int(meta["width"]))
    vh = max(16, int(meta["height"]))

    filters = []
    cur = "0:v"

    for idx, b in enumerate(req.blur_boxes[:12]):
        bx = max(0, min(vw - 8, int(round(max(0.0, min(1.0, b.x)) * vw)) // 2 * 2))
        by = max(0, min(vh - 8, int(round(max(0.0, min(1.0, b.y)) * vh)) // 2 * 2))
        bw = max(8, min(vw - bx, int(round(max(0.01, min(1.0, b.w)) * vw)) // 2 * 2))
        bh = max(8, min(vh - by, int(round(max(0.01, min(1.0, b.h)) * vh)) // 2 * 2))
        sz = max(6, min(28, int(b.strength or 16)))
        m_lbl = f"m{idx}"
        c_lbl = f"c{idx}"
        b_lbl = f"b{idx}"
        out_lbl = f"v{idx}"
        filters.append(f"[{cur}]split[{m_lbl}][{c_lbl}]")
        filters.append(f"[{c_lbl}]crop={bw}:{bh}:{bx}:{by},avgblur=sizeX={sz}:sizeY={max(6, sz - 2)}[{b_lbl}]")
        filters.append(f"[{m_lbl}][{b_lbl}]overlay={bx}:{by}[{out_lbl}]")
        cur = out_lbl

    if req.crop is not None:
        cx = max(0, min(vw - 16, int(round(max(0.0, min(1.0, req.crop.x)) * vw)) // 2 * 2))
        cy = max(0, min(vh - 16, int(round(max(0.0, min(1.0, req.crop.y)) * vh)) // 2 * 2))
        cw = max(16, min(vw - cx, int(round(max(0.05, min(1.0, req.crop.w)) * vw)) // 2 * 2))
        ch = max(16, min(vh - cy, int(round(max(0.05, min(1.0, req.crop.h)) * vh)) // 2 * 2))
        filters.append(f"[{cur}]crop={cw}:{ch}:{cx}:{cy}[vout]")
        cur = "vout"

    if not filters:
        raise RuntimeError("Select a crop area or add at least one blur box.")

    fc = ";".join(filters)
    ff_timeout = max(1800, int(max(10.0, meta["duration"]) * 3))
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(in_path),
        "-filter_complex", fc,
        "-map", f"[{cur}]",
        "-map", "0:a:0?",
        *_get_fast_video_enc_args(),
        "-c:a", "copy",
    ]
    if in_path.stat().st_size < 200 * 1024 * 1024:
        cmd.extend(["-movflags", "+faststart"])
    cmd.append(str(out_path))
    _run_ffmpeg_with_progress(cmd, float(meta["duration"]), ff_timeout, job=job, label="Applying blur/crop on server")
    return {"size_mb": round(out_path.stat().st_size / (1024 * 1024), 2)}


@app.post("/api/dub/jobs/{job_id}/edit")
async def edit_job_video(job_id: str, req: VideoEditRequest):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    in_path = Path(job.get("output_path") or "")
    if not in_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found on server.")

    out_filename = f"edited_{job_id}_{uuid.uuid4().hex[:5]}.mp4"
    out_path = OUTPUTS_DIR / out_filename
    loop = asyncio.get_running_loop()

    def _run_edit():
        try:
            res = _apply_video_edit_sync(in_path, out_path, req, job)
            job.update({
                "output_path": str(out_path),
                "download_url": f"/media/dub/{out_filename}",
                "size_mb": res["size_mb"],
                "edit_status": "done",
                "edit_progress": 100,
                "edit_download_url": f"/media/dub/{out_filename}",
                "edit_size_mb": res["size_mb"],
                "edit_error": "",
            })
            return res
        except Exception as exc:
            job.update({
                "edit_status": "error",
                "edit_error": str(exc),
                "edit_message": f"Edit failed: {exc}",
            })
            raise

    if req.async_edit:
        job.update({
            "edit_status": "processing",
            "edit_progress": 1,
            "edit_message": "Starting blur/crop on server... 0%",
            "edit_error": "",
        })
        loop.run_in_executor(None, _run_edit)
        return {"ok": True, "async_edit": True, "edit_status": "processing"}

    try:
        res = await loop.run_in_executor(None, _run_edit)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Edit failed: {exc}")

    return {"ok": True, "download_url": job["download_url"], "size_mb": res["size_mb"]}


class ThumbnailGenRequest(BaseModel):
    prompt: str = ""
    thumb_text: str = ""
    frame_b64: str = ""
    mode: str = "ai"  # ai | frame
    title: str = ""


@app.post("/api/dub/jobs/{job_id}/thumbnail")
async def generate_job_thumbnail(job_id: str, req: ThumbnailGenRequest):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    pkg = job.get("packaging") or {}
    prompt = (req.prompt or pkg.get("thumb_prompt") or pkg.get("title") or "High contrast YouTube thumbnail").strip()
    thumb_text = (req.thumb_text or pkg.get("thumb_text") or "WATCH NOW").strip()
    out_base = OUTPUTS_DIR / f"thumb_{job_id}_{uuid.uuid4().hex[:4]}"
    vid_path = Path(job.get("output_path") or "")
    duration = float(job.get("duration") or 0.0)
    story_hint = " | ".join((s.get("text") or "").strip() for s in (job.get("all_segments") or [])[:16])[:700]

    loop = asyncio.get_running_loop()
    res = await loop.run_in_executor(
        None,
        lambda: yt_packaging.generate_thumbnail_image(
            prompt=prompt,
            thumb_text=thumb_text,
            gemini_keys=get_gemini_keys(),
            out_path=out_base,
            video_path=vid_path if vid_path.exists() else None,
            duration=duration,
            frame_b64=req.frame_b64,
            story_hint=story_hint,
            title_hint=req.title or pkg.get("title") or "",
            mode=req.mode,
        ),
    )
    thumb_path: Path = res["path"]
    thumb_url = f"/media/thumb/{thumb_path.name}"
    job["thumbnail_path"] = str(thumb_path)
    job["thumbnail_url"] = thumb_url
    return {
        "thumbnail_url": thumb_url,
        "source": res["source"],
        "prompt_used": res.get("prompt_used", prompt),
        "warning": res["warning"],
    }


@app.get("/media/thumb/{filename}")
async def media_thumb(filename: str):
    safe_name = Path(filename).name
    path = OUTPUTS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return FileResponse(path=str(path), media_type=mime)


class YouTubeConfigRequest(BaseModel):
    client_id: str = ""
    client_secret: str = ""


class YouTubeUploadRequest(BaseModel):
    job_id: str
    title: str = ""
    description: str = ""
    tags: str = ""
    privacy_status: str = "private"
    publish_at: str = ""
    async_upload: bool = False


FIXED_LOCAL_REDIRECT = "http://127.0.0.1:8001/api/youtube/oauth2callback"


def _public_callback_url(request: Request, use_fixed: bool = False) -> str:
    if use_fixed:
        return FIXED_LOCAL_REDIRECT
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip()
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip()
    if host:
        return f"{proto}://{host}/api/youtube/oauth2callback"
    return str(request.url_for("youtube_oauth_callback"))


@app.get("/api/youtube/status")
async def youtube_status(request: Request):
    st = youtube_uploader.get_yt_status()
    st["redirect_uri"] = _public_callback_url(request)
    st["fixed_redirect_uri"] = FIXED_LOCAL_REDIRECT
    return st


@app.post("/api/youtube/config")
async def youtube_config(req: YouTubeConfigRequest):
    if not req.client_id.strip() or not req.client_secret.strip():
        raise HTTPException(status_code=400, detail="Client ID and Client Secret are required.")
    youtube_uploader.save_yt_config(req.client_id, req.client_secret)
    return {"ok": True, "message": "Google OAuth credentials saved."}


@app.get("/api/youtube/auth-url")
async def youtube_auth_url(request: Request, use_fixed: int = 0):
    try:
        cb = _public_callback_url(request, use_fixed=bool(use_fixed))
        url = youtube_uploader.build_yt_auth_url(cb)
        return {"auth_url": url, "redirect_uri": cb}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class YouTubeCompleteRequest(BaseModel):
    code: str = ""
    state: str = ""
    callback_url: str = ""
    redirect_uri: str = ""


@app.post("/api/youtube/complete")
async def youtube_complete_oauth(request: Request, req: YouTubeCompleteRequest):
    code = req.code.strip()
    state = req.state.strip()
    redirect_uri = req.redirect_uri.strip()
    if req.callback_url.strip():
        parsed = urllib.parse.urlparse(req.callback_url.strip())
        qs = urllib.parse.parse_qs(parsed.query)
        code = (qs.get("code") or [code])[0]
        state = (qs.get("state") or [state])[0]
        if parsed.scheme and parsed.netloc:
            redirect_uri = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    if not code:
        raise HTTPException(status_code=400, detail="Paste the full URL from the browser address bar (missing ?code=...).")
    try:
        res = youtube_uploader.finish_yt_oauth(code, redirect_uri or FIXED_LOCAL_REDIRECT, state=state)
        return {"ok": True, "channel_title": res.get("channel_title", "Connected")}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not complete YouTube login: {exc}")


@app.get("/api/youtube/oauth2callback", name="youtube_oauth_callback", response_class=HTMLResponse)
async def youtube_oauth_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    if error or not code:
        return HTMLResponse(
            f"<h3>YouTube connection cancelled</h3><p>{error or 'Missing auth code'}</p><script>window.close();</script>",
            status_code=400,
        )
    try:
        res = youtube_uploader.finish_yt_oauth(code, _public_callback_url(request), state=state)
        ch = res.get("channel_title", "Connected")
        return HTMLResponse(
            f"<html><body style='font-family:sans-serif;padding:24px;'>"
            f"<h2>Connected to YouTube: {ch}</h2>"
            f"<p>You can close this window and return to Video Language Dubbing Studio.</p>"
            f"<script>if(window.opener){{window.opener.postMessage({{ytConnected:true,ytOAuthCode:{json.dumps(code)},ytOAuthState:{json.dumps(state)},channel:{json.dumps(ch)}}},'*');}}setTimeout(()=>window.close(),1200);</script>"
            f"</body></html>"
        )
    except Exception as exc:
        # Relay code + state back to a remote opener (e.g. Kaggle tab using fixed 127.0.0.1 redirect) or allow manual paste
        full_url = str(request.url)
        return HTMLResponse(
            f"<html><body style='font-family:sans-serif;padding:24px;max-width:640px;'>"
            f"<h2>Authorization Code Ready</h2>"
            f"<p>Sending code back to Video Language Dubbing Studio... If this tab does not close automatically, copy the URL below and paste it into <strong>YouTube Setup</strong>:</p>"
            f"<input type='text' readonly value={json.dumps(full_url)} style='width:100%;padding:8px;font-family:monospace;' onclick='this.select()' />"
            f"<p style='color:#666;font-size:12px;margin-top:12px;'>Local note: {exc}</p>"
            f"<script>if(window.opener){{window.opener.postMessage({{ytOAuthCode:{json.dumps(code)},ytOAuthState:{json.dumps(state)},ytCallbackUrl:{json.dumps(full_url)}}},'*');setTimeout(()=>window.close(),1000);}}</script>"
            f"</body></html>"
        )


@app.post("/api/youtube/disconnect")
async def youtube_disconnect():
    youtube_uploader.disconnect_yt()
    return {"ok": True}


@app.post("/api/youtube/upload")
async def youtube_upload(req: YouTubeUploadRequest):
    job = JOBS.get(req.job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    vid_path = Path(job.get("output_path") or "")
    if not vid_path.exists() or vid_path.suffix.lower() not in (".mp4", ".mov", ".mkv", ".webm"):
        raise HTTPException(
            status_code=400,
            detail="Full MP4 is not on server yet (Fast Audio-Only mode was used). Wait for auto-upload of the muxed MP4 first.",
        )

    pkg = job.get("packaging") or {}
    title = (req.title or pkg.get("title") or job.get("filename") or "Dubbed Video").strip()
    desc = (req.description or pkg.get("description") or "").strip()
    tags_raw = req.tags or ",".join(pkg.get("tags") or [])
    tags = [t.strip() for t in tags_raw.split(",") if t.strip()][:15]
    thumb_path = Path(job["thumbnail_path"]) if job.get("thumbnail_path") else None
    pub_at = req.publish_at.strip() or None

    loop = asyncio.get_running_loop()

    def _run_yt():
        try:
            def _on_prog(pct: int):
                job.update({"yt_upload_progress": pct, "yt_upload_message": f"Uploading to YouTube... {pct}%"})

            yt_res = youtube_uploader.upload_dubbed_to_youtube(
                video_path=vid_path,
                title=title,
                description=desc,
                tags=tags,
                privacy_status=req.privacy_status,
                publish_at_iso=pub_at,
                thumbnail_path=thumb_path if (thumb_path and thumb_path.exists()) else None,
                progress_cb=_on_prog,
            )
            job.update({
                "youtube_upload": yt_res,
                "yt_upload_status": "done",
                "yt_upload_progress": 100,
                "yt_upload_message": "Uploaded to YouTube ✓",
                "yt_upload_error": "",
            })
            return yt_res
        except Exception as exc:
            msg = str(exc)
            if "accessNotConfigured" in msg or "has not been used in project" in msg:
                m_proj = re.search(r"project[= ](\d+)", msg)
                pid = m_proj.group(1) if m_proj else "your Cloud project"
                msg = (
                    f"YouTube Data API v3 is disabled in Google Cloud project {pid}. "
                    f"Open console.cloud.google.com, select project {pid}, enable 'YouTube Data API v3', wait 1 min, and retry."
                )
            job.update({
                "yt_upload_status": "error",
                "yt_upload_error": msg,
                "yt_upload_message": msg,
            })
            if not req.async_upload:
                raise

    if req.async_upload:
        job.update({
            "yt_upload_status": "processing",
            "yt_upload_progress": 1,
            "yt_upload_message": "Starting YouTube upload... 1%",
            "yt_upload_error": "",
        })
        loop.run_in_executor(None, _run_yt)
        return {"ok": True, "async_upload": True, "yt_upload_status": "processing"}

    try:
        return await loop.run_in_executor(None, _run_yt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"YouTube upload failed: {job.get('yt_upload_error') or exc}")


@app.get("/media/dub/{filename}")
async def media_dub(filename: str, request: Request, download: int = 0):
    safe_name = Path(filename).name
    path = OUTPUTS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dubbed file not found")

    headers = {"Accept-Ranges": "bytes"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'
    media_type = "audio/mp4" if path.suffix.lower() == ".m4a" else "video/mp4"
    return FileResponse(path=str(path), media_type=media_type, headers=headers)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8001"))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    uvicorn.run(app, host=host, port=port)
