import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import wave
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
TEMP_DIR = BASE_DIR / "temp"
VOICES_DIR = CACHE_DIR / "voices"
HF_CACHE_DIR = CACHE_DIR / "hf_cache"
TORCH_CACHE_DIR = CACHE_DIR / "torch_cache"
PIP_CACHE_DIR = CACHE_DIR / "pip_cache"

for _d in (VOICES_DIR, HF_CACHE_DIR, TORCH_CACHE_DIR, PIP_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _configure_cache_env() -> None:
    """Keep all HuggingFace / PyTorch / Pip downloads on D: drive (CACHE_DIR)."""
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR)
    os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)
    os.environ["PIP_CACHE_DIR"] = str(PIP_CACHE_DIR)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


_configure_cache_env()

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm"}
CHATTERBOX_LANGS = {"en", "hi", "es", "fr", "de", "ja", "ko", "ar", "pt", "zh"}
KOKORO_LANG_CODES = {
    "en": "a",
    "hi": "h",
    "es": "e",
    "fr": "f",
    "ja": "j",
    "pt": "p",
    "zh": "z",
}
KOKORO_DEFAULTS = {
    "en": {"female": "af_heart", "male": "am_michael"},
    "hi": {"female": "hf_alpha", "male": "hm_omega"},
    "es": {"female": "ef_dora", "male": "em_alex"},
    "fr": {"female": "ff_siwis", "male": "ff_siwis"},
    "ja": {"female": "jf_alpha", "male": "jm_kumo"},
    "pt": {"female": "pf_dora", "male": "pm_alex"},
    "zh": {"female": "zf_xiaobei", "male": "zm_yunjian"},
}

_CHATTERBOX_LOCK = threading.Lock()
_CHATTERBOX_MODEL = None
_CHATTERBOX_MONO = None
_KOKORO_LOCK = threading.Lock()
_KOKORO_PIPELINES: Dict[str, object] = {}
_PARLER_LOCK = threading.Lock()
_PARLER_BUNDLE = None


def _wav_duration(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            return wf.getnframes() / float(wf.getframerate() or 24000)
    except Exception:
        return 0.0


def _sanitize_audio_sample(src_path: Path, dest_wav: Path, max_secs: float = 18.0) -> float:
    """Trim silence, denoise gently, loudness-normalize, and export 24kHz mono PCM WAV."""
    af = (
        "highpass=f=75,"
        "silenceremove=start_periods=1:start_threshold=-45dB,"
        "areverse,silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB,areverse,"
        f"atrim=0:{max_secs:.2f},"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-threads", "1",
            "-i", str(src_path),
            "-vn", "-af", af,
            "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
            str(dest_wav),
        ],
        check=True,
        timeout=60,
    )
    return _wav_duration(dest_wav)


def save_uploaded_voice(
    raw_bytes: bytes,
    filename: str,
    name: str = "",
    gender_hint: str = "auto",
) -> dict:
    """Save an uploaded voice sample (.wav/.mp3/.m4a) or custom model (.pt/.pth/.zip)."""
    if not raw_bytes or len(raw_bytes) < 256:
        raise ValueError("Uploaded voice file is empty or too small.")

    clean_orig = Path(filename or "voice.wav").name
    ext = Path(clean_orig).suffix.lower()
    if ext not in AUDIO_EXTS | {".pt", ".pth", ".zip"}:
        raise ValueError("Upload a voice audio sample (.wav/.mp3/.m4a) or voice model (.pt/.pth/.zip).")

    voice_id = uuid.uuid4().hex[:10]
    vdir = VOICES_DIR / voice_id
    vdir.mkdir(parents=True, exist_ok=True)
    display_name = (name or "").strip() or Path(clean_orig).stem[:40] or f"Voice {voice_id[:4]}"
    display_name = re.sub(r"\s+", " ", display_name).strip()
    gender = gender_hint if gender_hint in ("male", "female") else "auto"

    meta: dict = {
        "voice_id": voice_id,
        "name": display_name,
        "filename": clean_orig,
        "gender": gender,
        "created_at": time.time(),
    }

    if ext in AUDIO_EXTS:
        raw_path = vdir / f"raw{ext}"
        sample_wav = vdir / "sample.wav"
        raw_path.write_bytes(raw_bytes)
        dur = _sanitize_audio_sample(raw_path, sample_wav)
        raw_path.unlink(missing_ok=True)
        if dur < 1.5:
            for p in vdir.glob("*"):
                p.unlink(missing_ok=True)
            vdir.rmdir()
            raise ValueError("Voice sample must contain at least 1.5 seconds of clear speech (5-15s recommended).")
        meta.update({
            "kind": "sample",
            "sample_file": "sample.wav",
            "duration_s": round(dur, 2),
            "engine_hint": "chatterbox",
            "ready_note": f"Zero-shot voice clone ready ({dur:.1f}s clean reference)",
        })
    elif ext == ".pt":
        pt_path = vdir / "voice.pt"
        pt_path.write_bytes(raw_bytes)
        meta.update({
            "kind": "kokoro_pt",
            "model_file": "voice.pt",
            "duration_s": 0.0,
            "engine_hint": "kokoro",
            "ready_note": "Custom Kokoro voice tensor (.pt) ready",
        })
    elif ext == ".pth":
        pth_path = vdir / "voice.pth"
        pth_path.write_bytes(raw_bytes)
        meta.update({
            "kind": "rvc_pth",
            "model_file": "voice.pth",
            "duration_s": 0.0,
            "engine_hint": "rvc",
            "ready_note": "RVC .pth voice model saved",
        })
    else:
        # ZIP bundle: may contain .pth, .index, .pt, or reference .wav/.mp3 sample
        zip_path = vdir / "bundle.zip"
        zip_path.write_bytes(raw_bytes)
        found_pth = False
        found_pt = False
        found_sample = False
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                mext = Path(member.filename).suffix.lower()
                data = zf.read(member.filename)
                if mext == ".pth" and not found_pth:
                    (vdir / "voice.pth").write_bytes(data)
                    found_pth = True
                elif mext == ".index":
                    (vdir / "voice.index").write_bytes(data)
                elif mext == ".pt" and not found_pt:
                    (vdir / "voice.pt").write_bytes(data)
                    found_pt = True
                elif mext in AUDIO_EXTS and not found_sample:
                    tmp_s = vdir / f"raw{mext}"
                    tmp_s.write_bytes(data)
                    dur = _sanitize_audio_sample(tmp_s, vdir / "sample.wav")
                    tmp_s.unlink(missing_ok=True)
                    if dur >= 1.5:
                        found_sample = True
                        meta["duration_s"] = round(dur, 2)
                        meta["sample_file"] = "sample.wav"
        zip_path.unlink(missing_ok=True)
        if not (found_pth or found_pt or found_sample):
            for p in vdir.glob("*"):
                p.unlink(missing_ok=True)
            vdir.rmdir()
            raise ValueError("ZIP file did not contain a valid .pth/.pt voice model or audio sample.")
        if found_pth:
            meta.update({
                "kind": "rvc_pth",
                "model_file": "voice.pth",
                "index_file": "voice.index" if (vdir / "voice.index").exists() else "",
                "engine_hint": "rvc",
                "ready_note": "RVC voice bundle (.pth) ready" + (" + reference sample" if found_sample else ""),
            })
        elif found_pt:
            meta.update({
                "kind": "kokoro_pt",
                "model_file": "voice.pt",
                "engine_hint": "kokoro",
                "ready_note": "Custom Kokoro voice (.pt) ready",
            })
        else:
            meta.update({
                "kind": "sample",
                "engine_hint": "chatterbox",
                "ready_note": f"Voice clone reference ready ({meta.get('duration_s', 0):.1f}s)",
            })

    (VOICES_DIR / f"{voice_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def list_voices() -> List[dict]:
    voices: List[dict] = []
    for jp in sorted(VOICES_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("voice_id"):
                voices.append(meta)
        except Exception:
            continue
    return voices


def get_voice(voice_id: str) -> Optional[dict]:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", (voice_id or "").strip())
    if not safe_id:
        return None
    jp = VOICES_DIR / f"{safe_id}.json"
    if not jp.exists():
        return None
    try:
        meta = json.loads(jp.read_text(encoding="utf-8"))
        meta["_dir"] = str(VOICES_DIR / safe_id)
        return meta
    except Exception:
        return None


def delete_voice(voice_id: str) -> bool:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", (voice_id or "").strip())
    if not safe_id:
        return False
    jp = VOICES_DIR / f"{safe_id}.json"
    vdir = VOICES_DIR / safe_id
    existed = jp.exists() or vdir.exists()
    jp.unlink(missing_ok=True)
    if vdir.exists():
        for p in vdir.glob("*"):
            p.unlink(missing_ok=True)
        vdir.rmdir()
    return existed


def extract_auto_speaker_refs(src_wav_16k: Path, segments: List[dict], out_dir: Path) -> Dict[str, Path]:
    """Extract clean 6-12s speaker reference WAVs per detected gender from the source video audio."""
    refs: Dict[str, Path] = {}
    if not src_wav_16k.exists() or not segments:
        return refs

    by_gender: Dict[str, List[dict]] = {"male": [], "female": []}
    for s in segments:
        g = s.get("gender", "male")
        dur = max(0.0, float(s.get("end", 0.0)) - float(s.get("start", 0.0)))
        if dur >= 1.2 and float(s.get("rel_db", -20.0)) >= -4.5:
            by_gender.setdefault(g, []).append(s)

    for g, segs in by_gender.items():
        if not segs:
            continue
        # Rank longest + clearest segments first so cloning hears stable vocal timbre
        ranked = sorted(
            segs,
            key=lambda x: min(10.0, float(x["end"]) - float(x["start"])) + max(-4.0, float(x.get("rel_db", 0.0))) * 0.4,
            reverse=True,
        )
        chosen = []
        acc_dur = 0.0
        for s in ranked:
            d = min(10.0, float(s["end"]) - float(s["start"]))
            chosen.append(s)
            acc_dur += d
            if acc_dur >= 9.0 or len(chosen) >= 3:
                break

        part_wavs: List[Path] = []
        for idx, s in enumerate(chosen):
            st = max(0.0, float(s["start"]))
            dur = min(10.0, max(1.0, float(s["end"]) - st))
            pw = out_dir / f"autoclone_{g}_{idx}.wav"
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-threads", "1",
                        "-ss", f"{st:.3f}", "-t", f"{dur:.3f}",
                        "-i", str(src_wav_16k),
                        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
                        str(pw),
                    ],
                    check=True,
                    timeout=15,
                )
                if _wav_duration(pw) >= 0.8:
                    part_wavs.append(pw)
            except Exception:
                continue

        if part_wavs:
            final_ref = out_dir / f"ref_{g}.wav"
            if len(part_wavs) == 1:
                _sanitize_audio_sample(part_wavs[0], final_ref, max_secs=14.0)
            else:
                list_txt = out_dir / f"ref_{g}_list.txt"
                list_txt.write_text(
                    "\n".join(f"file '{p.as_posix()}'" for p in part_wavs),
                    encoding="utf-8",
                )
                merged = out_dir / f"ref_{g}_merged.wav"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", str(list_txt), "-c", "copy", str(merged),
                    ],
                    check=True,
                    timeout=20,
                )
                _sanitize_audio_sample(merged, final_ref, max_secs=14.0)
                merged.unlink(missing_ok=True)
                list_txt.unlink(missing_ok=True)
            for pw in part_wavs:
                pw.unlink(missing_ok=True)
            if _wav_duration(final_ref) >= 1.5:
                refs[g] = final_ref
                refs.setdefault("default", final_ref)
    return refs


def check_clone_status() -> dict:
    has_cb = bool(importlib.util.find_spec("chatterbox"))
    has_kokoro = bool(importlib.util.find_spec("kokoro"))
    has_rvc = bool(importlib.util.find_spec("rvc_python"))
    cuda = False
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
    except Exception:
        pass
    return {
        "chatterbox_ready": has_cb,
        "kokoro_ready": has_kokoro,
        "rvc_ready": has_rvc,
        "cuda_available": cuda,
    }


def ensure_chatterbox_installed(progress_cb: Optional[Callable[[str], None]] = None) -> bool:
    """Install chatterbox-tts cleanly on demand with caches pinned to CACHE_DIR (D: drive)."""
    if importlib.util.find_spec("chatterbox"):
        return True
    _configure_cache_env()
    if progress_cb:
        progress_cb("Installing Chatterbox AI voice-cloning engine (first-time setup on D: drive)...")
    try:
        env = os.environ.copy()
        env["PIP_CACHE_DIR"] = str(PIP_CACHE_DIR)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-input", "chatterbox-tts"],
            env=env,
            check=True,
            timeout=600,
        )
        return bool(importlib.util.find_spec("chatterbox"))
    except Exception:
        return False


def _get_chatterbox_model(multilingual: bool = True):
    global _CHATTERBOX_MODEL, _CHATTERBOX_MONO
    _configure_cache_env()
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if multilingual:
        if _CHATTERBOX_MODEL is None:
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            _CHATTERBOX_MODEL = ChatterboxMultilingualTTS.from_pretrained(device=device)
        return _CHATTERBOX_MODEL
    if _CHATTERBOX_MONO is None:
        from chatterbox.tts import ChatterboxTTS
        _CHATTERBOX_MONO = ChatterboxTTS.from_pretrained(device=device)
    return _CHATTERBOX_MONO


def tts_chatterbox_segment(
    text: str,
    target_lang: str,
    ref_wav_path: Path,
    out_wav: Path,
    emotion: str = "neutral",
) -> bool:
    """Zero-shot voice cloning using ResembleAI Chatterbox Multilingual."""
    clean_text = (text or "").strip()
    if not any(ch.isalnum() for ch in clean_text) or not ref_wav_path or not ref_wav_path.exists():
        return False
    if target_lang not in CHATTERBOX_LANGS:
        return False

    exag_map = {
        "neutral": (0.50, 0.50),
        "dramatic": (0.62, 0.45),
        "excited": (0.72, 0.42),
        "tense": (0.60, 0.48),
        "angry": (0.75, 0.40),
        "sad": (0.40, 0.58),
        "whisper": (0.32, 0.62),
        "hopeful": (0.55, 0.50),
    }
    exag, cfg_w = exag_map.get(emotion, (0.50, 0.50))

    try:
        import soundfile as sf
        import torch

        with _CHATTERBOX_LOCK:
            use_mtl = target_lang != "en"
            model = _get_chatterbox_model(multilingual=use_mtl)
            with torch.inference_mode():
                if use_mtl:
                    wav_tensor = model.generate(
                        clean_text,
                        language_id=target_lang,
                        audio_prompt_path=str(ref_wav_path),
                        exaggeration=exag,
                        cfg_weight=cfg_w,
                    )
                else:
                    wav_tensor = model.generate(
                        clean_text,
                        audio_prompt_path=str(ref_wav_path),
                        exaggeration=exag,
                        cfg_weight=cfg_w,
                    )
            sr = int(getattr(model, "sr", 24000))

        audio_np = wav_tensor.squeeze().detach().cpu().numpy()
        raw_wav = out_wav.with_name(f"{out_wav.stem}_cbraw.wav")
        sf.write(str(raw_wav), audio_np, sr, subtype="PCM_16")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-threads", "1",
                "-i", str(raw_wav),
                "-af", "highpass=f=75,silenceremove=start_periods=1:start_threshold=-48dB,areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-48dB,areverse",
                "-ar", "48000", "-ac", "2",
                str(out_wav),
            ],
            check=True,
            timeout=25,
        )
        raw_wav.unlink(missing_ok=True)
        return out_wav.exists() and out_wav.stat().st_size > 200
    except Exception:
        return False


def tts_kokoro_segment(
    text: str,
    target_lang: str,
    gender: str,
    out_wav: Path,
    pt_path: Optional[Path] = None,
    speed: float = 1.0,
) -> bool:
    """Fast local neural TTS via Kokoro-82M or a user-uploaded custom .pt voice tensor."""
    lcode = KOKORO_LANG_CODES.get(target_lang)
    clean_text = (text or "").strip()
    if not lcode or not any(ch.isalnum() for ch in clean_text):
        return False
    _configure_cache_env()
    try:
        import numpy as np
        import soundfile as sf
        import torch
        from kokoro import KPipeline

        voice_arg = str(pt_path) if (pt_path and pt_path.exists()) else KOKORO_DEFAULTS[target_lang].get(gender, "am_michael")
        with _KOKORO_LOCK:
            pipe = _KOKORO_PIPELINES.get(lcode)
            if pipe is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                pipe = KPipeline(lang_code=lcode, device=device)
                _KOKORO_PIPELINES[lcode] = pipe
            chunks = []
            for _, _, audio in pipe(clean_text, voice=voice_arg, speed=max(0.75, min(1.35, float(speed)))):
                if audio is not None and len(audio) > 0:
                    chunks.append(audio)
        if not chunks:
            return False
        full_np = np.concatenate(chunks)
        raw_wav = out_wav.with_name(f"{out_wav.stem}_kraw.wav")
        sf.write(str(raw_wav), full_np, 24000, subtype="PCM_16")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-threads", "1",
                "-i", str(raw_wav),
                "-af", (
                    "highpass=f=75,"
                    "silenceremove=start_periods=1:start_threshold=-50dB,"
                    "areverse,silenceremove=start_periods=1:start_duration=0.025:start_threshold=-50dB,areverse,"
                    "volume=6dB,acompressor=threshold=-18dB:ratio=1.6:attack=15:release=140:makeup=1.2,alimiter=limit=0.95"
                ),
                "-ar", "48000", "-ac", "2",
                str(out_wav),
            ],
            check=True,
            timeout=25,
        )
        raw_wav.unlink(missing_ok=True)
        return out_wav.exists() and out_wav.stat().st_size > 200
    except Exception:
        return False


def tts_indic_parler_segment(
    text: str,
    target_lang: str,
    out_wav: Path,
    emotion: str = "neutral",
    speaker: str = "Aman",
) -> bool:
    """Stickman Hindi signature narrator via Indic Parler-TTS on GPU when parler_tts is installed."""
    if target_lang not in ("hi", "mr", "bn", "ta", "te", "ur"):
        return False
    clean_text = (text or "").strip()
    if not any(ch.isalnum() for ch in clean_text):
        return False
    if not importlib.util.find_spec("parler_tts"):
        return False
    _configure_cache_env()
    global _PARLER_BUNDLE
    try:
        import soundfile as sf
        import torch

        if not torch.cuda.is_available():
            return False

        emo_prompts = {
            "excitement": f"{speaker} speaks in an upbeat, lively, energetic tone with clear studio clarity.",
            "sadness": f"{speaker} speaks in a soft, gentle, poignant tone with expressive warmth and clear audio.",
            "fear": f"{speaker} speaks in a quiet, uneasy, tense tone with careful pauses and crisp audio.",
            "suspense": f"{speaker} speaks slowly in an atmospheric, suspenseful storytelling tone with studio clarity.",
            "anger": f"{speaker} speaks in a firm, intense, serious tone with commanding clarity.",
            "surprise": f"{speaker} speaks with sudden wonder and disbelief in a natural conversational tone.",
            "whispering": f"{speaker} speaks in a very soft, hushed, close conversational tone with clear audio.",
            "dramatic_emphasis": f"{speaker} speaks in a deep, measured, dramatic storytelling tone with natural pauses.",
        }
        desc = emo_prompts.get(
            emotion,
            f"{speaker} speaks in a relaxed, warm, conversational storytelling tone with varied natural intonation and clear studio clarity.",
        )

        with _PARLER_LOCK:
            if _PARLER_BUNDLE is None:
                from parler_tts import ParlerTTSForConditionalGeneration
                from transformers import AutoTokenizer

                model_id = "ai4bharat/indic-parler-tts"
                tok = AutoTokenizer.from_pretrained(model_id)
                desc_tok = AutoTokenizer.from_pretrained(model_id)
                mdl = ParlerTTSForConditionalGeneration.from_pretrained(model_id).to("cuda")
                _PARLER_BUNDLE = (mdl, tok, desc_tok)

            mdl, tok, desc_tok = _PARLER_BUNDLE
            torch.manual_seed(11)
            inp = desc_tok(desc, return_tensors="pt").to("cuda")
            prm = tok(clean_text, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                gen = mdl.generate(
                    input_ids=inp.input_ids,
                    attention_mask=inp.attention_mask,
                    prompt_input_ids=prm.input_ids,
                    prompt_attention_mask=prm.attention_mask,
                )
            audio_np = gen.cpu().numpy().squeeze()
            sr = int(mdl.config.sampling_rate)

        raw_wav = out_wav.with_name(f"{out_wav.stem}_ipraw.wav")
        sf.write(str(raw_wav), audio_np, sr, subtype="PCM_16")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-threads", "1",
                "-i", str(raw_wav),
                "-af", "highpass=f=75,silenceremove=start_periods=1:start_threshold=-48dB,areverse,silenceremove=start_periods=1:start_duration=0.025:start_threshold=-48dB,areverse",
                "-ar", "48000", "-ac", "2", str(out_wav),
            ],
            check=True,
            timeout=25,
        )
        raw_wav.unlink(missing_ok=True)
        return out_wav.exists() and out_wav.stat().st_size > 200
    except Exception:
        return False


def convert_rvc_pth(src_wav: Path, voice_meta: dict, out_wav: Path, pitch_shift: int = 0) -> bool:
    """Convert synthesized speech using an uploaded RVC .pth (+ optional .index) model when rvc_python is present."""
    if not voice_meta or voice_meta.get("kind") != "rvc_pth":
        return False
    vdir = Path(voice_meta.get("_dir", ""))
    pth = vdir / voice_meta.get("model_file", "voice.pth")
    if not pth.exists():
        return False
    idx_file = vdir / voice_meta.get("index_file", "") if voice_meta.get("index_file") else None
    if not importlib.util.find_spec("rvc_python"):
        return False
    _configure_cache_env()
    try:
        import torch
        from rvc_python.infer import RVCInference

        device = "cuda:0" if torch.cuda.is_available() else "cpu:0"
        rvc = RVCInference(device=device)
        rvc.load_model(
            str(pth),
            index_path=str(idx_file) if (idx_file and idx_file.exists()) else "",
        )
        rvc.set_params(f0up_key=int(pitch_shift), f0method="rmvpe" if torch.cuda.is_available() else "pm", index_rate=0.65)
        tmp_out = out_wav.with_name(f"{out_wav.stem}_rvc.wav")
        rvc.infer_file(str(src_wav), str(tmp_out))
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-threads", "1", "-i", str(tmp_out), "-ar", "48000", "-ac", "2", str(out_wav)],
            check=True,
            timeout=25,
        )
        tmp_out.unlink(missing_ok=True)
        return out_wav.exists() and out_wav.stat().st_size > 200
    except Exception:
        return False
