import asyncio
import hashlib
import re
import subprocess
import time
import urllib.parse
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ALL_EMOTIONS: Tuple[str, ...] = (
    "neutral",
    "excitement",
    "sadness",
    "fear",
    "suspense",
    "anger",
    "surprise",
    "curiosity",
    "whispering",
    "seriousness",
    "dramatic_emphasis",
)

EMOTION_ALIASES: Dict[str, str] = {
    "neutral": "neutral",
    "excitement": "excitement",
    "excited": "excitement",
    "sadness": "sadness",
    "sad": "sadness",
    "fear": "fear",
    "scared": "fear",
    "suspense": "suspense",
    "tense": "suspense",
    "tension": "suspense",
    "anger": "anger",
    "angry": "anger",
    "surprise": "surprise",
    "shock": "surprise",
    "curiosity": "curiosity",
    "curious": "curiosity",
    "hopeful": "curiosity",
    "whispering": "whispering",
    "whisper": "whispering",
    "seriousness": "seriousness",
    "serious": "seriousness",
    "dramatic_emphasis": "dramatic_emphasis",
    "dramatic": "dramatic_emphasis",
}

# Emotion prosody offsets kept intentionally subtle & natural so Edge Neural never sounds distorted or cartoonish.
_EMOTION_PARAMS: Dict[str, dict] = {
    "neutral":           {"rate": 0,  "pitch": 0,  "vol": 0,   "gain_db": 0.0,  "pre_ms": 140, "post_ms": 200, "dir": "natural, relaxed, conversational storyteller"},
    "excitement":        {"rate": 6,  "pitch": 3,  "vol": 4,   "gain_db": 0.9,  "pre_ms": 110, "post_ms": 180, "dir": "bright, energetic, lively enthusiasm"},
    "sadness":           {"rate": -6, "pitch": -3, "vol": -6,  "gain_db": -1.3, "pre_ms": 220, "post_ms": 340, "dir": "soft, gentle, poignant sadness"},
    "fear":              {"rate": -3, "pitch": 1,  "vol": -4,  "gain_db": -0.7, "pre_ms": 240, "post_ms": 310, "dir": "uneasy, vulnerable, quiet apprehension"},
    "suspense":          {"rate": -7, "pitch": -2, "vol": -4,  "gain_db": -0.4, "pre_ms": 280, "post_ms": 360, "dir": "slow, atmospheric, held-breath suspense"},
    "anger":             {"rate": 4,  "pitch": -2, "vol": 5,   "gain_db": 1.1,  "pre_ms": 120, "post_ms": 210, "dir": "firm, sharp, intense conviction"},
    "surprise":          {"rate": 4,  "pitch": 3,  "vol": 3,   "gain_db": 0.8,  "pre_ms": 180, "post_ms": 260, "dir": "wide-eyed, sudden realization and disbelief"},
    "curiosity":         {"rate": 1,  "pitch": 2,  "vol": 0,   "gain_db": 0.2,  "pre_ms": 150, "post_ms": 250, "dir": "inquiring, thoughtful, upward-leaning wonder"},
    "whispering":        {"rate": -8, "pitch": -2, "vol": -12, "gain_db": -2.4, "pre_ms": 260, "post_ms": 330, "dir": "intimate, hushed, close-mic quiet voice"},
    "seriousness":       {"rate": -4, "pitch": -3, "vol": 0,   "gain_db": 0.2,  "pre_ms": 200, "post_ms": 280, "dir": "grounded, steady, authoritative gravity"},
    "dramatic_emphasis": {"rate": -5, "pitch": -2, "vol": 2,   "gain_db": 0.7,  "pre_ms": 260, "post_ms": 380, "dir": "measured, weighty, impactful emphasis"},
}

NARRATION_PROFILES: Dict[str, dict] = {
    "storytelling": {
        "id": "storytelling",
        "name": "Storytelling (Engaging & Natural)",
        "desc": "Warm conversational storyteller cadence with smooth breath pauses and subtle emotion shifts.",
        "base_rate": -1,
        "base_pitch": -1,
        "emo_scale": 0.85,
        "pause_scale": 1.0,
        "variation": True,
        "default_emotion": "neutral",
    },
    "horror": {
        "id": "horror",
        "name": "Horror (Slow & Atmospheric)",
        "desc": "Unsettling slow pacing, hushed quieter drops, and lingering pauses before scary reveals.",
        "base_rate": -7,
        "base_pitch": -3,
        "emo_scale": 0.90,
        "pause_scale": 1.40,
        "variation": True,
        "default_emotion": "suspense",
    },
    "drama": {
        "id": "drama",
        "name": "Drama (Expressive Story)",
        "desc": "Rich emotional contrast across heartbreak, tension, anger, and revelation beats.",
        "base_rate": -2,
        "base_pitch": -1,
        "emo_scale": 1.0,
        "pause_scale": 1.20,
        "variation": True,
        "default_emotion": "neutral",
    },
    "documentary": {
        "id": "documentary",
        "name": "Documentary (Clear & Authoritative)",
        "desc": "Steady, grounded broadcast delivery with restrained pitch movement and crisp diction.",
        "base_rate": -3,
        "base_pitch": -2,
        "emo_scale": 0.65,
        "pause_scale": 1.08,
        "variation": False,
        "default_emotion": "seriousness",
    },
    "explainer": {
        "id": "explainer",
        "name": "Explainer (Friendly & Energetic)",
        "desc": "Clear, curious, slightly brisk YouTube explainer rhythm built for high audience retention.",
        "base_rate": 3,
        "base_pitch": 1,
        "emo_scale": 0.80,
        "pause_scale": 0.88,
        "variation": True,
        "default_emotion": "curiosity",
    },
    "cinematic": {
        "id": "cinematic",
        "name": "Cinematic (Dramatic Pacing)",
        "desc": "Measured, weighty trailer-style phrasing with deliberate emphasis and revelation pauses.",
        "base_rate": -5,
        "base_pitch": -2,
        "emo_scale": 0.95,
        "pause_scale": 1.30,
        "variation": True,
        "default_emotion": "dramatic_emphasis",
    },
}

_STAGE_DIR_RE = re.compile(
    r"\[(?:pause|sigh|whispers?|laugh(?:s|ter)?|gasp|music|sfx|dramatic[^\]]*)\]"
    r"|\((?:pause|sighs?|whispers?|softly|loudly|excitedly|sadly|angrily|dramatic[^\)]*)\)"
    r"|\*(?:pause|sighs?|whispers?|chuckles?|gasps?)\*",
    re.IGNORECASE,
)

_HI_CONJ = (
    "लेकिन", "परंतु", "किंतु", "मगर", "क्योंकि", "इसलिए", "फिर भी", "हालाँकि",
    "अचानक", "तभी", "इसके बाद", "इसके बावजूद", "असल में", "दरअसल", "जबकि",
)
_EN_CONJ = (
    "however", "meanwhile", "suddenly", "nevertheless", "fortunately", "unfortunately",
    "actually", "therefore", "although", "because", "and then", "but then", "at that moment",
)

_REVELATION_WORDS = (
    "secret", "truth", "revealed", "turns out", "actually", "realized", "hidden", "nobody knew",
    "until", "suddenly", "everything changed", "at last", "the real reason",
    "असली सच", "रहस्य", "पता चला", "अचानक", "राज", "हकीकत", "लेकिन तभी", "सब बदल",
)


def normalize_emotion(emotion: str, fallback: str = "neutral") -> str:
    key = (emotion or "").strip().lower().replace(" ", "_").replace("-", "_")
    return EMOTION_ALIASES.get(key, fallback if fallback in ALL_EMOTIONS else "neutral")


def normalize_profile(profile: str) -> str:
    key = (profile or "").strip().lower()
    return key if key in NARRATION_PROFILES else "storytelling"


def list_profiles() -> List[dict]:
    return [
        {"id": p["id"], "name": p["name"], "desc": p["desc"]}
        for p in NARRATION_PROFILES.values()
    ]


def clean_narration_text(text: str, lang: str = "en") -> str:
    """Remove literal stage directions and shape subtle clause breathing commas without breaking words."""
    t = (text or "").strip()
    if not t:
        return ""
    # Never allow literal acting cues like [pause] or *sigh* into TTS output
    t = _STAGE_DIR_RE.sub("", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    # Convert em-dash or spaced hyphen breaks into soft comma phrasing for natural breathing
    t = re.sub(r"\s+[—–]\s+", ", ", t)
    t = re.sub(r"([.?!।])\1{1,}", r"\1", t)
    # Keep ellipsis subtle so Edge TTS pauses slightly without reading dots weirdly
    t = re.sub(r"\.{3,}", "...", t)

    is_cjk = lang in ("zh", "ja", "ko") or bool(re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", t))
    is_hi = lang in ("hi", "mr") or bool(re.search(r"[\u0900-\u097F]", t))
    if is_cjk:
        pass
    elif is_hi:
        for conj in _HI_CONJ:
            t = re.sub(rf"(?<![।,?!;\n])\s+({re.escape(conj)})\b", r", \1", t)
    else:
        for conj in _EN_CONJ:
            t = re.sub(rf"(?<![,.?!;\n])\s+({re.escape(conj)})\b", r", \1", t, flags=re.IGNORECASE)

    t = re.sub(r",\s*,+", ",", t)
    t = re.sub(r"\s+([,?.!।])", r"\1", t)
    return t.strip()


def split_script_sentences(script: str) -> List[str]:
    """Split a full narration script into meaningful spoken sentences/thoughts without tiny fragments."""
    cleaned = re.sub(r"\r\n?", "\n", (script or "").strip())
    if not cleaned:
        return []
    paragraphs = [p.strip() for p in cleaned.split("\n") if p.strip()]
    sentences: List[str] = []
    for para in paragraphs:
        raw_parts = re.split(r"(?<=[.?!।])\s+|(?<=[।?!])(?=[^\s\d])", para)
        for part in raw_parts:
            p = part.strip()
            if not p:
                continue
            # Merge very short dangling exclamations only if ultra-short (<3 words and non-terminal)
            if sentences and len(p.split()) <= 2 and len(sentences[-1]) < 95 and not sentences[-1].endswith(("?", "!")):
                sentences[-1] = f"{sentences[-1]} {p}"
            else:
                sentences.append(p)
    return sentences


def _infer_context_emotion(
    text: str,
    orig: str = "",
    prev_emotion: str = "neutral",
    rel_idx: float = 0.5,
    seg: Optional[dict] = None,
    profile_id: str = "storytelling",
) -> str:
    """Infer one of 11 narration emotions using meaning, surrounding script context, and optional acoustic cues."""
    combined = f"{orig} {text}".lower()
    rel_db = float((seg or {}).get("rel_db", 0.0) or 0.0)
    f0_spread = float((seg or {}).get("f0_spread", 18.0) or 18.0)
    pace = float((seg or {}).get("pace_wps", 2.5) or 2.5)
    t_strip = (text or orig or "").strip()

    if seg and rel_db <= -4.5:
        return "whispering"
    if any(w in combined for w in ("whisper", "hushed", "quietly", "don't make a sound", "फुसफुसा", "चुपचाप", "धीरे से बोल")):
        return "whispering"
    if any(w in combined for w in ("terrified", "nightmare", "trembling", "panic", "scared", "afraid", "haunted", "डराव", "कांप", "खौफ", "भयानक")):
        return "fear"
    if any(w in combined for w in ("sadly", "cry", "tears", "alone", "grief", "heartbreak", "goodbye", "died", "lost everything", "abandoned", "आँसू", "दर्द", "अकेला", "रोने", "दुख", "टूटा", "अफसोस")):
        return "sadness"
    if any(w in combined for w in ("hate", "furious", "bastard", "shut up", "revenge", "kill", "destroy", "guilty", "गुस्सा", "बदला", "खत्म कर", "बर्बाद")):
        return "anger"
    if any(w in combined for w in ("scream", "unbelievable", "impossible", "shocked", "no way!", "what?!", "गजब", "असंभव", "हैरान", "चौंक")):
        return "surprise"
    if any(w in combined for w in ("shadow", "footsteps", "behind the door", "silent", "creaking", "watching", "darkness", "waiting", "warning", "परछाई", "सन्नाटा", "दरवाजे के पीछे", "साया", "खतरा")):
        return "suspense"
    if any(w in combined for w in ("everything changed", "the truth", "realized", "legend", "destiny", "never the same", "असली सच", "किस्मत", "हमेशा के लिए बदल", "आखिरकार")):
        return "dramatic_emphasis"
    if t_strip.endswith(("?", "？")) or any(w in combined for w in ("why ", "how did", "what if", "wonder", "mystery", "have you ever", "क्या आपने", "क्यों", "आखिर कैसे", "सोचिए")):
        return "curiosity"
    if t_strip.endswith(("!", "！")) or f0_spread >= 32.0 or rel_db >= 2.8 or any(w in combined for w in ("amazing", "victory", "finally", "unstoppable", "incredible", "शानदार", "जीत", "कमाल")):
        return "excitement"
    if any(w in combined for w in ("history", "evidence", "research", "important", "fact", "remember", "decided", "इतिहास", "सबूत", "गंभीर", "सच यह है")):
        return "seriousness"
    if "..." in t_strip or pace <= 1.65:
        return "dramatic_emphasis" if prev_emotion != "suspense" else "suspense"

    # Carry mild emotional inertia in Horror / Cinematic / Drama rather than snapping straight to flat neutral
    prof_def = NARRATION_PROFILES[normalize_profile(profile_id)]["default_emotion"]
    if prev_emotion in ("suspense", "fear") and profile_id == "horror":
        return "suspense"
    if rel_idx <= 0.12 and profile_id in ("storytelling", "explainer"):
        return "curiosity"
    return prof_def


def compute_tts_plan(
    text: str,
    emotion: str,
    profile_id: str = "storytelling",
    seg_idx: int = 0,
    total_segs: int = 1,
    seg: Optional[dict] = None,
    lang: str = "en",
) -> dict:
    """Compute subtle human rate, pitch, volume, and natural breath pauses for one sentence."""
    prof = NARRATION_PROFILES[normalize_profile(profile_id)]
    emo = normalize_emotion(emotion, fallback=prof["default_emotion"])
    ep = _EMOTION_PARAMS[emo]
    scale = float(prof["emo_scale"])

    # Subtle deterministic variation prevents identical monotone cadence across consecutive same-emotion lines
    seed_h = int(hashlib.md5(f"{seg_idx}:{text[:32]}".encode("utf-8", errors="ignore")).hexdigest()[:4], 16)
    var_rate = ((seed_h % 3) - 1) if prof["variation"] else 0  # -1, 0, or +1%
    var_pitch = (((seed_h >> 3) % 3) - 1) if prof["variation"] else 0  # -1, 0, or +1Hz

    pace_adj = 0
    pitch_delta = 0
    rel_db = 0.0
    if seg:
        pace_wps = float(seg.get("pace_wps", 2.5) or 2.5)
        pace_adj = max(-3, min(4, int(round((pace_wps - 2.5) * 2.5))))
        pitch_delta = max(-3, min(3, int(round(float(seg.get("pitch_delta_hz", 0) or 0) * 0.5))))
        rel_db = float(seg.get("rel_db", 0.0) or 0.0)

    rate_pct = int(round(prof["base_rate"] + ep["rate"] * scale + pace_adj + var_rate))
    rate_pct = max(-14, min(14, rate_pct))

    pitch_hz = int(round(prof["base_pitch"] + ep["pitch"] * scale + pitch_delta + var_pitch))
    # Clamp tightly so neural formants always sound human
    pitch_hz = max(-5, min(4, pitch_hz))

    vol_pct = max(-14, min(6, int(round(ep["vol"] * scale))))
    gain_db = max(-3.2, min(1.8, ep["gain_db"] * scale + rel_db * 0.25))

    revelation = any(w in text.lower() for w in _REVELATION_WORDS) or (total_segs > 3 and seg_idx >= int(total_segs * 0.78) and emo in ("dramatic_emphasis", "surprise"))
    pre_ms = int(round(ep["pre_ms"] * prof["pause_scale"])) + (180 if revelation else 0)
    post_ms = int(round(ep["post_ms"] * prof["pause_scale"])) + (120 if text.strip().endswith((".", "?", "!", "।")) else 0)

    return {
        "emotion": emo,
        "profile": prof["id"],
        "rate_pct": rate_pct,
        "pitch_hz": pitch_hz,
        "volume_pct": vol_pct,
        "gain_db": round(gain_db, 2),
        "pre_pause_ms": min(650, max(80, pre_ms)),
        "post_pause_ms": min(700, max(120, post_ms)),
        "is_revelation": revelation,
        "direction": ep["dir"],
    }


def analyze_narration_script(
    sentences: List[str],
    profile_id: str = "storytelling",
    lang: str = "en",
    orig_lines: Optional[List[str]] = None,
    segments_meta: Optional[List[dict]] = None,
) -> List[dict]:
    """Read the entire script, track emotional flow across sentences, and assign human TTS plans."""
    total = max(1, len(sentences))
    prev_emo = NARRATION_PROFILES[normalize_profile(profile_id)]["default_emotion"]
    plans: List[dict] = []

    for idx, sent in enumerate(sentences):
        meta = segments_meta[idx] if (segments_meta and idx < len(segments_meta)) else None
        orig = orig_lines[idx] if (orig_lines and idx < len(orig_lines)) else ""
        pre_tag = normalize_emotion(meta.get("emotion", ""), fallback="") if (meta and meta.get("emotion")) else ""
        if pre_tag in ALL_EMOTIONS and meta and meta.get("emotion_from_ai"):
            emo = pre_tag
        else:
            emo = _infer_context_emotion(
                sent,
                orig=orig,
                prev_emotion=prev_emo,
                rel_idx=idx / float(total),
                seg=meta,
                profile_id=profile_id,
            )
        clean_t = clean_narration_text(sent, lang=lang)
        plan = compute_tts_plan(
            clean_t or sent,
            emo,
            profile_id=profile_id,
            seg_idx=idx,
            total_segs=total,
            seg=meta,
            lang=lang,
        )
        plan["text"] = clean_t or sent
        plans.append(plan)
        prev_emo = emo
    return plans


def build_broadcast_voice_af(plan: Optional[dict] = None, expressive: bool = True) -> str:
    """Natural broadcast vocal mastering: trims dead lead/trail without cutting pauses, avoids clipping."""
    trim = (
        "silenceremove=start_periods=1:start_threshold=-50dB,"
        "areverse,silenceremove=start_periods=1:start_duration=0.025:start_threshold=-50dB,areverse"
    )
    if not expressive or not plan:
        return f"{trim},highpass=f=75,alimiter=limit=0.95"

    emo = plan.get("emotion", "neutral")
    hp = 120 if emo == "whispering" else 75
    gain_db = float(plan.get("gain_db", 0.0) or 0.0)
    chain = [trim, f"highpass=f={hp}", "acompressor=threshold=-19dB:ratio=1.55:attack=15:release=145:makeup=1.0"]
    if abs(gain_db) >= 0.25:
        chain.append(f"volume={gain_db:.2f}dB")
    chain.append("alimiter=limit=0.95")
    return ",".join(chain)


def _google_tts_fallback(text: str, lang: str, out_mp3: Path) -> None:
    tl = "zh-CN" if (lang or "").lower() == "zh" else lang
    chunks = [text[i : i + 180] for i in range(0, len(text), 180)] or [text]
    with open(out_mp3, "wb") as f:
        for ch in chunks:
            qs = urllib.parse.urlencode({"ie": "UTF-8", "client": "tw-ob", "tl": tl, "q": ch})
            req = urllib.request.Request(
                f"https://translate.google.com/translate_tts?{qs}",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                f.write(resp.read())


def _write_silence_wav(out_wav: Path, dur_s: float = 0.35, sr: int = 48000) -> None:
    n_frames = max(1, int(round(max(0.05, dur_s) * sr)))
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00" * (n_frames * 4))


def synthesize_edge_segment(
    text: str,
    voice: str,
    target_lang: str,
    out_wav: Path,
    plan: Optional[dict] = None,
    expressive: bool = True,
    target_dur: Optional[float] = None,
) -> dict:
    """Synthesize one human-paced Edge TTS segment using supported rate/pitch/volume controls + mastering."""
    import edge_tts

    clean_text = clean_narration_text(text, lang=target_lang)
    if not clean_text or not any(ch.isalnum() for ch in clean_text):
        _write_silence_wav(out_wav, 0.35)
        return {"ok": True, "rate_pct": 0, "pitch_hz": 0, "volume_pct": 0, "emotion": "neutral"}

    pl = plan or compute_tts_plan(clean_text, "neutral", profile_id="storytelling", lang=target_lang)
    rate_pct = int(pl["rate_pct"]) if expressive else 0
    pitch_hz = int(pl["pitch_hz"]) if expressive else 0
    vol_pct = int(pl["volume_pct"]) if expressive else 0
    tmp_mp3 = out_wav.with_suffix(".mp3")

    def _synth_edge_attempt(r_pct: int, p_hz: int, v_pct: int) -> bool:
        r_arg = f"{r_pct:+d}%"
        p_arg = f"{p_hz:+d}Hz"
        v_arg = f"{v_pct:+d}%"

        async def _run(use_pitch: bool, use_vol: bool):
            kwargs = {"rate": r_arg}
            if use_pitch and abs(p_hz) >= 1:
                kwargs["pitch"] = p_arg
            if use_vol and abs(v_pct) >= 3:
                kwargs["volume"] = v_arg
            await edge_tts.Communicate(clean_text, voice, **kwargs).save(str(tmp_mp3))

        # Stage retries: full (rate+pitch+volume) -> safe (rate+pitch) -> baseline (rate-only)
        attempts = [
            (expressive, expressive and abs(v_pct) >= 3),
            (expressive, False),
            (False, False),
        ]
        for idx_att, (up, uv) in enumerate(attempts):
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(asyncio.wait_for(_run(up, uv), timeout=18.0))
                if tmp_mp3.exists() and tmp_mp3.stat().st_size > 100:
                    return True
            except Exception:
                if idx_att < len(attempts) - 1:
                    time.sleep(0.35 * (idx_att + 1))
            finally:
                loop.close()
        return False

    ok = _synth_edge_attempt(rate_pct, pitch_hz, vol_pct)
    if not ok:
        try:
            _google_tts_fallback(clean_text, target_lang, tmp_mp3)
            ok = tmp_mp3.exists() and tmp_mp3.stat().st_size > 100
        except Exception:
            ok = False

    if not ok:
        _write_silence_wav(out_wav, 0.35)
        tmp_mp3.unlink(missing_ok=True)
        return {"ok": False, "rate_pct": rate_pct, "pitch_hz": pitch_hz, "volume_pct": vol_pct, "emotion": pl["emotion"]}

    af_chain = build_broadcast_voice_af(pl, expressive=expressive)

    def _decode_to_wav():
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-threads", "1",
                "-i", str(tmp_mp3), "-af", af_chain,
                "-ar", "48000", "-ac", "2", str(out_wav),
            ],
            check=True,
            timeout=25,
        )

    _decode_to_wav()

    # For synced video dubbing: adapt Edge Neural native rate first if segment ran long, avoiding robotic FFmpeg warp
    if target_dur and target_dur >= 0.45 and out_wav.exists():
        try:
            with wave.open(str(out_wav), "rb") as wchk:
                cur_dur = wchk.getnframes() / float(wchk.getframerate() or 48000)
            if cur_dur > target_dur * 1.13:
                needed_scale = cur_dur / max(0.35, target_dur * 0.98)
                cal_rate = int(round(((1.0 + rate_pct / 100.0) * needed_scale - 1.0) * 100.0))
                cal_rate = max(rate_pct + 5, min(36, cal_rate))
                if _synth_edge_attempt(cal_rate, pitch_hz, vol_pct):
                    rate_pct = cal_rate
                    _decode_to_wav()
        except Exception:
            pass

    tmp_mp3.unlink(missing_ok=True)
    return {"ok": True, "rate_pct": rate_pct, "pitch_hz": pitch_hz, "volume_pct": vol_pct, "emotion": pl["emotion"]}


def _apply_micro_fades_pcm(pcm: bytes, sr: int = 48000, fade_ms: int = 10) -> bytes:
    """Apply smooth 10ms fade-in/out to stereo int16 PCM frames so segment seams never click."""
    n_frames = len(pcm) // 4
    fade_f = min(n_frames // 4, max(1, int(sr * fade_ms / 1000)))
    if fade_f <= 1:
        return pcm
    try:
        import numpy as np
        arr = np.frombuffer(pcm, dtype=np.int16).reshape(-1, 2).astype(np.float32)
        ramp = np.linspace(0.0, 1.0, fade_f, dtype=np.float32)[:, None]
        arr[:fade_f] *= ramp
        arr[-fade_f:] *= ramp[::-1]
        return np.clip(arr, -32767, 32767).astype(np.int16).tobytes()
    except Exception:
        return pcm


def synthesize_narration_script(
    script: str,
    voice: str,
    target_lang: str,
    out_wav: Path,
    profile_id: str = "storytelling",
    expressive: bool = True,
    gemini_emotions: Optional[List[str]] = None,
) -> dict:
    """End-to-end human storytelling pipeline for standalone scripts with context analysis & natural pauses."""
    sentences = split_script_sentences(script)
    if not sentences:
        raise ValueError("Narration script is empty.")

    segs_meta = None
    if gemini_emotions and len(gemini_emotions) == len(sentences):
        segs_meta = [{"emotion": e, "emotion_from_ai": True} for e in gemini_emotions]

    plans = analyze_narration_script(sentences, profile_id=profile_id, lang=target_lang, segments_meta=segs_meta)
    work_dir = out_wav.parent / f"_nar_{out_wav.stem}"
    work_dir.mkdir(parents=True, exist_ok=True)
    seg_wavs: List[Path] = []
    seg_reports: List[dict] = []

    try:
        for i, pl in enumerate(plans):
            sw = work_dir / f"s_{i:03d}.wav"
            res = synthesize_edge_segment(
                pl["text"], voice, target_lang, sw, plan=pl, expressive=expressive, target_dur=None,
            )
            seg_wavs.append(sw)
            seg_reports.append({
                "idx": i,
                "text": pl["text"],
                "emotion": pl["emotion"],
                "rate_pct": res["rate_pct"],
                "pitch_hz": res["pitch_hz"],
                "volume_pct": res["volume_pct"],
                "pre_pause_ms": pl["pre_pause_ms"],
                "post_pause_ms": pl["post_pause_ms"],
                "revelation": pl["is_revelation"],
            })

        sr = 48000
        raw_merged = work_dir / "merged_raw.wav"
        with wave.open(str(raw_merged), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            for i, (sw, pl) in enumerate(zip(seg_wavs, plans)):
                if i > 0 and expressive:
                    pause_s = (plans[i - 1]["post_pause_ms"] + pl["pre_pause_ms"]) / 2000.0
                    p_frames = max(0, int(round(pause_s * sr)))
                    if p_frames > 0:
                        wf.writeframes(b"\x00" * (p_frames * 4))
                elif i > 0:
                    wf.writeframes(b"\x00" * (int(0.18 * sr) * 4))
                if sw.exists():
                    with wave.open(str(sw), "rb") as sf_in:
                        pcm = _apply_micro_fades_pcm(sf_in.readframes(sf_in.getnframes()), sr=sr)
                    wf.writeframes(pcm)

        # Broadcast loudness normalization (-14 LUFS, -1.5 dBTP true peak, zero clipping)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-threads", "1",
                "-i", str(raw_merged),
                "-af", "loudnorm=I=-14:TP=-1.5:LRA=10",
                "-ar", "48000", "-ac", "2", str(out_wav),
            ],
            check=True,
            timeout=60,
        )
        dur = 0.0
        with wave.open(str(out_wav), "rb") as wout:
            dur = round(wout.getnframes() / float(wout.getframerate() or 48000), 3)
        return {
            "out_wav": str(out_wav),
            "duration_s": dur,
            "profile": normalize_profile(profile_id),
            "segments": seg_reports,
        }
    finally:
        for p in work_dir.glob("*"):
            p.unlink(missing_ok=True)
        work_dir.rmdir()
