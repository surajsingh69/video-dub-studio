import base64
import io
import json
import os
import random
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

DESKTOP_LIMIT = 60
MOBILE_LIMIT = 40
HARD_LIMIT = 100

VAGUE_WORDS = {
    "amazing", "incredible", "insane", "crazy", "huge", "massive", "ultimate", "best",
    "powerful", "secret", "revolutionary", "mindblowing", "epic", "perfect", "complete",
    "everything",
}

STOP_WORDS = {
    "the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are", "was",
    "were", "be", "been", "with", "your", "you", "my", "i", "this", "that", "it",
    "how", "what", "why", "as", "at", "by", "from", "our", "we", "they", "them",
    "he", "she", "but", "so", "if", "then", "than", "there", "here", "which", "who",
    "when", "where", "not", "no", "yes", "do", "does", "did", "just", "really", "very",
    "like", "about", "into", "over", "out", "up", "down", "can", "could", "will",
    "would", "should", "have", "has", "had", "get", "got", "make", "made", "go",
    "going", "went", "one", "two",
}


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9'\u0900-\u097F]+", text.lower())


def lint_title_pair(title: str, thumb: Optional[str] = None) -> dict:
    """Score and lint a YouTube title + thumbnail text using yt-package rules."""
    t = (title or "").strip()
    n = len(t)
    issues, good = [], []

    if n > HARD_LIMIT:
        issues.append(["length", f"{n} chars — exceeds YouTube's {HARD_LIMIT}-char hard limit"])
    elif n > DESKTOP_LIMIT:
        issues.append(["length", f"{n} chars — desktop search truncates near {DESKTOP_LIMIT}"])
    else:
        good.append(f"{n} chars (fits {DESKTOP_LIMIT}-char desktop cut)")

    if n > MOBILE_LIMIT:
        head = t[:MOBILE_LIMIT].rsplit(" ", 1)[0]
        issues.append(["mobile", f'mobile shows "{head}..." — check subject survives'])

    caps = [w for w in t.split() if len(w) > 2 and w.isupper()]
    if len(caps) > 2:
        issues.append(["shouting", f"{len(caps)} all-caps words (max 2)"])
    elif caps:
        good.append(f"{len(caps)} all-caps word for emphasis")

    vague = [w for w in _words(t) if w in VAGUE_WORDS]
    if vague:
        issues.append(["vague", f"avoid vague words ({', '.join(sorted(set(vague)))})"])

    nums = re.findall(r"\d[\d,.]*%?", t)
    if nums:
        good.append(f"concrete figure ({', '.join(nums[:3])})")
    else:
        issues.append(["no-number", "no number, date, or concrete figure"])

    if t.endswith("?"):
        good.append("open question hook")

    front = [w for w in _words(t)[:3] if w not in STOP_WORDS]
    if not front:
        issues.append(["front-load", "first 3 words are filler — move subject forward"])

    if thumb:
        tw = set(_words(t)) - STOP_WORDS
        hw = set(_words(thumb)) - STOP_WORDS
        shared = tw & hw
        if shared:
            issues.append(["duplicate", f"thumbnail repeats title on {', '.join(sorted(shared))}"])
        else:
            good.append("thumbnail and title use distinct words")
        if len(_words(thumb)) > 3:
            issues.append(["thumb-length", f"{len(_words(thumb))} thumbnail words (max 3)"])

    score = max(0, min(100, 100 - 14 * len(issues) + 4 * len(good)))
    return {"title": t, "chars": n, "score": score, "issues": issues, "good": good}


def _fmt_mmss(sec: float) -> str:
    t = max(0, int(sec))
    h, m, s = t // 3600, (t % 3600) // 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _keywords(text: str) -> set:
    return {w for w in re.findall(r"[a-z'\u0900-\u097F]{4,}", text.lower()) if w not in STOP_WORDS}


def build_validated_chapters(segments: List[dict], duration: float, target: int = 7) -> List[dict]:
    """
    Build YouTube chapters from pause gaps + vocabulary shift (yt-chapters rules):
    starts at 0:00, >= 3 chapters, each >= 10 seconds long.
    """
    if duration < 30.0 or len(segments) < 4:
        return []

    cues = [
        (
            float(s["start"]),
            float(s["end"]),
            (s.get("text") or s.get("translated") or "").strip(),
        )
        for s in segments
    ]
    dur = max(duration, cues[-1][1])
    cand = []
    for i in range(1, len(cues)):
        gap = max(0.0, cues[i][0] - cues[i - 1][1])
        before = " ".join(c[2] for c in cues[max(0, i - 10) : i])
        after = " ".join(c[2] for c in cues[i : i + 10])
        kb, ka = _keywords(before), _keywords(after)
        shift = 1.0 - (len(kb & ka) / len(kb | ka)) if (kb | ka) else 0.0
        cand.append((gap * 1.6 + shift * 3.2, cues[i][0], i))

    cand.sort(reverse=True)
    picked = [0.0]
    min_len = 10.0
    for _, t, _ in cand:
        if len(picked) >= target:
            break
        if all(abs(t - p) >= min_len for p in picked) and (dur - t) >= min_len:
            picked.append(t)

    picked.sort()
    if len(picked) < 3:
        return []

    chapters = []
    for n, t in enumerate(picked):
        end = picked[n + 1] if n + 1 < len(picked) else dur
        if (end - t) < min_len:
            return []
        span_txt = " ".join(c[2] for c in cues if c[0] >= t and c[1] <= end)
        kw = list(_keywords(span_txt))
        kw.sort(key=lambda w: -span_txt.lower().count(w))
        draft = " ".join(w.capitalize() for w in kw[:3]) or f"Part {n + 1}"
        chapters.append({
            "start": round(t, 2),
            "label": "0:00" if n == 0 else _fmt_mmss(t),
            "title": draft,
            "seconds": round(end - t, 2),
        })
    return chapters


def _pick_distinct_thumb(titles: List[str], candidate_thumb: str, target_lang_name: str) -> str:
    words = [w for w in re.split(r"\s+", (candidate_thumb or "").strip()) if w]
    top_title = titles[0] if titles else ""
    title_words = set(_words(top_title)) - STOP_WORDS
    distinct = [w for w in words if re.sub(r"[^\w]", "", w).lower() not in title_words]
    if len(distinct) >= 2:
        return " ".join(distinct[:3]).upper()
    for fallback in ("WATCH FULL STORY", "REAL TRUTH INSIDE", "MUST WATCH NOW", "SEE WHAT HAPPENED"):
        f_words = [w for w in fallback.split() if w.lower() not in title_words]
        if len(f_words) >= 2:
            return " ".join(f_words[:3])
    return "WATCH NOW"


def generate_youtube_packaging(
    segments: List[dict],
    duration: float,
    target_lang_name: str,
    original_filename: str,
    gemini_keys: List[str],
) -> dict:
    """
    Generate YouTube title options (scored with yt-package), thumbnail text (<=3 words, no title overlap),
    SEO description + 3 search queries (yt-seo), validated chapters (yt-chapters), and up to 15 tags.
    """
    orig_excerpt = " ".join((s.get("text") or "").strip() for s in segments[:28])[:1600]
    tr_excerpt = " ".join((s.get("translated") or "").strip() for s in segments[:20])[:1200]
    chapters = build_validated_chapters(segments, duration)
    clean_name = re.sub(r"[_\-]+", " ", Path(original_filename or "video").stem).strip()
    clean_name = re.sub(r"\b[0-9a-f]{8,}\b", "", clean_name).strip()
    dur_min = max(1, round(duration / 60.0))

    if gemini_keys:
        chap_hint = (
            "Detected chapter timestamps (provide one concise 2-5 word title for each timestamp in 'chapter_titles'): "
            + ", ".join(c["label"] for c in chapters)
            if chapters
            else "No chapters needed (video too short or single topic)."
        )
        prompt = (
            f"You are a YouTube packaging & SEO specialist applying yt-package, yt-seo, and yt-chapters rules.\n"
            f"Target audience language: {target_lang_name}.\n"
            f"Rules you MUST follow:\n"
            f"1. Write 6 title candidates (primarily in English or {target_lang_name}—whichever fits search best, clearly indicating {target_lang_name} where helpful):\n"
            f"   - Under 58 characters (keep the core subject within the first 40 characters for mobile).\n"
            f"   - Max 2 ALL-CAPS words.\n"
            f"   - NO vague filler words (never use: amazing, incredible, insane, crazy, huge, massive, ultimate, best, powerful, secret, revolutionary, epic, perfect, complete, everything).\n"
            f"   - Never invent fake numbers or claims not present in the transcript.\n"
            f"2. Write 'thumb_text': MAXIMUM 3 WORDS, high contrast, MUST NOT repeat any non-stop word used in your top titles.\n"
            f"3. Write 'thumb_prompt': a vivid 16:9 YouTube thumbnail image prompt (following yt-package: clear main subject with expressive emotion/action, cinematic dramatic lighting, uncluttered high-contrast background leaving space for the bold 3-word text '{target_lang_name}', photorealistic, NO embedded text or watermarks).\n"
            f"4. Write 'search_queries': exactly 3 realistic search queries a viewer types to find this video.\n"
            f"5. Write 'description_intro': 2 crisp opening lines (above the fold) that directly state what the viewer gets using those search query words, followed by 1 short paragraph explaining who it is for.\n"
            f"6. {chap_hint}\n"
            f"7. Write 'tags': up to 15 targeted tags (disambiguation, topic names, {target_lang_name} dub keywords; no spam).\n"
            f"Return ONLY valid JSON with keys: titles, thumb_text, thumb_prompt, search_queries, description_intro, chapter_titles, tags.\n"
            f"Filename hint: {clean_name or 'video'} (duration ~{dur_min} min)\n"
            f"Source transcript: {orig_excerpt}\n"
            f"Translated sample: {tr_excerpt}"
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        dead_keys = set()
        for key in gemini_keys:
            if key in dead_keys:
                continue
            for g_model in (
                "gemini-3-flash-preview",
                "gemini-2.5-flash-lite",
                "gemini-3.1-flash-lite-preview",
                "gemini-flash-latest",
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
                    pkg = json.loads(raw_txt)
                    raw_titles = [str(t).strip()[:100] for t in (pkg.get("titles") or []) if str(t).strip()]
                    if not raw_titles:
                        continue
                    thumb_text = _pick_distinct_thumb(raw_titles, str(pkg.get("thumb_text") or ""), target_lang_name)
                    scored = [lint_title_pair(t, thumb_text) for t in raw_titles]
                    scored.sort(key=lambda r: (-r["score"], r["chars"]))
                    best_title = scored[0]["title"]
                    thumb_text = _pick_distinct_thumb([best_title], thumb_text, target_lang_name)
                    scored = [lint_title_pair(r["title"], thumb_text) for r in scored]
                    scored.sort(key=lambda r: (-r["score"], r["chars"]))

                    chap_titles = [
                        re.sub(r"^\d+:\d+(?::\d+)?\s*[-–—:]?\s*", "", str(x).strip()).strip()
                        for x in (pkg.get("chapter_titles") or [])
                    ]
                    if chapters and len(chap_titles) == len(chapters):
                        for c, ct in zip(chapters, chap_titles):
                            if ct:
                                c["title"] = ct[:60]

                    chapters_text = "\n".join(f"{c['label']} {c['title']}" for c in chapters)
                    desc_intro = str(pkg.get("description_intro") or "").strip()
                    desc = f"{desc_intro}\n\nChapters:\n{chapters_text}" if chapters_text else desc_intro

                    queries = [str(q).strip() for q in (pkg.get("search_queries") or []) if str(q).strip()][:3]
                    tags_seen = set()
                    tags = []
                    for t in (pkg.get("tags") or []):
                        ts = str(t).strip()
                        if ts and ts.lower() not in tags_seen:
                            tags_seen.add(ts.lower())
                            tags.append(ts[:40])
                        if len(tags) >= 15:
                            break

                    thumb_prompt = str(pkg.get("thumb_prompt") or "").strip()
                    if not thumb_prompt:
                        thumb_prompt = (
                            f"Cinematic 16:9 YouTube thumbnail scene representing '{best_title}', "
                            f"expressive focal subject on left, dramatic dark blue and amber rim lighting, "
                            f"clean high-contrast negative space on right, sharp photorealistic detail, no text."
                        )

                    return {
                        "title": scored[0]["title"],
                        "title_options": scored[:3],
                        "thumb_text": thumb_text,
                        "thumb_prompt": thumb_prompt,
                        "description": desc,
                        "tags": tags,
                        "chapters": chapters_text,
                        "search_queries": queries,
                        "source": "gemini+yt-package",
                    }
                except urllib.error.HTTPError as he:
                    if he.code in (401, 403):
                        dead_keys.add(key)
                        break
                    if he.code == 429:
                        break
                    continue
                except Exception:
                    continue

    # Deterministic rule-based fallback using transcript keywords + yt-package/yt-seo/yt-chapters
    kw_counts: Dict[str, int] = {}
    for w in _keywords(orig_excerpt):
        kw_counts[w] = kw_counts.get(w, 0) + 1
    top_kws = [w.capitalize() for w, _ in sorted(kw_counts.items(), key=lambda x: -x[1])[:5]]
    topic = " ".join(top_kws[:3]) or (clean_name[:32] if clean_name else "Full Video")

    candidates = [
        f"{topic} — Explained in {target_lang_name} ({dur_min} Min)",
        f"{topic}: Full {target_lang_name} Dubbed Breakdown",
        f"How {topic} Works — {target_lang_name} Dub",
    ]
    thumb_text = _pick_distinct_thumb(candidates, f"IN {target_lang_name}", target_lang_name)
    scored = [lint_title_pair(c, thumb_text) for c in candidates]
    scored.sort(key=lambda r: (-r["score"], r["chars"]))

    chapters_text = "\n".join(f"{c['label']} {c['title']}" for c in chapters)
    desc_parts = [
        f"Watch {topic} translated and dubbed clearly into {target_lang_name} ({dur_min} min).",
        f"Full spoken {target_lang_name} audio covering {', '.join(top_kws[:4]) or topic}.",
    ]
    if chapters_text:
        desc_parts.append(f"\nChapters:\n{chapters_text}")

    tags = []
    for cand in [
        topic,
        f"{topic} {target_lang_name}",
        f"{target_lang_name} dubbed",
        f"explained in {target_lang_name}",
        *[k.lower() for k in top_kws],
        f"{target_lang_name} translation",
    ]:
        c = cand.strip()
        if c and c.lower() not in {x.lower() for x in tags}:
            tags.append(c[:40])

    thumb_prompt = (
        f"Dramatic 16:9 YouTube thumbnail visual about {topic}, expressive main subject on the left, "
        f"cinematic dark teal and warm amber rim lighting, clean dark negative space on the right for bold text, "
        f"sharp high-contrast photography, no text or watermarks."
    )

    return {
        "title": scored[0]["title"],
        "title_options": scored[:3],
        "thumb_text": thumb_text,
        "thumb_prompt": thumb_prompt,
        "description": "\n".join(desc_parts),
        "tags": tags[:15],
        "chapters": chapters_text,
        "search_queries": [
            f"{topic} in {target_lang_name}".lower(),
            f"{topic} {target_lang_name} dubbed".lower(),
            f"{topic} explained".lower(),
        ],
        "source": "rule+yt-package",
    }


def _render_fallback_thumbnail(
    out_jpg: Path,
    thumb_text: str,
    video_path: Optional[Path] = None,
    duration: float = 0.0,
) -> Path:
    """Render a crisp 1280x720 YouTube thumbnail from a video frame (or dark gradient card) + bold text."""
    words = " ".join((thumb_text or "MUST WATCH").strip().split()[:3]).upper()
    if video_path and video_path.exists() and video_path.suffix.lower() not in (".m4a", ".mp3", ".wav", ".mka"):
        seek_t = min(max(1.0, duration * 0.35), max(0.5, duration - 1.0)) if duration > 1.5 else 0.2
        safe_txt = words.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        font_opt = "fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:" if os.name != "nt" else ""
        vf = (
            "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,"
            "eq=contrast=1.14:saturation=1.22,"
            "drawbox=x=0:y=ih*0.58:w=iw:h=ih*0.42:color=black@0.72:t=fill,"
            f"drawtext={font_opt}text='{safe_txt}':fontcolor=#FFE600:fontsize=96:"
            "borderw=6:bordercolor=black:x=(w-text_w)/2:y=h-text_h-52"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{seek_t:.2f}",
                "-i", str(video_path),
                "-frames:v", "1",
                "-vf", vf,
                "-q:v", "2",
                str(out_jpg),
            ],
            check=True,
            timeout=30,
        )
        return out_jpg

    # Graphic fallback using Pillow when no video file is on server
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1280, 720), (16, 20, 34))
    draw = ImageDraw.Draw(img)
    for y in range(720):
        t = y / 719.0
        r = int(15 + 32 * (1 - t))
        g = int(20 + 48 * t)
        b = int(38 + 65 * (1 - t))
        draw.line([(0, y), (1280, y)], fill=(r, g, b))
    draw.ellipse([760, -80, 1380, 540], fill=(245, 158, 11))
    draw.ellipse([790, -50, 1350, 510], fill=(24, 30, 50))

    font = None
    for fp in (
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(fp).exists():
            try:
                font = ImageFont.truetype(fp, 112)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), words, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx, ty = max(60, (1280 - tw) // 2), (720 - th) // 2 - 20
    draw.text((tx + 6, ty + 6), words, font=font, fill=(0, 0, 0))
    draw.text((tx, ty), words, font=font, fill=(250, 204, 21))
    img.save(str(out_jpg), quality=92)
    return out_jpg


def generate_thumbnail_image(
    prompt: str,
    thumb_text: str,
    gemini_keys: List[str],
    out_path: Path,
    video_path: Optional[Path] = None,
    duration: float = 0.0,
) -> dict:
    """
    Generate a 16:9 thumbnail image using Gemini image models from the yt-package prompt.
    Automatically falls back to rendering a high-contrast video-frame / graphic thumbnail if Gemini quota is exhausted.
    """
    full_prompt = (
        f"{prompt.strip()}\n"
        f"Style: viral high-CTR 16:9 YouTube thumbnail, crisp focal point, dramatic contrast, "
        f"clean composition. Do not include random garbled text."
    )
    body = {
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {
            "responseModalities": ["IMAGE", "TEXT"],
            "imageConfig": {"aspectRatio": "16:9"},
        },
    }

    last_err = ""
    if gemini_keys:
        dead_keys = set()
        for model in (
            "gemini-3.1-flash-image-preview",
            "gemini-2.5-flash-image",
            "gemini-3.1-flash-image",
            "gemini-3-pro-image-preview",
            "gemini-3-pro-image",
            "gemini-3.1-flash-lite-image",
        ):
            for key in gemini_keys:
                if key in dead_keys:
                    continue
                try:
                    req = urllib.request.Request(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                        data=json.dumps(body).encode("utf-8"),
                        headers={"Content-Type": "application/json", "x-goog-api-key": key},
                    )
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    for part in data["candidates"][0]["content"]["parts"]:
                        inline = part.get("inlineData") or {}
                        b64 = inline.get("data")
                        if b64:
                            mime = inline.get("mimeType", "image/png")
                            ext = ".jpg" if "jpeg" in mime or "jpg" in mime else ".png"
                            final_path = out_path.with_suffix(ext)
                            final_path.write_bytes(base64.b64decode(b64))
                            return {
                                "path": final_path,
                                "source": f"gemini:{model}",
                                "warning": "",
                            }
                except urllib.error.HTTPError as he:
                    try:
                        err_json = json.loads(he.read().decode("utf-8"))
                        last_err = err_json.get("error", {}).get("message", f"HTTP {he.code}")
                    except Exception:
                        last_err = f"HTTP {he.code}"
                    if he.code in (401, 403):
                        dead_keys.add(key)
                    elif he.code == 429:
                        # Free-tier AI Studio keys have quota=0 on image models; skip remaining image models for this key
                        continue
                except Exception as exc:
                    last_err = str(exc)

    # Free AI Art fallback (Pollinations) when Gemini API keys lack billing / image quota
    try:
        from PIL import Image

        clean_prompt = (prompt or thumb_text or "dramatic cinematic storytelling scene").strip()[:420]
        encoded = urllib.parse.quote(clean_prompt + ", vibrant dark contrast 16:9 YouTube thumbnail artwork, no text")
        seed = random.randint(10, 99999)
        for p_model in ("flux", "turbo"):
            p_url = f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=780&nologo=true&model={p_model}&seed={seed}"
            try:
                req = urllib.request.Request(p_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=35) as resp:
                    ctype = (resp.headers.get("content-type") or "").lower()
                    img_bytes = resp.read()
                if "image" in ctype and len(img_bytes) > 8000:
                    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    # Crop bottom 10% to remove any provider badge cleanly, then center-crop/resize to 1280x720
                    w, h = im.size
                    crop_h = max(360, int(h * 0.90))
                    im = im.crop((0, 0, w, crop_h)).resize((1280, 720), Image.Resampling.LANCZOS)
                    final_jpg = out_path.with_suffix(".jpg")
                    im.save(str(final_jpg), quality=93)
                    warn = (
                        "Gemini free API keys hit image quota (429/403); generated AI thumbnail via free Pollinations AI instead."
                        if last_err
                        else "No Gemini API key configured; generated AI thumbnail via free Pollinations AI."
                    )
                    return {
                        "path": final_jpg,
                        "source": f"pollinations:{p_model}",
                        "warning": warn,
                    }
            except Exception as pexc:
                last_err = f"{last_err} | Pollinations: {pexc}".strip(" |")
    except Exception:
        pass

    fallback_jpg = out_path.with_suffix(".jpg")
    _render_fallback_thumbnail(fallback_jpg, thumb_text, video_path=video_path, duration=duration)
    warn = (
        f"Gemini & AI image fallback unavailable ({last_err[:120]}); rendered high-contrast video-frame thumbnail instead."
        if last_err
        else "No Gemini API key configured; rendered high-contrast video-frame thumbnail instead."
    )
    return {
        "path": fallback_jpg,
        "source": "ffmpeg-fallback",
        "warning": warn,
    }
