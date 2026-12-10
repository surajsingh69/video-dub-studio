import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
CREDS_FILE = BASE_DIR / "youtube_creds.json"
TOKEN_FILE = BASE_DIR / "youtube_token.json"

YT_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def load_yt_config() -> dict:
    if CREDS_FILE.exists():
        try:
            return json.loads(CREDS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "client_id": os.environ.get("GOOGLE_CLIENT_ID", ""),
        "client_secret": os.environ.get("GOOGLE_CLIENT_SECRET", ""),
    }


def save_yt_config(client_id: str, client_secret: str):
    CREDS_FILE.write_text(
        json.dumps({"client_id": client_id.strip(), "client_secret": client_secret.strip()}, indent=2),
        encoding="utf-8",
    )


def build_yt_auth_url(redirect_uri: str) -> str:
    from google_auth_oauthlib.flow import Flow

    cfg = load_yt_config()
    if not cfg.get("client_id") or not cfg.get("client_secret"):
        raise RuntimeError("Save Google Client ID and Client Secret first.")

    client_config = {
        "web": {
            "client_id": cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redirect_uri],
        }
    }
    flow = Flow.from_client_config(client_config, scopes=YT_SCOPES, redirect_uri=redirect_uri)
    auth_url, _ = flow.authorization_url(access_type="offline", include_granted_scopes="true", prompt="consent")
    return auth_url


def finish_yt_oauth(code: str, redirect_uri: str) -> dict:
    from google_auth_oauthlib.flow import Flow
    from googleapiclient.discovery import build

    cfg = load_yt_config()
    client_config = {
        "web": {
            "client_id": cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redirect_uri],
        }
    }
    flow = Flow.from_client_config(client_config, scopes=YT_SCOPES, redirect_uri=redirect_uri)
    flow.fetch_token(code=code)
    creds = flow.credentials

    channel_title = "YouTube Channel"
    try:
        yt = build("youtube", "v3", credentials=creds)
        ch = yt.channels().list(part="snippet", mine=True).execute()
        items = ch.get("items") or []
        if items:
            channel_title = items[0]["snippet"]["title"]
    except Exception:
        pass

    payload = {
        "token": creds.token,
        "refresh_token": creds.refresh_token,
        "token_uri": creds.token_uri,
        "client_id": creds.client_id,
        "client_secret": creds.client_secret,
        "scopes": list(creds.scopes or YT_SCOPES),
        "channel_title": channel_title,
    }
    TOKEN_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"channel_title": channel_title}


def get_yt_status() -> dict:
    cfg = load_yt_config()
    configured = bool(cfg.get("client_id") and cfg.get("client_secret"))
    connected = False
    channel_title = ""
    if TOKEN_FILE.exists():
        try:
            tok = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
            connected = bool(tok.get("token") or tok.get("refresh_token"))
            channel_title = tok.get("channel_title") or "Connected"
        except Exception:
            pass
    return {"configured": configured, "connected": connected, "channel_title": channel_title}


def disconnect_yt():
    if TOKEN_FILE.exists():
        TOKEN_FILE.unlink()


def _fmt_chapter_ts(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def build_validated_chapters(segments: List[dict], duration: float) -> str:
    """Build YouTube chapters validated against YouTube rules (00:00 start, >=3 chapters, >=10s each)."""
    if duration < 35 or len(segments) < 3:
        return ""
    step = max(1, len(segments) // 5)
    picks = [0]
    last_t = 0.0
    for idx in range(step, len(segments), step):
        st = float(segments[idx]["start"])
        if st - last_t >= 12.0 and duration - st >= 12.0:
            picks.append(idx)
            last_t = st
        if len(picks) >= 6:
            break
    if len(picks) < 3:
        return ""
    lines = []
    for k, seg_idx in enumerate(picks):
        ts = "00:00" if k == 0 else _fmt_chapter_ts(segments[seg_idx]["start"])
        raw = (segments[seg_idx].get("translated") or segments[seg_idx].get("text") or "Part").strip()
        words = re.sub(r"[^\w\s\u0900-\u097F]", "", raw).split()[:5]
        label = " ".join(words) or f"Part {k + 1}"
        lines.append(f"{ts} {label}")
    return "\n".join(lines)


def generate_youtube_packaging(
    segments: List[dict],
    duration: float,
    target_lang_name: str,
    original_filename: str,
    gemini_keys: List[str],
) -> dict:
    """
    Apply yt-package, yt-seo, and yt-chapters rules:
    - Title <= 60 chars, max 2 ALL-CAPS words, specific subject first
    - Thumbnail <= 3 words, must NOT repeat title
    - SEO Description: strong first 2 lines + validated chapters
    - Up to 15 targeted tags
    """
    sample_text = " ".join((s.get("translated") or s.get("text") or "") for s in segments[:20])[:1500]
    chapters = build_validated_chapters(segments, duration)
    clean_name = re.sub(r"[_\-]+", " ", Path(original_filename).stem).strip()

    if gemini_keys:
        prompt = (
            f"You are a YouTube packaging & SEO expert following strict rules:\n"
            f"1. Write 3 clickable titles in English/{target_lang_name} under 58 characters (subject in first 40 chars, max 2 ALL-CAPS words, use a specific number/name/result).\n"
            f"2. Write 1 thumbnail text (MAXIMUM 3 WORDS, punchy, MUST NOT repeat words from the title).\n"
            f"3. Write an SEO description where the first 2 lines directly answer what the viewer gets, using search keywords.\n"
            f"4. Write 12 targeted YouTube tags (comma-separated, no spam).\n"
            f"Return ONLY JSON: {{\"titles\": [\"...\"], \"thumb_text\": \"...\", \"description\": \"...\", \"tags\": [\"...\"]}}\n"
            f"Video topic/filename: {clean_name}\n"
            f"Transcript excerpt: {sample_text}"
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        for key in gemini_keys:
            try:
                req = urllib.request.Request(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                    data=json.dumps(body).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": key},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                pkg = json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
                titles = [str(t).strip()[:60] for t in (pkg.get("titles") or []) if str(t).strip()]
                thumb_words = str(pkg.get("thumb_text") or "WATCH THIS NOW").strip().split()[:3]
                desc = str(pkg.get("description") or "").strip()
                if chapters:
                    desc = f"{desc}\n\nChapters:\n{chapters}"
                tags = [str(t).strip() for t in (pkg.get("tags") or []) if str(t).strip()][:15]
                if titles:
                    return {
                        "title": titles[0],
                        "title_options": titles[:3],
                        "thumb_text": " ".join(thumb_words).upper(),
                        "description": desc,
                        "tags": tags,
                        "chapters": chapters,
                    }
            except Exception:
                continue

    # Clean rule-based fallback
    base_title = f"{clean_name[:40]} ({target_lang_name} Dubbed)" if clean_name else f"Full Explained in {target_lang_name}"
    title = base_title[:60]
    thumb_text = f"IN {target_lang_name.upper()}"[:24] if target_lang_name else "MUST WATCH"
    if len(thumb_text.split()) > 3:
        thumb_text = " ".join(thumb_text.split()[:3])
    desc_lines = [
        f"Watch the complete {clean_name or 'video'} translated and dubbed into natural {target_lang_name}.",
        f"Subscribe for more full {target_lang_name} dubbed videos and breakdowns!",
    ]
    if chapters:
        desc_lines.append(f"\nChapters:\n{chapters}")
    tags = [clean_name or "video", f"{target_lang_name} dubbed", f"explained in {target_lang_name}", "full video"]
    return {
        "title": title,
        "title_options": [title],
        "thumb_text": thumb_text,
        "description": "\n".join(desc_lines),
        "tags": tags[:15],
        "chapters": chapters,
    }


def render_youtube_thumbnail(video_path: Path, out_jpg: Path, thumb_text: str, duration: float) -> Path:
    """Extract a sharp mid-video frame and render a high-contrast 1280x720 thumbnail (max 3 words)."""
    seek_t = min(max(1.0, duration * 0.35), max(1.0, duration - 1.0))
    words = " ".join((thumb_text or "MUST WATCH").strip().split()[:3]).upper()
    safe_txt = words.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    font_opt = "fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:" if os.name != "nt" else ""
    vf = (
        "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,"
        "eq=contrast=1.12:saturation=1.20,"
        "drawbox=x=0:y=ih*0.60:w=iw:h=ih*0.40:color=black@0.68:t=fill,"
        f"drawtext={font_opt}text='{safe_txt}':fontcolor=#FFE600:fontsize=96:"
        "borderw=6:bordercolor=black:x=(w-text_w)/2:y=h-text_h-55"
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


def upload_dubbed_to_youtube(
    video_path: Path,
    title: str,
    description: str,
    tags: List[str],
    privacy_status: str = "private",
    publish_at_iso: Optional[str] = None,
    thumbnail_path: Optional[Path] = None,
) -> dict:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    if not TOKEN_FILE.exists():
        raise RuntimeError("YouTube account is not connected.")
    tok = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
    creds = Credentials(
        token=tok.get("token"),
        refresh_token=tok.get("refresh_token"),
        token_uri=tok.get("token_uri", "https://oauth2.googleapis.com/token"),
        client_id=tok.get("client_id"),
        client_secret=tok.get("client_secret"),
        scopes=tok.get("scopes", YT_SCOPES),
    )
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        tok["token"] = creds.token
        TOKEN_FILE.write_text(json.dumps(tok, indent=2), encoding="utf-8")

    yt = build("youtube", "v3", credentials=creds)
    status_obj: Dict[str, object] = {"selfDeclaredMadeForKids": False}
    if publish_at_iso:
        # YouTube requires privacyStatus='private' when scheduling publishAt
        status_obj["privacyStatus"] = "private"
        status_obj["publishAt"] = publish_at_iso
    else:
        status_obj["privacyStatus"] = privacy_status

    body = {
        "snippet": {
            "title": (title or "Dubbed Video")[:100],
            "description": description or "",
            "tags": [t[:30] for t in tags[:15]],
            "categoryId": "24",
        },
        "status": status_obj,
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()

    vid_id = resp["id"]
    if thumbnail_path and thumbnail_path.exists():
        try:
            yt.thumbnails().set(
                videoId=vid_id,
                media_body=MediaFileUpload(str(thumbnail_path), mimetype="image/jpeg"),
            ).execute()
        except Exception:
            pass

    return {
        "video_id": vid_id,
        "url": f"https://www.youtube.com/watch?v={vid_id}",
        "scheduled_for": publish_at_iso or "",
        "privacy_status": status_obj["privacyStatus"],
    }
