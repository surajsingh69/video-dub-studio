import json
import os
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
CREDS_FILE = BASE_DIR / "youtube_creds.json"
TOKEN_FILE = BASE_DIR / "youtube_token.json"

YT_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]

# Track PKCE code_verifier across authorization_url -> oauth2callback
_PENDING_OAUTH: Dict[str, dict] = {}
_LAST_VERIFIER: Dict[str, str] = {}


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


def save_yt_config(client_id: str, client_secret: str) -> None:
    cid = client_id.strip()
    csec = client_secret.strip()
    prev = load_yt_config()
    CREDS_FILE.write_text(
        json.dumps({"client_id": cid, "client_secret": csec}, indent=2),
        encoding="utf-8",
    )
    if (prev.get("client_id") != cid or prev.get("client_secret") != csec) and TOKEN_FILE.exists():
        # Clear stale token bound to an old client ID / revoked client secret
        try:
            TOKEN_FILE.unlink()
        except Exception:
            pass


def _client_config(cfg: dict, redirect_uri: str) -> dict:
    return {
        "web": {
            "client_id": cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redirect_uri],
        }
    }


def build_yt_auth_url(redirect_uri: str) -> str:
    from google_auth_oauthlib.flow import Flow

    cfg = load_yt_config()
    if not cfg.get("client_id") or not cfg.get("client_secret"):
        raise RuntimeError("Save Google Client ID and Client Secret first.")

    flow = Flow.from_client_config(_client_config(cfg, redirect_uri), scopes=YT_SCOPES, redirect_uri=redirect_uri)
    auth_url, state = flow.authorization_url(access_type="offline", include_granted_scopes="true", prompt="consent")
    verifier = getattr(flow, "code_verifier", None) or ""
    if state:
        _PENDING_OAUTH[state] = {"code_verifier": verifier, "redirect_uri": redirect_uri}
    _LAST_VERIFIER["code_verifier"] = verifier
    _LAST_VERIFIER["redirect_uri"] = redirect_uri
    return auth_url


def finish_yt_oauth(code: str, redirect_uri: str, state: str = "") -> dict:
    from google_auth_oauthlib.flow import Flow
    from googleapiclient.discovery import build

    cfg = load_yt_config()
    if not cfg.get("client_id") or not cfg.get("client_secret"):
        raise RuntimeError("Google Client ID / Secret missing.")

    pending = _PENDING_OAUTH.pop(state, None) if state else None
    if not pending:
        pending = dict(_LAST_VERIFIER)
    verifier = pending.get("code_verifier") or None
    effective_redirect = pending.get("redirect_uri") or redirect_uri

    flow = Flow.from_client_config(
        _client_config(cfg, effective_redirect),
        scopes=YT_SCOPES,
        redirect_uri=effective_redirect,
        code_verifier=verifier,
        autogenerate_code_verifier=False,
    )
    flow.fetch_token(code=code, code_verifier=verifier)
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


def get_yt_status(verify: bool = True) -> dict:
    cfg = load_yt_config()
    configured = bool(cfg.get("client_id") and cfg.get("client_secret"))
    connected = False
    channel_title = ""
    error_msg = ""
    if TOKEN_FILE.exists():
        try:
            tok = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
            has_creds = bool(tok.get("token") or tok.get("refresh_token"))
            channel_title = tok.get("channel_title") or "Connected"
            if has_creds and verify and tok.get("refresh_token"):
                # Periodically validate token against Google when file is >45 min old so revoked secrets are detected immediately
                age_s = 999999
                try:
                    import time
                    age_s = time.time() - TOKEN_FILE.stat().st_mtime
                except Exception:
                    pass
                if age_s > 2700 or channel_title == "YouTube Channel":
                    try:
                        from google.auth.transport.requests import Request
                        from google.oauth2.credentials import Credentials
                        from googleapiclient.discovery import build

                        creds = Credentials(
                            token=tok.get("token"),
                            refresh_token=tok.get("refresh_token"),
                            token_uri=tok.get("token_uri", "https://oauth2.googleapis.com/token"),
                            client_id=cfg.get("client_id") or tok.get("client_id"),
                            client_secret=cfg.get("client_secret") or tok.get("client_secret"),
                            scopes=tok.get("scopes", YT_SCOPES),
                        )
                        creds.refresh(Request())
                        tok["token"] = creds.token
                        tok["client_id"] = creds.client_id
                        tok["client_secret"] = creds.client_secret
                        if channel_title in ("", "YouTube Channel", "Connected"):
                            try:
                                yt = build("youtube", "v3", credentials=creds)
                                ch = yt.channels().list(part="snippet", mine=True).execute()
                                items = ch.get("items") or []
                                if items:
                                    channel_title = items[0]["snippet"]["title"]
                                    tok["channel_title"] = channel_title
                            except Exception as api_exc:
                                if "accessNotConfigured" in str(api_exc) or "has not been used in project" in str(api_exc):
                                    error_msg = "Enable 'YouTube Data API v3' in Google Cloud Console before uploading."
                        TOKEN_FILE.write_text(json.dumps(tok, indent=2), encoding="utf-8")
                        connected = True
                    except Exception as exc:
                        err_s = str(exc)
                        if "invalid_client" in err_s or "invalid_grant" in err_s:
                            error_msg = "Client secret changed or token revoked — save valid Client ID/Secret and reconnect once."
                            connected = False
                        else:
                            # Network hiccup: don't drop local status
                            connected = has_creds
                else:
                    connected = True
            else:
                connected = has_creds
        except Exception:
            pass
    return {"configured": configured, "connected": connected, "channel_title": channel_title, "error": error_msg}


def disconnect_yt() -> None:
    if TOKEN_FILE.exists():
        TOKEN_FILE.unlink()


def upload_dubbed_to_youtube(
    video_path: Path,
    title: str,
    description: str,
    tags: List[str],
    privacy_status: str = "private",
    publish_at_iso: Optional[str] = None,
    thumbnail_path: Optional[Path] = None,
    progress_cb=None,
) -> dict:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    if not TOKEN_FILE.exists():
        raise RuntimeError("YouTube account is not connected.")
    if not video_path.exists():
        raise RuntimeError("Final MP4 video file is missing on server.")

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
        status_obj["privacyStatus"] = "private"
        status_obj["publishAt"] = publish_at_iso
    else:
        status_obj["privacyStatus"] = privacy_status if privacy_status in ("private", "unlisted", "public") else "private"

    body = {
        "snippet": {
            "title": (title or "Dubbed Video")[:100],
            "description": description or "",
            "tags": [t[:30] for t in tags[:15] if t.strip()],
            "categoryId": "24",
        },
        "status": status_obj,
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    try:
        while resp is None:
            status, resp = req.next_chunk(num_retries=4)
            if status and progress_cb:
                progress_cb(min(95, max(1, int(status.progress() * 95))))
    finally:
        try:
            if getattr(media, "_fd", None):
                media._fd.close()
        except Exception:
            pass

    vid_id = resp["id"]
    thumb_uploaded = False
    if thumbnail_path and thumbnail_path.exists():
        if progress_cb:
            progress_cb(97)
        try:
            mime = "image/png" if thumbnail_path.suffix.lower() == ".png" else "image/jpeg"
            yt.thumbnails().set(
                videoId=vid_id,
                media_body=MediaFileUpload(str(thumbnail_path), mimetype=mime),
            ).execute()
            thumb_uploaded = True
        except Exception:
            pass
    if progress_cb:
        progress_cb(100)

    return {
        "video_id": vid_id,
        "url": f"https://www.youtube.com/watch?v={vid_id}",
        "scheduled_for": publish_at_iso or "",
        "privacy_status": status_obj["privacyStatus"],
        "thumbnail_uploaded": thumb_uploaded,
    }
