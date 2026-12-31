---
title: Video Language Dubbing Studio
emoji: 🎬
colorFrom: yellow
colorTo: blue
sdk: docker
app_port: 10000
pinned: false
---

# Video Language Dubbing Studio

Dub any video into **14 languages** (Hindi, English, Urdu, Tamil, Telugu, Bengali, Marathi, Spanish, French, Arabic, Japanese, Korean, Portuguese, German) with **automatic male/female speaker matching**, **background music preservation**, **caption blur**, **fast audio-only browser upload/remux**, and **auto-generated YouTube Title, Thumbnail Text, SEO Description, Chapters & Tags**.

---

## Key Features

- **Human Storytelling Narration (`narration_engine.py`) & 6 YouTube Profiles**: Analyzes the full script context to classify every line across **11 emotions** (`neutral`, `excitement`, `sadness`, `fear`, `suspense`, `anger`, `surprise`, `curiosity`, `whispering`, `seriousness`, `dramatic_emphasis`), adapts rate, pitch, volume, natural breath commas, and revelation pauses cleanly with selectable YouTube profiles (**Storytelling**, **Horror**, **Drama**, **Documentary**, **Explainer**, **Cinematic**), and masters output to `-14 LUFS` with zero clipping.
- **Stickman Narration + Voice Cloning (`voice_cloner.py`)**: Includes the Stickman signature voice option (**Kokoro `am_michael`** for English + **Indic Parler `Aman`** on GPU / studio-mastered **`Madhur`** for Hindi), plus upload support for 5–15s voice clips (`.wav`/`.mp3`/`.m4a`), custom Kokoro `.pt` tensors, or RVC `.pth`/`.zip` bundles.
- **Auto Male & Female Voice Matching (`Auto (Match)`)**: Detects each speaker's pitch per segment using YIN fundamental-frequency estimation (`app.py`) and matches male/female voices automatically, or lets you force `Male` / `Female`.
- **Unlimited Free TTS + Optional Gemini AI**: Uses Microsoft Edge Neural voices (`edge-tts`) with Google Translate TTS fallback (zero API limits), or optional Gemini TTS (`gemini-2.5-flash-preview-tts`).
- **Fast Audio-Only Upload & Local Remux**: For videos over 15 MB, extracts only the audio track locally in the browser using `ffmpeg.wasm`, uploads in 3× parallel 4 MB chunks, and remuxes the dubbed audio back onto your original video locally (up to ~25× smaller transfer).
- **Copyright-Free Storytelling & Manhwa BGM (`bgm/`)**: Built-in 10 royalty-free looping music presets (*Manhwa Action / Fight*, *Dungeon / Dark Aura*, *Plot Twist & Reveal*, *Story Mystery*, *Emotional / Sad Flashback*, *Thriller & Suspense*, *Lore / History*, *Lo-Fi Recap*, *Happy Ending*, plus custom MP3 upload) with automatic speech ducking so the voice stays crystal clear.
- **Caption Blur (`Off` / `Bottom` / `Wide` / `Top`) + Interactive Crop & Blur Editor**: Auto-blur burned-in subtitles (using crash-free Gaussian blur with automatic server fallback when Fast Audio-Only WASM hits browser limits), or grab any frame on an interactive canvas before downloading/uploading to draw custom blur boxes (watermarks, logos, thin caption strips) and custom or preset crops (`9:16` Shorts, `1:1`, `4:5`, `16:9`).
- **Auto YouTube Packaging (`yt_packaging.py`)**: Generates scored title options (≤60-char desktop / ≤40-char mobile checks), ≤3-word non-overlapping thumbnail text, a visual **Thumbnail Image Prompt**, SEO description, validated `0:00` chapters, and up to 15 targeted tags with 1-click Copy & Regenerate.
- **AI Thumbnail Generator & Direct YouTube Upload (`youtube_uploader.py`)**: Generates 16:9 thumbnails with Gemini image models (automatically falling back to free Pollinations AI art or high-contrast video frames when free-tier Gemini image quota is 0), connects your YouTube channel via OAuth, and uploads or schedules the final cropped/blurred video + thumbnail directly to YouTube.
- **Local + 1-Click Kaggle Hosting**: Run locally on your own machine or deploy with 1 click to a free private Kaggle Notebook (30 GB RAM) via Cloudflare Tunnel (with optional permanent `CF_TUNNEL_TOKEN`).

---

## 1. Prerequisites

- **Python 3.10+** (tested on Python 3.11 – 3.14)
- **FFmpeg & FFprobe** installed and available on `PATH`
  - **Windows**: `winget install Gyan.FFmpeg` (or download from [ffmpeg.org](https://ffmpeg.org/download.html))
  - **macOS**: `brew install ffmpeg`
  - **Ubuntu / Debian**: `sudo apt-get update && sudo apt-get install -y ffmpeg`

---

## 2. Local Installation & Setup

### Step 1: Clone the repository
```bash
git clone https://github.com/surajsingh69/video-dub-studio.git
cd video-dub-studio
```

### Step 2: Create a virtual environment & install dependencies
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 3: (Optional) Add Gemini API Keys
The studio works out of the box with **free Edge Neural voices** and **Google Translate**.
For higher-quality natural translation, Gemini TTS voices, and AI-written YouTube titles/descriptions/tags:

1. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Either:
   - Copy `gemini_keys.example.txt` to `gemini_keys.txt` and paste one key per line, **or**
   - Set the environment variable `GEMINI_API_KEYS="AIzaSy...,AIzaSy..."`, **or**
   - Click **Gemini Keys** in the web UI after starting the app.

> `gemini_keys.txt` is listed in `.gitignore` and will never be committed to Git.

### Step 4: Run the app
- **Windows (1-click)**: Double-click `start.bat` (opens `http://127.0.0.1:8001` automatically).
- **Command line (Windows / macOS / Linux)**:
  ```bash
  python app.py
  ```
  Then open **http://127.0.0.1:8001** in your browser.

---

## 3. Free Personal Cloud Hosting on Kaggle (1-Click, No Local CPU Load)

If you want to run Whisper + FFmpeg on Kaggle's free **30 GB RAM** servers instead of your own PC:

### One-Time Setup
1. Install the Kaggle CLI package:
   ```bash
   pip install kaggle
   ```
2. Download your API token (`kaggle.json`) from **Kaggle → Settings → API → Create New Token** and save it to:
   - **Windows**: `C:\Users\<YourUsername>\.kaggle\kaggle.json`
   - **macOS / Linux**: `~/.kaggle/kaggle.json` (`chmod 600 ~/.kaggle/kaggle.json`)

### Launch
- **Windows**: Double-click `start_kaggle.bat`
- **Command line**:
  ```bash
  python deploy_kaggle.py
  ```

What it does automatically:
1. Bundles `app.py`, `yt_packaging.py`, `static/`, `requirements.txt`, and (optionally) `gemini_keys.txt` into a **private** Kaggle script kernel with Internet enabled.
2. Installs any missing packages on Kaggle, starts Uvicorn + Cloudflare Tunnel, verifies `/health`, saves the active URL in `temp/kaggle_url.txt`, and opens it in your browser.
3. Subsequent runs reuse the live session instantly if it is still active.

Useful flags & Kaggle tunnel notes:
- `--redeploy` — force a fresh push to Kaggle
- `--gpu` — request a Kaggle GPU (uses CUDA `float16` for faster Whisper transcription)
- `--no-keys` — deploy without uploading local `gemini_keys.txt` / YouTube OAuth files
- `--no-browser` — print the live URL without opening a browser tab
- **Session lifetime & permanent URL**: Free Kaggle runs stay active up to **11.5 hours**; once a session ends (or if a quick tunnel disconnects), `*.trycloudflare.com` DNS records expire (`Server Not Found`). The UI shows a live countdown/disconnect banner—re-run `start_kaggle.bat` for a fresh link, or set `CF_TUNNEL_TOKEN` + `CF_TUNNEL_URL` (from a free Cloudflare Zero Trust tunnel) before running `start_kaggle.bat` for a permanent non-expiring URL.

---

## 4. Direct YouTube Upload Setup (Optional)

1. In [Google Cloud Console](https://console.cloud.google.com/), enable **YouTube Data API v3** and create an **OAuth 2.0 Client ID (Web application)**.
2. Click **YouTube Setup** in the app header, copy the shown **Authorized Redirect URI** (e.g. `http://127.0.0.1:8001/api/youtube/oauth2callback` locally, or your tunnel callback URL on Kaggle), and add it in Google Cloud Console.
3. Paste your **Client ID** and **Client Secret**, click **Save Credentials**, then **Connect YouTube Channel**.

> `youtube_creds.json` and `youtube_token.json` are listed in `.gitignore` and never pushed to GitHub.

---

## 5. Docker Setup

```bash
docker build -t video-dub-studio .
docker run -d -p 10000:10000 \
  -e WHISPER_MODEL=base \
  -e GEMINI_API_KEYS="AIzaSy..." \
  --name video-dub-studio \
  video-dub-studio
```
Open **http://127.0.0.1:10000**.

---

## 6. Environment Variables

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `base` (local) / `tiny` (when `PORT` is set) | Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `GEMINI_API_KEYS` | *(empty)* | Comma- or newline-separated Gemini API keys (fallback: `gemini_keys.txt`) |
| `CF_TUNNEL_TOKEN` | *(empty)* | Optional Cloudflare Named Tunnel token for a permanent URL on Kaggle |
| `CF_TUNNEL_URL` | *(empty)* | Public hostname URL for your `CF_TUNNEL_TOKEN` tunnel |
| `PORT` | `8001` | Server listen port |
| `HOST` | `127.0.0.1` (`0.0.0.0` if `PORT` is set) | Server bind host |

---

## Project Structure

```text
├── app.py                     # FastAPI backend, Whisper STT, YIN speaker gender detection, TTS, crop/blur & YouTube routes
├── yt_packaging.py            # YouTube title linter, thumbnail prompt/image generator, SEO description, chapters & tags
├── youtube_uploader.py        # Google OAuth 2.0 + resumable YouTube video & thumbnail uploader
├── deploy_kaggle.py           # 1-click private Kaggle deployer + Cloudflare Tunnel auto-launcher
├── static/
│   ├── index.html             # Web UI (Fast Audio-Only ffmpeg.wasm uploader, Caption Blur, YouTube Packaging)
│   └── vendor/                # Self-hosted ffmpeg.wasm UMD loader & worker scripts
├── start.bat                  # Windows 1-click local launcher
├── start_kaggle.bat           # Windows 1-click Kaggle launcher
├── start_public.bat           # Windows local server + Cloudflare Quick Tunnel launcher
├── Dockerfile                 # Container image (Python 3.11 + FFmpeg)
├── requirements.txt           # Core Python dependencies
└── gemini_keys.example.txt    # Template for optional Gemini API keys
```
