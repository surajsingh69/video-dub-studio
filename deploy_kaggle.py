import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
URL_FILE = TEMP_DIR / "kaggle_url.txt"

KERNEL_SLUG = "video-dub-studio-host"
KERNEL_TITLE = "Video Dub Studio Host"


def find_kaggle_username() -> str:
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user
    for p in (
        Path.home() / ".kaggle" / "kaggle.json",
        Path.home() / ".config" / "kaggle" / "kaggle.json",
    ):
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("username"):
                return data["username"].strip()
    raise RuntimeError("Kaggle credentials not found in ~/.kaggle/kaggle.json")


def _doh_resolve(host: str) -> Optional[str]:
    """Resolve hostname via DNS-over-HTTPS without polluting the local OS DNS cache."""
    import socket

    for doh in (
        f"https://1.1.1.1/dns-query?name={host}&type=A",
        f"https://dns.google/resolve?name={host}&type=A",
    ):
        try:
            req = urllib.request.Request(
                doh,
                headers={"Accept": "application/dns-json", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=6) as r:
                ans = json.loads(r.read().decode("utf-8")).get("Answer", [])
            for a in ans:
                if a.get("type") == 1 and a.get("data"):
                    return a["data"]
        except Exception:
            continue
    try:
        return socket.gethostbyname(host)
    except Exception:
        return None


def check_health(url: str, timeout: int = 5) -> bool:
    import http.client
    import socket
    import ssl
    import urllib.parse

    host = urllib.parse.urlparse(url).hostname
    if not host:
        return False

    # Wait for DoH first so we don't trigger a negative NXDOMAIN cache in Windows DNS
    ip = _doh_resolve(host)
    if not ip:
        return False

    try:
        ctx = ssl.create_default_context()
        raw = socket.create_connection((ip, 443), timeout=timeout)
        tls = ctx.wrap_socket(raw, server_hostname=host)
        conn = http.client.HTTPSConnection(host, 443, timeout=timeout)
        conn.sock = tls
        conn.request("GET", "/health", headers={"Host": host, "User-Agent": "Mozilla/5.0"})
        r = conn.getresponse()
        r.read()
        conn.close()
        return r.status == 200
    except Exception:
        return False


def wait_for_local_dns(url: str, timeout_s: int = 30) -> bool:
    """Wait for DoH propagation, flush Windows negative DNS cache if needed, then verify OS DNS."""
    import socket
    import urllib.parse

    host = urllib.parse.urlparse(url).hostname
    if not host:
        return False

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _doh_resolve(host):
            break
        time.sleep(2)

    if os.name == "nt":
        subprocess.run(["ipconfig", "/flushdns"], capture_output=True, check=False)

    while time.time() < deadline:
        try:
            socket.getaddrinfo(host, 443)
            return True
        except OSError:
            if os.name == "nt":
                subprocess.run(["ipconfig", "/flushdns"], capture_output=True, check=False)
            time.sleep(2)
    return False


def build_remote_script(whisper_model: str, include_keys: bool) -> str:
    files_b64 = {
        "app.py": base64.b64encode((BASE_DIR / "app.py").read_bytes()).decode("ascii"),
        "narration_engine.py": base64.b64encode((BASE_DIR / "narration_engine.py").read_bytes()).decode("ascii"),
        "voice_cloner.py": base64.b64encode((BASE_DIR / "voice_cloner.py").read_bytes()).decode("ascii"),
        "yt_packaging.py": base64.b64encode((BASE_DIR / "yt_packaging.py").read_bytes()).decode("ascii"),
        "youtube_uploader.py": base64.b64encode((BASE_DIR / "youtube_uploader.py").read_bytes()).decode("ascii"),
        "requirements.txt": base64.b64encode((BASE_DIR / "requirements.txt").read_bytes()).decode("ascii"),
    }
    static_root = BASE_DIR / "static"
    for p in static_root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(BASE_DIR).as_posix()
            files_b64[rel] = base64.b64encode(p.read_bytes()).decode("ascii")
    if include_keys:
        for secret_name in ("gemini_keys.txt", "youtube_creds.json", "youtube_token.json"):
            sp = BASE_DIR / secret_name
            if sp.exists():
                files_b64[secret_name] = base64.b64encode(sp.read_bytes()).decode("ascii")
    cf_token = os.environ.get("CF_TUNNEL_TOKEN", "").strip()

    payload_json = json.dumps(files_b64)
    return f'''import base64
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

WHISPER_MODEL = {json.dumps(whisper_model)}
CF_TUNNEL_TOKEN = {json.dumps(cf_token)}
FILES_B64 = json.loads({json.dumps(payload_json)})

WORK = Path("/kaggle/working/dub-studio")
WORK.mkdir(parents=True, exist_ok=True)
for rel, b64 in FILES_B64.items():
    dest = WORK / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(base64.b64decode(b64))

os.chdir(WORK)
print("[1/4] Unpacked app files into", WORK, flush=True)

if not shutil.which("ffmpeg"):
    print("[2/4] Installing ffmpeg...", flush=True)
    subprocess.run(["apt-get", "-qq", "update"], check=False)
    subprocess.run(["apt-get", "-qq", "install", "-y", "ffmpeg"], check=True)
else:
    print("[2/4] ffmpeg already installed.", flush=True)

missing_pkgs = []
for mod, pkg in [
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("pydantic", "pydantic"),
    ("faster_whisper", "faster-whisper"),
    ("edge_tts", "edge-tts"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
    ("googleapiclient.discovery", "google-api-python-client"),
    ("google_auth_oauthlib.flow", "google-auth-oauthlib"),
    ("google.auth.transport.requests", "google-auth-httplib2"),
]:
    try:
        __import__(mod)
    except Exception:
        missing_pkgs.append(pkg)

if missing_pkgs:
    print("[3/4] Installing missing Python packages:", ", ".join(missing_pkgs), flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-input", *missing_pkgs],
        check=True,
    )
else:
    print("[3/4] All Python packages already installed.", flush=True)

env = os.environ.copy()
env["WHISPER_MODEL"] = WHISPER_MODEL
env["SESSION_EXPIRES_AT"] = str(int(time.time() + 11.5 * 3600))
env.pop("PORT", None)

print("[4/4] Starting Dubbing Studio server...", flush=True)
srv = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8001"],
    cwd=str(WORK),
    env=env,
    stdout=open("/tmp/uvicorn.log", "w"),
    stderr=subprocess.STDOUT,
)

healthy = False
for _ in range(60):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=2) as r:
            if r.status == 200:
                healthy = True
                break
    except Exception:
        time.sleep(1)

if not healthy:
    print("Server failed to become healthy! Log:", flush=True)
    print(Path("/tmp/uvicorn.log").read_text(errors="ignore"), flush=True)
    raise SystemExit(1)


def _drain(pipe):
    for _ in pipe:
        pass


def _auth_ns_ready(hostname: str) -> bool:
    import socket, struct
    qname = b"".join(bytes([len(p)]) + p.encode() for p in hostname.split(".")) + b"\\x00"
    pkt = struct.pack(">HHHHHH", 0x1234, 0x0100, 1, 0, 0, 0) + qname + struct.pack(">HH", 1, 1)
    auth_ok = False
    for ns_host in ("kevin.ns.cloudflare.com", "dns.cloudflare.com"):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(3)
        try:
            s.sendto(pkt, (ns_host, 53))
            resp, _ = s.recvfrom(512)
            rcode = resp[3] & 0x0F
            ancount = struct.unpack(">H", resp[6:8])[0]
            if rcode == 0 and ancount > 0:
                auth_ok = True
                break
        except Exception:
            pass
        finally:
            s.close()
    if not auth_ok:
        return False
    # Also confirm Cloudflare 1.1.1.1 DoH (used by Firefox/Chrome DoH) resolves the subdomain
    try:
        req = urllib.request.Request(
            f"https://1.1.1.1/dns-query?name={{hostname}}&type=A",
            headers={{"Accept": "application/dns-json", "User-Agent": "Mozilla/5.0"}},
        )
        with urllib.request.urlopen(req, timeout=4) as r:
            ans = json.loads(r.read().decode("utf-8")).get("Answer", [])
        return any(a.get("type") == 1 for a in ans)
    except Exception:
        return True


def start_tunnel():
    # Primary: Cloudflare Tunnel (supports optional permanent CF_TUNNEL_TOKEN or free quick tunnel)
    cf_bin = Path("/tmp/cloudflared")
    if not cf_bin.exists():
        print("[tunnel] Downloading cloudflared...", flush=True)
        try:
            req = urllib.request.Request(
                "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                headers={{"User-Agent": "Mozilla/5.0"}},
            )
            with urllib.request.urlopen(req, timeout=25) as r, open(cf_bin, "wb") as f:
                shutil.copyfileobj(r, f)
            cf_bin.chmod(0o755)
        except Exception as exc:
            print("[tunnel] cloudflared download failed:", exc, flush=True)
            if cf_bin.exists():
                cf_bin.unlink()

    if cf_bin.exists() and CF_TUNNEL_TOKEN:
        proc = subprocess.Popen(
            [str(cf_bin), "tunnel", "--no-autoupdate", "run", "--token", CF_TUNNEL_TOKEN],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        threading.Thread(target=_drain, args=(proc.stdout,), daemon=True).start()
        return proc, os.environ.get("CF_TUNNEL_URL", "https://your-named-tunnel.example.com")

    if cf_bin.exists():
        proc = subprocess.Popen(
            [str(cf_bin), "tunnel", "--url", "http://127.0.0.1:8001", "--protocol", "http2", "--ha-connections", "2", "--no-autoupdate"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        public_url = None
        registered = False
        deadline = time.time() + 30
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    break
                time.sleep(0.2)
                continue
            m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", line)
            if m:
                public_url = m.group(0)
            if "Registered tunnel connection" in line:
                registered = True
                break
        if public_url and registered:
            threading.Thread(target=_drain, args=(proc.stdout,), daemon=True).start()
            host = public_url.replace("https://", "")
            dns_deadline = time.time() + 50
            while time.time() < dns_deadline:
                if _auth_ns_ready(host):
                    return proc, public_url
                if proc.poll() is not None:
                    break
                time.sleep(2)
        try:
            proc.terminate()
        except Exception:
            pass

    # Fallback: serveo.net / localhost.run SSH tunnel
    if shutil.which("ssh"):
        for ssh_args, url_pat in [
            (
                [
                    "ssh",
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=20",
                    "-o", "ServerAliveCountMax=3",
                    "-T",
                    "-R", "80:127.0.0.1:8001",
                    "serveo.net",
                ],
                r"https://[a-z0-9.-]+\\.serveo(?:usercontent\\.com|\\.net)",
            ),
            (
                [
                    "ssh",
                    "-o", "StrictHostKeyChecking=no",
                    "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=20",
                    "-o", "ServerAliveCountMax=3",
                    "-T",
                    "-R", "80:127.0.0.1:8001",
                    "nokey@localhost.run",
                ],
                r"https://[a-z0-9.-]+\\.lhr\\.life",
            ),
        ]:
            proc = subprocess.Popen(
                ssh_args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            deadline = time.time() + 15
            while time.time() < deadline:
                line = proc.stdout.readline()
                if not line:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.1)
                    continue
                clean = re.sub(r"\\x1b\\[[0-9;]*m", "", line)
                m = re.search(url_pat, clean)
                if m:
                    threading.Thread(target=_drain, args=(proc.stdout,), daemon=True).start()
                    return proc, m.group(0)
            try:
                proc.terminate()
            except Exception:
                pass
    return None, None


tun, app_url = start_tunnel()
print("==========================================", flush=True)
print("LIVE DUB STUDIO URL:", app_url, flush=True)
print("==========================================", flush=True)

# Keep Kaggle session alive up to 11.5 hours (with tunnel health self-check)
start_t = time.time()
last_ext_check = time.time()
while time.time() - start_t < 11.5 * 3600:
    if srv.poll() is not None:
        print("Server exited unexpectedly, restarting...", flush=True)
        srv = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8001"],
            cwd=str(WORK),
            env=env,
        )
    if tun is None or tun.poll() is not None:
        print("Tunnel dropped, reconnecting...", flush=True)
        tun, app_url = start_tunnel()
        if app_url:
            print("LIVE DUB STUDIO URL:", app_url, flush=True)
    elif app_url and (time.time() - last_ext_check) >= 180:
        last_ext_check = time.time()
        try:
            with urllib.request.urlopen(f"{{app_url}}/health", timeout=8) as r:
                if r.status != 200:
                    raise RuntimeError("non-200")
        except Exception:
            print("Tunnel health check failed, reconnecting...", flush=True)
            try:
                tun.terminate()
            except Exception:
                pass
            tun, app_url = start_tunnel()
            if app_url:
                print("LIVE DUB STUDIO URL:", app_url, flush=True)
    time.sleep(15)
'''


def pick_available_slug(username: str) -> tuple:
    """Return (kernel_id, title) that is not currently running/queued on Kaggle."""
    candidates = [
        (KERNEL_SLUG, KERNEL_TITLE),
        (f"{KERNEL_SLUG}-2", f"{KERNEL_TITLE} 2"),
        (f"{KERNEL_SLUG}-3", f"{KERNEL_TITLE} 3"),
        (f"{KERNEL_SLUG}-4", f"{KERNEL_TITLE} 4"),
    ]
    for slug, title in candidates:
        kid = f"{username}/{slug}"
        try:
            st = subprocess.run(
                [sys.executable, "-m", "kaggle", "kernels", "status", kid],
                capture_output=True,
                text=True,
                timeout=10,
            )
            out = (st.stdout or "").upper()
            if "RUNNING" not in out and "QUEUED" not in out:
                return kid, title
        except Exception:
            return kid, title
    ts = time.strftime("%H%M%S")
    return f"{username}/{KERNEL_SLUG}-{ts}", f"{KERNEL_TITLE} {ts}"


def fetch_latest_url_from_running(kernel_id: str, wait_s: float = 7.0) -> Optional[str]:
    """Read current buffered Kaggle logs (without blocking) and return the latest LIVE DUB STUDIO URL."""
    import threading
    from kaggle import api

    api.authenticate()
    found_urls: list = []
    done = threading.Event()

    def _reader():
        try:
            for chunk in api.kernels_logs_stream(kernel_id):
                data = (chunk or {}).get("data", "")
                for line in data.splitlines():
                    m = re.search(r"LIVE DUB STUDIO URL:\s*(https://[a-z0-9.-]+)", line.strip())
                    if m:
                        found_urls.append(m.group(1))
        except Exception:
            pass
        finally:
            done.set()

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    done.wait(timeout=wait_s)
    return found_urls[-1] if found_urls else None


def stream_url_from_kaggle(kernel_id: str, timeout_s: int = 240) -> Optional[str]:
    """Poll Kaggle log stream cleanly (non-blocking) until LIVE DUB STUDIO URL is printed."""
    import threading
    from kaggle import api

    api.authenticate()
    deadline = time.time() + timeout_s
    last_url = None
    printed_lines = set()

    while time.time() < deadline:
        done = threading.Event()

        def _reader():
            nonlocal last_url
            try:
                for chunk in api.kernels_logs_stream(kernel_id):
                    data = (chunk or {}).get("data", "")
                    for line in data.splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        if line not in printed_lines and (
                            line.startswith("[") or "LIVE DUB STUDIO URL:" in line or "failed" in line.lower()
                        ):
                            printed_lines.add(line)
                            print("  [kaggle]", line, flush=True)
                        m = re.search(r"LIVE DUB STUDIO URL:\s*(https://[a-z0-9.-]+)", line)
                        if m:
                            last_url = m.group(1)
                    if last_url or time.time() >= deadline:
                        break
            except Exception:
                pass
            finally:
                done.set()

        threading.Thread(target=_reader, daemon=True).start()
        done.wait(timeout=6.0)
        if last_url:
            return last_url

        try:
            st = subprocess.run(
                [sys.executable, "-m", "kaggle", "kernels", "status", kernel_id],
                capture_output=True,
                text=True,
                timeout=12,
            )
            status_txt = (st.stdout or "").strip()
            if "ERROR" in status_txt.upper():
                raise RuntimeError(f"Kaggle kernel failed: {status_txt}")
        except RuntimeError:
            raise
        except Exception:
            pass

        time.sleep(2)

    return last_url


def main():
    include_keys = "--no-keys" not in sys.argv
    use_gpu = "--gpu" in sys.argv
    no_browser = "--no-browser" in sys.argv
    redeploy = "--redeploy" in sys.argv
    whisper_model = os.environ.get("WHISPER_MODEL", "base")

    if not redeploy and URL_FILE.exists():
        saved_url = URL_FILE.read_text(encoding="utf-8").strip()
        if saved_url and check_health(saved_url, timeout=6):
            print("\n============================================================")
            print(f"  DUB STUDIO ALREADY LIVE ON KAGGLE: {saved_url}")
            print("  (Pass --redeploy to force a fresh push)")
            print("============================================================\n")
            if not no_browser:
                try:
                    webbrowser.open(saved_url)
                except Exception:
                    pass
            return

    username = find_kaggle_username()

    # Check if main kernel is already running with a newer rotated URL
    if not redeploy:
        main_kid = f"{username}/{KERNEL_SLUG}"
        try:
            st = subprocess.run(
                [sys.executable, "-m", "kaggle", "kernels", "status", main_kid],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if "RUNNING" in (st.stdout or "").upper():
                print(f"Existing Kaggle session {main_kid} is RUNNING; checking latest URL...", flush=True)
                latest = fetch_latest_url_from_running(main_kid, wait_s=7.0)
                if latest and check_health(latest, timeout=6):
                    URL_FILE.write_text(latest, encoding="utf-8")
                    print("\n============================================================")
                    print(f"  DUB STUDIO LIVE ON KAGGLE: {latest}")
                    print("============================================================\n")
                    if not no_browser:
                        try:
                            webbrowser.open(latest)
                        except Exception:
                            pass
                    return
        except Exception:
            pass

    kernel_id, kernel_title = pick_available_slug(username)

    print(f"Kaggle account : {username}", flush=True)
    print(f"Kernel target  : {kernel_id} (private, internet ON)", flush=True)

    push_dir = Path(tempfile.mkdtemp(prefix="kaggle_push_", dir=str(TEMP_DIR)))
    try:
        metadata = {
            "id": kernel_id,
            "title": kernel_title,
            "code_file": "kaggle_server.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true" if use_gpu else "false",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (push_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (push_dir / "kaggle_server.py").write_text(
            build_remote_script(whisper_model, include_keys),
            encoding="utf-8",
        )

        print("Pushing Dubbing Studio to Kaggle...", flush=True)
        res = None
        for push_try in range(3):
            try:
                res = subprocess.run(
                    [sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(push_dir)],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if res.returncode == 0:
                    break
            except subprocess.TimeoutExpired:
                res = None
            if push_try < 2:
                print(f"  Retrying Kaggle push ({push_try + 2}/3)...", flush=True)
                time.sleep(3)
        if not res or res.returncode != 0:
            if res:
                print(res.stdout, flush=True)
                print(res.stderr, flush=True)
            raise RuntimeError("kaggle kernels push failed.")
        print(res.stdout.strip(), flush=True)
    finally:
        shutil.rmtree(push_dir, ignore_errors=True)

    print("Streaming Kaggle boot logs for live URL (usually 25-60s)...", flush=True)
    app_url = stream_url_from_kaggle(kernel_id, timeout_s=240)
    if not app_url:
        print(f"\nTimed out waiting for URL. Check: https://www.kaggle.com/code/{kernel_id}")
        return

    print("Verifying server health...", flush=True)
    for _ in range(15):
        if check_health(app_url, timeout=5):
            break
        time.sleep(1)
    if "trycloudflare.com" in app_url:
        wait_for_local_dns(app_url, timeout_s=30)

    URL_FILE.write_text(app_url, encoding="utf-8")
    print("\n============================================================")
    print(f"  DUB STUDIO LIVE ON KAGGLE: {app_url}")
    print("============================================================\n")
    if not no_browser:
        try:
            webbrowser.open(app_url)
        except Exception:
            pass


if __name__ == "__main__":
    main()
