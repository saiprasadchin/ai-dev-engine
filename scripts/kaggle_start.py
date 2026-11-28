
import os
import re
import sys
import time
import threading
import subprocess
import urllib.request
import urllib.error
from pathlib import Path

import uvicorn
from kaggle_secrets import UserSecretsClient


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
PORT = int(os.getenv("API_PORT", "8000"))
STARTUP_TIMEOUT = 2700
TUNNEL_TIMEOUT = 120

CLOUDFLARED = Path("/usr/local/bin/cloudflared")


# ============================================================
# 1. PROJECT PATH AND PYTHON IMPORTS
# ============================================================

PROJECT_DIR = PROJECT_DIR.resolve()

# Ensure Python can import app, config, and other project packages.
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

os.chdir(PROJECT_DIR)

print("=" * 60)
print("AI DEVELOPMENT ENGINE")
print("=" * 60)
print("Project directory:", PROJECT_DIR)
print("Python executable:", sys.executable)


# Verify required project files.
required_files = [
    PROJECT_DIR / "app" / "__init__.py",
    PROJECT_DIR / "app" / "main.py",
    PROJECT_DIR / "app" / "inference.py",
    PROJECT_DIR / "app" / "schemas.py",
    PROJECT_DIR / "config" / "settings.py",
]

missing_files = [
    str(path)
    for path in required_files
    if not path.exists()
]

if missing_files:
    raise FileNotFoundError(
        "Required project files are missing:\n"
        + "\n".join(missing_files)
    )

# Fail early if application imports are broken.
import app.main

print("Project imports verified.")


# ============================================================
# 2. LOAD KAGGLE SECRET SECURELY
# ============================================================

print("\nLoading Kaggle secret...")

api_key = UserSecretsClient().get_secret(
    "AI_DEV_ENGINE_API_KEY"
)

if not api_key or len(api_key) < 32:
    raise RuntimeError(
        "Invalid or missing AI_DEV_ENGINE_API_KEY secret."
    )

os.environ["API_KEY"] = api_key
os.environ["API_HOST"] = "0.0.0.0"
os.environ["API_PORT"] = str(PORT)

print("API key loaded securely.")


# ============================================================
# 3. INSTALL CLOUDFLARE TUNNEL IF REQUIRED
# ============================================================

if not CLOUDFLARED.exists():
    print("\nDownloading Cloudflare Tunnel...")

    download_url = (
        "https://github.com/cloudflare/cloudflared/"
        "releases/latest/download/cloudflared-linux-amd64"
    )

    CLOUDFLARED.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    urllib.request.urlretrieve(
        download_url,
        CLOUDFLARED,
    )

    CLOUDFLARED.chmod(0o755)

if not os.access(CLOUDFLARED, os.X_OK):
    raise RuntimeError(
        "Cloudflare Tunnel is not executable."
    )

print("Cloudflare Tunnel is available.")


# ============================================================
# 4. START FASTAPI
# ============================================================

print("\nStarting AI Development Engine...")
print("Loading Qwen onto available GPUs...")

config = uvicorn.Config(
    "app.main:app",
    host="0.0.0.0",
    port=PORT,
    log_level="info",
    app_dir=str(PROJECT_DIR),
)

server = uvicorn.Server(config)

server_thread = threading.Thread(
    target=server.run,
    name="fastapi-server",
    daemon=True,
)

server_thread.start()


# ============================================================
# 5. WAIT FOR MODEL AND API
# ============================================================

print("\nWaiting for model and API...")

ready = False
deadline = time.time() + STARTUP_TIMEOUT

while time.time() < deadline:

    if not server_thread.is_alive():
        raise RuntimeError(
            "FastAPI server stopped unexpectedly. "
            "Check the Uvicorn traceback above."
        )

    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{PORT}/health",
            timeout=5,
        ) as response:

            if response.status == 200:
                ready = True
                break

    except (
        urllib.error.URLError,
        TimeoutError,
        ConnectionError,
    ):
        pass

    time.sleep(5)

if not ready:
    raise TimeoutError(
        "Model/API startup timed out after "
        f"{STARTUP_TIMEOUT} seconds."
    )

print("\nAI Development Engine is ready!")


# ============================================================
# 6. START CLOUDFLARE QUICK TUNNEL
# ============================================================

print("\nStarting Cloudflare HTTPS tunnel...")

tunnel = subprocess.Popen(
    [
        str(CLOUDFLARED),
        "tunnel",
        "--no-autoupdate",
        "--url",
        f"http://127.0.0.1:{PORT}",
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)


tunnel_url = None
tunnel_lock = threading.Lock()


def read_tunnel_output():
    global tunnel_url

    if tunnel.stdout is None:
        return

    for line in tunnel.stdout:

        print("[Cloudflare]", line.rstrip())

        match = re.search(
            r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
            line,
        )

        if match:
            with tunnel_lock:
                tunnel_url = match.group(0)


reader = threading.Thread(
    target=read_tunnel_output,
    name="cloudflare-output",
    daemon=True,
)

reader.start()


# ============================================================
# 7. WAIT FOR TUNNEL URL
# ============================================================

print("\nWaiting for Cloudflare HTTPS URL...")

deadline = time.time() + TUNNEL_TIMEOUT

while time.time() < deadline:

    if tunnel.poll() is not None:
        raise RuntimeError(
            "Cloudflare Tunnel exited unexpectedly."
        )

    with tunnel_lock:
        if tunnel_url:
            break

    time.sleep(1)

with tunnel_lock:
    final_tunnel_url = tunnel_url

if not final_tunnel_url:
    raise TimeoutError(
        "Could not obtain Cloudflare HTTPS URL."
    )


# ============================================================
# 8. DISPLAY CONNECTION DETAILS
# ============================================================

print("\n" + "=" * 60)
print("AI DEVELOPMENT ENGINE IS ONLINE")
print("=" * 60)

print("API Base URL:", final_tunnel_url + "/v1")
print("Health URL:", final_tunnel_url + "/health")
print("Models URL:", final_tunnel_url + "/v1/models")
print("Model:", "qwen-coder")
print("API key: Stored securely in Kaggle Secrets.")

print("=" * 60)

print(
    "\nConfigure Continue using the API Base URL above."
)

print(
    "Keep this Kaggle session running while using Continue."
)


# ============================================================
# 9. KEEP SERVER AND TUNNEL ALIVE
# ============================================================

try:

    while (
        server_thread.is_alive()
        and tunnel.poll() is None
    ):
        time.sleep(2)

    if not server_thread.is_alive():
        raise RuntimeError(
            "FastAPI server stopped unexpectedly."
        )

    if tunnel.poll() is not None:
        raise RuntimeError(
            "Cloudflare Tunnel stopped unexpectedly."
        )

except KeyboardInterrupt:

    print("\nStopping AI Development Engine...")

finally:

    print("\nShutting down services...")

    server.should_exit = True

    if tunnel.poll() is None:
        tunnel.terminate()

        try:
            tunnel.wait(timeout=15)
        except subprocess.TimeoutExpired:
            tunnel.kill()
            tunnel.wait()

    server_thread.join(timeout=30)

    print("AI Development Engine stopped.")
