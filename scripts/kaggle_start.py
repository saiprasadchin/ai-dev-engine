
import os
import re
import sys
import json
import time
import threading
import subprocess
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
PORT = 8000

os.chdir(PROJECT_DIR)

# IMPORTANT: Make the project root importable.
sys.path.insert(0, str(PROJECT_DIR))

# 1. Load Kaggle API secret
print("Loading Kaggle secret...", flush=True)

from kaggle_secrets import UserSecretsClient

api_key = UserSecretsClient().get_secret("AI_DEV_ENGINE_API_KEY")

if not api_key or len(api_key) < 32:
    raise RuntimeError("Missing or invalid Kaggle API key.")

os.environ["API_KEY"] = api_key
os.environ["API_HOST"] = "0.0.0.0"
os.environ["API_PORT"] = str(PORT)

# 2. Download Cloudflare if necessary
cloudflared = Path("/usr/local/bin/cloudflared")

if not cloudflared.exists():
    print("Downloading Cloudflare Tunnel...", flush=True)

    url = (
        "https://github.com/cloudflare/cloudflared/"
        "releases/latest/download/cloudflared-linux-amd64"
    )

    urllib.request.urlretrieve(url, cloudflared)
    cloudflared.chmod(0o755)

# 3. Import the FastAPI application directly.
# This avoids Uvicorn failing to find the app package.
print("Importing FastAPI application...", flush=True)

import uvicorn
from app.main import app

# 4. Start API in this same Python process
print("Starting FastAPI and loading Qwen...", flush=True)

config = uvicorn.Config(
    app,
    host="0.0.0.0",
    port=PORT,
    log_level="info",
)

server = uvicorn.Server(config)

server_thread = threading.Thread(
    target=server.run,
    daemon=True,
    name="AI-Development-Engine",
)

server_thread.start()

# 5. Wait for the actual model to load.
print("Waiting for Qwen model readiness...", flush=True)

ready = False
deadline = time.time() + 2700

while time.time() < deadline:
    if not server_thread.is_alive():
        raise RuntimeError(
            "FastAPI stopped. Check the error printed above."
        )

    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{PORT}/health",
            timeout=5,
        ) as response:

            health = json.loads(response.read().decode())

            if (
                health.get("status") == "running"
                and health.get("model_status") == "loaded"
            ):
                ready = True
                break

    except Exception:
        pass

    time.sleep(5)

if not ready:
    raise TimeoutError("Qwen model did not become ready.")

print("Qwen model and FastAPI are ready.", flush=True)

# 6. Start Cloudflare tunnel
print("Starting Cloudflare HTTPS tunnel...", flush=True)

tunnel = subprocess.Popen(
    [
        str(cloudflared),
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

def read_tunnel_output():
    global tunnel_url

    for line in tunnel.stdout:
        print("[Cloudflare]", line.rstrip(), flush=True)

        match = re.search(
            r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
            line,
        )

        if match:
            tunnel_url = match.group(0)

reader = threading.Thread(
    target=read_tunnel_output,
    daemon=True,
)

reader.start()

deadline = time.time() + 120

while time.time() < deadline and tunnel_url is None:
    if tunnel.poll() is not None:
        raise RuntimeError("Cloudflare tunnel stopped unexpectedly.")

    if not server_thread.is_alive():
        raise RuntimeError("FastAPI server stopped unexpectedly.")

    time.sleep(1)

if not tunnel_url:
    raise TimeoutError("Cloudflare URL was not generated.")

# 7. Display connection information
print("\n" + "=" * 55, flush=True)
print("AI DEVELOPMENT ENGINE IS ONLINE", flush=True)
print("=" * 55, flush=True)
print("API Base URL:", tunnel_url + "/v1", flush=True)
print("Health URL:", tunnel_url + "/health", flush=True)
print("Model: qwen-coder", flush=True)
print("API key: Stored securely in Kaggle Secrets", flush=True)
print("=" * 55, flush=True)
print("Keep this Kaggle session running.", flush=True)

# 8. Keep both services alive
try:
    while server_thread.is_alive() and tunnel.poll() is None:
        time.sleep(2)

    if not server_thread.is_alive():
        raise RuntimeError("FastAPI server stopped.")

    if tunnel.poll() is not None:
        raise RuntimeError("Cloudflare tunnel stopped.")

except KeyboardInterrupt:
    print("Stopping AI Development Engine...", flush=True)

finally:
    server.should_exit = True

    if tunnel.poll() is None:
        tunnel.terminate()
        tunnel.wait(timeout=15)

    server_thread.join(timeout=15)

    print("AI Development Engine stopped.", flush=True)
