
import os
import re
import sys
import time
import threading
import subprocess
import urllib.request
from pathlib import Path

import uvicorn
from kaggle_secrets import UserSecretsClient

PROJECT_DIR = Path(__file__).resolve().parent.parent
PORT = 8000

os.chdir(PROJECT_DIR)

# 1. Load API key securely
print("Loading Kaggle secret...")

api_key = UserSecretsClient().get_secret("AI_DEV_ENGINE_API_KEY")

if not api_key or len(api_key) < 32:
    raise RuntimeError("Invalid or missing API key.")

os.environ["API_KEY"] = api_key
os.environ["API_HOST"] = "0.0.0.0"
os.environ["API_PORT"] = str(PORT)

print("API key loaded securely.")

# 2. Install Cloudflare Tunnel if necessary
cloudflared = Path("/usr/local/bin/cloudflared")

if not cloudflared.exists():
    print("Downloading Cloudflare Tunnel...")

    url = (
        "https://github.com/cloudflare/cloudflared/"
        "releases/latest/download/cloudflared-linux-amd64"
    )

    urllib.request.urlretrieve(url, cloudflared)
    cloudflared.chmod(0o755)

print("Cloudflare Tunnel is available.")

# 3. Start FastAPI in this process
print("\nStarting AI Development Engine...")
print("Qwen will load automatically onto both GPUs.")

config = uvicorn.Config(
    "app.main:app",
    host="0.0.0.0",
    port=PORT,
    log_level="info",
)

server = uvicorn.Server(config)

server_thread = threading.Thread(
    target=server.run,
    daemon=True,
)

server_thread.start()

# 4. Wait for model loading and API startup
print("\nWaiting for model and API...")

ready = False
deadline = time.time() + 2700

while time.time() < deadline:
    if not server_thread.is_alive():
        raise RuntimeError("FastAPI server stopped unexpectedly.")

    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{PORT}/health",
            timeout=5,
        ) as response:
            if response.status == 200:
                ready = True
                break
    except Exception:
        pass

    time.sleep(5)

if not ready:
    raise TimeoutError("Model/API startup timed out.")

print("\nAI Development Engine is ready!")

# 5. Start Cloudflare Quick Tunnel
print("\nStarting Cloudflare HTTPS tunnel...")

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
        print("[Cloudflare]", line.rstrip())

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

# 6. Display connection details
deadline = time.time() + 120

while time.time() < deadline and tunnel_url is None:
    if tunnel.poll() is not None:
        raise RuntimeError("Cloudflare Tunnel exited unexpectedly.")
    time.sleep(1)

if not tunnel_url:
    raise TimeoutError("Could not obtain Cloudflare HTTPS URL.")

print("\n" + "=" * 55)
print("AI DEVELOPMENT ENGINE IS ONLINE")
print("=" * 55)
print("API Base URL:", tunnel_url + "/v1")
print("Health URL:", tunnel_url + "/health")
print("Model:", "qwen-coder")
print("API key: Use the value stored in Kaggle Secrets.")
print("=" * 55)
print("\nKeep this Kaggle session running while using Cursor.")

# 7. Keep server and tunnel alive
try:
    while server_thread.is_alive() and tunnel.poll() is None:
        time.sleep(2)
except KeyboardInterrupt:
    print("\nStopping AI Development Engine...")
finally:
    server.should_exit = True
    tunnel.terminate()
    tunnel.wait(timeout=15)
    server_thread.join(timeout=15)
    print("AI Development Engine stopped.")
