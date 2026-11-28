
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


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
PORT = 8000

os.chdir(PROJECT_DIR)

# Make the project package available to Python.
sys.path.insert(0, str(PROJECT_DIR))


# --------------------------------------------------
# 2. Load API key securely
# --------------------------------------------------

print("Loading Kaggle secret...")

api_key = UserSecretsClient().get_secret(
    "AI_DEV_ENGINE_API_KEY"
)

if not api_key or len(api_key) < 32:
    raise RuntimeError("Invalid or missing API key.")

os.environ["API_KEY"] = api_key
os.environ["API_HOST"] = "0.0.0.0"
os.environ["API_PORT"] = str(PORT)

print("API key loaded securely.")


# --------------------------------------------------
# 3. Import FastAPI application
# --------------------------------------------------

print("Importing FastAPI application...")

from app.main import app

print("FastAPI application imported successfully.")


# --------------------------------------------------
# 4. Install Cloudflare Tunnel if necessary
# --------------------------------------------------

cloudflared = Path("/usr/local/bin/cloudflared")

if not cloudflared.exists():

    print("Downloading Cloudflare Tunnel...")

    cloudflared.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    url = (
        "https://github.com/cloudflare/cloudflared/"
        "releases/latest/download/cloudflared-linux-amd64"
    )

    urllib.request.urlretrieve(
        url,
        cloudflared,
    )

    cloudflared.chmod(0o755)

print("Cloudflare Tunnel is available.")


# --------------------------------------------------
# 5. Start FastAPI
# --------------------------------------------------

print("\nStarting AI Development Engine...")
print("Qwen will load automatically onto both GPUs.")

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
)

server_thread.start()


# --------------------------------------------------
# 6. Wait until Qwen is fully loaded
# --------------------------------------------------

print("\nWaiting for Qwen model readiness...")

ready = False
deadline = time.time() + 2700

while time.time() < deadline:

    if not server_thread.is_alive():
        raise RuntimeError(
            "FastAPI server stopped unexpectedly. "
            "Check the traceback above."
        )

    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{PORT}/health",
            timeout=5,
        ) as response:

            if response.status == 200:

                import json

                health = json.loads(
                    response.read().decode("utf-8")
                )

                if health.get("model_status") == "loaded":
                    ready = True
                    break

    except Exception:
        pass

    time.sleep(5)


if not ready:
    raise TimeoutError(
        "Qwen model/API startup timed out."
    )

print("\nQwen model and FastAPI are ready.")


# --------------------------------------------------
# 7. Start Cloudflare HTTPS Tunnel
# --------------------------------------------------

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


# --------------------------------------------------
# 8. Wait for tunnel URL
# --------------------------------------------------

deadline = time.time() + 120

while time.time() < deadline and tunnel_url is None:

    if tunnel.poll() is not None:
        raise RuntimeError(
            "Cloudflare Tunnel exited unexpectedly."
        )

    time.sleep(1)


if not tunnel_url:
    raise TimeoutError(
        "Could not obtain Cloudflare HTTPS URL."
    )


# --------------------------------------------------
# 9. Display connection details
# --------------------------------------------------

print("\n" + "=" * 55)
print("AI DEVELOPMENT ENGINE IS ONLINE")
print("=" * 55)

print("API Base URL:", tunnel_url + "/v1")
print("Health URL:", tunnel_url + "/health")
print("Model:", "qwen-coder")
print("API key: Stored securely in Kaggle Secrets")

print("=" * 55)
print("\nKeep this Kaggle session running.")


# --------------------------------------------------
# 10. Keep server and tunnel alive
# --------------------------------------------------

try:

    while server_thread.is_alive() and tunnel.poll() is None:
        time.sleep(2)

except KeyboardInterrupt:

    print("\nStopping AI Development Engine...")

finally:

    server.should_exit = True

    tunnel.terminate()

    try:
        tunnel.wait(timeout=15)
    except subprocess.TimeoutExpired:
        tunnel.kill()

    server_thread.join(timeout=15)

    print("AI Development Engine stopped.")
