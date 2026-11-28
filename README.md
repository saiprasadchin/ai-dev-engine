# AI Development Engine

A GPU-powered coding model API designed to connect open-source
coding models with AI development tools such as Cursor.

## Architecture

- Kaggle GPU T4 x2: Model inference
- Qwen2.5-Coder-7B-Instruct: Coding model
- FastAPI: OpenAI-compatible API
- Cloudflare Tunnel: Temporary secure HTTPS access
- Cursor: Local AI coding environment

## Project Structure

```text
ai-dev-engine/
|-- app/
|   |-- inference.py
|   |-- main.py
|   |-- model_loader.py
|   |-- schemas.py
|   |-- __init__.py
|-- config/
|   |-- settings.py
|   |-- __init__.py
|-- notebooks/
|-- scripts/
|   |-- setup.sh
|   |-- start.sh
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Model

Qwen/Qwen2.5-Coder-7B-Instruct

- 4-bit NF4 quantization
- FP16 compute
- Automatic GPU distribution

## API Endpoints

| Method | Endpoint             | Purpose                   |
| ------ | -------------------- | ------------------------- |
| GET    | /health              | Health status             |
| GET    | /v1/models           | List available models     |
| POST   | /v1/chat/completions | Generate coding responses |

## Setup

Run dependency installation:

```bash
bash scripts/setup.sh
```

Configure environment variables:

```bash
export API_KEY="your-secret-key"
export API_HOST="0.0.0.0"
export API_PORT="8000"
```

Start the API:

```bash
bash scripts/start.sh
```

## Important

- The model requires a CUDA-compatible GPU.
- Kaggle GPU sessions are temporary.
- Keep API keys outside source control.
- Cloudflare tunnel URLs are temporary.
- Streaming is not supported in the initial API version.

## Project Status

Initial implementation: In progress.
