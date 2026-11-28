
#!/bin/bash
set -e

echo "Starting AI Development Engine..."

uvicorn app.main:app \
    --host "${API_HOST:-0.0.0.0}" \
    --port "${API_PORT:-8000}"
