
#!/bin/bash
set -e

echo "Preparing AI Development Engine..."

python -m pip install --upgrade pip

python -m pip install \
    "transformers==5.24.1" \
    "bitsandbytes==0.50.2" \
    accelerate \
    fastapi \
    "uvicorn[standard]" \
    pydantic \
    requests \
    nest-asyncio

echo "Dependency installation completed."
