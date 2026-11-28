
#!/bin/bash
set -e

echo "Preparing AI Development Engine..."

python -m pip install --upgrade pip

python -m pip install -r requirements.txt

echo "Dependency installation completed."
