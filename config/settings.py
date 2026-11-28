
import os


# Model configuration
MODEL_ID = os.getenv(
    "MODEL_ID",
    "Qwen/Qwen2.5-Coder-7B-Instruct"
)

MODEL_NAME = os.getenv("MODEL_NAME", "qwen-coder")

# Quantization configuration
LOAD_IN_4BIT = True
BNB_4BIT_QUANT_TYPE = "nf4"
BNB_4BIT_COMPUTE_DTYPE = "float16"
BNB_4BIT_USE_DOUBLE_QUANT = True

# API configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

API_KEY = os.getenv("API_KEY", "")

# Generation defaults
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.2

# GPU configuration
DEVICE_MAP = "auto"
