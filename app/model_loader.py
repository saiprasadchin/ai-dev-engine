
import logging
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

from config.settings import (
    MODEL_ID,
    LOAD_IN_4BIT,
    BNB_4BIT_QUANT_TYPE,
    BNB_4BIT_COMPUTE_DTYPE,
    BNB_4BIT_USE_DOUBLE_QUANT,
    DEVICE_MAP,
)

logger = logging.getLogger(__name__)

tokenizer = None
model = None


def load_model():
    global tokenizer, model

    if model is not None:
        logger.info("Model already loaded.")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    logger.info("Loading tokenizer: %s", MODEL_ID)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    compute_dtype = getattr(
        torch,
        BNB_4BIT_COMPUTE_DTYPE
    )

    quant_config = BitsAndBytesConfig(
        load_in_4bit=LOAD_IN_4BIT,
        bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=BNB_4BIT_USE_DOUBLE_QUANT,
    )

    logger.info("Loading model onto available GPUs...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quant_config,
        device_map=DEVICE_MAP,
        dtype=torch.float16,
    )

    model.eval()

    logger.info("Model loaded successfully.")
    logger.info("GPU count: %s", torch.cuda.device_count())
    logger.info("Device map: %s", model.hf_device_map)

    return model, tokenizer


def get_model():
    if model is None or tokenizer is None:
        raise RuntimeError("Model has not been loaded.")

    return model, tokenizer
