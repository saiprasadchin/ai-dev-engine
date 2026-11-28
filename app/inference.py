
import logging
import threading
import torch

from app.model_loader import get_model
from config.settings import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
)

logger = logging.getLogger(__name__)

# Only one GPU generation request at a time.
generation_lock = threading.Lock()


def generate_response(
    messages: list,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:

    model, tokenizer = get_model()

    formatted_messages = [
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in messages
    ]

    inputs = tokenizer.apply_chat_template(
        formatted_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    input_ids = inputs["input_ids"].to("cuda:0")
    attention_mask = inputs["attention_mask"].to("cuda:0")

    generation_args = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if temperature > 0:
        generation_args["temperature"] = temperature

    with generation_lock:
        with torch.inference_mode():
            outputs = model.generate(**generation_args)

    generated_tokens = outputs[0, input_ids.shape[-1]:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return response.strip()
