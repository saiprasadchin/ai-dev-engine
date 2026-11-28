
import logging
import threading
import torch

from transformers import TextIteratorStreamer

from app.model_loader import get_model
from config.settings import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
)

logger = logging.getLogger(__name__)

# Only one generation request at a time.
generation_lock = threading.Lock()


def prepare_inputs(messages, tokenizer):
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

    return {
        "input_ids": inputs["input_ids"].to("cuda:0"),
        "attention_mask": inputs["attention_mask"].to("cuda:0"),
    }


def build_generation_args(
    inputs,
    tokenizer,
    max_tokens,
    temperature,
):
    args = {
        **inputs,
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if temperature > 0:
        args["temperature"] = temperature

    return args


def generate_response(
    messages: list,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:

    model, tokenizer = get_model()

    inputs = prepare_inputs(messages, tokenizer)

    generation_args = build_generation_args(
        inputs,
        tokenizer,
        max_tokens,
        temperature,
    )

    with generation_lock:
        with torch.inference_mode():
            outputs = model.generate(**generation_args)

    generated_tokens = outputs[0, inputs["input_ids"].shape[-1]:]

    return tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()


def generate_response_stream(
    messages: list,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
):
    model, tokenizer = get_model()

    inputs = prepare_inputs(messages, tokenizer)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=120,
    )

    generation_args = build_generation_args(
        inputs,
        tokenizer,
        max_tokens,
        temperature,
    )

    def run_generation():
        try:
            with generation_lock:
                with torch.inference_mode():
                    model.generate(
                        **generation_args,
                        streamer=streamer,
                    )
        except Exception:
            logger.exception("Streaming generation failed")
            streamer.end()

    generation_thread = threading.Thread(
        target=run_generation,
        daemon=True,
    )

    generation_thread.start()

    try:
        for text_chunk in streamer:
            if text_chunk:
                yield text_chunk
    finally:
        generation_thread.join(timeout=10)



# import logging
# import threading
# import torch

# from app.model_loader import get_model
# from config.settings import (
#     DEFAULT_MAX_TOKENS,
#     DEFAULT_TEMPERATURE,
# )

# logger = logging.getLogger(__name__)

# # Only one GPU generation request at a time.
# generation_lock = threading.Lock()


# def generate_response(
#     messages: list,
#     max_tokens: int = DEFAULT_MAX_TOKENS,
#     temperature: float = DEFAULT_TEMPERATURE,
# ) -> str:

#     model, tokenizer = get_model()

#     formatted_messages = [
#         {
#             "role": message["role"],
#             "content": message["content"],
#         }
#         for message in messages
#     ]

#     inputs = tokenizer.apply_chat_template(
#         formatted_messages,
#         tokenize=True,
#         add_generation_prompt=True,
#         return_dict=True,
#         return_tensors="pt",
#     )

#     input_ids = inputs["input_ids"].to("cuda:0")
#     attention_mask = inputs["attention_mask"].to("cuda:0")

#     generation_args = {
#         "input_ids": input_ids,
#         "attention_mask": attention_mask,
#         "max_new_tokens": max_tokens,
#         "do_sample": temperature > 0,
#         "pad_token_id": tokenizer.eos_token_id,
#     }

#     if temperature > 0:
#         generation_args["temperature"] = temperature

#     with generation_lock:
#         with torch.inference_mode():
#             outputs = model.generate(**generation_args)

#     generated_tokens = outputs[0, input_ids.shape[-1]:]

#     response = tokenizer.decode(
#         generated_tokens,
#         skip_special_tokens=True,
#     )

#     return response.strip()
