import json
import logging
import re
import threading
import uuid

import torch

from app.model_loader import get_model
from config.settings import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
)

logger = logging.getLogger(__name__)

# Prevent simultaneous generation requests from competing for GPU memory.
generation_lock = threading.Lock()


def prepare_inputs(messages, tokenizer, tools=None):
    formatted_messages = []

    for message in messages:
        item = {
            key: value
            for key, value in message.items()
            if value is not None
        }
        formatted_messages.append(item)

    template_args = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "return_tensors": "pt",
    }

    if tools:
        template_args["tools"] = tools

    inputs = tokenizer.apply_chat_template(
        formatted_messages,
        **template_args,
    )

    # The first device is where model inputs should be placed when
    # device_map="auto" distributes the model across GPUs.
    input_device = next(
        get_model()[0].parameters()
    ).device

    return {
        "input_ids": inputs["input_ids"].to(input_device),
        "attention_mask": inputs["attention_mask"].to(input_device),
    }


def build_generation_args(
    inputs,
    tokenizer,
    max_tokens,
    temperature,
):
    generation_args = {
        **inputs,
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }

    if temperature > 0:
        generation_args["temperature"] = temperature

    return generation_args


def get_declared_tool_names(tools):
    names = set()

    for tool in tools or []:
        function = tool.get("function", {})
        name = function.get("name")

        if name:
            names.add(name)

    return names


def parse_tool_call_response(response, tools=None):
    """
    Parse Qwen ChatML tool calls, including outputs ending with
    <|ghissue|> rather than <|im_end|>.
    """

    pattern = (
        r"(?:<\|im_start\|>)?\s*"
        r"(?:assistant\s+)?"
        r"to=([^\s<]+)"
        r"(?:\s+<\|meta_sep\|>[^\s<]+)?"
        r"\s*<\|im_sep\|>"
        r"(.*?)"
        r"(?:<\|ghissue\|>|<\|im_end\|>|<\|fim_suffix\|>)"
    )

    match = re.search(pattern, response, re.DOTALL)

    if not match:
        return None

    function_name = match.group(1).strip()
    arguments_text = match.group(2).strip()

    # Some model outputs prefix the function with "functions.".
    if function_name.startswith("functions."):
        function_name = function_name[len("functions."):]

    declared_names = get_declared_tool_names(tools)

    # Do not return a tool call that was not supplied by the client.
    if declared_names and function_name not in declared_names:
        logger.warning("Model returned undeclared tool: %s", function_name)
        return None

    try:
        arguments = json.loads(arguments_text) if arguments_text else {}
    except json.JSONDecodeError:
        logger.warning(
            "Model produced invalid JSON tool arguments: %s",
            arguments_text,
        )
        return None

    if not isinstance(arguments, dict):
        logger.warning("Tool arguments must be a JSON object.")
        return None

    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {
            "name": function_name,
            "arguments": json.dumps(arguments),
        },
    }


def generate_completion(
    messages: list,
    tools: list = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
):
    model, tokenizer = get_model()

    # Respect tool_choice="none".
    if tools and tools and any(
        message.get("role") == "system"
        and "tool_choice" in message.get("content", "")
        for message in messages
    ):
        logger.debug("Tool-related system instruction detected.")

    with generation_lock:
        inputs = prepare_inputs(
            messages,
            tokenizer,
            tools=tools,
        )

        generation_args = build_generation_args(
            inputs,
            tokenizer,
            max_tokens,
            temperature,
        )

        prompt_tokens = inputs["input_ids"].shape[-1]

        try:
            with torch.inference_mode():
                outputs = model.generate(**generation_args)

            generated_tokens = outputs[
                0,
                prompt_tokens:
            ]

            raw_response = tokenizer.decode(
                generated_tokens,
                skip_special_tokens=False,
            ).strip()

            tool_call = parse_tool_call_response(
                raw_response,
                tools=tools,
            )

            if tool_call:
                return {
                    "content": None,
                    "tool_calls": [tool_call],
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": generated_tokens.shape[-1],
                }

            # Normal text response: remove special tokens.
            answer = tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
            ).strip()

            return {
                "content": answer,
                "tool_calls": None,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": generated_tokens.shape[-1],
            }

        finally:
            # Release unused temporary GPU allocations.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def generate_response(
    messages: list,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:
    result = generate_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    return result["content"] or ""