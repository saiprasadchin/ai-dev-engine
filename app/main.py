import json
import logging
import secrets
import time
import uuid

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.inference import generate_completion
from app.model_loader import get_model, load_model
from app.schemas import ChatRequest
from config.settings import API_KEY, MODEL_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Development Engine",
    description="OpenAI-compatible coding model API",
    version="1.2.0",
)

security = HTTPBearer(auto_error=False)


def verify_api_key(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    if not API_KEY:
        raise HTTPException(
            status_code=500,
            detail="API key is not configured.",
        )

    if (
        credentials is None
        or not secrets.compare_digest(
            credentials.credentials,
            API_KEY,
        )
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
        )

    return True


@app.on_event("startup")
def startup_event():
    logger.info("Starting AI Development Engine...")
    load_model()
    logger.info("AI Development Engine started.")


@app.get("/health")
def health_check():
    try:
        get_model()
        model_status = "loaded"
    except RuntimeError:
        model_status = "not_loaded"

    return {
        "status": "running",
        "model": MODEL_NAME,
        "model_status": model_status,
    }


@app.get("/v1/models")
def list_models(_: bool = Depends(verify_api_key)):
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "owned_by": "local",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(
    request: ChatRequest,
    _: bool = Depends(verify_api_key),
):
    if not request.messages:
        raise HTTPException(
            status_code=400,
            detail="Messages cannot be empty.",
        )

    if request.model and request.model != MODEL_NAME:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{request.model}' not found.",
        )

    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    messages = [
        message.model_dump(exclude_none=True)
        for message in request.messages
    ]

    tools = None

    if request.tools and request.tool_choice != "none":
        tools = [
            tool.model_dump(exclude_none=True)
            for tool in request.tools
        ]

    def run_generation():
        return generate_completion(
            messages=messages,
            tools=tools,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )

    if request.stream:

        def stream_chunks():
            try:
                # Generation is buffered so that tool calls can be parsed
                # before sending the OpenAI-compatible SSE response.
                result = run_generation()

                if result["tool_calls"]:
                    delta = {
                        "tool_calls": [
                            {
                                "index": index,
                                **tool_call,
                            }
                            for index, tool_call
                            in enumerate(result["tool_calls"])
                        ]
                    }
                    finish_reason = "tool_calls"
                else:
                    delta = {
                        "content": result["content"] or ""
                    }
                    finish_reason = "stop"

                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_NAME,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish_reason,
                        }
                    ],
                }

                yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"

            except Exception:
                logger.exception("Streaming generation failed")

                error = {
                    "error": {
                        "message": "Streaming generation failed.",
                        "type": "server_error",
                    }
                }

                yield f"data: {json.dumps(error)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            stream_chunks(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        start_time = time.time()
        result = run_generation()
        elapsed = time.time() - start_time

        if result["tool_calls"]:
            assistant_message = {
                "role": "assistant",
                "content": None,
                "tool_calls": result["tool_calls"],
            }
            finish_reason = "tool_calls"
        else:
            assistant_message = {
                "role": "assistant",
                "content": result["content"] or "",
            }
            finish_reason = "stop"

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": assistant_message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": (
                    result["prompt_tokens"]
                    + result["completion_tokens"]
                ),
            },
            "processing_time_seconds": round(elapsed, 2),
        }

    except Exception as exc:
        logger.exception("Generation failed")

        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {str(exc)}",
        )