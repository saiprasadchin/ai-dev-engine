
import logging
import time
import uuid
import secrets

from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from app.inference import generate_response
from app.model_loader import load_model, get_model
from app.schemas import ChatRequest
from config.settings import (
    API_KEY,
    MODEL_NAME,
    MODEL_ID,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Development Engine",
    description="OpenAI-compatible coding model API",
    version="1.0.0",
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
    if request.stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming is not supported yet.",
        )

    if request.model and request.model != MODEL_NAME:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{request.model}' not found.",
        )

    if not request.messages:
        raise HTTPException(
            status_code=400,
            detail="Messages cannot be empty.",
        )

    start_time = time.time()

    try:
        messages = [
            message.model_dump()
            for message in request.messages
        ]

        answer = generate_response(
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )

        elapsed = time.time() - start_time

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": answer,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            },
            "processing_time_seconds": round(elapsed, 2),
        }

    except Exception as exc:
        logger.exception("Generation failed")
        raise HTTPException(
            status_code=500,
            detail=f"Generation failed: {str(exc)}",
        )
