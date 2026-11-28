
from pydantic import BaseModel, Field
from typing import Literal, Optional, Any


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: Optional[str] = "qwen-coder"
    messages: list[Message]

    max_tokens: int = Field(
        default=1024,
        ge=1,
        le=4096,
    )

    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )

    stream: bool = False

    tools: Optional[list[dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
