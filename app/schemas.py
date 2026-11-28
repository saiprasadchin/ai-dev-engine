from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class FunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: FunctionCall


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: Optional[str] = None

    # Tool response fields
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

    # Assistant tool-call fields
    tool_calls: Optional[list[ToolCall]] = None


class FunctionDefinition(BaseModel):
    name: str
    description: Optional[str] = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionDefinition


class ChatRequest(BaseModel):
    model: Optional[str] = "qwen-coder"
    messages: list[Message]

    max_tokens: int = Field(default=1024, ge=1, le=4096)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    stream: bool = False

    tools: Optional[list[ToolDefinition]] = None
    tool_choice: Optional[Any] = None