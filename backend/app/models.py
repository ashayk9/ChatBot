"""
models.py — Pydantic models for the API boundary only.

These validate incoming requests and structure outgoing responses.
Everything internal uses raw dicts.
"""

from pydantic import BaseModel
from typing import Literal


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    stream: bool = False
    appliance: str | None = None  # "refrigerator" or "dishwasher" — from UI selector


class ChatResponse(BaseModel):
    content: str
