"""
llm.py — LLM API client wrapper (Groq).

Groq uses an OpenAI-compatible API, so we use the OpenAI Python SDK
pointed at Groq's base URL. This gives us async support for FastAPI.

Includes rate limit handling with exponential backoff (from previous Groq project)
and code fence stripping as a safety net for JSON parsing.
"""

import json
import re
import asyncio
from openai import AsyncOpenAI, APIError, APITimeoutError, RateLimitError
from . import config


def _strip_code_fences(text: str) -> str:
    """
    Remove markdown code fences from LLM output.
    Even with JSON mode, some models occasionally wrap output in ```json ... ```.
    """
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text).strip()
    return text


class LLMClient:
    """
    Wraps Groq API via OpenAI-compatible async client.

    Includes exponential backoff for rate limits (Groq free tier hits these often).
    """

    def __init__(self, api_key: str = None, model: str = None,
                 max_retries: int = 5, initial_backoff: float = 5.0):
        self._client = AsyncOpenAI(
            api_key=api_key or config.GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1",
        )
        self._model = model or config.GROQ_MODEL
        self._max_retries = max_retries
        self._initial_backoff = initial_backoff

    async def _call_with_backoff(self, call_fn):
        """
        Execute an API call with exponential backoff on rate limits.
        Groq free tier: 30 req/min, 6000 tokens/min.
        Backoff: 5s → 10s → 20s → 40s → 80s
        """
        for attempt in range(self._max_retries):
            try:
                return await call_fn()
            except RateLimitError:
                if attempt == self._max_retries - 1:
                    raise LLMError("Rate limit exceeded after max retries")
                wait = self._initial_backoff * (2 ** attempt)
                print(f"[LLM] Rate limited, waiting {wait}s (attempt {attempt + 1})")
                await asyncio.sleep(wait)
            except APITimeoutError:
                raise LLMError("LLM request timed out")
            except APIError as e:
                raise LLMError(f"LLM API error: {e}") from e

    async def chat(self, messages: list[dict], tools: list[dict] = None,
                   stream: bool = False, temperature: float = 0.2):
        """
        Call Groq chat completions.
        - tools: OpenAI function-calling tool schemas (optional)
        - stream: if True, returns an async iterator of chunks
        """
        async def _call():
            kwargs = {
                "model": self._model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": 2048,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            if stream:
                return await self._client.chat.completions.create(**kwargs, stream=True)
            return await self._client.chat.completions.create(**kwargs)

        return await self._call_with_backoff(_call)

    async def chat_json(self, messages: list[dict], temperature: float = 0.1) -> dict:
        """
        Call Groq with JSON response format.
        Used for guardrail classification and self-evaluation.
        Returns parsed dict, or empty dict on parse failure.
        """
        async def _call():
            return await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                max_tokens=2048,
                response_format={"type": "json_object"},
            )

        try:
            response = await self._call_with_backoff(_call)
            raw = response.choices[0].message.content or ""
            raw = _strip_code_fences(raw)
            return json.loads(raw)
        except (json.JSONDecodeError, LLMError):
            return {}

    async def chat_text(self, messages: list[dict], temperature: float = 0.2) -> str:
        """Simple text completion. Returns the assistant message content."""
        async def _call():
            return await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                max_tokens=2048,
            )

        try:
            response = await self._call_with_backoff(_call)
            return response.choices[0].message.content or ""
        except LLMError:
            raise


class LLMError(Exception):
    """Raised when an LLM call fails after retries."""
    pass
