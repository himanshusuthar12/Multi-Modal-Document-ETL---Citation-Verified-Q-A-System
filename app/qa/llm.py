"""Thin multi-provider LLM client for free-tier APIs.

Providers, in order of preference (first configured key wins):
  1. Groq      - OpenAI-compatible, generous free RPM
  2. OpenRouter- OpenAI-compatible, free model variants
  3. Gemini    - OpenAI-compatible endpoint

All calls are wrapped so callers get uniform errors, token accounting, and a
`RateLimited` exception for 429s (the pipeline retries those with backoff).

If no key is configured, `available` is False and the Q&A layer falls back to
the extractive answerer (still citation-verified, still refuses when unsure).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .. import config


class RateLimited(Exception):
    pass


class LLMUnavailable(Exception):
    pass


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    errors: int = 0
    rate_limited: int = 0
    total_latency_ms: int = 0


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    latency_ms: int = 0


@dataclass
class LLMClient:
    usage: LLMUsage = field(default_factory=LLMUsage)

    # ------------------------------------------------------------------ set-up
    @property
    def provider(self) -> str | None:
        if config.GROQ_API_KEY:
            return "groq"
        if config.OPENROUTER_API_KEY:
            return "openrouter"
        if config.GEMINI_API_KEY:
            return "gemini"
        return None

    @property
    def available(self) -> bool:
        return self.provider is not None

    def _endpoint(self) -> tuple[str, str, dict[str, str]]:
        if config.GROQ_API_KEY:
            return (
                f"{config.GROQ_BASE_URL}/chat/completions",
                config.GROQ_MODEL,
                {"Authorization": f"Bearer {config.GROQ_API_KEY}"},
            )
        if config.OPENROUTER_API_KEY:
            return (
                f"{config.OPENROUTER_BASE_URL}/chat/completions",
                config.OPENROUTER_MODEL,
                {
                    "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
                    "HTTP-Referer": "https://localhost",
                    "X-Title": "DocETL-QA",
                },
            )
        return (
            f"{config.GEMINI_BASE_URL}/chat/completions",
            config.GEMINI_MODEL,
            {"Authorization": f"Bearer {config.GEMINI_API_KEY}"},
        )

    # ------------------------------------------------------------------- calls
    async def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        retries: int = 3,
    ) -> LLMResponse:
        if not self.available:
            raise LLMUnavailable("No LLM API key configured")
        url, model, headers = self._endpoint()
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        last_err: Exception | None = None
        for attempt in range(retries):
            start = time.monotonic()
            try:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    resp = await client.post(
                        url, json=payload, headers=headers
                    )
                elapsed = int((time.monotonic() - start) * 1000)
                if resp.status_code == 429:
                    self.usage.rate_limited += 1
                    last_err = RateLimited("HTTP 429 rate limited")
                    # Respect Retry-Header if present, else exponential backoff.
                    retry_after = resp.headers.get("retry-after")
                    delay = float(retry_after) if retry_after else 2.0 * (attempt + 1)
                    import asyncio

                    await asyncio.sleep(min(delay, 30.0))
                    continue
                if resp.status_code >= 500:
                    last_err = LLMUnavailable(f"HTTP {resp.status_code}")
                    import asyncio

                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"].get("content") or ""
                usage = data.get("usage", {}) or {}
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))
                self.usage.prompt_tokens += pt
                self.usage.completion_tokens += ct
                self.usage.calls += 1
                self.usage.total_latency_ms += elapsed
                _record_event(True, elapsed, pt, ct, None, model)
                return LLMResponse(
                    text=text,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    model=model,
                    latency_ms=elapsed,
                )
            except httpx.HTTPStatusError as exc:
                last_err = exc
                self.usage.errors += 1
                _record_event(
                    False,
                    int((time.monotonic() - start) * 1000),
                    0,
                    0,
                    str(exc)[:300],
                    model,
                )
                if exc.response.status_code == 429:
                    raise RateLimited(str(exc)) from exc
                if exc.response.status_code >= 500:
                    import asyncio

                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                raise
            except Exception as exc:  # noqa: BLE001 - network errors etc.
                last_err = exc
                self.usage.errors += 1
                _record_event(
                    False,
                    int((time.monotonic() - start) * 1000),
                    0,
                    0,
                    str(exc)[:300],
                    model,
                )
                import asyncio

                await asyncio.sleep(1.0 * (attempt + 1))
        raise last_err or LLMUnavailable("LLM call failed")

    async def chat_stream(
        self,
        messages: list[dict[str, str]],
        usage: dict | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> Any:
        """Yield content chunks from a streaming chat completion."""
        if not self.available:
            raise LLMUnavailable("No LLM API key configured")
        url, model, headers = self._endpoint()
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if usage is not None:
            usage.setdefault("model", model)
        start = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                async with client.stream(
                    "POST", url, json=payload, headers=headers
                ) as resp:
                    if resp.status_code == 429:
                        self.usage.rate_limited += 1
                        raise RateLimited("HTTP 429 rate limited")
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        import json as _json

                        try:
                            data = _json.loads(data_str)
                        except ValueError:
                            continue
                        choices = data.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {}) or {}
                        piece = delta.get("content") or ""
                        if piece:
                            yield piece
                        tok = data.get("usage") or {}
                        if tok and usage is not None:
                            usage["prompt_tokens"] = int(
                                tok.get("prompt_tokens", usage.get("prompt_tokens", 0))
                            )
                            usage["completion_tokens"] = int(
                                tok.get(
                                    "completion_tokens",
                                    usage.get("completion_tokens", 0),
                                )
                            )
        except httpx.HTTPStatusError as exc:
            self.usage.errors += 1
            if exc.response.status_code == 429:
                raise RateLimited(str(exc)) from exc
            raise LLMUnavailable(str(exc)) from exc
        except httpx.HTTPError as exc:
            self.usage.errors += 1
            raise LLMUnavailable(str(exc)) from exc
        elapsed = int((time.monotonic() - start) * 1000)
        self.usage.calls += 1
        self.usage.total_latency_ms += elapsed
        pt = (usage or {}).get("prompt_tokens", 0)
        ct = (usage or {}).get("completion_tokens", 0)
        self.usage.prompt_tokens += pt
        self.usage.completion_tokens += ct
        _record_event(True, elapsed, pt, ct, None, model)

    async def caption_figure(self, bbox: Any, context: str) -> str:
        resp = await self.chat(
            [
                {
                    "role": "user",
                    "content": (
                        "You are captioning a chart/figure extracted from a "
                        "financial/compliance document. Given the figure's page "
                        "context below, write ONE factual sentence describing what "
                        "the figure likely shows. If nothing can be inferred, "
                        "reply with an empty string.\n\nContext:\n"
                        + context[:2500]
                    ),
                }
            ],
            max_tokens=120,
        )
        return resp.text.strip()[:300]


def _record_event(
    ok: bool,
    latency_ms: int,
    tokens_in: int,
    tokens_out: int,
    error: str | None,
    model: str,
) -> None:
    from .. import db

    try:
        db.execute(
            "INSERT INTO api_events (scope, document_id, ok, latency_ms, "
            "tokens_in, tokens_out, error, created_at) VALUES "
            "('ingest', NULL, ?, ?, ?, ?, ?, ?)",
            (1 if ok else 0, latency_ms, tokens_in, tokens_out, error, db.now()),
        )
    except Exception:  # noqa: BLE001 - metrics must never break the call
        pass


# Singleton used by API routes and workers.
llm = LLMClient()
