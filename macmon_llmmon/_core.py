from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import AsyncIterator, Callable, Iterator, Optional

import httpx

from ._exporter import Exporter


@dataclass
class Options:
    endpoint: str
    app: str = ""
    feature: str = ""
    log_prompts: bool = False
    transport: Optional[httpx.BaseTransport] = None
    async_transport: Optional[httpx.AsyncBaseTransport] = None


def Wrap(opts: Options) -> "LLMMonTransport":
    return LLMMonTransport(opts)


# ── stream wrappers ───────────────────────────────────────────────────────────

class _SyncRecordingStream(httpx.SyncByteStream):
    def __init__(
        self,
        stream: httpx.SyncByteStream,
        on_done: Callable[[bytes], None],
        on_first_chunk: Callable[[], None],
    ) -> None:
        self._stream = stream
        self._on_done = on_done
        self._on_first_chunk = on_first_chunk
        self._buf: list[bytes] = []
        self._first = False
        self._closed = False

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._stream:
            if chunk and not self._first:
                self._first = True
                self._on_first_chunk()
            self._buf.append(chunk)
            yield chunk

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._on_done(b"".join(self._buf))
        self._stream.close()


class _AsyncRecordingStream(httpx.AsyncByteStream):
    def __init__(
        self,
        stream: httpx.AsyncByteStream,
        on_done: Callable[[bytes], None],
        on_first_chunk: Callable[[], None],
    ) -> None:
        self._stream = stream
        self._on_done = on_done
        self._on_first_chunk = on_first_chunk
        self._buf: list[bytes] = []
        self._first = False
        self._closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._stream:
            if chunk and not self._first:
                self._first = True
                self._on_first_chunk()
            self._buf.append(chunk)
            yield chunk

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            self._on_done(b"".join(self._buf))
        await self._stream.aclose()


# ── transport ─────────────────────────────────────────────────────────────────

class LLMMonTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    def __init__(self, opts: Options) -> None:
        self._app = opts.app
        self._feature = opts.feature
        self._log_prompts = opts.log_prompts
        self._exporter = Exporter(opts.endpoint)
        self._sync = opts.transport or httpx.HTTPTransport()
        self._async = opts.async_transport or httpx.AsyncHTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        provider = _detect_provider(request.url.host)
        if not provider:
            return self._sync.handle_request(request)

        req_body = request.content
        is_stream = _is_streaming(req_body)
        start = time.monotonic()

        try:
            response = self._sync.handle_request(request)
        except Exception as exc:
            rec = _make_record(provider, req_body, b"", 0, _ms(start), 0,
                               self._app, self._feature, self._log_prompts)
            rec["error"] = str(exc)
            self._exporter.send(rec)
            raise

        latency_ms = _ms(start)

        if is_stream and response.status_code == 200:
            ttft: list[int] = [0]
            t0 = start

            def on_first() -> None:
                ttft[0] = _ms(t0)

            def on_done(buf: bytes) -> None:
                rec = _parse_stream_record(provider, req_body, buf, response.status_code,
                                           latency_ms, ttft[0], self._app, self._feature, self._log_prompts)
                self._exporter.send(rec)

            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                stream=_SyncRecordingStream(response.stream, on_done, on_first),
                extensions=response.extensions,
            )

        chunks = list(response.stream)
        body = b"".join(chunks)
        rec = _make_record(provider, req_body, body, response.status_code,
                           latency_ms, 0, self._app, self._feature, self._log_prompts)
        self._exporter.send(rec)

        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            content=body,
            extensions=response.extensions,
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        provider = _detect_provider(request.url.host)
        if not provider:
            return await self._async.handle_async_request(request)

        req_body = request.content
        is_stream = _is_streaming(req_body)
        start = time.monotonic()

        try:
            response = await self._async.handle_async_request(request)
        except Exception as exc:
            rec = _make_record(provider, req_body, b"", 0, _ms(start), 0,
                               self._app, self._feature, self._log_prompts)
            rec["error"] = str(exc)
            self._exporter.send(rec)
            raise

        latency_ms = _ms(start)

        if is_stream and response.status_code == 200:
            ttft: list[int] = [0]
            t0 = start

            def on_first() -> None:
                ttft[0] = _ms(t0)

            def on_done(buf: bytes) -> None:
                rec = _parse_stream_record(provider, req_body, buf, response.status_code,
                                           latency_ms, ttft[0], self._app, self._feature, self._log_prompts)
                self._exporter.send(rec)

            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                stream=_AsyncRecordingStream(response.stream, on_done, on_first),
                extensions=response.extensions,
            )

        chunks: list[bytes] = []
        async for chunk in response.stream:
            chunks.append(chunk)
        body = b"".join(chunks)
        rec = _make_record(provider, req_body, body, response.status_code,
                           latency_ms, 0, self._app, self._feature, self._log_prompts)
        self._exporter.send(rec)

        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            content=body,
            extensions=response.extensions,
        )


# ── parsing ───────────────────────────────────────────────────────────────────

def _ms(start: float) -> int:
    return int((time.monotonic() - start) * 1000)


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _detect_provider(host: str) -> str:
    if "api.openai.com" in host:
        return "openai"
    if "api.anthropic.com" in host:
        return "anthropic"
    if "generativelanguage.googleapis.com" in host:
        return "gemini"
    if "openrouter.ai" in host:
        return "openrouter"
    if "api.mistral.ai" in host:
        return "mistral"
    if "api.cohere.com" in host:
        return "cohere"
    if "api.groq.com" in host:
        return "groq"
    return ""


def _is_streaming(body: bytes) -> bool:
    return b'"stream":true' in body or b'"stream": true' in body


def _extract_prompt_text(messages: list) -> str:
    parts = []
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            parts.append(f"{m.get('role', '')}: {content}")
    return "\n".join(parts)


def _make_record(
    provider: str, req_body: bytes, resp_body: bytes,
    status: int, latency_ms: int, ttft_ms: int,
    app: str, feature: str, log_prompts: bool,
) -> dict:
    rec: dict = {
        "timestamp": _ts(),
        "provider": provider,
        "app": app,
        "latency_ms": latency_ms,
        "status_code": status,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    if feature:
        rec["feature"] = feature
    if ttft_ms:
        rec["ttft_ms"] = ttft_ms

    try:
        rq = json.loads(req_body)
    except Exception:
        rq = {}

    rec["model"] = rq.get("model", "")
    rec["streaming"] = rq.get("stream", False)
    if log_prompts:
        rec["prompt_text"] = _extract_prompt_text(rq.get("messages", []))

    if resp_body:
        try:
            rp = json.loads(resp_body)
        except Exception:
            rp = {}

        if not rec["model"] and rp.get("model"):
            rec["model"] = rp["model"]

        usage = rp.get("usage") or {}
        if usage.get("total_tokens"):
            rec["prompt_tokens"] = usage.get("prompt_tokens", 0)
            rec["completion_tokens"] = usage.get("completion_tokens", 0)
            rec["total_tokens"] = usage["total_tokens"]
        elif usage.get("input_tokens") or usage.get("output_tokens"):
            rec["prompt_tokens"] = usage.get("input_tokens", 0)
            rec["completion_tokens"] = usage.get("output_tokens", 0)
            rec["total_tokens"] = rec["prompt_tokens"] + rec["completion_tokens"]
            if usage.get("cache_read_input_tokens"):
                rec["cache_read_tokens"] = usage["cache_read_input_tokens"]
            if usage.get("cache_creation_input_tokens"):
                rec["cache_write_tokens"] = usage["cache_creation_input_tokens"]

        choices = rp.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            tcs = [{"name": tc.get("function", {}).get("name", ""), "id": tc.get("id", "")}
                   for tc in msg.get("tool_calls") or []]
            if tcs:
                rec["tool_calls"] = tcs
            if log_prompts and msg.get("content"):
                rec["response_text"] = msg["content"]

        for blk in rp.get("content") or []:
            if blk.get("type") == "tool_use":
                rec.setdefault("tool_calls", []).append(
                    {"name": blk.get("name", ""), "id": blk.get("id", "")}
                )
            elif blk.get("type") == "text" and log_prompts and blk.get("text"):
                rec["response_text"] = blk["text"]

        err = rp.get("error")
        if err:
            rec["error"] = err.get("message", str(err)) if isinstance(err, dict) else str(err)

    rec["cost_usd"] = _estimate_cost(
        provider, rec.get("model", ""),
        rec["prompt_tokens"], rec["completion_tokens"], rec.get("cache_read_tokens", 0),
    )
    return rec


def _parse_stream_record(
    provider: str, req_body: bytes, sse_body: bytes,
    status: int, latency_ms: int, ttft_ms: int,
    app: str, feature: str, log_prompts: bool,
) -> dict:
    rec: dict = {
        "timestamp": _ts(),
        "provider": provider,
        "app": app,
        "latency_ms": latency_ms,
        "ttft_ms": ttft_ms,
        "status_code": status,
        "streaming": True,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    if feature:
        rec["feature"] = feature

    try:
        rq = json.loads(req_body)
    except Exception:
        rq = {}

    rec["model"] = rq.get("model", "")
    if log_prompts:
        rec["prompt_text"] = _extract_prompt_text(rq.get("messages", []))

    prompt_tok = complete_tok = cache_read_tok = cache_write_tok = 0
    sb: list[str] = []

    for line in sse_body.decode(errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except Exception:
            continue

        if not rec["model"] and chunk.get("model"):
            rec["model"] = chunk["model"]

        choices = chunk.get("choices") or []
        if choices:
            sb.append(choices[0].get("delta", {}).get("content") or "")

        usage = chunk.get("usage") or {}
        if usage.get("total_tokens"):
            prompt_tok = usage.get("prompt_tokens", 0)
            complete_tok = usage.get("completion_tokens", 0)
            rec["total_tokens"] = usage["total_tokens"]

        chunk_type = chunk.get("type", "")
        if chunk_type == "message_start":
            mu = chunk.get("message", {}).get("usage", {})
            prompt_tok = mu.get("input_tokens", 0)
            cache_read_tok = mu.get("cache_read_input_tokens", 0)
            cache_write_tok = mu.get("cache_creation_input_tokens", 0)
        elif chunk_type == "message_delta":
            complete_tok = (chunk.get("usage") or {}).get("output_tokens", 0)
        elif chunk_type == "content_block_delta":
            delta = chunk.get("delta") or {}
            if delta.get("type") == "text_delta":
                sb.append(delta.get("text") or "")

    rec["prompt_tokens"] = prompt_tok
    rec["completion_tokens"] = complete_tok
    if not rec.get("total_tokens"):
        rec["total_tokens"] = prompt_tok + complete_tok
    if cache_read_tok:
        rec["cache_read_tokens"] = cache_read_tok
    if cache_write_tok:
        rec["cache_write_tokens"] = cache_write_tok
    if log_prompts and sb:
        rec["response_text"] = "".join(sb)

    rec["cost_usd"] = _estimate_cost(provider, rec["model"], prompt_tok, complete_tok, cache_read_tok)
    return rec


def _estimate_cost(provider: str, model: str, prompt_tok: int, complete_tok: int, cache_read_tok: int) -> float:
    inp, out = _price_per_1m(provider, model)
    if inp == 0 and out == 0:
        return 0.0
    cost = prompt_tok / 1_000_000 * inp + complete_tok / 1_000_000 * out
    if cache_read_tok:
        cost += cache_read_tok / 1_000_000 * inp * 0.1
    return round(cost, 8)


def _price_per_1m(provider: str, model: str) -> tuple[float, float]:
    m = model.lower()
    if provider == "openai":
        if "gpt-4o-mini" in m:   return 0.15, 0.60
        if "gpt-4o" in m:        return 2.50, 10.00
        if "gpt-4-turbo" in m:   return 10.00, 30.00
        if "gpt-4" in m:         return 30.00, 60.00
        if "gpt-3.5" in m:       return 0.50, 1.50
        if "o1-mini" in m:       return 3.00, 12.00
        if "o1" in m:            return 15.00, 60.00
        if "o3-mini" in m:       return 1.10, 4.40
        if "o3" in m:            return 10.00, 40.00
    elif provider == "anthropic":
        if "haiku-4-5" in m or "haiku-3-5" in m: return 0.80, 4.00
        if "haiku" in m:         return 0.25, 1.25
        if "sonnet-4" in m:      return 3.00, 15.00
        if "sonnet-3-7" in m or "sonnet-3.7" in m: return 3.00, 15.00
        if "sonnet-3-5" in m or "sonnet-3.5" in m: return 3.00, 15.00
        if "sonnet" in m:        return 3.00, 15.00
        if "opus-4" in m:        return 15.00, 75.00
        if "opus" in m:          return 15.00, 75.00
    elif provider == "gemini":
        if "flash" in m:         return 0.075, 0.30
        if "pro" in m:           return 1.25, 5.00
        if "ultra" in m:         return 7.00, 21.00
    elif provider == "mistral":
        if "tiny" in m:          return 0.25, 0.25
        if "small" in m:         return 1.00, 3.00
        if "medium" in m:        return 2.70, 8.10
        if "large" in m:         return 8.00, 24.00
    elif provider == "groq":
        return 0.10, 0.10
    return 0.0, 0.0
