import hmac
import hashlib
import logging
import json
import os
import re
import asyncio
import base64
import time
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ai-relay")

_ai_client: AsyncOpenAI | None = None
_probe_task: asyncio.Task | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _ai_client, _probe_task
    # Never hold ASGI startup/readiness on an external provider health probe.
    _probe_task = asyncio.create_task(_probe_proxyapi(), name="proxyapi-startup-probe")
    try:
        yield
    finally:
        if _probe_task is not None:
            _probe_task.cancel()
            await asyncio.gather(_probe_task, return_exceptions=True)
            _probe_task = None
        if _ai_client is not None:
            await _ai_client.close()
            _ai_client = None


app = FastAPI(title="AI Relay Service", version="1.7.0", lifespan=lifespan)


def _clean_env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip().strip('"').strip("'")


def _normalize_base_url(raw_url: str) -> str:
    u = (raw_url or "").strip().strip('"').strip("'")
    if not u:
        return "https://api.proxyapi.ru/v1"
    if not u.startswith(("http://", "https://")):
        u = "https://" + u.lstrip("/")
    u = u.rstrip("/")
    if u.endswith("/chat/completions"):
        u = u[: -len("/chat/completions")]
    return u


RELAY_SECRET = _clean_env("RELAY_SECRET")
RELAY_REQUIRE_SIGNATURE = _clean_env("RELAY_REQUIRE_SIGNATURE", "1").lower() in ("1", "true", "yes", "on")
_REPLAYED_NONCES: dict[str, int] = {}
_REPLAY_LOCK = asyncio.Lock()
PROXYAPI_KEY = _clean_env("PROXYAPI_KEY") or _clean_env("PROXYAPI_API_KEY")
PROXYAPI_BASE_URL = _normalize_base_url(
    _clean_env("PROXYAPI_BASE_URL", "https://api.proxyapi.ru/v1")
)
PROXYAPI_MODEL = _clean_env("PROXYAPI_MODEL", "qwen/qwen3.5-flash-02-23")
# A low-cost JSON-capable ProxyAPI backup keeps food logging available if
# Qwen returns malformed content. Current catalog price: 10.11 RUB/M input,
# 27.37 RUB/M output. It is intentionally the only automatic backup added.
SAFE_JSON_FALLBACK_MODEL = "mistralai/mistral-small-3.2-24b-instruct"
PROXYAPI_ALLOWED_MODELS = {
    item.strip() for item in _clean_env("PROXYAPI_ALLOWED_MODELS", "qwen/qwen3.5-flash-02-23").split(",") if item.strip()
}
PROXYAPI_ALLOWED_MODELS.add(SAFE_JSON_FALLBACK_MODEL)
PROXYAPI_FALLBACK_MODELS = list(dict.fromkeys([
    *[m.strip() for m in _clean_env("PROXYAPI_FALLBACK_MODELS", "").split(",") if m.strip()],
    SAFE_JSON_FALLBACK_MODEL,
]))
# Claude can be enabled deliberately, but is excluded from automatic routing by default.
ALLOW_EXPENSIVE_FALLBACKS = _clean_env("PROXYAPI_ALLOW_EXPENSIVE_FALLBACKS", "0").lower() in (
    "1", "true", "yes", "on"
)
SAFE_DEFAULT_MODEL = "qwen/qwen3.5-flash-02-23"
DEFAULT_MAX_TOKENS = max(64, min(8192, int(_clean_env("RELAY_DEFAULT_MAX_TOKENS", "900") or "900")))
MAX_TOKENS_CAP = max(64, min(8192, int(_clean_env("RELAY_MAX_TOKENS_CAP", "1800") or "1800")))
MAX_CONCURRENT_REQUESTS = max(1, min(32, int(_clean_env("RELAY_MAX_CONCURRENT_REQUESTS", "4") or "4")))
QUEUE_TIMEOUT_SEC = max(1, min(60, int(_clean_env("RELAY_QUEUE_TIMEOUT_SEC", "6") or "20")))
TRANSCRIBE_MODEL = _clean_env("RELAY_TRANSCRIBE_MODEL", "whisper-1")
# Keep provider calls shorter than SnapEat's 60-second caller timeout so a
# timed-out caller does not leave expensive upstream work running in the background.
UPSTREAM_TIMEOUT_SEC = max(10, min(55, int(_clean_env("RELAY_UPSTREAM_TIMEOUT_SEC", "12") or "12")))
_request_semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)


async def _probe_proxyapi() -> None:
    """Check ProxyAPI connectivity and key/model access without generating tokens."""
    if not PROXYAPI_KEY:
        log.error("ProxyAPI startup probe skipped: PROXYAPI_KEY is not configured")
        return
    endpoint = f"{PROXYAPI_BASE_URL.rstrip('/')}/models"
    started = time.monotonic()
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(8.0, connect=4.0),
            follow_redirects=False,
        ) as client:
            response = await client.get(
                endpoint,
                headers={"Authorization": f"Bearer {PROXYAPI_KEY}"},
            )
        latency_ms = int((time.monotonic() - started) * 1000)
        if response.status_code != 200:
            log.error(
                "ProxyAPI startup probe failed host=%s status=%s latency_ms=%s",
                urlsplit(endpoint).hostname or "unknown",
                response.status_code,
                latency_ms,
            )
            return
        payload = response.json()
        available_ids = {
            str(item.get("id") or "")
            for item in (payload.get("data") or [])
            if isinstance(item, dict)
        }
        configured_models = [PROXYAPI_MODEL, *PROXYAPI_FALLBACK_MODELS]
        configured_available = all(model in available_ids for model in configured_models)
        log.info(
            "ProxyAPI startup probe OK host=%s status=200 latency_ms=%s models=%s configured_models_available=%s",
            urlsplit(endpoint).hostname or "unknown",
            latency_ms,
            len(available_ids),
            configured_available,
        )
    except Exception as exc:
        cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
        log.error(
            "ProxyAPI startup probe network failure host=%s type=%s cause=%s",
            urlsplit(endpoint).hostname or "unknown",
            type(exc).__name__,
            type(cause).__name__ if cause is not None else "none",
        )


def _is_connection_error(exc: Exception) -> bool:
    current: BaseException | None = exc
    for _ in range(4):
        if current is None:
            break
        if type(current).__name__ in {"APIConnectionError", "ConnectError", "ConnectTimeout", "NetworkError"}:
            return True
        current = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
    return False


def _should_retry_connection_error(exc: Exception, attempt: int) -> bool:
    return attempt == 0 and _is_connection_error(exc)


@asynccontextmanager
async def _upstream_slot():
    try:
        await asyncio.wait_for(_request_semaphore.acquire(), timeout=QUEUE_TIMEOUT_SEC)
    except TimeoutError:
        raise HTTPException(status_code=503, detail="AI Relay is busy; retry shortly")
    try:
        yield
    finally:
        _request_semaphore.release()


def get_ai_client() -> AsyncOpenAI:
    global _ai_client
    if not PROXYAPI_KEY:
        raise HTTPException(status_code=500, detail="PROXYAPI_KEY is not configured")
    if _ai_client is None:
        # Fail fast on unreachable upstreams; the bot has independent provider fallbacks.
        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(float(UPSTREAM_TIMEOUT_SEC), connect=5.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=30.0),
        )
        _ai_client = AsyncOpenAI(
            api_key=PROXYAPI_KEY,
            base_url=PROXYAPI_BASE_URL,
            http_client=http_client,
            max_retries=0,
        )
    return _ai_client


class RelayTranscriptionRequest(BaseModel):
    audio_base64: str = Field(min_length=16, max_length=5_500_000)
    audio_mime: str = Field(default="audio/ogg", max_length=80)
    filename: str = Field(default="voice.ogg", max_length=100)


class RelayRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    system_prompt: str = Field(
        default="Ты полезный ассистент. Отвечай кратко и по делу.",
        max_length=4000,
    )
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=64, le=8192)
    model: str | None = Field(default=None, max_length=120)
    image_base64: str | None = Field(default=None, max_length=5_500_000)
    image_mime: str = Field(default="image/jpeg", max_length=50)
    json_mode: bool = Field(default=False)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
        return "".join(chunks).strip()
    return ""


def _parse_json_object(answer: str) -> dict:
    """Accept a JSON object wrapped in harmless markdown/prose, reject everything else."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(answer or ""), flags=re.I | re.S).strip()
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.I).replace("```", "").strip()
    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        candidates.append(cleaned[start:end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model response does not contain a valid JSON object")


def _build_user_content(req: RelayRequest) -> Any:
    text_part = req.prompt.strip()
    if not req.image_base64:
        return text_part

    raw_b64 = req.image_base64.strip()
    mime = (req.image_mime or "image/jpeg").strip().lower()
    if raw_b64.startswith("data:"):
        head, sep, rest = raw_b64.partition(",")
        if not sep:
            raise HTTPException(status_code=400, detail="Invalid image data URL")
        parsed_mime = head[5:].split(";", 1)[0].strip().lower()
        if parsed_mime:
            mime = parsed_mime
        raw_b64 = rest.strip()
    if mime not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
        raise HTTPException(status_code=415, detail="Unsupported image type")
    try:
        image_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image encoding")
    if not image_bytes or len(image_bytes) > 4_000_000:
        raise HTTPException(status_code=413, detail="Image is too large")
    normalized_b64 = base64.b64encode(image_bytes).decode("ascii")

    return [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{normalized_b64}"}},
        {"type": "text", "text": text_part},
    ]


def _candidate_models(requested_model: str | None) -> list[str]:
    ordered: list[str] = []
    # A task-specific model must not silently fall back to the legacy primary.
    candidates = (
        [requested_model, *PROXYAPI_FALLBACK_MODELS]
        if requested_model
        else [PROXYAPI_MODEL, *PROXYAPI_FALLBACK_MODELS]
    )
    for model in candidates:
        cleaned = (model or "").strip()
        if not cleaned or cleaned in ordered:
            continue
        if cleaned not in PROXYAPI_ALLOWED_MODELS:
            log.warning("Skipping model outside PROXYAPI_ALLOWED_MODELS: %s", cleaned)
            continue
        if not ALLOW_EXPENSIVE_FALLBACKS and "claude" in cleaned.lower():
            log.warning("Skipping Claude model in automatic routing; explicit opt-in is required")
            continue
        ordered.append(cleaned)

    # Keep the service usable if legacy environment variables contain only
    # blocked expensive models. Callers with vision requests pass a vision model.
    return ordered or [SAFE_DEFAULT_MODEL]


async def _verify_secret(
    x_relay_secret: str,
    authorization: str,
    timestamp: str,
    nonce: str,
    signature: str,
    raw_body: bytes,
) -> None:
    if not RELAY_SECRET:
        raise HTTPException(status_code=500, detail="RELAY_SECRET is not configured")

    candidate = (x_relay_secret or "").strip()
    if not candidate and authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            candidate = parts[1].strip()
    if not candidate or not hmac.compare_digest(
        candidate.encode("utf-8"), RELAY_SECRET.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")

    # Signed requests are the production default. Set RELAY_REQUIRE_SIGNATURE=0 only
    # for a short, explicitly approved migration window; unsigned calls are rejected by default.
    if not timestamp or not nonce or not signature:
        if RELAY_REQUIRE_SIGNATURE:
            raise HTTPException(status_code=401, detail="Signed request required")
        return
    try:
        request_ts = int(timestamp)
    except (TypeError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid request timestamp")
    now = int(time.time())
    if abs(now - request_ts) > 300:
        raise HTTPException(status_code=401, detail="Request timestamp expired")
    if len(nonce) < 16 or len(nonce) > 128:
        raise HTTPException(status_code=401, detail="Invalid request nonce")

    body_hash = hashlib.sha256(raw_body).hexdigest()
    signed = f"{timestamp}\\n{nonce}\\n{body_hash}".encode("utf-8")
    expected = hmac.new(RELAY_SECRET.encode("utf-8"), signed, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        raise HTTPException(status_code=401, detail="Invalid request signature")

    async with _REPLAY_LOCK:
        # Keep the replay cache bounded and discard expired entries.
        for old_nonce, expiry in list(_REPLAYED_NONCES.items()):
            if expiry < now:
                _REPLAYED_NONCES.pop(old_nonce, None)
        if nonce in _REPLAYED_NONCES:
            raise HTTPException(status_code=409, detail="Request already processed")
        if len(_REPLAYED_NONCES) >= 10000:
            raise HTTPException(status_code=503, detail="Relay replay guard is busy")
        _REPLAYED_NONCES[nonce] = now + 300


def _is_retryable_upstream_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in (408, 409, 425, 429):
        return True
    if isinstance(status, int) and status >= 500:
        return True
    return type(exc).__name__ in {"APITimeoutError", "TimeoutException", "ReadTimeout", "NetworkError"}


async def _call_model(client: AsyncOpenAI, model: str, req: RelayRequest, user_content: Any):
    is_claude = "claude" in model.lower()
    use_json = req.json_mode and not is_claude
    requested_max_tokens = req.max_tokens if req.max_tokens is not None else DEFAULT_MAX_TOKENS
    # Server-side hard cap: a client cannot accidentally request an unbounded response.
    effective_max_tokens = max(64, min(int(requested_max_tokens), MAX_TOKENS_CAP))
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": req.temperature,
        "max_tokens": effective_max_tokens,
        "messages": [
            {"role": "system", "content": req.system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    # Qwen3.5 Flash enables reasoning by default. In non-streaming JSON calls
    # that reasoning can consume the output budget and leave message.content empty.
    # SnapEat needs a short structured answer, not chain-of-thought, so disable it.
    if model.lower().startswith("qwen/qwen3.5"):
        # Qwen3.5 on OpenAI-compatible vLLM/SGLang gateways expects the
        # switch inside chat_template_kwargs (not as a top-level field).
        kwargs["extra_body"] = {
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    # ProxyAPI currently returns HTTP 200 for Qwen3.5 JSON-mode calls but the
    # model's content is not valid JSON (observed in production: finish_reason=stop,
    # 23 completion tokens, followed by a failed repair). For Qwen3.5, enforce JSON
    # through the system prompt and validate locally instead of relying on this
    # provider-side response_format implementation. Other models keep JSON mode.
    if use_json and not model.lower().startswith("qwen/qwen3.5"):
        kwargs["response_format"] = {"type": "json_object"}

    try:
        resp = await client.chat.completions.create(**kwargs)
    except Exception as e:
        # Some OpenAI-compatible endpoints do not implement response_format.
        # Retry without JSON mode, but NEVER drop max_tokens: it is our cost guard.
        if use_json and getattr(e, "status_code", None) in (400, 422):
            kwargs.pop("response_format", None)
            resp = await client.chat.completions.create(**kwargs)
        else:
            raise

    usage_objects = [getattr(resp, "usage", None)]
    choice = (resp.choices or [None])[0]
    if choice is None:
        raise RuntimeError("Empty choices from model")
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason == "length" and effective_max_tokens < MAX_TOKENS_CAP:
        # A truncated JSON answer is more expensive to recover through a second
        # provider. Retry the same model once with a bounded larger output budget.
        retry_max_tokens = min(
            MAX_TOKENS_CAP,
            max(DEFAULT_MAX_TOKENS, effective_max_tokens + 256),
        )
        if retry_max_tokens > effective_max_tokens:
            log.warning(
                "Relay model output truncated model=%s max_tokens=%s; retrying once with max_tokens=%s",
                model, effective_max_tokens, retry_max_tokens,
            )
            retry_kwargs = dict(kwargs)
            retry_kwargs["max_tokens"] = retry_max_tokens
            retry_resp = await client.chat.completions.create(**retry_kwargs)
            usage_objects.append(getattr(retry_resp, "usage", None))
            resp = retry_resp
            effective_max_tokens = retry_max_tokens
            kwargs = retry_kwargs
            choice = (resp.choices or [None])[0]
            if choice is None:
                raise RuntimeError("Empty choices from model after truncation retry")
            finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason == "length":
        usage_obj = getattr(resp, "usage", None)
        log.warning(
            "Relay model output still truncated model=%s max_tokens=%s completion_tokens=%s",
            model,
            effective_max_tokens,
            getattr(usage_obj, "completion_tokens", None),
        )
        raise RuntimeError("Model response truncated at max_tokens")
    msg = getattr(choice, "message", None)
    answer = _extract_message_text(getattr(msg, "content", None))
    if not answer:
        log.warning(
            "Relay model returned empty content model=%s finish_reason=%s completion_tokens=%s",
            model,
            finish_reason,
            getattr(getattr(resp, "usage", None), "completion_tokens", None),
        )
        raise RuntimeError("Empty response from model")
    if req.json_mode:
        try:
            _parse_json_object(answer)
        except ValueError:
            # Some compatible models occasionally ignore JSON mode or wrap output
            # in reasoning/prose. Retry once with a stricter, zero-temperature
            # instruction before declaring the upstream request failed.
            retry_kwargs = dict(kwargs)
            retry_kwargs["temperature"] = 0.0
            retry_kwargs["messages"] = [
                {
                    "role": "system",
                    "content": str(req.system_prompt)
                    + "\n\nCRITICAL OUTPUT RULE: Return exactly one valid JSON object. "
                    + "No markdown, no code fences, no explanation, no reasoning text. "
                    + "Use double quotes and valid JSON numbers.",
                },
                {"role": "user", "content": user_content},
            ]
            retry_resp = await client.chat.completions.create(**retry_kwargs)
            usage_objects.append(getattr(retry_resp, "usage", None))
            retry_choice = (retry_resp.choices or [None])[0]
            retry_msg = getattr(retry_choice, "message", None) if retry_choice else None
            retry_answer = _extract_message_text(getattr(retry_msg, "content", None))
            retry_finish_reason = getattr(retry_choice, "finish_reason", None) if retry_choice else None
            retry_usage = getattr(retry_resp, "usage", None)
            if not retry_answer or retry_finish_reason == "length":
                log.warning(
                    "Relay JSON repair retry unusable model=%s finish_reason=%s max_tokens=%s "
                    "completion_tokens=%s has_reasoning_channel=%s",
                    model,
                    retry_finish_reason,
                    effective_max_tokens,
                    getattr(retry_usage, "completion_tokens", None),
                    bool(getattr(retry_msg, "reasoning_content", None) or getattr(retry_msg, "reasoning", None)),
                )
                raise HTTPException(status_code=502, detail="Model returned invalid JSON after repair retry")
            try:
                _parse_json_object(retry_answer)
            except ValueError:
                log.warning(
                    "Relay JSON repair retry invalid JSON model=%s finish_reason=%s "
                    "completion_tokens=%s has_reasoning_channel=%s",
                    model,
                    retry_finish_reason,
                    getattr(retry_usage, "completion_tokens", None),
                    bool(getattr(retry_msg, "reasoning_content", None) or getattr(retry_msg, "reasoning", None)),
                )
                raise HTTPException(status_code=502, detail="Model returned invalid JSON after repair retry")
            answer = retry_answer
            resp = retry_resp

    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    usage_seen = False
    for usage_obj in usage_objects:
        if usage_obj is None:
            continue
        for key in usage_totals:
            value = getattr(usage_obj, key, None)
            if value is not None:
                usage_totals[key] += int(value)
                usage_seen = True
    usage = usage_totals if usage_seen else None
    return answer, usage


@app.get("/")
@app.get("/health")
@app.head("/")
@app.head("/health")
async def health():
    # Keep public health probes deliberately low-information.
    return {"ok": True, "service": "ai-relay"}


@app.post("/v1/ask")
async def ask(
    req: RelayRequest,
    request: Request,
    x_relay_secret: str = Header(default=""),
    authorization: str = Header(default=""),
    x_relay_timestamp: str = Header(default=""),
    x_relay_nonce: str = Header(default=""),
    x_relay_signature: str = Header(default=""),
):
    raw_body = await request.body()
    await _verify_secret(
        x_relay_secret, authorization, x_relay_timestamp,
        x_relay_nonce, x_relay_signature, raw_body,
    )
    client = get_ai_client()
    models = _candidate_models(req.model)
    if not models:
        raise HTTPException(status_code=500, detail="No model configured")

    user_content = _build_user_content(req)
    errors: list[str] = []
    model_output_failed = False

    for target_model in models:
        # Retry transient provider/network failures once before moving to the next model.
        for attempt in range(2):
            try:
                async with _upstream_slot():
                    answer, usage = await _call_model(client, target_model, req, user_content)
                log.info(
                    "Relay success model=%s usage=%s",
                    target_model,
                    usage,
                )
                return {
                    "ok": True,
                    "model": target_model,
                    "answer": answer,
                    "usage": usage,
                }
            except HTTPException as e:
                if e.status_code in (503, 504) and attempt == 0:
                    log.warning("Relay capacity/transient error model=%s status=%s; retrying once", target_model, e.status_code)
                    await asyncio.sleep(1.0)
                    continue
                if e.status_code in (401, 403):
                    raise HTTPException(status_code=502, detail="AI Relay authentication failed upstream")
                errors.append(f"{target_model}: {str(e.detail)[:120]}")
                break
            except Exception as e:
                status = getattr(e, "status_code", None)
                error_type = type(e).__name__
                safe_reason = str(e).lower()
                if "empty response from model" in safe_reason or "truncated at max_tokens" in safe_reason:
                    model_output_failed = True
                errors.append(f"{target_model}: {error_type}")
                cause = getattr(e, "__cause__", None) or getattr(e, "__context__", None)
                cause_type = type(cause).__name__ if cause is not None else "none"
                log.warning(
                    "Relay attempt failed model=%s attempt=%s type=%s cause=%s status=%s",
                    target_model, attempt + 1, error_type, cause_type, status,
                )
                if status in (401, 403):
                    raise HTTPException(status_code=502, detail="AI Relay authentication failed upstream")
                # A single short retry covers transient TCP/DNS/TLS blips. If the
                # upstream host is still unreachable, do not waste time trying
                # every model on the same host; let SnapEat use its independent
                # Gemini/Groq fallbacks.
                if _is_connection_error(e):
                    if _should_retry_connection_error(e, attempt):
                        log.warning("Relay upstream connection failed; retrying once after short backoff")
                        await asyncio.sleep(0.5)
                        continue
                    log.error("Relay upstream connection unavailable after retry; skipping remaining models")
                    raise HTTPException(status_code=502, detail="AI upstream connection unavailable")
                retryable = _is_retryable_upstream_error(e)
                if retryable and attempt == 0:
                    # Respect a short provider backoff for rate limits, while
                    # keeping the retry bounded by the caller's overall timeout.
                    retry_after = 0.5
                    response = getattr(e, "response", None)
                    headers = getattr(response, "headers", {}) or {}
                    try:
                        retry_after = min(2.0, max(0.1, float(headers.get("retry-after", retry_after))))
                    except (TypeError, ValueError):
                        pass
                    await asyncio.sleep(retry_after)
                    continue
                break
    if any("invalid JSON" in item or "invalid json" in item for item in errors):
        raise HTTPException(status_code=502, detail="AI Relay model returned invalid JSON after repair retry")
    if model_output_failed:
        # Stable, content-free category lets SnapEat avoid a paid duplicate call
        # to the exact same model after an empty or truncated generation.
        raise HTTPException(status_code=502, detail="AI Relay model output unavailable")
    raise HTTPException(status_code=502, detail="AI Relay upstream error")


@app.post("/v1/transcribe")
async def transcribe(
    req: RelayTranscriptionRequest,
    request: Request,
    x_relay_secret: str = Header(default=""),
    authorization: str = Header(default=""),
    x_relay_timestamp: str = Header(default=""),
    x_relay_nonce: str = Header(default=""),
    x_relay_signature: str = Header(default=""),
):
    """Optional audio-transcription path. Unsupported upstreams fail cleanly so the bot can use its fallback providers."""
    raw_body = await request.body()
    await _verify_secret(
        x_relay_secret, authorization, x_relay_timestamp,
        x_relay_nonce, x_relay_signature, raw_body,
    )
    try:
        raw = base64.b64decode(req.audio_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid audio encoding")
    if not raw or len(raw) > 4_000_000:
        raise HTTPException(status_code=413, detail="Audio file is too large")
    mime = (req.audio_mime or "audio/ogg").lower()
    if not mime.startswith("audio/"):
        raise HTTPException(status_code=415, detail="Unsupported audio type")
    client = get_ai_client()
    started = time.monotonic()
    try:
        async with _upstream_slot():
            result = await client.audio.transcriptions.create(
                model=TRANSCRIBE_MODEL,
                file=(req.filename or "voice.ogg", raw, mime),
                language="ru",
            )
        transcript = (getattr(result, "text", "") or "").strip()
        if not transcript:
            raise RuntimeError("Empty transcription")
        log.info("Relay transcription success model=%s bytes=%s duration_ms=%s", TRANSCRIBE_MODEL, len(raw), int((time.monotonic()-started)*1000))
        return {"ok": True, "text": transcript, "model": TRANSCRIBE_MODEL}
    except Exception as exc:
        log.warning("Relay transcription unavailable: %s", str(exc)[:180])
        raise HTTPException(status_code=502, detail="Transcription upstream unavailable")
