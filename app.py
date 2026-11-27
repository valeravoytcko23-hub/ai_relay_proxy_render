import hmac
import logging
import os
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ai-relay")

app = FastAPI(title="AI Relay Service", version="1.2.0")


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
PROXYAPI_KEY = _clean_env("PROXYAPI_KEY") or _clean_env("PROXYAPI_API_KEY")
PROXYAPI_BASE_URL = _normalize_base_url(
    _clean_env("PROXYAPI_BASE_URL", "https://api.proxyapi.ru/v1")
)
PROXYAPI_MODEL = _clean_env("PROXYAPI_MODEL", "anthropic/claude-haiku-4-5")
PROXYAPI_FALLBACK_MODELS = [
    m.strip()
    for m in _clean_env("PROXYAPI_FALLBACK_MODELS", "").split(",")
    if m.strip()
]

_ai_client: AsyncOpenAI | None = None


def get_ai_client() -> AsyncOpenAI:
    global _ai_client
    if not PROXYAPI_KEY:
        raise HTTPException(status_code=500, detail="PROXYAPI_KEY is not configured")
    if _ai_client is None:
        http_client = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0))
        _ai_client = AsyncOpenAI(
            api_key=PROXYAPI_KEY,
            base_url=PROXYAPI_BASE_URL,
            http_client=http_client,
        )
    return _ai_client


class RelayRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)
    system_prompt: str = Field(
        default="Ты полезный ассистент. Отвечай кратко и по делу.",
        max_length=4000,
    )
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    model: str | None = Field(default=None, max_length=120)
    image_base64: str | None = Field(default=None, max_length=4_500_000)
    image_mime: str = Field(default="image/jpeg", max_length=50)
    json_mode: bool = Field(default=False)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
                elif isinstance(part.get("text"), str):
                    chunks.append(part["text"])
        return "".join(chunks).strip()
    return ""


def _build_user_content(req: RelayRequest) -> Any:
    text_part = req.prompt.strip()
    if not req.image_base64:
        return text_part

    raw_b64 = req.image_base64.strip()
    mime = (req.image_mime or "image/jpeg").strip().lower()
    if raw_b64.startswith("data:"):
        head, sep, rest = raw_b64.partition(",")
        if sep:
            if head.startswith("data:") and ";" in head:
                parsed_mime = head[5:].split(";", 1)[0].strip().lower()
                if parsed_mime:
                    mime = parsed_mime
            raw_b64 = rest.strip()

    return [
        {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{raw_b64}"},
        },
        {
            "type": "text",
            "text": text_part,
        },
    ]


def _candidate_models(requested_model: str | None) -> list[str]:
    ordered: list[str] = []
    for m in [requested_model, PROXYAPI_MODEL, *PROXYAPI_FALLBACK_MODELS]:
        cleaned = (m or "").strip()
        if cleaned and cleaned not in ordered:
            ordered.append(cleaned)
    return ordered


def _verify_secret(x_relay_secret: str, authorization: str) -> None:
    if not RELAY_SECRET:
        raise HTTPException(status_code=500, detail="RELAY_SECRET is not configured")

    candidate = (x_relay_secret or "").strip()
    if not candidate and authorization:
        parts = authorization.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            candidate = parts[1].strip()

    if not candidate or not hmac.compare_digest(candidate, RELAY_SECRET):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/")
@app.get("/health")
async def health():
    return {
        "ok": True,
        "service": "ai-relay",
        "model": PROXYAPI_MODEL,
        "fallback_models": PROXYAPI_FALLBACK_MODELS,
        "base_url": PROXYAPI_BASE_URL,
        "key_configured": bool(PROXYAPI_KEY),
        "secret_configured": bool(RELAY_SECRET),
    }


@app.post("/v1/ask")
async def ask(
    req: RelayRequest,
    x_relay_secret: str = Header(default=""),
    authorization: str = Header(default=""),
):
    _verify_secret(x_relay_secret, authorization)
    client = get_ai_client()
    models = _candidate_models(req.model)
    if not models:
        raise HTTPException(status_code=500, detail="No model configured")

    user_content = _build_user_content(req)
    errors: list[str] = []

    for target_model in models:
        try:
            kwargs: dict[str, Any] = {
                "model": target_model,
                "temperature": req.temperature,
                "messages": [
                    {"role": "system", "content": req.system_prompt},
                    {"role": "user", "content": user_content},
                ],
            }
            if req.json_mode and not req.image_base64:
                kwargs["response_format"] = {"type": "json_object"}

            resp = await client.chat.completions.create(**kwargs)
            choice = (resp.choices or [None])[0]
            msg = getattr(choice, "message", None)
            answer = _extract_message_text(getattr(msg, "content", None))
            if not answer:
                raise RuntimeError("Empty response from model")

            usage_obj = getattr(resp, "usage", None)
            usage_data = None
            if usage_obj is not None:
                usage_data = {
                    "prompt_tokens": getattr(usage_obj, "prompt_tokens", None),
                    "completion_tokens": getattr(usage_obj, "completion_tokens", None),
                    "total_tokens": getattr(usage_obj, "total_tokens", None),
                }

            return {
                "ok": True,
                "model": target_model,
                "answer": answer,
                "usage": usage_data,
            }
        except Exception as e:
            err_txt = f"{target_model}: {str(e).strip()[:220]}"
            errors.append(err_txt)
            log.warning("Relay attempt failed for %s", err_txt)

    raise HTTPException(status_code=502, detail="ProxyAPI error: " + " | ".join(errors))
