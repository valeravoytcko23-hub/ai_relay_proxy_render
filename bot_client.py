import asyncio
import base64
import io
import json
import logging
import os
import re
from typing import Any

import httpx
from PIL import Image, ImageOps

log = logging.getLogger("snapeat-relay-client")


def _clean_env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip().strip('"').strip("'")


AI_RELAY_URL = _clean_env("AI_RELAY_URL")
RELAY_SECRET = _clean_env("RELAY_SECRET")


def _normalize_relay_url(raw_url: str) -> str:
    u = (raw_url or "").strip().strip('"').strip("'")
    if not u:
        return ""
    if not u.startswith(("http://", "https://")):
        u = "https://" + u.lstrip("/")
    u = u.rstrip("/")
    if not u.endswith("/v1/ask"):
        u = u + "/v1/ask"
    return u


def _strip_json_fences(raw_text: str) -> str:
    s = (raw_text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def prepare_food_image_base64(
    raw_bytes: bytes,
    max_side: int = 896,
    jpeg_quality: int = 72,
) -> tuple[str, str]:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        longest = max(w, h)
        if longest > max_side:
            scale = max_side / float(longest)
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
        return base64.b64encode(buf.getvalue()).decode("ascii"), "image/jpeg"


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = _strip_json_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise RuntimeError(f"Модель вернула невалидный JSON: {cleaned[:200]}")
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise RuntimeError("Ожидался JSON-объект верхнего уровня")
    return parsed


async def ask_ai_via_relay_with_meta(
    prompt: str,
    system_prompt: str = "Ты полезный ассистент. Отвечай кратко и по делу.",
    temperature: float = 0.3,
    max_tokens: int | None = None,
    model: str | None = None,
    image_base64: str | None = None,
    image_mime: str = "image/jpeg",
    json_mode: bool = False,
    retries: int = 1,
    timeout_sec: float = 75.0,
) -> dict[str, Any]:
    endpoint = _normalize_relay_url(AI_RELAY_URL)
    if not endpoint or not RELAY_SECRET:
        raise RuntimeError("AI_RELAY_URL или RELAY_SECRET не заданы в переменных окружения бота")

    headers = {
        "Content-Type": "application/json",
        "X-Relay-Secret": RELAY_SECRET,
    }
    payload: dict[str, Any] = {
        "prompt": prompt,
        "system_prompt": system_prompt,
        "temperature": temperature,
        "json_mode": json_mode,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if model:
        payload["model"] = model
    if image_base64:
        payload["image_base64"] = image_base64
        payload["image_mime"] = image_mime

    last_exc: Exception | None = None
    timeout = httpx.Timeout(timeout_sec, connect=20.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(retries + 1):
            try:
                response = await client.post(endpoint, headers=headers, json=payload)
                if response.status_code in (502, 503, 504) and attempt < retries:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                data = response.json()
                answer = (data.get("answer") or "").strip()
                if not answer:
                    raise RuntimeError("Пустой ответ от AI Relay")
                usage = data.get("usage")
                if usage:
                    log.info(
                        "Relay usage model=%s total_tokens=%s prompt_tokens=%s completion_tokens=%s",
                        data.get("model"),
                        usage.get("total_tokens"),
                        usage.get("prompt_tokens"),
                        usage.get("completion_tokens"),
                    )
                return {
                    "answer": answer,
                    "model": data.get("model"),
                    "usage": usage,
                }
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_exc = e
                if attempt < retries:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"Ошибка соединения с AI Relay: {e}") from e
            except httpx.HTTPStatusError as e:
                detail = e.response.text[:240]
                raise RuntimeError(f"HTTP {e.response.status_code} от AI Relay: {detail}") from e

    raise RuntimeError(f"Не удалось получить ответ от AI Relay: {last_exc}")


async def ask_ai_via_relay(
    prompt: str,
    system_prompt: str = "Ты полезный ассистент. Отвечай кратко и по делу.",
    temperature: float = 0.3,
    max_tokens: int | None = None,
    model: str | None = None,
    image_base64: str | None = None,
    image_mime: str = "image/jpeg",
    json_mode: bool = False,
    retries: int = 1,
    timeout_sec: float = 75.0,
) -> str:
    result = await ask_ai_via_relay_with_meta(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        model=model,
        image_base64=image_base64,
        image_mime=image_mime,
        json_mode=json_mode,
        retries=retries,
        timeout_sec=timeout_sec,
    )
    return result["answer"]


async def ask_ai_json_via_relay(
    prompt: str,
    system_prompt: str = "Отвечай строго валидным JSON без markdown.",
    temperature: float = 0.2,
    max_tokens: int | None = 1200,
    model: str | None = None,
    image_base64: str | None = None,
    image_mime: str = "image/jpeg",
    retries: int = 1,
    timeout_sec: float = 75.0,
) -> dict[str, Any]:
    raw = await ask_ai_via_relay(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        model=model,
        image_base64=image_base64,
        image_mime=image_mime,
        json_mode=True,
        retries=retries,
        timeout_sec=timeout_sec,
    )
    return parse_json_payload(raw)
