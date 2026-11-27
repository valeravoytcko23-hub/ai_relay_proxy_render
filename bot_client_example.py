import os
import httpx

AI_RELAY_URL = (os.getenv("AI_RELAY_URL") or "").strip()   # например: https://ai-relay-proxy.onrender.com/v1/ask
RELAY_SECRET = (os.getenv("RELAY_SECRET") or "").strip()   # тот же самый секрет, что и на Render


async def ask_ai_via_relay(prompt: str, system_prompt: str = "Ты полезный ассистент.") -> str:
    if not AI_RELAY_URL or not RELAY_SECRET:
        raise RuntimeError("AI_RELAY_URL или RELAY_SECRET не заданы в переменных окружения бота")

    headers = {
        "Content-Type": "application/json",
        "X-Relay-Secret": RELAY_SECRET,
    }
    payload = {
        "prompt": prompt,
        "system_prompt": system_prompt,
        "temperature": 0.3,
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(AI_RELAY_URL, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        return data["answer"]
