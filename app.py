import os
from fastapi import FastAPI, Header, HTTPException
from openai import AsyncOpenAI
from pydantic import BaseModel

app = FastAPI(title="AI Relay Service")

RELAY_SECRET = (os.getenv("RELAY_SECRET") or "").strip()
PROXYAPI_KEY = (os.getenv("PROXYAPI_KEY") or "").strip()
PROXYAPI_BASE_URL = (os.getenv("PROXYAPI_BASE_URL") or "https://api.proxyapi.ru/v1").strip()
PROXYAPI_MODEL = (os.getenv("PROXYAPI_MODEL") or "anthropic/claude-haiku-5-5").strip()

ai_client = AsyncOpenAI(
    api_key=PROXYAPI_KEY,
    base_url=PROXYAPI_BASE_URL,
)


class RelayRequest(BaseModel):
    prompt: str
    system_prompt: str = "Ты полезный ассистент. Отвечай кратко и по делу."
    temperature: float = 0.3
    model: str | None = None


@app.get("/")
@app.get("/health")
async def health():
    return {
        "ok": True,
        "service": "ai-relay",
        "model": PROXYAPI_MODEL,
        "key_configured": bool(PROXYAPI_KEY),
    }


@app.post("/v1/ask")
async def ask(req: RelayRequest, x_relay_secret: str = Header(default="")):
    if not RELAY_SECRET or x_relay_secret != RELAY_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not PROXYAPI_KEY:
        raise HTTPException(status_code=500, detail="PROXYAPI_KEY is not configured")

    target_model = (req.model or PROXYAPI_MODEL).strip()

    try:
        resp = await ai_client.chat.completions.create(
            model=target_model,
            temperature=req.temperature,
            messages=[
                {"role": "system", "content": req.system_prompt},
                {"role": "user", "content": req.prompt},
            ],
        )
        answer = (resp.choices[0].message.content or "").strip()
        if not answer:
            raise RuntimeError("Empty response from model")
        return {
            "ok": True,
            "model": target_model,
            "answer": answer,
        }
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"ProxyAPI error: {e}")
