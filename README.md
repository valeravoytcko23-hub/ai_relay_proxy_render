# SnapEat AI Relay

Отдельный FastAPI-сервис, который принимает запросы от SnapEat, проверяет `RELAY_SECRET`, вызывает ProxyAPI и возвращает `answer`, `model` и `usage`.

## Переменные окружения

- `RELAY_SECRET` — общий секрет, совпадает с настройкой в основном SnapEat.
- `PROXYAPI_KEY` — ключ ProxyAPI.
- `PROXYAPI_BASE_URL` — по умолчанию `https://api.proxyapi.ru/v1`.
- `PROXYAPI_MODEL` — основная модель, по умолчанию `anthropic/claude-haiku-4-5`.
- `PROXYAPI_FALLBACK_MODELS` — необязательные резервные модели через запятую.
- `RELAY_DEFAULT_MAX_TOKENS` — лимит по умолчанию, 1200 (в текущем Render-конфиге — 900).
- `RELAY_MAX_TOKENS_CAP` — серверный жёсткий предел, 1200 (в текущем Render-конфиге — 1800).

`/health` показывает состояние конфигурации и оба лимита. `POST /v1/ask` требует `X-Relay-Secret` или `Authorization: Bearer ...`.

Развёртывание: `pip install -r requirements.txt`, затем `uvicorn app:app --host 0.0.0.0 --port $PORT`.
