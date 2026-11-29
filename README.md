# AI Relay Proxy (Прослойка между ботом и ProxyAPI)

Сервис принимает запрос от вашего бота/бэкенда, проверяет секретный ключ, отправляет запрос в ProxyAPI и возвращает ответ обратно.

## Переменные окружения

### На Render (`ai-relay-proxy`)
- `RELAY_SECRET` — секретный ключ для проверки запросов (`X-Relay-Secret` или `Authorization: Bearer ...`).
- `PROXYAPI_KEY` — API-ключ из личного кабинета ProxyAPI.
- `PROXYAPI_BASE_URL` — по умолчанию `https://api.proxyapi.ru/v1`.
- `PROXYAPI_MODEL` — по умолчанию `anthropic/claude-haiku-4-5`.
- `PROXYAPI_FALLBACK_MODELS` — список резервных моделей через запятую.

### В сервисе бота / бэкенда (`SnapEat`)
- `AI_RELAY_URL` — URL сервиса на Render (с `/v1/ask` или базовый URL).
- `RELAY_SECRET` — тот же секретный ключ, что и на Render.
