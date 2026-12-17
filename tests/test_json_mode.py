import unittest
from types import SimpleNamespace

import app


class FakeCompletions:
    def __init__(self, content):
        self.content = content
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=self.content),
            )],
            usage=None,
        )


class FakeClient:
    def __init__(self, content):
        self.completions = FakeCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


class RelayJsonModeTests(unittest.IsolatedAsyncioTestCase):
    async def test_json_mode_is_enforced_for_vision_requests(self):
        client = FakeClient('{"items":[]}')
        req = app.RelayRequest(
            prompt="Распознай еду",
            image_base64="YWJj",
            json_mode=True,
        )
        answer, _usage = await app._call_model(client, "qwen/qwen3.5-flash-02-23", req, [])
        self.assertEqual(answer, '{"items":[]}')
        self.assertEqual(
            client.completions.calls[0].get("response_format"),
            {"type": "json_object"},
        )

    async def test_qwen35_uses_prompt_json_without_provider_response_format(self):
        client = FakeClient('{"items":[]}')
        req = app.RelayRequest(prompt="Распознай еду и верни JSON", json_mode=True)
        await app._call_model(client, "qwen/qwen3.5-flash-02-23", req, "Распознай еду")
        call = client.completions.calls[0]
        self.assertNotIn("response_format", call)
        self.assertEqual(
            call.get("extra_body"),
            {
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    async def test_qwen35_thinking_is_disabled_for_structured_requests(self):
        client = FakeClient('{"items":[]}')
        req = app.RelayRequest(prompt="Распознай еду", json_mode=True)
        await app._call_model(client, "qwen/qwen3.5-flash-02-23", req, "test")
        self.assertEqual(
            client.completions.calls[0].get("extra_body"),
            {
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    async def test_empty_model_content_is_classified(self):
        client = FakeClient("")
        req = app.RelayRequest(prompt="Распознай еду", json_mode=True)
        with self.assertRaisesRegex(RuntimeError, "Empty response from model"):
            await app._call_model(client, "qwen/qwen3.5-flash-02-23", req, "test")
    async def test_invalid_json_is_rejected_instead_of_returned_as_success(self):
        client = FakeClient("Вот результат без JSON")
        req = app.RelayRequest(prompt="Распознай еду", json_mode=True)
        with self.assertRaises(app.HTTPException) as ctx:
            await app._call_model(client, "qwen/qwen3.5-flash-02-23", req, "test")
        self.assertEqual(ctx.exception.status_code, 502)


if __name__ == "__main__":
    unittest.main()

        client = FakeClient('{"items":[]}')
        req = app.RelayRequest(prompt="Распознай еду", json_mode=True)
        await app._call_model(client, "qwen/qwen3.5-flash-02-23", req, "test")
        self.assertEqual(
            client.completions.calls[0].get("extra_body"),
            {
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    async def test_empty_model_content_is_classified(self):
        client = FakeClient("")
        req = app.RelayRequest(prompt="Распознай еду", json_mode=True)
        with self.assertRaisesRegex(RuntimeError, "Empty response from model"):
            await app._call_model(client, "qwen/qwen3.5-flash-02-23", req, "test")
    async def test_invalid_json_is_rejected_instead_of_returned_as_success(self):
        client = FakeClient("Вот результат без JSON")
        req = app.RelayRequest(prompt="Распознай еду", json_mode=True)
        with self.assertRaises(app.HTTPException) as ctx:
            await app._call_model(client, "qwen/qwen3.5-flash-02-23", req, "test")
        self.assertEqual(ctx.exception.status_code, 502)


if __name__ == "__main__":
    unittest.main()
