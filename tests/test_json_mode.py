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


class SequenceCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        usage = response.get("usage")
        usage_obj = SimpleNamespace(**usage) if usage is not None else None
        return SimpleNamespace(
            choices=[SimpleNamespace(
                finish_reason=response.get("finish_reason", "stop"),
                message=SimpleNamespace(content=response.get("content", "")),
            )],
            usage=usage_obj,
        )


class SequenceClient:
    def __init__(self, responses):
        self.completions = SequenceCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


class RelayJsonModeTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_truncated_output_retries_once_with_larger_budget_and_aggregates_usage(self):
        client = SequenceClient([
            {
                "content": "{\\"items\\":[",
                "finish_reason": "length",
                "usage": {"prompt_tokens": 100, "completion_tokens": 500, "total_tokens": 600},
            },
            {
                "content": "{\\"items\\":[]}",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 110, "completion_tokens": 80, "total_tokens": 190},
            },
        ])
        req = app.RelayRequest(
            prompt="Распознай еду и верни JSON",
            max_tokens=500,
            json_mode=True,
        )
        answer, usage = await app._call_model(
            client, "qwen/qwen3.5-flash-02-23", req, "Распознай еду"
        )
        self.assertEqual(answer, "{\\"items\\":[]}")
        self.assertEqual([call["max_tokens"] for call in client.completions.calls], [500, 900])
        self.assertEqual(
            usage,
            {"prompt_tokens": 210, "completion_tokens": 580, "total_tokens": 790},
        )

    async def test_json_repair_usage_is_included_in_returned_totals(self):
        client = SequenceClient([
            {
                "content": "not json",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
            {
                "content": "{\\"items\\":[]}",
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 110, "completion_tokens": 30, "total_tokens": 140},
            },
        ])
        req = app.RelayRequest(prompt="Распознай еду", max_tokens=500, json_mode=True)
        answer, usage = await app._call_model(
            client, "qwen/qwen3.5-flash-02-23", req, "Распознай еду"
        )
        self.assertEqual(answer, "{\\"items\\":[]}")
        self.assertEqual(
            usage,
            {"prompt_tokens": 210, "completion_tokens": 50, "total_tokens": 260},
        )

    async def test_other_models_keep_provider_json_mode(self):
        client = FakeClient('{"items":[]}')
        req = app.RelayRequest(prompt="Return JSON", json_mode=True)
        await app._call_model(client, "mistralai/mistral-small-2603", req, "Return JSON")
        self.assertEqual(
            client.completions.calls[0].get("response_format"),
            {"type": "json_object"},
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
