import unittest
from unittest.mock import patch

import app


class UpstreamRetryPolicyTests(unittest.TestCase):
    def test_json_parser_accepts_fenced_and_prefixed_object(self):
        self.assertEqual(app._parse_json_object("""```json
{"items": []}
```"""), {"items": []})
        self.assertEqual(app._parse_json_object('Here is the result: {"items": []}'), {"items": []})

    def test_json_parser_rejects_non_json_answer(self):
        with self.assertRaises(ValueError):
            app._parse_json_object("I cannot provide that information.")

    def test_rate_limits_and_transient_server_errors_are_retryable(self):
        for status in (408, 409, 425, 429, 500, 502, 503, 504):
            exc = type("ProviderError", (Exception,), {"status_code": status})()
            self.assertTrue(app._is_retryable_upstream_error(exc), status)

    def test_client_errors_are_not_retried_as_transient(self):
        for status in (400, 401, 403, 404, 422):
            exc = type("ProviderError", (Exception,), {"status_code": status})()
            self.assertFalse(app._is_retryable_upstream_error(exc), status)

    def test_known_timeout_errors_are_retryable_but_connection_errors_fail_fast(self):
        self.assertTrue(app._is_retryable_upstream_error(type("APITimeoutError", (Exception,), {})()))
        self.assertFalse(app._is_retryable_upstream_error(type("APIConnectionError", (Exception,), {})()))


class RelaySignatureTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app._REPLAYED_NONCES.clear()
        self.secret = "relay-test-secret"
        self.body = b'{"prompt":"test","temperature":0.2}'
        self.timestamp = str(int(app.time.time()))
        self.nonce = "0123456789abcdef0123456789abcdef"
        body_hash = app.hashlib.sha256(self.body).hexdigest()
        signed = f"{self.timestamp}\\n{self.nonce}\\n{body_hash}".encode("utf-8")
        self.signature = app.hmac.new(self.secret.encode("utf-8"), signed, app.hashlib.sha256).hexdigest()

    async def test_snap_eat_signature_is_accepted(self):
        with patch.object(app, "RELAY_SECRET", self.secret), patch.object(app, "RELAY_REQUIRE_SIGNATURE", True):
            await app._verify_secret(self.secret, "", self.timestamp, self.nonce, self.signature, self.body)

    async def test_bad_signature_is_rejected(self):
        with patch.object(app, "RELAY_SECRET", self.secret), patch.object(app, "RELAY_REQUIRE_SIGNATURE", True):
            with self.assertRaises(app.HTTPException) as ctx:
                await app._verify_secret(self.secret, "", self.timestamp, self.nonce, "0" * 64, self.body)
            self.assertEqual(ctx.exception.status_code, 401)

    async def test_replayed_nonce_is_rejected(self):
        with patch.object(app, "RELAY_SECRET", self.secret), patch.object(app, "RELAY_REQUIRE_SIGNATURE", True):
            await app._verify_secret(self.secret, "", self.timestamp, self.nonce, self.signature, self.body)
            with self.assertRaises(app.HTTPException) as ctx:
                await app._verify_secret(self.secret, "", self.timestamp, self.nonce, self.signature, self.body)
            self.assertEqual(ctx.exception.status_code, 409)

    async def test_missing_signature_is_rejected_when_required(self):
        with patch.object(app, "RELAY_SECRET", self.secret), patch.object(app, "RELAY_REQUIRE_SIGNATURE", True):
            with self.assertRaises(app.HTTPException) as ctx:
                await app._verify_secret(self.secret, "", "", "", "", self.body)
            self.assertEqual(ctx.exception.status_code, 401)


class CandidateModelRoutingTests(unittest.TestCase):
    def test_low_cost_json_fallback_is_allowed_and_included(self):
        self.assertIn(app.SAFE_JSON_FALLBACK_MODEL, app.PROXYAPI_ALLOWED_MODELS)
        self.assertIn(app.SAFE_JSON_FALLBACK_MODEL, app.PROXYAPI_FALLBACK_MODELS)


    def test_requested_task_model_does_not_fall_back_to_claude_by_default(self):
        with patch.object(app, "ALLOW_EXPENSIVE_FALLBACKS", False), patch.object(
            app,
            "PROXYAPI_FALLBACK_MODELS",
            ["anthropic/claude-haiku-5-5", "qwen/qwen3.5-35b-a3b"],
        ), patch.object(
            app, "PROXYAPI_ALLOWED_MODELS", {"qwen/qwen3.5-flash-02-23", "qwen/qwen3.5-35b-a3b"}
        ):
            self.assertEqual(
                app._candidate_models("qwen/qwen3.5-flash-02-23"),
                [
                    "qwen/qwen3.5-flash-02-23",
                    "qwen/qwen3.5-35b-a3b",
                ],
            )

    def test_unapproved_requested_model_is_replaced_by_safe_default(self):
        with patch.object(app, "PROXYAPI_ALLOWED_MODELS", {"qwen/qwen3.5-flash-02-23"}):
            self.assertEqual(
                app._candidate_models("openai/gpt-5.5-pro"),
                ["qwen/qwen3.5-flash-02-23"],
            )

    def test_legacy_claude_only_configuration_uses_safe_default(self):
        with patch.object(app, "ALLOW_EXPENSIVE_FALLBACKS", False), patch.object(
            app, "PROXYAPI_MODEL", "anthropic/claude-haiku-5-5"
        ), patch.object(
            app, "PROXYAPI_FALLBACK_MODELS", ["anthropic/claude-haiku-4-5"]
        ):
            self.assertEqual(app._candidate_models(None), [app.SAFE_DEFAULT_MODEL])

    def test_expensive_fallback_requires_explicit_opt_in(self):
        with patch.object(app, "ALLOW_EXPENSIVE_FALLBACKS", True), patch.object(
            app, "PROXYAPI_FALLBACK_MODELS", ["anthropic/claude-haiku-5-5"]
        ), patch.object(
            app, "PROXYAPI_ALLOWED_MODELS", {"qwen/qwen3.5-flash-02-23", "anthropic/claude-haiku-5-5"}
        ):
            self.assertEqual(
                app._candidate_models("qwen/qwen3.5-flash-02-23"),
                ["qwen/qwen3.5-flash-02-23", "anthropic/claude-haiku-5-5"],
            )



    def test_connection_error_detection_walks_exception_cause_chain(self):
        connect_error = type("ConnectError", (Exception,), {})("connection refused")
        api_error = type("APIConnectionError", (Exception,), {})("upstream unavailable")
        api_error.__cause__ = connect_error
        self.assertTrue(app._is_connection_error(api_error))
        self.assertFalse(app._is_connection_error(ValueError("invalid model")))

    def test_connection_error_gets_one_retry_only(self):
        exc = type("APIConnectionError", (Exception,), {})("upstream unavailable")
        self.assertTrue(app._should_retry_connection_error(exc, 0))
        self.assertFalse(app._should_retry_connection_error(exc, 1))


if __name__ == "__main__":
    unittest.main()
