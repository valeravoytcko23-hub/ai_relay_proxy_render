import unittest
from unittest.mock import patch

import app


class UpstreamRetryPolicyTests(unittest.TestCase):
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


class CandidateModelRoutingTests(unittest.TestCase):
    def test_requested_task_model_does_not_fall_back_to_claude_by_default(self):
        with patch.object(app, "ALLOW_EXPENSIVE_FALLBACKS", False), patch.object(
            app,
            "PROXYAPI_FALLBACK_MODELS",
            ["anthropic/claude-haiku-5-5", "inclusionai/ling-3.0-flash-vl"],
        ):
            self.assertEqual(
                app._candidate_models("inclusionai/ling-3.0-flash"),
                [
                    "inclusionai/ling-3.0-flash",
                    "inclusionai/ling-3.0-flash-vl",
                ],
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
        ):
            self.assertEqual(
                app._candidate_models("inclusionai/ling-3.0-flash"),
                ["inclusionai/ling-3.0-flash", "anthropic/claude-haiku-5-5"],
            )


if __name__ == "__main__":
    unittest.main()
