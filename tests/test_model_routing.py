import unittest
from unittest.mock import patch

import app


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
