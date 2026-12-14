from pathlib import Path
import unittest


class SignedRequestDefaultTests(unittest.TestCase):
    def test_hmac_signature_is_required_by_default(self):
        source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
        self.assertIn('_clean_env("RELAY_REQUIRE_SIGNATURE", "1")', source)
        self.assertIn('if RELAY_REQUIRE_SIGNATURE:', source)
        self.assertIn('raise HTTPException(status_code=401, detail="Signed request required")', source)


if __name__ == "__main__":
    unittest.main()
