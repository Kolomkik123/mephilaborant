"""The source judge uses the same OpenRouter configuration as the web app."""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch


class CheckerConfigTests(unittest.TestCase):
    def test_openrouter_settings_are_shared_with_source_judge(self):
        path = Path(__file__).resolve().parents[1] / "modules/verifier/checker/config.py"
        spec = importlib.util.spec_from_file_location("checker_config_test", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {
            "LLM_PROVIDER": "openrouter",
            "OPENROUTER_API_KEY": "test-key-only",
            "LLM_MODEL": "openrouter/free",
            "OPENAI_API_KEY": "",
            "CHECKER_MODEL": "",
            "BASE_URL": "",
        }):
            spec.loader.exec_module(module)
        self.assertEqual(module.OPENAI_API_KEY, "test-key-only")
        self.assertEqual(module.CHECKER_MODEL, "openrouter/free")
        self.assertEqual(module.BASE_URL, "https://openrouter.ai/api/v1")


if __name__ == "__main__":
    unittest.main()
