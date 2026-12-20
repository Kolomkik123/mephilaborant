"""The OpenRouter source judge runs without an Ollama installation."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules/verifier"))
from checker.grounding import source_judge


class SourceJudgeTests(unittest.TestCase):
    def test_openrouter_judge_uses_only_installed_client(self):
        expected = {"claims": [], "overall_status": "pass", "issues": []}
        structured = Mock()
        structured.invoke.return_value.model_dump.return_value = expected
        with patch.object(source_judge, "OPENAI_API_KEY", "test-key-only"), \
             patch.object(source_judge, "CHECKER_MODEL", "openrouter/free"), \
             patch.object(source_judge, "BASE_URL", "https://openrouter.ai/api/v1"), \
             patch("langchain_openai.ChatOpenAI") as client:
            client.return_value.with_structured_output.return_value = structured
            result = source_judge.judge_sources("Измеряют период", [{"id": "p9", "text": "Период"}])
        self.assertEqual(result, expected)
        client.assert_called_once()
        structured.invoke.assert_called_once()


if __name__ == "__main__":
    unittest.main()
