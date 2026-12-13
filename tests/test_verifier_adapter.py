"""Проверяющий (modules/verifier) за переходником app.agents.verifier."""
import unittest
from unittest import mock

from app.agents import verifier as adapter
from app.orchestrator.graph import FAIL_TEXT, run_request

PAYLOAD = {
    "indirect": {"quantity": "g", "value": 9.8696, "error": 0.19},
    "methodics": [{"citation": "МЕТОДИЧКА, с. 8", "text": "g = 4*pi**2*L/T**2"}],
}
GOOD = "Ускорение свободного падения g = 9.87 ± 0.19 м/с²"
BAD = "Ускорение свободного падения g = 5.00 ± 0.19 м/с²"
NO_LLM = {"claims": [], "overall_status": "needs_review", "issues": ["LLM не настроена"]}
JUDGE = "checker.grounding.source_judge.judge_sources"


def agent_with(answer):
    return {"calculator": lambda s, c: {"answer": answer, "payload": PAYLOAD, "citations": ["МЕТОДИЧКА, с. 8"]}}


def run(answer, judge=NO_LLM):
    adapter._checker()  # кладёт modules/verifier в sys.path
    with mock.patch(JUDGE, return_value=judge):
        return run_request({"question": "посчитай", "table_text": "T\n1"}, agents=agent_with(answer),
                           verifier=adapter.verifier_node)


class VerifierAdapterTests(unittest.TestCase):
    def test_correct_number_passes_but_sources_marked_unverified(self):
        out = run(GOOD)
        self.assertEqual(out["verdict"], "ok")
        self.assertEqual(out["answer"], GOOD)
        self.assertEqual(out["check_status"], "partial")
        self.assertTrue(any("LLM" in note for note in out["check_notes"]))

    def test_wrong_number_is_caught_even_without_llm(self):
        out = run(BAD)
        self.assertEqual(out["verdict"], "fail")
        self.assertEqual(out["answer"], FAIL_TEXT)
        self.assertTrue(out["refused"])
        self.assertEqual(out["retries"], 1)

    def test_source_judge_revise_means_retry_then_fail(self):
        judge = {"claims": [], "overall_status": "revise", "issues": ["не подтверждено источником"]}
        out = run(GOOD, judge)
        self.assertEqual(out["verdict"], "fail")
        self.assertEqual(out["retries"], 1)

    def test_all_checks_pass_with_working_judge(self):
        out = run(GOOD, {"claims": [], "overall_status": "pass", "issues": []})
        self.assertEqual((out["verdict"], out["check_status"]), ("ok", "pass"))

    def test_no_numbers_means_needs_review_but_answer_goes_out(self):
        adapter._checker()
        agents = {"calculator": lambda s, c: {"answer": "Наклон k = 2.0", "payload": {}}}
        with mock.patch(JUDGE, return_value=NO_LLM):
            out = run_request({"question": "посчитай", "table_text": "T\n1"}, agents=agents,
                              verifier=adapter.verifier_node)
        self.assertEqual((out["verdict"], out["check_status"]), ("ok", "needs_review"))

    def test_refused_answer_is_not_checked(self):
        out = adapter.verifier_node({"answer": "Не вижу таблицы измерений", "refused": True})
        self.assertEqual((out["verdict"], out["check_status"]), ("ok", "skipped"))

    def test_broken_checker_is_reported_not_hidden(self):
        with mock.patch.object(adapter, "_checker", side_effect=ImportError("нет pint")):
            out = adapter.verifier_node({"answer": GOOD, "route": "calculator", "payload": PAYLOAD})
        self.assertEqual((out["verdict"], out["check_status"]), ("ok", "unavailable"))
        self.assertIn("нет pint", out["check_notes"][0])

    def test_real_calculator_through_real_verifier(self):
        adapter._checker()
        with mock.patch(JUDGE, return_value=NO_LLM):
            out = run_request({"question": "формула g = 4*pi**2*L/T**2\nL = 1 м",
                               "table_text": "T, с\n2.00\n2.01\n1.99\n2.02\n1.98",
                               "instrument_errors": {"T": {"value": 0.01, "unit": "с"}}})
        self.assertEqual(out["verdict"], "ok")
        self.assertIn("9.87", out["answer"])

    def test_default_verifier_is_the_adapter(self):
        from app.orchestrator import graph
        self.assertIs(graph.VERIFIER, adapter.verifier_node)


if __name__ == "__main__":
    unittest.main()
