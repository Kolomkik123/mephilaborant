"""Одинаковые номера работ и страниц в разных PDF."""
import unittest
from unittest.mock import patch

from app.agents.base import AgentContext, DummyTrace
from app.agents.calculator import Calculator
from app.agents.consultant import Consultant
from app.agents.examiner.agent import ExamTurn
from app.agents.examiner.team import turn_to_update
from app.data.index import BM25Index
from app.data.parse import Fragment
from app.data.retriever import Retriever


def retriever(fragments):
    index = BM25Index()
    index.add(fragments)
    with patch("app.data.retriever.load_index", return_value=index):
        return Retriever()


class MultiPDFTests(unittest.TestCase):
    def setUp(self):
        self.ctx = AgentContext(DummyTrace())
        self.a = Fragment("Математический маятник подвешивают на нити.", "Первый", 40, "1.1")
        self.b = Fragment("Математическим маятником называется материальная точка на нити.",
                          "Второй", 40, "1.1")

    def test_filter_before_top_k_and_no_other_lab_fallback(self):
        other = Fragment("Маятник маятник маятник", "Другой", 5, "1.2")
        r = retriever([other] * 30 + [self.a, self.b])
        self.assertEqual(len(r.search_work("маятник", "1.1", 2).hits), 2)
        self.assertFalse(r.fragments_for("маятник", work="9.9").hits)

    @patch("app.agents.consultant._use_model", return_value=False)
    def test_definition_from_second_manual(self, _):
        agent = Consultant(self.ctx, retriever([self.a, self.b]))
        out = agent.process(dict(question="Что такое математический маятник?", work="1.1"))
        self.assertEqual(out["citations"], [self.b.citation])

    @patch("app.agents.consultant._use_model", return_value=True)
    def test_model_page_is_scoped_to_its_book(self, _):
        agent = Consultant(self.ctx, retriever([self.a, self.b]))
        with patch.object(agent, "_from_model", return_value="Ответ [с. 40]") as ask:
            out = agent.process(dict(question="Математический маятник", work="1.1"))
        context = ask.call_args.args[1]
        self.assertEqual(len(context), 1)
        self.assertEqual(out["citations"], [context[0].fragment.citation])

    @patch("app.agents.consultant._use_model", return_value=False)
    def test_used_page_is_kept_for_verification(self, _):
        heading = Fragment("Математический маятник", "Второй", 39, "1.1")
        agent = Consultant(self.ctx, retriever([heading] * 6 + [self.b]))
        out = agent.process(dict(question="Что такое математический маятник?", work="1.1"))
        self.assertIn(self.b.citation, [f["citation"] for f in out["payload"]["methodics"]])

    def test_formula_after_first_book(self):
        formula = Fragment("Рабочая формула: g = 4*pi**2*L/T**2", "Второй", 46, "1.1")
        agent = Calculator(self.ctx, retriever([self.a] * 8 + [formula]))
        selected = agent._lookup_formula("Найди g", ["T"], "1.1", known={"L": 1})
        self.assertEqual(selected.source, formula.citation)

    def test_exam_question_cites_its_own_page(self):
        turn = ExamTurn(status="question", question={"source": {"title": "Второй", "work": "1.1", "page": 40}},
                        sources=[{"title": "Первый", "work": "1.1", "page": 40}])
        self.assertEqual(turn_to_update(turn)["citations"], ["1.1, с. 40 — Второй"])
