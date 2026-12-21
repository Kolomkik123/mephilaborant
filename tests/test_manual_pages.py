import unittest
from pathlib import Path
from unittest.mock import patch

from app.data.parse import parse_pdf
from app.data.retriever import work_from_question


class ManualPagesTests(unittest.TestCase):
    def test_questions_across_pages(self):
        pages = [
            "1\nСОДЕРЖАНИЕ\nРабота 1.1\nРабота 1.1а",
            "2\nРабота 1.1\nНадо ответить на контрольные вопросы.\n1. Выполните задание.",
            "3\nКОНТРОЛЬНЫЕ ВОПРОСЫ\n1. Что такое математический маятник?",
            "4\n2. \nКак измерить период ма-\nятника?",
            "5\nРабота 1.1а\n3. Запишите показания прибора.",
            "6\nКОНТРОЛЬНЫЕ  ВОПРОСЫ\n1. Как измерить силу тока?\nПРИЛОЖЕНИЕ\n1. Справочные данные",
        ]
        with patch("app.data.parse._page_texts", return_value=pages):
            doc = parse_pdf(Path("book.pdf"))
        self.assertEqual([(q.page, q.work) for q in doc.questions], [(3, "1.1"), (4, "1.1"), (6, "1.1а")])
        self.assertEqual(doc.questions[1].text, "Как измерить период маятника?")
        self.assertEqual(doc.questions[2].text, "Как измерить силу тока?")
        self.assertEqual(work_from_question("В работе 1.1а"), "1.1а")

    def test_chat_passes_backend_to_both_agents(self):
        from app.agents.consultant import consultant_node
        from app.agents.calculator import calculator_node
        from app.agents.base import AgentContext, DummyTrace
        for node, name in [(consultant_node, "consultant.Consultant"), (calculator_node, "calculator.Calculator")]:
            with patch("app.data.search_backend.make_retriever") as factory, patch("app.agents." + name) as agent:
                context = AgentContext(DummyTrace())
                node({"retrieval_backend": "team"}, context)
                factory.assert_called_once_with("team")
                agent.assert_called_once_with(context, retriever=factory.return_value)
