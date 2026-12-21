"""Проверки восстановления формулы и обработки фото без обращения к сети."""
from unittest import TestCase
from unittest.mock import patch, Mock

from app.llm.provider import LLMError, LLMResult
from app.tools.pdf_relations import period_equation
from app.tools.tables import parse_photo_table


class ManualCalculatorTests(TestCase):
    def test_drawn_radical_is_required(self):
        import pymupdf
        page = Mock()
        equation = {"=": 20, "T": 10, "π": 40, "l": 60, "g": 80, "/": 70, "2": 30, "(2.3.8)": 110}
        spans = [{"text": t, "bbox": (x, 20, x+6, 32)} for t, x in equation.items()]
        page.get_text.side_effect = lambda *a: (
            {"blocks": [{"lines": [{"spans": spans}]}]} if a else
            "При малых колебаниях маятника период зависит от g. Здесь g — ускорение свободного падения."
        )
        page.get_drawings.return_value = []
        self.assertIsNone(period_equation(page, "2.3"))
        p = pymupdf.Point
        page.get_drawings.return_value = [{"items": [
            ("l", p(55, 33), p(59, 20)), ("l", p(59, 20), p(87, 20))]}]
        self.assertEqual(period_equation(page, "2.3"), "(2.3.8) T = 2π√(l/g)")
        self.assertIsNone(period_equation(page, "1.1"))
        spans[4]["text"] = "a"
        self.assertIsNone(period_equation(page, "2.3"))

    def test_groq_is_independent_of_text_provider(self):
        with patch("app.llm.provider.groq_vision") as vision, patch("app.llm.provider.get_provider") as text:
            vision.return_value.chat.return_value = LLMResult(text='{"columns":{"T, s":[1.2,1.3,1.4]}}')
            result = parse_photo_table(b"test", "Личные заметки", mode="groq")
            text.assert_not_called()
            self.assertNotIn("Личные заметки", str(vision.return_value.chat.call_args))
            self.assertEqual(result.columns, {"T": [1.2,1.3,1.4]})

    def test_local_and_rate_limit_fallback(self):
        with patch("app.llm.provider.groq_vision", side_effect=LLMError("Groq (429)")) as vision, \
                patch("app.tools.grid_ocr.read_grid", return_value={"columns":{"T, s":["1.7","1.8"]}}):
            local = parse_photo_table(b"png", mode="local")
            vision.assert_not_called()
            fallback = parse_photo_table(b"png", mode="groq")
            vision.assert_called_once()
            self.assertEqual(local.columns, {"T":[1.7, 1.8]})
            self.assertEqual(local.columns, fallback.columns)
            self.assertIn("Сработало локальное распознавание", fallback.warnings[0])
        with patch("app.llm.provider.groq_vision", side_effect=LLMError("Groq (429)")):
            failed = parse_photo_table(b"not_an_image", mode="groq")
            self.assertTrue(failed.is_empty)
            self.assertIn("не смогли", failed.warnings[0])

    def test_bad_image_does_not_invent_data(self):
        self.assertTrue(parse_photo_table(b"invalid", mode="local").is_empty)

    def test_real_manual_if_installed(self):
        from app.config import ROOT
        from app.agents.base import AgentContext, DummyTrace
        from app.agents.calculator import Calculator
        from app.data.parse import Fragment
        from app.tools import pdf_relations
        import math
        import pymupdf
        books = ROOT / "artifacts/voronov-2015/manuals"
        path = books / "МИФИ_Механика_Воронов_2015.pdf"
        if not path.is_file():
            self.skipTest("Локальная книга не установлена")
        with pymupdf.open(path) as doc:
            fragment = Fragment(text=doc[40].get_text(), source=path.stem, page=41, work="1.1")
        retriever = Mock()
        retriever.fragments_for.return_value.hits = [Mock(fragment=fragment)]
        with patch.object(pdf_relations, "settings", methodics_dir=books):
            for question, length in [("Найди g. L = 1 м",1), ("Найди g. l = 85 см",0.85),
                                     ("Найди g. L = 90 см, D = 2 см",0.91)]:
                result = Calculator(AgentContext(DummyTrace()),retriever).process(
                    dict(question=question, table_text="T, с\n2.2\n2.3\n2.4", mode="repeat", work="1.1"))
                indirect = result["payload"]["indirect"]
                self.assertAlmostEqual(indirect["value"],4*math.pi**2*length/2.3**2)
                self.assertEqual(indirect["citation"],fragment.citation)
                self.assertIn("(1.1.11)",result["answer"])
