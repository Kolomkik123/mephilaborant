"""Общий чат в Streamlit: один вход для всех агентов."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from app.agents.examiner import Examiner, team
from app.agents.examiner.config import get_settings
from app.agents.examiner.team import ExaminerNode
from app.ui import chat



def make_node(tmp: str) -> ExaminerNode:
    base = Path(tmp)
    settings = replace(get_settings(), provider="fake", search_backend="pdf",
                       memory_db=base / "m.db", checkpoint_db=base / "c.db",
                       journal_db=base / "j.db", feedback_log=base / "f.jsonl")
    return ExaminerNode(Examiner.from_settings(settings))


APP = str(Path(__file__).resolve().parents[1] / "src" / "app" / "ui" / "app.py")
TABLE = "T, с\n2.00\n2.01\n1.99\n2.02\n1.98"


class SendMessageTests(unittest.TestCase):
    def test_calculation_goes_through_the_common_entry(self):
        out = chat.send_message("формула g = 4*pi**2*L/T**2\nL = 1 м", student_id="w1", chat_id="web",
                                table_text=TABLE, errors_text="T = 0.01 с")
        self.assertEqual(out["route"], "calculator")
        self.assertIn("9.87", out["answer"])
        self.assertNotIn("image", out)

    def test_bad_instrument_errors_are_reported_as_value_error(self):
        with self.assertRaises(ValueError):
            chat.send_message("посчитай", student_id="w1", chat_id="web", table_text=TABLE, errors_text="чепуха")

    def test_theory_question_goes_to_consultant(self):
        out = chat.send_message("Что такое математический маятник?", student_id="w1", chat_id="web")
        self.assertEqual(out["route"], "consultant")
        self.assertTrue(out["citations"])


class ChatPageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = mock.patch.object(team, "_default_node", make_node(self._tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def open(self):
        at = AppTest.from_file(APP, default_timeout=60)
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def say(self, at, text):
        at.chat_input[0].set_value(text).run()
        self.assertFalse(at.exception, at.exception)
        return at

    def texts(self, at):
        return " ".join(m.markdown[0].value for m in at.chat_message if m.markdown)

    def test_chat_is_the_default_page_with_greeting(self):
        at = self.open()
        self.assertIn("Ассистент лаборанта", at.title[0].value)
        self.assertIn("Я помогу с лабораторной", self.texts(at))

    def test_exam_dialog_in_the_chat_keeps_the_same_session(self):
        at = self.open()
        self.say(at, "Проверь меня по теме маятник")
        self.assertIn("Вопрос 1/", self.texts(at))
        self.say(at, "Угол должен быть малым, тогда колебания гармонические")
        text = self.texts(at)
        self.assertIn("Оценка", text)
        captions = " ".join(c.value for c in at.caption)
        self.assertIn("Экзаменатор", captions)

    def test_new_dialog_button_clears_history(self):
        at = self.open()
        self.say(at, "Что такое математический маятник?")
        self.assertGreater(len(at.chat_message), 2)
        next(b for b in at.sidebar.button if b.label == "Новый диалог").click().run()
        self.assertEqual(len(at.chat_message), 1)  # осталось только приветствие

    def test_calculator_form_is_still_available(self):
        at = self.open()
        at.selectbox(key="page").set_value("🧮 Расчётчик (форма)").run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("Расчётчик измерений", at.title[0].value)


if __name__ == "__main__":
    unittest.main()
