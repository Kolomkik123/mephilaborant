"""Общий чат интерфейса: состояние для run_request и разбор ответа (без Streamlit)."""
import unittest

from app.ui.chat_helpers import build_state, describe_result, new_chat_id


class ChatHelpersTests(unittest.TestCase):
    def test_partial_consultation_does_not_claim_numerical_validation(self):
        result = {"route": "consultant", "answer": "Определение", "check_status": "partial",
                  "check_notes": ["LLM не настроена: Source Judge не запускался."]}
        out = describe_result(result)
        self.assertEqual(out["notes"], [])
        self.assertIn("Source Judge", result["check_notes"][0])
        self.assertNotIn("числа сверены", out["caption"])
        self.assertIn("источники не проверены", out["caption"])

    def test_chat_keeps_findings_without_checker_diagnostics(self):
        error = "Число для g не совпадает с ожидаемым значением."
        source = "Утверждение о периоде не подтверждено методичкой."
        out = describe_result({"route": "calculator", "check_status": "refuse",
                               "check_notes": [{"quantity_key": "g", "message": error}, source,
                                               "Ошибка Source Judge: TimeoutError"]})
        self.assertEqual(out["notes"], [error, source])
        self.assertIn("не пройдена", out["caption"])

    def test_checker_status_is_visible_without_service_notes(self):
        for route, status, note, label in [
            ("calculator", "partial", "Источники не переданы: невозможно подтвердить утверждения по sources.",
             "источники не проверены"),
            ("calculator", "needs_review", "Поле numbers пусто: численная сверка невозможна.", "перепроверьте"),
            ("consultant", "unavailable", "Проверяющий недоступен: ImportError", "недоступен"),
            ("examiner", "skipped", "Вопросы Экзаменатора проверяются внутри самого Экзаменатора.", "проверяет вопросы сам"),
            ("calculator", "skipped", "Проверять нечего: агент отказался или ответа нет.", "не проводилась"),
        ]:
            with self.subTest(route=route, status=status):
                out = describe_result({"route": route, "check_status": status, "check_notes": [note]})
                self.assertEqual(out["notes"], [])
                self.assertIn(label, out["caption"])

    def test_state_keeps_ids_for_examiner(self):
        state = build_state("  Проверь меня по теме маятник ", student_id="u1", chat_id="c1", work=" 1.3 ")
        self.assertEqual(state["question"], "Проверь меня по теме маятник")
        self.assertEqual((state["student_id"], state["chat_id"], state["work"]), ("u1", "c1", "1.3"))
        self.assertNotIn("image", state)

    def test_state_with_table_and_photo(self):
        state = build_state("посчитай", student_id="u", chat_id="c", table_text="T, с\n2.0", image=b"\xff\xd8")
        self.assertEqual(state["table_text"], "T, с\n2.0")
        self.assertEqual(state["image"], b"\xff\xd8")

    def test_new_chat_id_is_new(self):
        self.assertNotEqual(new_chat_id(), new_chat_id())

    def test_describe_result(self):
        out = describe_result({"route": "consultant", "answer": " Ответ ", "citations": ["Работа 1, стр. 5"],
                               "check_status": "pass"})
        self.assertEqual(out["text"], "Ответ")
        self.assertEqual(out["citations"], ["Работа 1, стр. 5"])
        self.assertEqual(out["caption"], "Агент: Консультант · проверка: пройдена")

    def test_describe_empty_answer(self):
        out = describe_result({"route": "refuse", "refused": True})
        self.assertEqual(out["text"], "Агент не вернул ответ.")
        self.assertTrue(out["refused"])


class ChatThroughGraphTests(unittest.TestCase):
    """Тот же путь, что у кнопки чата: build_state -> run_request -> describe_result."""

    def test_two_messages_reach_examiner_in_same_chat(self):
        from app.orchestrator.graph import public_result, run_request
        seen = []

        def examiner(state, context):
            seen.append((context.student_id, state["chat_id"], state["question"]))
            return {"answer": f"принято: {state['question']}"}

        waiting = {"examiner": lambda state, context: bool(seen)}  # после первого вопроса ждёт ответа
        for text in ("Проверь меня по теме маятник", "период не зависит от амплитуды"):
            state = build_state(text, student_id="u1", chat_id="c1")
            result = run_request(state, student_id="u1", agents={"examiner": examiner},
                                 verifier=lambda s, c: {"verdict": "ok", "check_status": "skipped"},
                                 waiting=waiting, llm=lambda q: '{"route":"examiner","reason":"допуск"}')
            out = describe_result(public_result(result))
        self.assertEqual([s[1] for s in seen], ["c1", "c1"])
        self.assertEqual(seen[1][2], "период не зависит от амплитуды")
        self.assertIn("Экзаменатор", out["caption"])


if __name__ == "__main__":
    unittest.main()
