"""Общий чат интерфейса: что отправить в run_request и как показать ответ.

Без Streamlit, чтобы логику можно было проверить обычными тестами.
Страница (app.py) только рисует то, что вернули эти функции.
"""
import uuid

AGENT_TITLES = {
    "calculator": "Расчётчик",
    "consultant": "Консультант",
    "examiner": "Экзаменатор",
}

# Значения check_status из src/app/agents/verifier.py
CHECK_TITLES = {
    "pass": "пройдена",
    "partial": "числа сверены, источники не проверены",
    "needs_review": "проверить не удалось — перепроверьте сами",
    "revise": "ответ переделан",
    "refuse": "не пройдена",
    "skipped": "Экзаменатор проверяет вопросы сам",
    "unavailable": "Проверяющий недоступен",
}


def new_chat_id() -> str:
    """Новый диалог = новый chat_id. По нему Экзаменатор отличает один опрос от другого."""
    return uuid.uuid4().hex[:12]


def build_state(question: str, *, student_id: str, chat_id: str, work: str = "",
                table_text: str = "", image: bytes | None = None) -> dict:
    """Состояние для run_request — те же поля, что собирает API /ask."""
    state = {
        "question": question.strip(),
        "work": work.strip(),
        "table_text": table_text,
        "mode": "repeat",
        "x_column": "",
        "y_column": "",
        "instrument_errors": {},
        "student_id": student_id,
        "chat_id": chat_id,
    }
    if image:
        state["image"] = image
    return state


def describe_result(result: dict) -> dict:
    """Что показать в чате: текст ответа, источники, подпись «агент / проверка», картинки."""
    answer = (result.get("answer") or "").strip() or "Агент не вернул ответ."
    route = result.get("route") or ""
    check = result.get("check_status") or ""
    caption_parts = [f"Агент: {AGENT_TITLES.get(route, route or '—')}"]
    if check:
        caption_parts.append(f"проверка: {CHECK_TITLES.get(check, check)}")
    return {
        "text": answer,
        "citations": [str(c) for c in (result.get("citations") or [])],
        "caption": " · ".join(caption_parts),
        "attachments": [str(p) for p in (result.get("attachments") or [])],
        "refused": bool(result.get("refused")),
        "notes": [str(n) for n in (result.get("check_notes") or [])],
    }
