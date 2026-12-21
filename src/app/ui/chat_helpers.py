"""Общий чат интерфейса: что отправить в run_request и как показать ответ.

Без Streamlit, чтобы логику можно было проверить обычными тестами.
Страница (app.py) только рисует то, что вернули эти функции.
"""
import re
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
    "skipped": "не проводилась",
    "unavailable": "Проверяющий недоступен",
}


# Only requests to perform a fit belong in the form. A question about
# what a slope means is still a normal chat message.
_FIT_TERMS = r"(?:график(?:а|у|ом|е|и|ов|ам|ами|ах)?|мнк|метод\w* наименьших квадратов|линейн\w* регресси\w*)"
_FIT_ACTION = re.compile(
    r"\b(?:постро(?:й|йте|ить|ишь|ите)|нарису(?:й|йте|ешь)|нарисовать|начерт(?:и|ите|ить)|"
    r"сделай(?:те)?|покажи(?:те)?|выведи(?:те)?|создай(?:те)?|"
    r"рассчита(?:й|йте|ть)|посчита(?:й|йте|ть)|примени(?:те|ть)?|"
    r"найди(?:те)?|проведи(?:те)?|обработай(?:те)?|хочу|нужен|нужна|нужно|давай)\b"
)


def requests_fit(question: str, *, attached: bool = False) -> bool:
    """Распознать прямую просьбу построить график или выполнить МНК."""
    text = " ".join(question.lower().split())
    if re.search(r"\b(?:без (?:построения )?(?:график\w*|мнк)|график не нужен|"
                 r"не (?:надо |нужно )?(?:стро\w*|постро\w*|рису\w*))\b", text):
        return False
    if re.search(r"\bрежим\s*[:=]\s*(?:мнк|fit)\b", text):
        return True
    if re.search(r"\b(?:проверь меня|задай вопрос\w*)\b", text):
        return False
    if re.search(r"\b(?:построй(?:те)?|нарисуй(?:те)?|начерти(?:те)?)\b.*\bграфик\w*\b", text):
        return True
    if re.search(r"\b(?:как|что такое|объясни\w*|расскажи\w*|зачем|почему)\b", text):
        return False
    if re.search(r"\b(?:построй(?:те)?|построить|нарисуй(?:те)?)\s+(?:мне\s+)?зависимость\b", text):
        return True
    term = re.search(r"\b" + _FIT_TERMS + r"\b", text)
    if not term:
        return False
    if term.start() == 0 and not re.search(r"\b(?:что|как|зачем|почему|означает)\b", text):
        return True
    if attached and re.search(r"\b(?:по|через|с помощью) мнк\b", text):
        return True
    return bool(_FIT_ACTION.search(text))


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
    if requests_fit(question, attached=bool(image or table_text.strip())):
        state["chat_fit_request"] = True
    if image:
        state["image"] = image
    return state


def _student_notes(result: dict) -> list[str]:
    """В чате оставляем замечания к ответу. Диагностика остаётся в check_notes."""
    if result.get("check_status") in {"skipped", "unavailable"}:
        return []
    diagnostics = (
        "LLM не настроена", "Ошибка Source Judge:", "Источники не переданы:",
        "Поле numbers пусто:", "Некорректная запись numbers[",
    )
    notes = []
    for issue in result.get("check_notes") or []:
        # Численный валидатор возвращает запись с полями сравнения и сообщением.
        message = issue.get("message") if isinstance(issue, dict) else issue
        text = str(message or "").strip()
        if text and not text.startswith(diagnostics):
            notes.append(text)
    return notes


def describe_result(result: dict) -> dict:
    """Что показать в чате: текст ответа, источники, подпись «агент / проверка», картинки."""
    answer = (result.get("answer") or "").strip() or "Агент не вернул ответ."
    route = result.get("route") or ""
    check = result.get("check_status") or ""
    caption_parts = [] if route == "fit_form" else [f"Агент: {AGENT_TITLES.get(route, route or '—')}"]
    if check:
        status = CHECK_TITLES.get(check, check)
        if route == "consultant" and check == "partial":
            status = "источники не проверены автоматически"
        elif route == "examiner" and check == "skipped" and not result.get("refused"):
            status = "Экзаменатор проверяет вопросы сам"
        caption_parts.append(f"проверка: {status}")
    return {
        "text": answer,
        "citations": [str(c) for c in (result.get("citations") or [])],
        "caption": " · ".join(caption_parts),
        "attachments": [str(p) for p in (result.get("attachments") or [])],
        "refused": bool(result.get("refused")),
        "notes": _student_notes(result),
    }
