"""Общий чат: один вход для Расчётчика, Консультанта и Экзаменатора (через Диспетчера и Проверяющего)."""
from __future__ import annotations

import uuid
from pathlib import Path

import streamlit as st

from app.orchestrator.graph import public_result, run_request
from app.tools.options import parse_instrument_errors

ROUTES = {"calculator": "Расчётчик", "consultant": "Консультант", "examiner": "Экзаменатор",
          "refuse": "Защита от инъекций", "fail": "Проверка не пройдена"}
CHECKS = {"pass": "проверено", "partial": "числа сверены, источники не проверены",
          "needs_review": "требует проверки человеком", "unavailable": "проверка недоступна",
          "revise": "ответ не прошёл проверку", "refuse": "ответ не прошёл проверку"}
GREETING = ("Я помогу с лабораторной: отвечу на вопрос по методичке, посчитаю погрешности по вашим измерениям "
            "или проверю подготовку. Например: «Что такое математический маятник?» или «Проверь меня по теме маятник».")


def send_message(question: str, *, student_id: str, chat_id: str, work: str = "", table_text: str = "",
                 photo: bytes | None = None, errors_text: str = "", mode: str = "repeat",
                 x_column: str = "", y_column: str = "") -> dict:
    """Один запрос через общий вход. ValueError — понятное сообщение для студента (например, неверные погрешности)."""
    state = {"question": question, "work": work.strip(), "table_text": table_text, "mode": mode,
             "x_column": x_column, "y_column": y_column,
             "instrument_errors": parse_instrument_errors(errors_text),
             "student_id": student_id, "chat_id": chat_id}
    if photo:
        state["image"] = photo
    return public_result(run_request(state, student_id=student_id))


def _show(result: dict) -> None:
    st.markdown(result.get("answer", ""))
    for path in result.get("attachments") or []:
        if isinstance(path, str) and Path(path).is_file():
            st.image(path)
    if result.get("citations"):
        st.caption("Источник: " + "; ".join(map(str, result["citations"])))
    notes = [ROUTES.get(result.get("route", ""), result.get("route", ""))]
    if result.get("check_status") in CHECKS:
        notes.append(CHECKS[result["check_status"]])
    st.caption(" · ".join(filter(None, notes)))


def _reset() -> None:
    for key in ("chat_student", "chat_messages", "attach_key"):
        st.session_state.pop(key, None)


def render_chat() -> None:
    ss = st.session_state
    ss.setdefault("chat_student", f"web-{uuid.uuid4().hex[:8]}")
    ss.setdefault("chat_messages", [])
    ss.setdefault("attach_key", 0)

    st.title("💬 Ассистент лаборанта")
    with st.sidebar:
        if st.button("Новый диалог"):
            _reset()
            st.rerun()
        st.caption("Диспетчер сам выбирает, кто отвечает: Расчётчик, Консультант или Экзаменатор.")

    n = ss.attach_key  # новый ключ после отправки очищает форму вложения
    with st.expander("Прикрепить измерения к следующему сообщению"):
        work = st.text_input("Номер лабораторной работы", key=f"work{n}", placeholder="Например: 1.3")
        mode_label = st.radio("Что обрабатываем", ["Повторные измерения", "Зависимость y(x), МНК"], key=f"mode{n}")
        table_text = st.text_area("Таблица с заголовком и единицами", key=f"table{n}", height=120,
                                  placeholder="T, с\n2.00\n2.01\n1.99")
        photo = st.file_uploader("…или фото таблицы", type=["png", "jpg", "jpeg"], key=f"photo{n}")
        errors_text = st.text_input("Приборные границы погрешностей", key=f"err{n}", placeholder="T = 0.01 с; L = 1 мм")
        mode = "repeat" if mode_label == "Повторные измерения" else "fit"
        x_column = y_column = ""
        if mode == "fit":
            x_column = st.text_input("Ось x", key=f"x{n}")
            y_column = st.text_input("Ось y", key=f"y{n}")

    with st.chat_message("assistant"):
        st.markdown(GREETING)
    for message in ss.chat_messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["text"])
            else:
                _show(message["result"])

    prompt = st.chat_input("Ваш вопрос или ответ на вопрос Экзаменатора")
    if not prompt:
        return
    try:
        with st.spinner("Думаю…"):
            result = send_message(prompt, student_id=ss.chat_student, chat_id="web", work=work,
                                  table_text=table_text, photo=photo.getvalue() if photo else None,
                                  errors_text=errors_text, mode=mode, x_column=x_column, y_column=y_column)
    except ValueError as exc:
        st.warning(str(exc))
        return
    ss.chat_messages += [{"role": "user", "text": prompt}, {"role": "assistant", "result": result}]
    ss.attach_key += 1
    st.rerun()
