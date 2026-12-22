"""Streamlit interface for repeat measurements and linear fits."""
import json
import sys
from pathlib import Path
# Streamlit puts this script's directory first. Resolve the app package from
# src before importing it, otherwise this app.py shadows the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import streamlit as st
from app.config import settings
import os
from app.data.index import index_manifest as legacy_manifest
from app.team_search.search import index_manifest as team_manifest
from app.data.search_backend import make_retriever
from app.agents.calculator import Calculator
from app.agents.base import AgentContext, DummyTrace
from app.tools.tables import parse_text_table
from app.tools.options import parse_instrument_errors
from app.orchestrator.graph import run_request, public_result
from app.ui.chat_helpers import build_state, describe_result, new_chat_id

st.set_page_config(page_title="ИИ-лаборант МИФИ", page_icon="🧪")
st.title("🧪 ИИ-лаборант физпрактикума")
st.write("Общий чат с агентами (Консультант, Экзаменатор, Расчётчик) и отдельная форма расчёта измерений.")

# Состояние чата живёт в session_state и переживает перерисовку страницы.
# student_id и chat_id не меняются между сообщениями: по ним Экзаменатор узнаёт свой опрос.
st.session_state.setdefault("lab_messages", [])
st.session_state.setdefault("chat_id", new_chat_id())
st.session_state.setdefault("student_id", "student-" + new_chat_id()[:6])
st.session_state.setdefault("attach_n", 0)


def show_message(message: dict) -> None:
    """Одно сообщение чата: текст, картинки, источники, подпись «агент · проверка»."""
    if message.get("refused") and message["role"] == "assistant":
        st.warning(message["text"])
    else:
        st.markdown(message["text"])
    if message.get("photo_columns"):
        with st.expander("Сверить измерения с фото (СИ)"):
            st.dataframe(message["photo_columns"])
    for path in message.get("attachments", []):
        if Path(path).is_file():
            st.image(path)
    if message.get("citations"):
        st.caption("Источник: " + "; ".join(message["citations"]))
    if message.get("notes"):
        with st.expander("Замечания Проверяющего"):
            for note in message["notes"]:
                st.write("• " + note)
    if message.get("caption"):
        st.caption(message["caption"])

with st.sidebar:
    photo_mode = "provider"
    if settings.is_mock:
        photo_mode = "local"
        st.caption("Текст и расчёты обрабатываются локально.")
        if os.getenv("GROQ_API_KEY", "").strip() and settings.vision_model.startswith("groq/"):
            if st.checkbox("Отправлять фото таблиц в Groq", key="use_groq"):
                photo_mode = "groq"
        if photo_mode == "local":
            st.caption("Фото обрабатываются на компьютере. Подойдут печатные таблицы с ровной сеткой.")
        else:
            st.caption(f"Распознавание через {settings.vision_model}. При сбое попробуем прочитать таблицу локально.")
    else:
        st.caption(f"Провайдер: {settings.provider}")
        st.caption(f"Модель текста: {settings.model}; зрения: {settings.vision_model}")
    backend = st.selectbox("Поиск по методичкам", ["team", "legacy"],
        index=0 if os.getenv("RETRIEVAL_BACKEND", "team")=="team" else 1,
        format_func=lambda value: "Поисковик команды · MiniLM + Chroma" if value=="team" else "Встроенный BM25")
    if backend == "team" and team_manifest().get("fragments"):
        try:
            import chromadb
        except (ImportError, OSError):
            st.warning("Не удалось загрузить Chroma. Для поиска по PDF используется BM25.")
            backend = "legacy"
    manifest = team_manifest() if backend=="team" else legacy_manifest()
    st.metric("Пособий в поиске", manifest.get("documents", 0))
    for source in manifest.get("sources", []):
        st.caption("Источник — " + source)
    if backend == "team" and not manifest.get("fragments"):
        st.warning("База MiniLM не собрана. Выполните run.py search-model, run.py search-ocr-model и run.py search-index или выберите BM25.")
    st.caption("Выбор действует для Консультанта и Расчётчика. Экзаменатор использует банк вопросов BM25.")
    if st.checkbox("Показать оригинал PDF и контрольные вопросы"):
        import pymupdf
        from app.data.index import load_index
        books = sorted(settings.methodics_dir.glob("*.pdf"))
        if books:
            book = st.selectbox("PDF для просмотра", books, format_func=lambda path: path.stem,
                                help="Выбор страницы не ограничивает поиск по другим пособиям.")
            with pymupdf.open(book) as pdf:
                number = st.number_input("Страница PDF", min_value=1, max_value=len(pdf), value=1)
                st.image(pdf[number - 1].get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7)).tobytes("png"),
                         caption=f"{book.stem}, с. {number}")
            questions = [f for f in load_index("bm25").fragments
                         if f.source == book.stem and f.kind == "question" and f.page == number]
            st.caption(f"Контрольные вопросы со страницы по индексу BM25 — {len(questions)}")
            for item in questions:
                st.text(item.text)
        else:
            st.info("Добавьте практикум в папку методичек и обновите базу.")
    st.caption("Поиск идёт по всем PDF в базе. Номер работы ограничивает поиск разделами с этим номером.")
    st.divider()
    st.text_input("Ваш ник (для памяти Экзаменатора)", key="student_id")
    st.caption(f"Диалог: {st.session_state.chat_id}")
    if st.button("Начать новый диалог"):
        st.session_state.chat_id = new_chat_id()
        st.session_state.lab_messages = []
        st.rerun()

tab_chat, tab_calc = st.tabs(["💬 Общий чат", "🧮 Форма расчёта"])

with tab_chat:
    st.caption("Пишите как в обычном чате: вопрос по методичке → Консультант, «Проверь меня по теме…» → "
               "Экзаменатор, повторные измерения → Расчётчик. Для графиков и МНК откройте «Форму расчёта».")
    chat_work = st.text_input("Номер лабораторной работы (необязательно)", key="chat_work",
                              placeholder="Например: 1.1",
                              help="Ищем во всех пособиях. Для общего вопроса оставьте поле пустым.")
    with st.expander("Приложить таблицу или фото к следующему сообщению"):
        chat_table = st.text_area("Таблица с заголовком и единицами", "", height=120,
                                  key=f"chat_table_{st.session_state.attach_n}",
                                  placeholder="T, с\n2.00\n2.01\n1.99")
        chat_photo = st.file_uploader("Фото таблицы", type=["png", "jpg", "jpeg"],
                                      key=f"chat_photo_{st.session_state.attach_n}")
        st.caption("Таблица или фото уходят Расчётчику вместе с сообщением и после отправки очищаются.")

    for message in st.session_state.lab_messages:
        with st.chat_message(message["role"]):
            show_message(message)

    if prompt := st.chat_input("Сообщение…"):
        user_message = {"role": "user", "text": prompt}
        if chat_table.strip() or chat_photo is not None:
            user_message["text"] += "\n\n_(приложена таблица)_" if chat_table.strip() else "\n\n_(приложено фото)_"
        st.session_state.lab_messages.append(user_message)
        with st.chat_message("user"):
            st.markdown(user_message["text"])
        with st.chat_message("assistant"):
            try:
                state = build_state(prompt, student_id=st.session_state.student_id,
                                    chat_id=st.session_state.chat_id, work=chat_work,
                                    table_text=chat_table,
                                    image=chat_photo.getvalue() if chat_photo is not None else None)
                state["retrieval_backend"] = backend
                state["photo_mode"] = photo_mode
                with st.spinner("Диспетчер выбирает агента…"):
                    result = run_request(state, student_id=st.session_state.student_id)
                reply = {"role": "assistant", **describe_result(public_result(result))}
                if chat_photo is not None and not reply["refused"]:
                    reply["photo_columns"] = (result.get("payload") or {}).get("columns")
            except Exception as exc:  # страница не должна падать из-за одного запроса
                reply = {"role": "assistant", "text": f"Ошибка при обработке запроса: {exc}",
                         "citations": [], "caption": "", "attachments": [], "refused": True, "notes": []}
            show_message(reply)
        st.session_state.lab_messages.append(reply)
        if chat_table.strip() or chat_photo is not None:
            st.session_state.attach_n += 1  # новые ключи виджетов = пустые поля
            st.rerun()

with tab_calc:
    mode_label = st.radio("Что обрабатываем", ["Повторные измерения", "Зависимость y(x), МНК"])
    mode = "repeat" if mode_label == "Повторные измерения" else "fit"
    source = st.radio("Данные", ["Фотография", "Текст таблицы"], horizontal=True, key="data_source")
    example = "T, с\n2.00\n2.01\n1.99\n2.02\n1.98" if mode == "repeat" else "x, с; y, м\n1; 2.1\n2; 3.9\n3; 6.2\n4; 7.8\n5; 10.1"
    table_text, photo = "", None
    names = []
    if source == "Текст таблицы":
        table_text = st.text_area("Таблица с заголовком и единицами", example, height=180, key=f"table_{mode}")
        st.caption("Разделяйте столбцы точкой с запятой или табуляцией. Пропуски нужно исправить.")
        try:
            names = list(parse_text_table(table_text).columns)
        except ValueError as exc:
            st.warning(str(exc))
    else:
        photo = st.file_uploader("Фото таблицы", type=["png", "jpg", "jpeg"])
        st.caption("Числа после распознавания будут показаны для сверки с журналом.")
    work = st.text_input("Номер лабораторной работы", placeholder="Например: 1.3",
        help="Укажите номер работы. Ищем во всех пособиях с этим номером. Маятник у Воронова — работа 1.1.")
    question = st.text_area("Что найти и какие величины заданы (необязательно)",
        "",
        placeholder="Например: найди ускорение свободного падения. L = 1 м",
        help="Формулу можно оставить пустой: расчётчик найдёт её в методичке выбранной работы. Если знаете формулу, напишите: формула g = 4*pi**2*L/T**2",
        key=f"question_{mode}")
    errors_text = st.text_input("Приборные границы погрешностей", placeholder="T = 0.01 с; L = 1 мм",
        help="Укажите каждую величину отдельно. Пропущенная величина считается без приборной составляющей.")
    x_column = y_column = ""
    if mode == "fit":
        if len(names) >= 2:
            x_column = st.selectbox("Ось x", names)
            y_column = st.selectbox("Ось y", [n for n in names if n != x_column])
        else:
            x_column = st.text_input("Обозначение x на фото")
            y_column = st.text_input("Обозначение y на фото")
        st.caption("Линейный МНК: x считается точным. Подозрительные точки отмечаются без удаления.")
        st.caption("Оси выбирайте по методичке. Например, в образце работы 1.2: x = t², y = S; ускорение находится из наклона графика.")
    if st.button("Посчитать", type="primary"):
        try:
            state = {"question": question, "work": work.strip(), "table_text": table_text, "mode": mode,
                     "photo_mode": photo_mode,
                     "instrument_errors": parse_instrument_errors(errors_text),
                     "x_column": x_column, "y_column": y_column}
            if source == "Фотография":
                if photo is None:
                    raise ValueError("Прикрепите фотографию или выберите текстовый ввод")
                state["image"] = photo.getvalue()
            with st.spinner("Распознаю таблицу, ищу формулу в методичке и считаю…" if source == "Фотография" else "Обрабатываю таблицу и ищу формулу в методичке…"):
                result = Calculator(AgentContext(DummyTrace()), retriever=make_retriever(backend)).process(state)
            if result.get("refused"):
                st.warning(result["answer"])
            else:
                st.success("Расчёт завершён")
                summary = result.get("payload", {}).get("indirect", {}).get("result_text", "")
                if summary:
                    st.markdown(f"**{summary}**")
                    with st.expander("Ход расчёта и погрешности"):
                        st.markdown(result["answer"])
                else:
                    st.markdown(result["answer"])
                if result.get("payload", {}).get("columns"):
                    st.write("Числа, использованные в расчёте (СИ)")
                    st.dataframe(result["payload"]["columns"])
                for path in result.get("attachments", []):
                    if Path(path).is_file():
                        st.image(path)
                if result.get("citations"):
                    st.caption("Источник: " + "; ".join(result["citations"]))
                methodics = result.get("payload", {}).get("methodics", [])
                if methodics:
                    with st.expander("Теория и методика из PDF"):
                        for fragment in methodics:
                            st.caption(fragment["citation"])
                            st.text(fragment["text"])
                st.download_button("Скачать результат JSON", json.dumps(result, ensure_ascii=False, indent=2),
                                   file_name="calculation.json", mime="application/json")
        except ValueError as exc:
            st.warning(str(exc))

with st.sidebar:
    if st.button("Обновить базу PDF"):
        try:
            with st.spinner("Обрабатываем новые и изменённые PDF…"):
                if backend=="team":
                    from app.team_search.parse_manuals import parse_all
                    from app.team_search.build_index import build_database
                    manifest=build_database(parse_all())
                else:
                    from app.data.index import build_index
                    manifest=build_index(backend="bm25")
            st.success("База уже актуальна" if manifest.get("reused") else "База обновлена")
        except Exception as exc:
            st.error(str(exc))
