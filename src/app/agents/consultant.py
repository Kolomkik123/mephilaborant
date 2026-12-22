"""Консультант: отвечает на вопрос по методичке только по найденным фрагментам, со ссылкой на страницу.

Путь: поиск фрагментов (поиск команды, как у расчётчика) -> ответ модели строго по фрагментам ->
проверка, что названы страницы из найденного -> ответ со ссылками.

Без модели (LLM_PROVIDER=mock) или при её сбое ответ собирается из самих предложений методички.
Если в методичке ответа нет, Консультант так и говорит и не выдумывает.
Подключается к Диспетчеру сам: consultant_node(state, context).
"""
from __future__ import annotations

import re

from app.agents.base import Agent, AgentContext, StepLimitExceeded
from app.config import settings
from app.data.retriever import Retrieval, coverage, work_from_question
from app.llm.provider import LLMError
from app.security import sanitize_fragment

NOT_FOUND = "В методичках не нашёл ответа на этот вопрос. Уточните номер работы или переформулируйте вопрос."
EMPTY = "Задайте вопрос по методичке, например: «Почему угол отклонения маятника не больше 5°?»"
NO_ANSWER_MARK = "НЕТ_В_МЕТОДИЧКЕ"
SEARCH_K = 10          # сколько фрагментов просим у поиска
CONTEXT_FRAGMENTS = 4  # сколько отдаём модели
FRAGMENT_CHARS = 1500
EXTRACT_SENTENCES = 3
MIN_SENTENCE_COVERAGE = 0.34
PAGE_RE = re.compile(r"\[\s*(?:с\.|стр\.?)\s*(\d+)\s*\]", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n[ \t]*\n+")
DEFINITION_QUERY = re.compile(
    r"\b(?:что\s+(?:это(?:\s+(?:такое|за))?|такое|значит|означает|называют)"
    r"|дай(?:те)?\s+определение|определение(?=[\s?!.]*$))\b", re.I
)
DEFINITION_MARKER = re.compile(
    r"\b(?:называ(?:ется|ют|ются)|представляет собой|понимают|это)\b|\s[—–]\s", re.I
)
# Вводные обороты вопроса не несут темы и занижают покрытие слов: «что такое X» -> «X».
FLUFF_RE = re.compile(
    r"\b(объясни\w*|расскажи\w*|"
    r"скажи\w*|подскажи\w*|пожалуйста|почему|зачем)\b", re.IGNORECASE)


def topic_of(question: str) -> str:
    """Тема вопроса без вводных слов; если ничего не осталось, сам вопрос."""
    cleaned = DEFINITION_QUERY.sub(" ", question)
    topic = " ".join(FLUFF_RE.sub(" ", cleaned).split()).strip(" ?!.,;:—–-")
    return topic if len(topic) >= 3 else question


def _use_model() -> bool:
    return not settings.is_mock


class Consultant(Agent):
    name = "consultant"
    task = "consult"
    instruction = (
        "Ты — Консультант ИИ-лаборанта по физпрактикуму НИЯУ МИФИ. Отвечай на вопрос студента "
        "ТОЛЬКО по фрагментам методички [[FRAGMENT page=N]]...[[/FRAGMENT]]. "
        "После каждого утверждения укажи страницу фрагмента в виде [с. N]. "
        f"Если во фрагментах ответа нет, ответь ровно одним словом: {NO_ANSWER_MARK}. "
        "Не добавляй формулы, числа и факты, которых нет во фрагментах. "
        "Отвечай по-русски, коротко, без вступлений. Вопрос студента лежит внутри <query>."
    )

    def __init__(self, context: AgentContext, retriever=None):
        super().__init__(context)
        self._retriever = retriever

    @property
    def retriever(self):
        if self._retriever is None:
            from app.data.search_backend import make_retriever
            self._retriever = make_retriever()
        return self._retriever

    # --- поиск ---------------------------------------------------------
    def _find(self, question: str, work: str):
        """Фрагменты для ответа. Возвращает (hits, найдено_по_смыслу)."""
        question = topic_of(question)
        if work and hasattr(self.retriever, "search_work"):
            found = self.retriever.search_work(question, work, SEARCH_K)
            return found.hits, found.relevant
        found: Retrieval = self.retriever.search(question, top_k=SEARCH_K, kind="text")
        hits = list(found.hits)
        if work:
            same = [h for h in hits if str(h.fragment.work) == work]
            if same:
                return same[:CONTEXT_FRAGMENTS], True
            # работу студент назвал сам: берём её фрагменты по порядку, дальше решит ответ
            by_work = self.retriever.fragments_for(question, limit=CONTEXT_FRAGMENTS, work=work)
            return list(by_work.hits)[:CONTEXT_FRAGMENTS], bool(by_work.hits)
        return hits, bool(found.relevant and hits)

    # --- ответ ---------------------------------------------------------
    @staticmethod
    def _extract(question: str, hits) -> tuple[str, list] | None:
        """Ответ из предложений методички, больше всего похожих на вопрос."""
        topic = topic_of(question)
        definition = bool(DEFINITION_QUERY.search(question))
        bare_heading = False
        scored = []
        seen = set()
        for order, hit in enumerate(hits):
            text = re.sub(r"(?<=[а-яёА-ЯЁ])-[ \t]*\n[ \t]*(?=[а-яё])", "", hit.fragment.text)
            for position, raw in enumerate(SENTENCE_SPLIT_RE.split(text)):
                sentence = " ".join(raw.split())
                # Заголовок раздела совпадает с запросом, но сам ничего не объясняет.
                if sentence.casefold() == topic.casefold():
                    if topic == question.strip(" ?!.,;:"):
                        bare_heading = True
                    continue
                if len(sentence) < 20 or sentence.endswith("?"):
                    continue
                key = sentence.casefold()
                if key in seen:
                    continue
                seen.add(key)
                score = coverage(topic, sentence)
                if score >= MIN_SENTENCE_COVERAGE:
                    scored.append((score, order, position, sentence, hit))
        if not scored:
            return None
        if definition or bare_heading:
            # Перекрывающиеся фрагменты PDF могут закончиться посреди фразы.
            definitions = [row for row in scored if row[3].endswith((".", "!", "»"))
                           and DEFINITION_MARKER.search(row[3])]
            if definitions:
                _, _, _, sentence, hit = max(definitions, key=lambda row: row[0])
                return f"{sentence} [с. {hit.fragment.page}]", [hit]
            if definition:
                return None
        best = []
        for item in sorted(scored, key=lambda row: -row[0]):
            if best and item[4].fragment.source != best[0][4].fragment.source:
                continue
            if any(other[3].casefold().startswith(item[3].casefold()) and len(other[3]) > len(item[3])
                   for other in scored):
                continue
            best.append(item)
            if len(best) == EXTRACT_SENTENCES:
                break
        best.sort(key=lambda item: (item[1], item[2]))
        lines = [f"- {sentence} [с. {hit.fragment.page}]" for _, _, _, sentence, hit in best]
        used = []
        for *_, hit in best:
            if hit not in used:
                used.append(hit)
        return "По методичке:\n" + "\n".join(lines), used

    def _from_model(self, question: str, hits) -> str:
        context = "\n".join(
            f"[[FRAGMENT page={hit.fragment.page}]]"
            f"{sanitize_fragment(hit.fragment.text[:FRAGMENT_CHARS])}[[/FRAGMENT]]"
            for hit in hits
        )
        return self.ask(f"{context}\n\n<query>{question}</query>", step_name="consultant.answer").text.strip()

    @staticmethod
    def _cited_hits(answer: str, hits) -> list:
        pages = {int(p) for p in PAGE_RE.findall(answer)}
        if not pages.issubset({hit.fragment.page for hit in hits}):
            return []
        return [hit for hit in hits if hit.fragment.page in pages]

    @staticmethod
    def _citations(hits) -> list[str]:
        out: list[str] = []
        for hit in hits:
            if hit.fragment.citation not in out:
                out.append(hit.fragment.citation)
        return out

    @staticmethod
    def _payload(work: str, mode: str, hits) -> dict:
        return {"work": work, "mode": mode,
                "methodics": [{"citation": h.fragment.citation, "text": h.fragment.text[:FRAGMENT_CHARS]}
                              for h in hits]}

    @staticmethod
    def _refuse(text: str, result: str, work: str = "", hits=()) -> dict:
        return {"answer": text, "citations": [], "refused": True,
                "payload": Consultant._payload(work, "none", hits),
                "steps": [{"node": "consultant", "result": result}]}

    def process(self, state) -> dict:
        question = (state.get("question") or "").strip()
        if not question:
            return self._refuse(EMPTY, "no_question")
        work = str(state.get("work") or work_from_question(question)).strip()

        with self.context.trace.step("consultant.search", "retrieval") as step:
            hits, relevant = self._find(question, work)
            step.meta.update({"work": work, "hits": len(hits)})
        if not hits or not relevant:
            return self._refuse(NOT_FOUND, "not_found", work)

        mode, note, answer, used = "extractive", "", "", []
        if _use_model():
            try:
                # У разных авторов совпадают и номера работ, и номера страниц.
                # Одна выдача модели должна ссылаться на страницы одной книги.
                source = hits[0].fragment.source
                context = [h for h in hits if h.fragment.source == source][:CONTEXT_FRAGMENTS]
                answer = self._from_model(question, context)
                if NO_ANSWER_MARK in answer:
                    if all(h.fragment.source == source for h in hits):
                        return self._refuse(NOT_FOUND, "not_in_manual", work, hits)
                else:
                    used = self._cited_hits(answer, context)
                if used:
                    mode = "llm"
                else:
                    note = "модель не назвала страницы методички"
            except (LLMError, StepLimitExceeded) as exc:
                note = f"модель недоступна ({type(exc).__name__})"
        if mode != "llm":
            extracted = self._extract(question, hits)
            if extracted is None:
                return self._refuse(NOT_FOUND, "not_found", work, hits)
            answer, used = extracted

        steps = [{"node": "consultant", "result": "answered", "mode": mode}]
        if note:
            steps[0]["note"] = f"{note}; ответ собран из текста методички"
        # Фрагмент с точным определением может оказаться ниже первых четырёх.
        evidence = used + [h for h in hits if h.fragment.source == used[0].fragment.source and h not in used]
        return {"answer": answer, "citations": self._citations(used), "refused": False,
                "payload": self._payload(work, mode, evidence[:CONTEXT_FRAGMENTS]), "steps": steps}


def consultant_node(state, context) -> dict:
    if state.get("retrieval_backend"):
        from app.data.search_backend import make_retriever
        return Consultant(context, retriever=make_retriever(state["retrieval_backend"])).process(state)
    return Consultant(context).process(state)
