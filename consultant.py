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
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")
# Вводные обороты вопроса не несут темы и занижают покрытие слов: «что такое X» -> «X».
FLUFF_RE = re.compile(
    r"\b(что\s+такое|что\s+значит|что\s+означает|что\s+это|объясни\w*|расскажи\w*|"
    r"скажи\w*|подскажи\w*|пожалуйста|почему|зачем)\b", re.IGNORECASE)


def topic_of(question: str) -> str:
    """Тема вопроса без вводных слов; если ничего не осталось, сам вопрос."""
    topic = " ".join(FLUFF_RE.sub(" ", question).split()).strip(" ?!.,;:")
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
        found: Retrieval = self.retriever.search(question, top_k=SEARCH_K, kind="text")
        hits = list(found.hits)
        if work:
            same = [h for h in hits if str(h.fragment.work) == work]
            if same:
                return same[:CONTEXT_FRAGMENTS], True
            # работу студент назвал сам: берём её фрагменты по порядку, дальше решит ответ
            by_work = self.retriever.fragments_for(question, limit=CONTEXT_FRAGMENTS, work=work)
            return list(by_work.hits)[:CONTEXT_FRAGMENTS], bool(by_work.hits)
        return hits[:CONTEXT_FRAGMENTS], bool(found.relevant and hits)

    # --- ответ ---------------------------------------------------------
    @staticmethod
    def _extract(question: str, hits) -> tuple[str, list] | None:
        """Ответ из предложений методички, больше всего похожих на вопрос."""
        scored = []
        for order, hit in enumerate(hits):
            for position, raw in enumerate(SENTENCE_SPLIT_RE.split(hit.fragment.text)):
                sentence = " ".join(raw.split())
                if len(sentence) < 20:
                    continue
                score = coverage(question, sentence)
                if score >= MIN_SENTENCE_COVERAGE:
                    scored.append((score, order, position, sentence, hit))
        if not scored:
            return None
        best = sorted(scored, key=lambda item: -item[0])[:EXTRACT_SENTENCES]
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
                answer = self._from_model(question, hits)
                if NO_ANSWER_MARK in answer:
                    return self._refuse(NOT_FOUND, "not_in_manual", work, hits)
                used = self._cited_hits(answer, hits)
                if used:
                    mode = "llm"
                else:
                    note = "модель не назвала страницы методички"
            except (LLMError, StepLimitExceeded) as exc:
                note = f"модель недоступна ({type(exc).__name__})"
        if mode != "llm":
            extracted = self._extract(topic_of(question), hits)
            if extracted is None:
                return self._refuse(NOT_FOUND, "not_found", work, hits)
            answer, used = extracted

        steps = [{"node": "consultant", "result": "answered", "mode": mode}]
        if note:
            steps[0]["note"] = f"{note}; ответ собран из текста методички"
        return {"answer": answer, "citations": self._citations(used), "refused": False,
                "payload": self._payload(work, mode, hits), "steps": steps}


def consultant_node(state, context) -> dict:
    return Consultant(context).process(state)
