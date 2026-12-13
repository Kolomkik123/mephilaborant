"""Переходник между Проверяющим (modules/verifier, пакет checker) и Диспетчером.

Диспетчер ждёт от verifier_node(state, context) вердикт "ok" | "retry" | "fail".
Проверяющий отвечает "pass" | "revise" | "refuse" | "needs_review".

Соответствие:
  pass          -> ok,    check_status = "pass"
  pass без LLM  -> ok,    check_status = "partial" (числа сверены, источники НЕ проверены)
  needs_review  -> ok,    check_status = "needs_review" (проверить не удалось, ответ помечен)
  revise        -> retry, check_status = "revise"
  ответ Экзаменатора не проверяется здесь: он диалоговый и проверяет вопросы сам (check_status = "skipped")
  refuse        -> fail,  check_status = "refuse", причина в error

Чтобы проверка чисел работала без ключа LLM, источники, которые судья не смог проверить,
не участвуют в решении: иначе needs_review от судьи перекрыл бы найденную ошибку в числах.
Ошибки самого модуля (нет зависимостей и т. п.) не прячутся: ответ уходит с check_status = "unavailable".
"""
from __future__ import annotations

import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[3] / "modules" / "verifier"
MAX_RETRIES = 1


def _checker():
    """Подключает пакет checker из modules/verifier (импорт отложен до первого вызова)."""
    if str(MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(MODULE_DIR))
    from checker import decision
    from checker.examiner import validator as examiner
    from checker.grounding import source_judge
    from checker.numerical import validator as numerical
    return decision, examiner, source_judge, numerical


def _numbers(payload: dict | None) -> dict:
    """Итоговая величина расчётчика в формате проверяющего. Допуск — доля погрешности,
    потому что в тексте число округлено до разряда погрешности."""
    indirect = (payload or {}).get("indirect") or {}
    quantity, value = indirect.get("quantity"), indirect.get("value")
    if not quantity or value is None:
        return {}
    error = abs(float(indirect.get("error") or 0.0))
    return {str(quantity): {"value": float(value), "display_name": str(quantity),
                            "tolerance_rel": 1e-3, "tolerance_abs": 0.1 * error}}


def _sources(payload: dict | None) -> list[dict]:
    return [{"id": str(item.get("citation", i)), "text": str(item.get("text", "")), "origin": "lab_manual"}
            for i, item in enumerate((payload or {}).get("methodics") or [])]


def verifier_node(state, context=None) -> dict:
    answer = state.get("answer") or ""
    if state.get("refused") or not answer:
        return {"verdict": "ok", "check_status": "skipped",
                "check_notes": ["Проверять нечего: агент отказался или ответа нет."]}
    if state.get("route") == "examiner":
        # Экзаменатор ведёт диалог: повторный вызов засчитал бы ответ студента второй раз.
        # Вопросы «не из методички» он проверяет сам (TeamQuestionVerifier) до показа.
        return {"verdict": "ok", "check_status": "skipped",
                "check_notes": ["Вопросы Экзаменатора проверяются внутри самого Экзаменатора."]}
    try:
        decision, _examiner, source_judge, numerical = _checker()
    except Exception as exc:  # нет зависимостей, сломан модуль и т. п.
        return {"verdict": "ok", "check_status": "unavailable",
                "check_notes": [f"Проверяющий недоступен: {type(exc).__name__}: {exc}"]}

    route = state.get("route", "unknown")
    numbers, sources = _numbers(state.get("payload")), _sources(state.get("payload"))
    notes: list[str] = []

    if numbers or route == "calculator":
        number_result = numerical.validate_numbers(answer, numbers)
    else:
        number_result = {"status": "pass", "issues": [], "warnings": []}

    source_result = source_judge.judge_sources(answer, sources, numbers)
    results = {"numbers": number_result}
    sources_checked = source_result.get("overall_status") != "needs_review"
    if sources_checked:
        results["sources"] = source_result
    else:
        notes.extend(str(issue) for issue in source_result.get("issues", []))

    decided = decision.decide({"check_results": results, "retry_count": state.get("retries", 0),
                               "max_retries": MAX_RETRIES})
    notes = list(decided.get("feedback", [])) + notes
    verdict = decided["verdict"]

    if verdict == "revise":
        return {"verdict": "retry", "check_status": "revise", "check_notes": notes,
                "feedback": decided.get("feedback", [])}
    if verdict == "refuse":
        return {"verdict": "fail", "check_status": "refuse", "check_notes": notes,
                "error": decided.get("refusal_reason", "")}
    if verdict == "needs_review":
        return {"verdict": "ok", "check_status": "needs_review", "check_notes": notes}
    return {"verdict": "ok", "check_status": "pass" if sources_checked else "partial", "check_notes": notes}
