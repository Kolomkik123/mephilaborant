"""Вход и результат самостоятельного расчётчика."""
from __future__ import annotations

from typing import Any, Literal, TypedDict


class CalculationState(TypedDict, total=False):
    retrieval_backend: Literal["team", "legacy"]
    question: str
    student_id: str
    image: bytes | None
    photo_mode: Literal["local", "groq", "provider"]
    table_text: str
    mode: Literal["repeat", "fit"]
    chat_fit_request: bool
    x_column: str
    y_column: str
    instrument_errors: dict[str, dict[str, Any]]
    work: str
    answer: str
    citations: list[str]
    attachments: list[str]
    payload: dict[str, Any]
    steps: list[dict[str, Any]]
    refused: bool
    error: str
