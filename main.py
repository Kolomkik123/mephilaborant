"""Calculator API; forms also accept plain text without an image."""
from typing import Any, Literal
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from starlette.concurrency import run_in_threadpool
from app.config import settings
import os
from app.data.index import build_index, index_manifest
from app.agents.calculator import Calculator
from app.agents.base import AgentContext, DummyTrace
from app.tools.options import parse_instrument_errors

app = FastAPI(title="MIFI Calculator API", version="1.2.0")

@app.get("/health")
def health() -> dict[str, Any]:
    if os.getenv("RETRIEVAL_BACKEND", "team")=="team":
        from app.team_search.search import index_manifest as selected_manifest
        manifest=selected_manifest()
    else:
        manifest = index_manifest()
    return {"status": "ok", "provider": settings.provider, "index": manifest}

@app.post("/calculate")
async def calculate(question: str = Form(""), table_text: str = Form(""),
                    work: str = Form(""),
                    mode: Literal["repeat", "fit"] = Form("repeat"),
                    x_column: str = Form(""), y_column: str = Form(""),
                    instrument_errors: str = Form(""), student_id: str = Form("anon"),
                    image: UploadFile | None = File(None)) -> dict[str, Any]:
    try:
        errors = parse_instrument_errors(instrument_errors)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    state = {"question": question, "work": work.strip(), "table_text": table_text, "mode": mode,
             "x_column": x_column, "y_column": y_column, "instrument_errors": errors}
    if image:
        state["image"] = await image.read()
    calculator = Calculator(AgentContext(DummyTrace(), student_id=student_id))
    return await run_in_threadpool(calculator.process, state)

@app.post("/ask")
async def ask(question: str = Form(""), table_text: str = Form(""),
              work: str = Form(""),
              mode: Literal["repeat", "fit"] = Form("repeat"),
              x_column: str = Form(""), y_column: str = Form(""),
              instrument_errors: str = Form(""), student_id: str = Form("anon"),
              chat_id: str = Form("main"),
              image: UploadFile | None = File(None)) -> dict[str, Any]:
    """Общий вход: Диспетчер -> агент -> Проверяющий -> ответ.

    student_id и chat_id нужны Экзаменатору: сессия допуска хранится на пару «студент + чат».
    """
    from app.orchestrator.graph import run_request, public_result
    try:
        errors = parse_instrument_errors(instrument_errors)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    state = {"question": question, "work": work.strip(), "table_text": table_text, "mode": mode,
             "x_column": x_column, "y_column": y_column, "instrument_errors": errors,
             "student_id": student_id, "chat_id": chat_id}
    if image:
        state["image"] = await image.read()
    result = await run_in_threadpool(run_request, state, student_id=student_id)
    return public_result(result)

@app.post("/index/rebuild")
def rebuild_index() -> dict[str, Any]:
    try:
        if os.getenv("RETRIEVAL_BACKEND", "team")=="team":
            from app.team_search.parse_manuals import parse_all
            from app.team_search.build_index import build_database
            return build_database(parse_all())
        return build_index()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(422,str(exc)) from exc
