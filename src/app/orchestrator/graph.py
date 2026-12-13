"""Путь запроса: Диспетчер -> агент -> Проверяющий -> ответ.

Агенты подключаются в словаре AGENTS: функция (state, context) -> dict с изменениями.
Проверяющий подключается через VERIFIER и возвращает {"verdict": "ok" | "retry" | "fail"}.

Модули других участников подхватываются сами, если лежат в src/app/agents/:
  consultant.py -> consultant_node(state, context)
  examiner.py   -> examiner_node(state, context)
  verifier.py   -> verifier_node(state, context) -> {"verdict": "ok" | "retry" | "fail"}
Пока файла нет, работает заглушка. Ошибка ВНУТРИ существующего модуля не скрывается.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable

from app.agents.base import AgentContext, DummyTrace
from app.agents.calculator import calculator_node
from app.orchestrator.dispatcher import Dispatcher
from app.state import CalculationState

END = "__end__"
MAX_HOPS = 8
MAX_RETRIES = 1
AGENT_NAMES = ("calculator", "consultant", "examiner")

FAIL_TEXT = "Не смог дать надёжный ответ. Уточните номер работы или вопрос."


def _not_connected(title: str) -> Callable:
    def node(state, context):
        return {"answer": f"{title} ещё не подключён к системе.", "refused": True}
    return node


def _plug_in(module: str, attr: str, fallback: Callable) -> Callable:
    """Берёт функцию из модуля участника; если модуля нет — заглушку."""
    try:
        return getattr(importlib.import_module(module), attr)
    except ModuleNotFoundError as exc:
        if exc.name != module:  # сломан импорт внутри самого модуля — не прячем
            raise
        return fallback


def pass_through_verifier(state, context):
    return {"verdict": "ok"}


def _examiner():
    """Один Экзаменатор на процесс. Импорт отложен: пакеты langgraph/langchain нужны только ему."""
    from app.agents.examiner.team import make_examiner_node
    return make_examiner_node()


def examiner_node(state, context):
    try:
        return _examiner()(state, context)
    except ImportError as exc:
        return {"answer": f"Экзаменатор недоступен: не установлен пакет «{exc.name}» (pip install -r requirements.txt).",
                "refused": True, "error": f"{type(exc).__name__}: {exc}",
                "steps": [{"node": "examiner", "result": "unavailable"}]}


def examiner_waiting(state, context) -> bool:
    """Правило для Диспетчера: Экзаменатор ждёт ответа студента в этом чате."""
    try:
        from app.agents.examiner import team
        if getattr(team, "_default_node", None) is None:
            # Экзаменатор в этом процессе ещё не создавали: если файла сессий нет, диалогов не было,
            # и поднимать его ради каждого запроса не нужно.
            from app.agents.examiner.config import get_settings
            if not get_settings().checkpoint_db.exists():
                return False
        return _examiner().is_waiting(state, context)
    except ImportError:
        return False


AGENTS: dict[str, Callable] = {
    "calculator": calculator_node,
    "consultant": _plug_in("app.agents.consultant", "consultant_node", _not_connected("Консультант")),
    "examiner": examiner_node,
}

# Агенты с диалогом: пока такой агент ждёт ответа, следующее сообщение идёт ему, а не Расчётчику.
WAITING: dict[str, Callable] = {"examiner": examiner_waiting}

VERIFIER: Callable = _plug_in("app.agents.verifier", "verifier_node", pass_through_verifier)

# Что уходит наружу: без байтов фото и служебных счётчиков.
PUBLIC_KEYS = ("route", "route_reason", "answer", "refused", "verdict", "citations",
               "attachments", "payload", "steps", "error", "check_status", "check_notes")


def public_result(state: dict) -> dict:
    return {key: state[key] for key in PUBLIC_KEYS if key in state}


class GraphState(CalculationState, total=False):
    """Поля общего состояния для LangGraph: незаявленные поля граф молча отбрасывает."""
    route: str
    route_reason: str
    verdict: str
    retries: int
    hops: int
    chat_id: str
    feedback: list
    check_status: str
    check_notes: list


def after_dispatcher(state) -> str:
    return state["route"] if state.get("route") in AGENT_NAMES else "finalize"


def after_verifier(state) -> str:
    verdict = state.get("verdict", "ok")
    if verdict == "ok":
        return "finalize"
    if verdict == "retry" and state.get("retries", 0) <= MAX_RETRIES and state.get("hops", 0) < MAX_HOPS:
        return state["route"]
    return "fail"


NEXT: dict[str, Callable] = {
    "dispatcher": after_dispatcher,
    "calculator": lambda s: "verifier",
    "consultant": lambda s: "verifier",
    "examiner": lambda s: "verifier",
    "verifier": after_verifier,
    "fail": lambda s: "finalize",
    "finalize": lambda s: END,
}


def make_nodes(context: AgentContext, llm=None, agents=None, verifier=None, waiting=None) -> dict[str, Callable]:
    # свои агенты (тесты) — без проверки «ждёт ли настоящий Экзаменатор», если не передали waiting явно
    waiting = WAITING if waiting is None and agents is None else (waiting or {})
    agents = {**AGENTS, **(agents or {})}
    verify = verifier or VERIFIER

    def wrap(fn: Callable) -> Callable:
        def node(state):
            update = dict(fn(state) or {})
            update["steps"] = list(state.get("steps", [])) + list(update.get("steps", []))
            update["hops"] = state.get("hops", 0) + 1
            return update
        return node

    def verifier_node(state):
        update = dict(verify(state, context) or {})
        if update.get("verdict") == "retry":
            update["retries"] = state.get("retries", 0) + 1
        return update

    def fail_node(state):
        return {"verdict": "fail", "answer": FAIL_TEXT, "refused": True}

    nodes = {"dispatcher": wrap(lambda s: Dispatcher(context, llm, waiting).route(s)),
             "verifier": wrap(verifier_node),
             "fail": wrap(fail_node),
             "finalize": wrap(lambda s: {})}
    for name in AGENT_NAMES:
        nodes[name] = wrap(lambda s, fn=agents[name]: fn(s, context))
    return nodes


def run_request(state: dict, *, student_id: str = "anon", llm=None, agents=None,
                verifier=None, waiting=None, use_langgraph: bool = False) -> dict:
    context = AgentContext(DummyTrace(), student_id=student_id)
    nodes = make_nodes(context, llm, agents, verifier, waiting)
    state = {**state}
    if use_langgraph:
        return build_graph(context, llm, agents, verifier, waiting).invoke(state)
    node = "dispatcher"
    while node != END:
        state.update(nodes[node](state))
        node = "fail" if state.get("hops", 0) >= MAX_HOPS and node != "finalize" else NEXT[node](state)
    return state


def build_graph(context: AgentContext, llm=None, agents=None, verifier=None, waiting=None):
    from langgraph.graph import END as LG_END, START, StateGraph

    nodes = make_nodes(context, llm, agents, verifier, waiting)
    graph = StateGraph(GraphState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)
    graph.add_edge(START, "dispatcher")
    graph.add_conditional_edges("dispatcher", after_dispatcher,
                                {**{n: n for n in AGENT_NAMES}, "finalize": "finalize"})
    for name in AGENT_NAMES:
        graph.add_edge(name, "verifier")
    graph.add_conditional_edges("verifier", after_verifier,
                                {**{n: n for n in AGENT_NAMES}, "finalize": "finalize", "fail": "fail"})
    graph.add_edge("fail", "finalize")
    graph.add_edge("finalize", LG_END)
    return graph.compile()
