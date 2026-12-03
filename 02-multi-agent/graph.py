"""Project 2 — wiring the agents into a LangGraph state machine.

    planner ──Send×N──► worker (parallel) ──► synthesizer ──► judge ──► END
                                                   ▲            │ fail & retries left
                                                   └────────────┘
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agents import MAX_ATTEMPTS, judge, planner, synthesizer, worker


class State(TypedDict, total=False):
    question: str
    sub_questions: list[str]
    findings: Annotated[list[dict], operator.add]   # reducer: parallel workers APPEND
    draft: str
    attempts: int
    verdict: dict
    trace: Annotated[list[str], operator.add]


def fan_out(state: State) -> list[Send]:
    """Map step: one worker per sub-question. Send() gives each worker its own input,
    and LangGraph runs them concurrently, then waits for all before 'synthesizer'."""
    return [Send("worker", {"sub_question": q}) for q in state["sub_questions"]]


def after_judge(state: State) -> str:
    if state["verdict"]["pass"] or state["attempts"] >= MAX_ATTEMPTS:
        return END
    return "synthesizer"


def build():
    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("worker", worker)
    g.add_node("synthesizer", synthesizer)
    g.add_node("judge", judge)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["worker"])
    g.add_edge("worker", "synthesizer")
    g.add_edge("synthesizer", "judge")
    g.add_conditional_edges("judge", after_judge, ["synthesizer", END])
    return g.compile()


app = build()
