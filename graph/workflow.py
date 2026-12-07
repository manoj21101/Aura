"""
AURA LangGraph Workflow

The path depends on the result of each step:

    emotion failed          -> analysis_failed
    high risk               -> safety_response -> save_memory
    low confidence          -> follow_up
    everything else         -> memory -> reflection -> response -> save_memory

With use_memory=False (used by the web app), the memory, reflection and
save_memory steps are skipped, so no database is opened.
"""

from __future__ import annotations

from datetime import datetime

from langgraph.graph import StateGraph, START, END
from loguru import logger

from agents.emotion_agent import EmotionAgentError, emotion_agent
from agents.escalation_agent import escalation_agent
from agents.memory_agent import MemoryAgentError, memory_agent
from agents.reflection_agent import reflection_agent
from agents.response_agent import response_agent
from agents.risk_agent import risk_agent
from config.constants import FOLLOW_UP_CONFIDENCE_THRESHOLD, RiskLevel
from config.messages import (
    CHECK_IN_FAILED_MESSAGE,
    FOLLOW_UP_QUESTION,
    HIGH_RISK_SUMMARY,
    SAFETY_MESSAGE,
)
from graph.state import WellMindState
from models.conversation import ConversationTurn, MemoryRecord


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------

def detect_emotion_node(state: WellMindState):
    try:
        return {"emotion": emotion_agent.analyse(state["transcript"])}
    except EmotionAgentError:
        # The agent has already logged the details. No emotion means no risk
        # level, so the failure can never be mistaken for low risk.
        return {"emotion": None}


def analysis_failed_node(state: WellMindState):
    return {"route": "failed", "response_text": CHECK_IN_FAILED_MESSAGE}


def risk_node(state: WellMindState):
    return {
        "risk_level": risk_agent.analyse(state["emotion"]),
        "risk_reassessed": True,
    }


def safety_response_node(state: WellMindState):
    """High risk: a fixed reply and a fixed summary, with no LLM call."""
    phone = escalation_agent.get_helpline()["phone"]
    return {
        "route": "safety",
        "response_text": SAFETY_MESSAGE.format(phone=phone),
        "conversation_summary": HIGH_RISK_SUMMARY,
    }


def follow_up_node(state: WellMindState):
    return {"route": "follow_up", "response_text": FOLLOW_UP_QUESTION}


def memory_node(state: WellMindState):
    return {"memory_context": memory_agent.retrieve(state["employee_id"])}


def reflection_node(state: WellMindState):
    return {"conversation_summary": reflection_agent.summarise(state["transcript"])}


def response_node(state: WellMindState):
    answer = response_agent.generate(
        transcript=state["transcript"],
        emotion=state["emotion"],
        risk=state["risk_level"],
        memories=state.get("memory_context", []),
    )
    return {"route": "normal", "response_text": answer}


def save_memory_node(state: WellMindState):
    turn = ConversationTurn(
        employee_id=state["employee_id"],
        transcript=state["transcript"],
        emotion=state["emotion"],
        risk=state["risk_level"],
        timestamp=datetime.now(),
    )
    try:
        memory_agent.save(MemoryRecord.from_turn(turn, state["conversation_summary"]))
    except MemoryAgentError:
        # A database problem must not stop the safety message being shown.
        if state["route"] != "safety":
            raise
        logger.error("High-risk check-in could not be saved; still showing the safety message.")
        return {"memory_saved": False}
    return {"memory_saved": True}


# --------------------------------------------------------------------------
# Decisions: each returns the name of the next step
# --------------------------------------------------------------------------

def route_after_emotion(state: WellMindState) -> str:
    return "analysis_failed" if state["emotion"] is None else "risk"


def route_after_risk(state: WellMindState) -> str:
    # Risk comes first: a high-risk message is never delayed by a question.
    if state["risk_level"] == RiskLevel.HIGH:
        return "safety_response"
    unsure = state["emotion"].confidence < FOLLOW_UP_CONFIDENCE_THRESHOLD
    if unsure and not state.get("follow_up_asked", False):
        return "follow_up"
    return "memory" if _uses_memory(state) else "response"


def route_after_reply(state: WellMindState) -> str:
    return "save_memory" if _uses_memory(state) else END


def _uses_memory(state: WellMindState) -> bool:
    return state.get("use_memory", True)


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------

builder = StateGraph(WellMindState)

builder.add_node("detect_emotion", detect_emotion_node)
builder.add_node("analysis_failed", analysis_failed_node)
builder.add_node("risk", risk_node)
builder.add_node("safety_response", safety_response_node)
builder.add_node("follow_up", follow_up_node)
builder.add_node("memory", memory_node)
builder.add_node("reflection", reflection_node)
builder.add_node("response", response_node)
builder.add_node("save_memory", save_memory_node)

builder.add_edge(START, "detect_emotion")
builder.add_conditional_edges("detect_emotion", route_after_emotion, ["analysis_failed", "risk"])
builder.add_conditional_edges(
    "risk", route_after_risk, ["safety_response", "follow_up", "memory", "response"]
)

builder.add_edge("memory", "reflection")
builder.add_edge("reflection", "response")
builder.add_conditional_edges("response", route_after_reply, ["save_memory", END])
builder.add_conditional_edges("safety_response", route_after_reply, ["save_memory", END])

builder.add_edge("analysis_failed", END)
builder.add_edge("follow_up", END)
builder.add_edge("save_memory", END)

workflow = builder.compile()
