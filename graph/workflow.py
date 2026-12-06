"""
AURA LangGraph Workflow
"""

from __future__ import annotations

from langgraph.graph import StateGraph, START, END

from graph.state import WellMindState

from agents.emotion_agent import emotion_agent
from agents.risk_agent import risk_agent
from agents.memory_agent import memory_agent
from agents.reflection_agent import reflection_agent
from agents.response_agent import response_agent


# ------------------------
# Emotion
# ------------------------
def detect_emotion_node(state: WellMindState):

    emotion = emotion_agent.analyse(
        state["transcript"]
    )

    return {
        "emotion": emotion
    }


# ------------------------
# Risk
# ------------------------
def risk_node(state: WellMindState):

    risk = risk_agent.analyse(
        state["emotion"]
    )

    return {
        "risk_level": risk,
        "risk_reassessed": True,
    }


# ------------------------
# Memory
# ------------------------
def memory_node(state: WellMindState):

    memories = memory_agent.retrieve(
        state["employee_id"]
    )

    return {
        "memory_context": memories
    }


# ------------------------
# Reflection
# ------------------------
def reflection_node(state: WellMindState):

    summary = reflection_agent.summarise(
        state["transcript"]
    )

    return {
        "conversation_summary": summary
    }


# ------------------------
# Response
# ------------------------
def response_node(state: WellMindState):

    answer = response_agent.generate(

        transcript=state["transcript"],

        emotion=state["emotion"],

        risk=state["risk_level"],

        memories=state.get(
            "memory_context",
            [],
        ),

    )

    return {

        "response_text": answer

    }


# ------------------------
# Save Memory
# ------------------------
def save_memory_node(state: WellMindState):

    from datetime import datetime

    from models.conversation import (
        ConversationTurn,
        MemoryRecord,
    )

    turn = ConversationTurn(
        employee_id=state["employee_id"],
        transcript=state["transcript"],
        emotion=state["emotion"],
        risk=state["risk_level"],
        timestamp=datetime.now(),
    )

    record = MemoryRecord.from_turn(

        turn,

        state["conversation_summary"],

    )

    memory_agent.save(record)

    return {"memory_saved": True}


# ------------------------
# Graph
# ------------------------

builder = StateGraph(WellMindState)

builder.add_node(
    "detect_emotion",
    detect_emotion_node,
)

builder.add_node(
    "risk",
    risk_node,
)

builder.add_node(
    "memory",
    memory_node,
)

builder.add_node(
    "reflection",
    reflection_node,
)

builder.add_node(
    "response",
    response_node,
)

builder.add_node(
    "save_memory",
    save_memory_node,
)

builder.add_edge(
    START,
    "detect_emotion",
)

builder.add_edge(
    "detect_emotion",
    "risk",
)

builder.add_edge(
    "risk",
    "memory",
)

builder.add_edge(
    "memory",
    "reflection",
)

builder.add_edge(
    "reflection",
    "response",
)

builder.add_edge(
    "response",
    "save_memory",
)

builder.add_edge(
    "save_memory",
    END,
)

workflow = builder.compile()