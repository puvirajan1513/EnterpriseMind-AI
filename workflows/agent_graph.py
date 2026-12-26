from typing import TypedDict, Literal, Any

from langgraph.graph import StateGraph, START, END

from agents.router import route_question
from agents.document_agent import document_agent
from agents.sql_agent import sql_agent
from agents.hybrid_agent import hybrid_agent


class AgentState(TypedDict, total=False):
    question: str
    route: Literal["document", "sql", "hybrid"]
    answer: str
    sources: list[dict]
    vector_store: Any


def router_node(state: AgentState):
    route = route_question(state["question"])
    return {"route": route}


def document_node(state: AgentState):
    result = document_agent(
        state["question"],
        state.get("vector_store")
    )

    return {
        "answer": result["answer"],
        "sources": result["sources"]
    }


def sql_node(state: AgentState):
    return sql_agent(state["question"])


def hybrid_node(state: AgentState):
    return hybrid_agent(
        state["question"],
        state.get("vector_store")
    )



def select_route(state: AgentState):
    return state["route"]


builder = StateGraph(AgentState)

builder.add_node("router", router_node)
builder.add_node("document", document_node)
builder.add_node("sql", sql_node)
builder.add_node("hybrid", hybrid_node)

builder.add_edge(START, "router")

builder.add_conditional_edges(
    "router",
    select_route,
    {
        "document": "document",
        "sql": "sql",
        "hybrid": "hybrid"
    }
)

builder.add_edge("document", END)
builder.add_edge("sql", END)
builder.add_edge("hybrid", END)

agent_graph = builder.compile()