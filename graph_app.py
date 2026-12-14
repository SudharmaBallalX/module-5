import os
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"


def normalize_model_name(model: str | None) -> str:
    """Normalize model identifier (strips 'models/' prefix if present)."""
    raw = (model or DEFAULT_MODEL).strip()
    if raw.startswith("models/"):
        return raw.removeprefix("models/")
    return raw or DEFAULT_MODEL


def extract_text_content(content: Any) -> str:
    """Convert LangChain/Gemini message content (str or list of blocks) into clean text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text" and "text" in block:
                    parts.append(str(block["text"]))
                elif "text" in block and "signature" not in block:
                    parts.append(str(block["text"]))
            else:
                text_attr = getattr(block, "text", None)
                if text_attr:
                    parts.append(str(text_attr))
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return str(content).strip() if content is not None else ""


def get_llm(model: str = DEFAULT_MODEL) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model instance using backend environment configuration."""
    resolved_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not resolved_key:
        raise ValueError("Missing GOOGLE_API_KEY in .env or environment variables.")
    selected_model = normalize_model_name(model)
    return ChatGoogleGenerativeAI(
        model=selected_model,
        temperature=0,
        google_api_key=resolved_key,
    )


def format_conversation_history(messages: list[BaseMessage], limit: int = 8) -> str:
    """Format recent turns so agents understand follow-up requests."""
    recent = messages[-limit:]
    lines: list[str] = []
    for msg in recent:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        text = extract_text_content(msg.content)
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


def get_latest_user_request(messages: list[BaseMessage]) -> str:
    """Extract the most recent user message text."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return extract_text_content(msg.content)
    return extract_text_content(messages[-1].content) if messages else ""


# ---------------------------------------------------------------------------
# 1. SHARED CONTEXT (Graph State across turns)
# ---------------------------------------------------------------------------
class PlannerState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    plan_output: str
    budget_output: str
    plan_updated_this_turn: bool
    budget_updated_this_turn: bool
    next_agent: str
    handoff_log: list[str]
    agents_used: list[str]


# ---------------------------------------------------------------------------
# 2. SPECIALIST TOOLS
# ---------------------------------------------------------------------------
@tool
def estimate_inr_total(item_costs_inr: list[float]) -> str:
    """Calculate the total cost in INR (₹) from a list of item amounts."""
    total = sum(item_costs_inr)
    return f"Itemized INR values: {item_costs_inr} | Total: ₹{total:,.2f}"


@tool
def format_day_blocks(topic_or_goal: str, days: int) -> str:
    """Create clean day-by-day block labels for a plan."""
    safe_days = max(1, min(days, 14))
    return ", ".join([f"Day {d}: {topic_or_goal}" for d in range(1, safe_days + 1)])


# ---------------------------------------------------------------------------
# 3. SUPERVISOR (Coordinator & Follow-Up Router)
# ---------------------------------------------------------------------------
class RouteDecision(BaseModel):
    next_agent: Literal["planner", "budget", "FINISH"] = Field(
        description=(
            "Choose 'planner' if a schedule/plan is needed or should be edited, "
            "'budget' if INR costs need calculation or editing, or 'FINISH' once "
            "needed updates for this turn are complete."
        )
    )
    reason: str = Field(description="Brief explanation of why this route was chosen.")


def build_multi_agent_graph(model: str = DEFAULT_MODEL):
    llm = get_llm(model=model)

    def supervisor_node(state: PlannerState) -> Command[Literal["planner", "budget", "__end__"]]:
        has_plan = bool(state.get("plan_output"))
        has_budget = bool(state.get("budget_output"))
        plan_done_turn = bool(state.get("plan_updated_this_turn"))
        budget_done_turn = bool(state.get("budget_updated_this_turn"))
        current_log = list(state.get("handoff_log", []))
        used_agents = list(state.get("agents_used", []))
        if "Supervisor" not in used_agents:
            used_agents.append("Supervisor")

        user_request = get_latest_user_request(state["messages"])
        history_text = format_conversation_history(state["messages"])

        router_llm = llm.with_structured_output(RouteDecision)
        system_prompt = SystemMessage(
            content=(
                "You are a coordinator supervisor managing two specialist agents in a chat:\n"
                "- 'planner': creates or revises schedules, study plans, or itineraries.\n"
                "- 'budget': calculates or revises costs and budgets in INR (₹).\n"
                "- 'FINISH': use once specialists needed for the latest message have run.\n"
                "Do not route to the same specialist twice in the same turn."
            )
        )
        routing_user_turn = HumanMessage(
            content=(
                f"Conversation:\n{history_text}\n\n"
                f"Latest message: {user_request}\n"
                f"Existing plan: {has_plan} | Updated this turn: {plan_done_turn}\n"
                f"Existing budget: {has_budget} | Updated this turn: {budget_done_turn}"
            )
        )

        decision: RouteDecision = router_llm.invoke([system_prompt, routing_user_turn])

        if decision.next_agent == "planner" and plan_done_turn:
            decision = RouteDecision(next_agent="FINISH", reason="Planner already ran this turn.")
        elif decision.next_agent == "budget" and budget_done_turn:
            decision = RouteDecision(next_agent="FINISH", reason="Budget already ran this turn.")

        step_entry = f"supervisor -> {decision.next_agent}: {decision.reason}"
        current_log.append(step_entry)

        if decision.next_agent == "FINISH":
            final_prompt = SystemMessage(
                content=(
                    "Present the updated plan and/or budget clearly in INR (₹) using metric units. "
                    "Acknowledge requested changes and keep unchanged sections clear without "
                    "repeating the plan inside the budget section."
                )
            )
            summary_turn = HumanMessage(
                content=(
                    f"Latest user message:\n{user_request}\n\n"
                    f"Current Plan:\n{state.get('plan_output') or 'None'}\n\n"
                    f"Current Budget:\n{state.get('budget_output') or 'None'}"
                )
            )
            summary = llm.invoke([final_prompt, summary_turn])
            clean_summary = extract_text_content(summary.content)
            return Command(
                update={
                    "next_agent": "FINISH",
                    "handoff_log": current_log,
                    "agents_used": used_agents,
                    "messages": [AIMessage(content=clean_summary, name="supervisor")],
                },
                goto=END,
            )

        return Command(
            update={
                "next_agent": decision.next_agent,
                "handoff_log": current_log,
                "agents_used": used_agents,
            },
            goto=decision.next_agent,
        )

    def planner_node(state: PlannerState) -> Command[Literal["supervisor"]]:
        planner_llm = llm.bind_tools([format_day_blocks])
        user_request = get_latest_user_request(state["messages"])
        existing_plan = state.get("plan_output", "")
        history_text = format_conversation_history(state["messages"])

        prompt = SystemMessage(
            content=(
                "You are a specialist Planner Agent. Create or revise a practical schedule or plan. "
                "Use format_day_blocks when helpful. Output ONLY the schedule or plan, and do not "
                "write a budget table or calculate costs."
            )
        )
        user_turn = HumanMessage(
            content=(
                f"Recent conversation:\n{history_text}\n\n"
                f"Existing plan:\n{existing_plan or 'None'}\n\n"
                f"Latest request: {user_request}"
            )
        )
        response = planner_llm.invoke([prompt, user_turn])

        if getattr(response, "tool_calls", None):
            tool_messages: list[ToolMessage] = []
            for call in response.tool_calls:
                if call["name"] == "format_day_blocks":
                    tool_result = format_day_blocks.invoke(call["args"])
                else:
                    tool_result = f"Unsupported tool: {call['name']}"
                tool_messages.append(
                    ToolMessage(content=str(tool_result), tool_call_id=call["id"])
                )
            follow_up = llm.invoke([prompt, user_turn, response, *tool_messages])
            plan_text = extract_text_content(follow_up.content)
        else:
            plan_text = extract_text_content(response.content)

        updated_log = list(state.get("handoff_log", [])) + ["planner -> supervisor: plan_output updated"]
        used_agents = list(state.get("agents_used", []))
        if "Planner Agent" not in used_agents:
            used_agents.append("Planner Agent")

        return Command(
            update={
                "plan_output": plan_text,
                "plan_updated_this_turn": True,
                "handoff_log": updated_log,
                "agents_used": used_agents,
                "messages": [AIMessage(content=plan_text, name="planner")],
            },
            goto="supervisor",
        )

    def budget_node(state: PlannerState) -> Command[Literal["supervisor"]]:
        budget_llm = llm.bind_tools([estimate_inr_total])
        user_request = get_latest_user_request(state["messages"])
        existing_plan = state.get("plan_output", "")
        existing_budget = state.get("budget_output", "")
        history_text = format_conversation_history(state["messages"])

        prompt = SystemMessage(
            content=(
                "You are a specialist Budget Agent. Calculate or update costs in INR (₹) using "
                "estimate_inr_total whenever adding numbers. Output ONLY the cost breakdown and "
                "total in INR (₹), without repeating the full schedule."
            )
        )
        user_turn = HumanMessage(
            content=(
                f"Recent conversation:\n{history_text}\n\n"
                f"Existing budget:\n{existing_budget or 'None'}\n\n"
                f"Plan reference (do not repeat):\n{existing_plan or 'None'}\n\n"
                f"Latest request: {user_request}"
            )
        )
        response = budget_llm.invoke([prompt, user_turn])

        if getattr(response, "tool_calls", None):
            tool_messages: list[ToolMessage] = []
            for call in response.tool_calls:
                if call["name"] == "estimate_inr_total":
                    tool_result = estimate_inr_total.invoke(call["args"])
                else:
                    tool_result = f"Unsupported tool: {call['name']}"
                tool_messages.append(
                    ToolMessage(content=str(tool_result), tool_call_id=call["id"])
                )
            follow_up = llm.invoke([prompt, user_turn, response, *tool_messages])
            budget_text = extract_text_content(follow_up.content)
        else:
            budget_text = extract_text_content(response.content)

        updated_log = list(state.get("handoff_log", [])) + ["budget -> supervisor: budget_output updated"]
        used_agents = list(state.get("agents_used", []))
        if "Budget Agent" not in used_agents:
            used_agents.append("Budget Agent")

        return Command(
            update={
                "budget_output": budget_text,
                "budget_updated_this_turn": True,
                "handoff_log": updated_log,
                "agents_used": used_agents,
                "messages": [AIMessage(content=budget_text, name="budget")],
            },
            goto="supervisor",
        )

    builder = StateGraph(PlannerState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("planner", planner_node)
    builder.add_node("budget", budget_node)
    builder.add_edge(START, "supervisor")
    return builder.compile()