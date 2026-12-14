import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from graph_app import DEFAULT_MODEL, build_multi_agent_graph, extract_text_content

load_dotenv()

st.set_page_config(
    page_title="Smart Trip & Schedule Planner",
    page_icon="🗺️",
    layout="wide",
)

st.title("Smart Trip & Schedule Planner")
st.caption("Plan trips or schedules, calculate your budget in INR (₹), and refine either anytime in chat.")

STARTER_PROMPTS = [
    "Plan a trip to Goa for 5 days with a ₹10,000 budget.",
    "Create a 3-day Python weekend study plan and calculate the total INR budget for books (₹1,200), cloud practice labs (₹800), and snacks (₹500).",
    "Plan a 2-day weekend trip to Lonavala from Pune with travel (₹600), stay (₹2,500), and food (₹1,200).",
]

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "lc_messages" not in st.session_state:
    st.session_state.lc_messages: list[BaseMessage] = []
if "plan_output" not in st.session_state:
    st.session_state.plan_output = ""
if "budget_output" not in st.session_state:
    st.session_state.budget_output = ""
if "last_handoff_log" not in st.session_state:
    st.session_state.last_handoff_log = []


def render_agents_used(agents_used: list[str]) -> None:
    """Show which agents generated the response when available."""
    if not agents_used:
        return
    flow = " → ".join(f"**{agent}**" for agent in agents_used)
    st.caption(f"🤖 **Agents used:** {flow}")


def process_user_message(prompt_text: str) -> None:
    """Run one turn of the multi-agent graph while preserving shared plan/budget state."""
    clean_prompt = prompt_text.strip()
    if not clean_prompt:
        return

    st.session_state.chat_history.append({"role": "user", "content": clean_prompt})
    st.session_state.lc_messages.append(HumanMessage(content=clean_prompt))

    with st.chat_message("user"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Planning and calculating budget..."):
            app = build_multi_agent_graph(model=DEFAULT_MODEL)
            result = app.invoke(
                {
                    "messages": st.session_state.lc_messages,
                    "plan_output": st.session_state.plan_output,
                    "budget_output": st.session_state.budget_output,
                    "plan_updated_this_turn": False,
                    "budget_updated_this_turn": False,
                    "next_agent": "",
                    "handoff_log": [],
                    "agents_used": [],
                }
            )

        agents_used = result.get("agents_used", [])
        reply_text = extract_text_content(result["messages"][-1].content) if result.get("messages") else ""

        render_agents_used(agents_used)
        st.markdown(reply_text)

    st.session_state.plan_output = extract_text_content(result.get("plan_output", ""))
    st.session_state.budget_output = extract_text_content(result.get("budget_output", ""))
    st.session_state.last_handoff_log = result.get("handoff_log", [])
    st.session_state.lc_messages.append(AIMessage(content=reply_text))
    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": reply_text,
            "agents_used": agents_used,
        }
    )


with st.sidebar:
    st.header("Quick Starters")
    for idx, starter in enumerate(STARTER_PROMPTS):
        if st.button(starter[:58] + "...", key=f"starter_{idx}", use_container_width=True):
            st.session_state["queued_prompt"] = starter

    st.divider()
    if st.button("New Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.lc_messages = []
        st.session_state.plan_output = ""
        st.session_state.budget_output = ""
        st.session_state.last_handoff_log = []
        st.rerun()

    st.divider()
    st.subheader("Behind the Scenes (Latest Turn)")
    if st.session_state.last_handoff_log:
        for idx, entry in enumerate(st.session_state.last_handoff_log, start=1):
            st.code(f"{idx}. {entry}", language="text")
    else:
        st.caption("Send a message to see how the agents route and collaborate.")

    with st.expander("Current Saved Plan", expanded=False):
        st.markdown(st.session_state.plan_output or "_No plan saved yet._")

    with st.expander("Current Saved Budget", expanded=False):
        st.markdown(st.session_state.budget_output or "_No budget saved yet._")


if not st.session_state.chat_history:
    st.info(
        "Start by asking for a trip or study plan and budget—for example, "
        "*\"Plan a trip to Goa for 5 days with a ₹10,000 budget.\"*—then ask for edits anytime."
    )

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_agents_used(msg.get("agents_used", []))
        st.markdown(msg["content"])

queued = st.session_state.pop("queued_prompt", None)
chat_input_text = st.chat_input("Ask for a trip, schedule, budget, or suggest changes...")

active_prompt = queued or chat_input_text
if active_prompt:
    try:
        process_user_message(active_prompt)
        if queued:
            st.rerun()
    except Exception as exc:
        st.error(f"Something went wrong: {exc}")