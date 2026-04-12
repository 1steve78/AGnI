import traceback
import uuid

import streamlit as st

from seo_agent.storage import (
    delete_session,
    get_all_sessions,
    init_db,
    load_history,
    save_message,
)


WELCOME_MESSAGE = (
    "Ask me for SEO writing, research, code, web search, analysis, Obsidian notes, or scraping. "
    "For scraping, include a URL and say whether it is static, JavaScript, "
    "or product listings."
)

# ── Tool definitions (mirrors agent.py TOOLS keys) ────────────────────────────
TOOL_OPTIONS = [
    ("🤖 Auto",              "auto"),
    ("📝 SEO",               "seo"),
    ("💻 Code",              "code"),
    ("🔬 Research",          "research"),
    ("✍️ Writing",           "writing"),
    ("📊 Analysis",          "analysis"),
    ("🌐 Web Search",        "web_search"),
    ("💬 General",           "general"),
    ("🗒️ Obsidian Notes",    "obsidian_search"),
    ("🕸️ Static Scraping",   "static_scraping"),
    ("⚡ JS Scraping",       "js_scraping"),
    ("🛒 E-commerce Scraping","ecommerce_scraping"),
    ("🧠 Vector Insert",     "vector_insert"),
    ("🔍 Vector Search",     "vector_search"),
]

init_db()


st.set_page_config(
    page_title="Apna Agent Chatbot",
    page_icon="AI",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background: #0f0f0f;
    }

    [data-testid="stSidebar"] {
        background: #1a1a1a;
        border-right: 1px solid #2e2e2e;
    }

    [data-testid="stChatMessage"] {
        background: #1e1e1e !important;
        border-radius: 10px;
        padding: 0.5rem;
        margin-bottom: 0.5rem;
    }

    [data-testid="stChatMessageContent"] p {
        color: #e0e0e0 !important;
    }

    .tool-pill {
        display: inline-block;
        border: 1px solid #3a3a3a;
        border-radius: 8px;
        padding: 0.2rem 0.55rem;
        margin: 0.12rem;
        background: #2a2a2a;
        color: #c0c0c0;
        font-size: 0.8rem;
    }

    /* Chat input */
    [data-testid="stChatInput"] {
        background: #1e1e1e !important;
        border: 1px solid #3a3a3a !important;
        color: #e0e0e0 !important;
    }

    /* Buttons */
    .stButton > button {
        background: #2a2a2a !important;
        color: #e0e0e0 !important;
        border: 1px solid #3a3a3a !important;
    }

    .stButton > button:hover {
        background: #3a3a3a !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)



@st.cache_resource(show_spinner=False)
def load_agent():
    from seo_agent.agent import INITIAL_STATE, graph

    return graph, INITIAL_STATE


def run_agent(
    user_input: str,
    session_id: str,
    history: list[dict] | None = None,
    forced_tool: str | None = None,
) -> dict:
    graph, initial_state = load_agent()
    state = {
        **initial_state,
        "user_input": user_input,
        "chat_history": history or [],
    }
    # Bypass master-node routing when the user has selected a specific tool
    if forced_tool and forced_tool != "auto":
        state["tool_selected"] = forced_tool
        state["tool_input"]    = user_input
    config = {"configurable": {"thread_id": session_id}}
    return graph.invoke(state, config=config)


def reset_chat() -> None:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": WELCOME_MESSAGE,
        }
    ]


if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    saved_history = load_history(st.session_state.session_id)
    st.session_state.messages = saved_history if saved_history else [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]

if "selected_tool" not in st.session_state:
    st.session_state.selected_tool = "auto"


with st.sidebar:
    st.title("Apna Agent")
    st.subheader("Past Sessions")
    sessions = get_all_sessions()
    for session_id, created_at in sessions[:5]:
        label = created_at[:10] if created_at else session_id[:8]
        col1, col2 = st.columns([3, 1])
        with col1:
            if st.button(label, key=f"open_{session_id}", use_container_width=True):
                st.session_state.session_id = session_id
                saved_history = load_history(session_id, limit=50)
                st.session_state.messages = saved_history if saved_history else [
                    {"role": "assistant", "content": WELCOME_MESSAGE}
                ]
                st.rerun()
        with col2:
            if st.button("Del", key=f"del_{session_id}", use_container_width=True):
                delete_session(session_id)
                if st.session_state.session_id == session_id:
                    st.session_state.session_id = str(uuid.uuid4())
                    reset_chat()
                st.rerun()

    if st.button("New Chat", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())
        reset_chat()
        st.rerun()

    st.divider()
    st.write("Available tools:")
    pills_html = "".join(
        f'<span class="tool-pill">{label}</span>'
        for label, _ in TOOL_OPTIONS
        if _ != "auto"
    )
    st.markdown(pills_html, unsafe_allow_html=True)
    st.divider()
    show_debug = st.toggle("Show routing details", value=True)
    if st.button("Clear chat", use_container_width=True):
        delete_session(st.session_state.session_id)
        reset_chat()
        st.rerun()


st.title("Apna Agent Chatbot")
st.caption("Chat with your LangGraph agent from `seo_agent/agent.py`.")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if show_debug and message.get("tool_selected"):
            with st.expander("Routing details", expanded=False):
                st.write(f"Tool selected: `{message['tool_selected']}`")
                st.write(f"Human check: `{message.get('human_feedback')}`")


# ── Tool selector ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    div[data-testid="stHorizontalBlock"] > div {
        padding: 0 0.15rem !important;
    }
    .tool-btn > button {
        font-size: 0.78rem !important;
        padding: 0.25rem 0.5rem !important;
        border-radius: 20px !important;
        white-space: nowrap;
    }
    .tool-btn-active > button {
        font-size: 0.78rem !important;
        padding: 0.25rem 0.5rem !important;
        border-radius: 20px !important;
        white-space: nowrap;
        background: #5865f2 !important;
        border-color: #5865f2 !important;
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

tool_cols = st.columns(len(TOOL_OPTIONS))
for col, (label, key) in zip(tool_cols, TOOL_OPTIONS):
    is_active = st.session_state.selected_tool == key
    btn_class = "tool-btn-active" if is_active else "tool-btn"
    with col:
        st.markdown(f'<div class="{btn_class}">', unsafe_allow_html=True)
        if st.button(label, key=f"tool_btn_{key}", use_container_width=True):
            st.session_state.selected_tool = key
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

# Show which tool is currently pinned
if st.session_state.selected_tool != "auto":
    active_label = next(l for l, k in TOOL_OPTIONS if k == st.session_state.selected_tool)
    st.info(f"🔒 Tool locked to **{active_label}** — the agent will skip routing and use it directly.")

prompt = st.chat_input("Type your request...")

if prompt:
    history = load_history(st.session_state.session_id, limit=10)
    st.session_state.messages.append({"role": "user", "content": prompt})
    save_message(st.session_state.session_id, "user", prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = run_agent(
                    prompt,
                    st.session_state.session_id,
                    history,
                    forced_tool=st.session_state.selected_tool,
                )
                answer = result.get("final_output") or result.get("tool_output") or ""
                if not answer:
                    answer = "I ran the graph, but it did not return a final output."

                st.markdown(answer)
                save_message(
                    st.session_state.session_id,
                    "assistant",
                    answer,
                    tool_used=result.get("tool_selected"),
                )

                if show_debug:
                    with st.expander("Routing details", expanded=False):
                        st.write(f"Tool selected: `{result.get('tool_selected')}`")
                        st.write(f"Human check: `{result.get('human_feedback')}`")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "tool_selected": result.get("tool_selected"),
                        "human_feedback": result.get("human_feedback"),
                    }
                )
            except Exception as exc:
                error_message = f"Something went wrong: `{exc}`"
                st.error(error_message)
                save_message(
                    st.session_state.session_id,
                    "assistant",
                    error_message,
                )
                if show_debug:
                    st.code(traceback.format_exc(), language="text")

                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message}
                )
