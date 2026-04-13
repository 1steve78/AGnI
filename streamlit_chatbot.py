import time
import traceback
import uuid
from collections import Counter

import streamlit as st

from seo_agent.storage import (
    cache_response,
    delete_session,
    get_all_sessions,
    get_cached_response,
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
    page_icon="🤖",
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

    /* Emoji action buttons — compact */
    .action-btn > button {
        font-size: 0.85rem !important;
        padding: 0.15rem 0.4rem !important;
        min-height: 0 !important;
        line-height: 1 !important;
        border-radius: 6px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Agent loader (cached once across all reruns) ──────────────────────────────
@st.cache_resource(show_spinner=False)
def load_agent():
    from seo_agent.agent import (
        INITIAL_STATE,
        graph,
        master_node,
        human_check,
        stream_tool_output,
        _STREAMABLE_TOOLS,
    )
    return graph, INITIAL_STATE, master_node, human_check, stream_tool_output, _STREAMABLE_TOOLS


def run_agent(
    user_input: str,
    session_id: str,
    history: list[dict] | None = None,
    forced_tool: str | None = None,
) -> dict:
    graph, initial_state, *_ = load_agent()
    state = {
        **initial_state,
        "user_input":   user_input,
        "chat_history": history or [],
    }
    if forced_tool and forced_tool != "auto":
        state["tool_selected"] = forced_tool
        state["tool_input"]    = user_input
    config = {"configurable": {"thread_id": session_id}}
    return graph.invoke(state, config=config)


def reset_chat() -> None:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]


# ── Session-state initialisation ──────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    saved = load_history(st.session_state.session_id)
    st.session_state.messages = saved if saved else [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]

if "selected_tool" not in st.session_state:
    st.session_state.selected_tool = "auto"

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Apna Agent")

    # ── Past sessions ─────────────────────────────────────────────────────────
    st.subheader("Past Sessions")
    sessions = get_all_sessions()
    for sid, created_at in sessions[:5]:
        label = created_at[:10] if created_at else sid[:8]
        col1, col2 = st.columns([3, 1])
        with col1:
            if st.button(label, key=f"open_{sid}", use_container_width=True):
                st.session_state.session_id = sid
                saved = load_history(sid, limit=50)
                st.session_state.messages = saved if saved else [
                    {"role": "assistant", "content": WELCOME_MESSAGE}
                ]
                st.rerun()
        with col2:
            if st.button("Del", key=f"del_{sid}", use_container_width=True):
                delete_session(sid)
                if st.session_state.session_id == sid:
                    st.session_state.session_id = str(uuid.uuid4())
                    reset_chat()
                st.rerun()

    col_new, col_clear = st.columns(2)
    with col_new:
        if st.button("New Chat", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())
            reset_chat()
            st.rerun()
    with col_clear:
        if st.button("Clear", use_container_width=True):
            delete_session(st.session_state.session_id)
            reset_chat()
            st.rerun()

    st.divider()

    # ── 5. Search chat history ────────────────────────────────────────────────
    st.subheader("🔍 Search Chats")
    search_query = st.text_input("Search…", placeholder="keyword", label_visibility="collapsed")
    if search_query:
        matches = [
            m for m in st.session_state.messages
            if search_query.lower() in m["content"].lower()
        ]
        st.caption(f"{len(matches)} result(s)")
        for m in matches:
            preview = m["content"][:60].replace("\n", " ")
            with st.expander(f"{m['role']}: {preview}…"):
                highlighted = m["content"].replace(
                    search_query, f"**{search_query}**"
                )
                st.markdown(highlighted)

    st.divider()

    # ── 3. Download chat history ──────────────────────────────────────────────
    if st.session_state.messages:
        chat_text = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in st.session_state.messages
        )
        st.download_button(
            label="📥 Download chat",
            data=chat_text,
            file_name="chat_history.txt",
            mime="text/plain",
            use_container_width=True,
        )

    st.divider()

    # ── 8. Session stats ──────────────────────────────────────────────────────
    total_msgs  = len(st.session_state.messages)
    user_msgs   = sum(1 for m in st.session_state.messages if m["role"] == "user")
    tools_used  = [
        m.get("tool_selected")
        for m in st.session_state.messages
        if m.get("tool_selected") and m.get("tool_selected") != "cache"
    ]

    st.markdown("**📊 Session Stats**")
    c1, c2 = st.columns(2)
    c1.metric("Messages", total_msgs)
    c2.metric("Your asks", user_msgs)
    if tools_used:
        top_tool, top_count = Counter(tools_used).most_common(1)[0]
        st.caption(f"Top tool: `{top_tool}` ({top_count}×)")

    st.divider()

    # ── Available tools pills + debug toggle ─────────────────────────────────
    st.write("Available tools:")
    pills_html = "".join(
        f'<span class="tool-pill">{lbl}</span>'
        for lbl, k in TOOL_OPTIONS if k != "auto"
    )
    st.markdown(pills_html, unsafe_allow_html=True)
    st.divider()
    show_debug = st.toggle("Show routing details", value=False)


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("Apna Agent Chatbot")
st.caption("Chat with your LangGraph agent from `seo_agent/agent.py`.")


# ── Message history display ───────────────────────────────────────────────────
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message["content"] != WELCOME_MESSAGE:
            words = len(message["content"].split())
            chars = len(message["content"])

            # Metadata row: word count | elapsed | token usage
            meta_parts = [f"{words} words · {chars} chars"]
            if message.get("elapsed"):
                meta_parts.append(f"⏱️ {message['elapsed']:.1f}s")
            if message.get("token_usage"):
                u = message["token_usage"]
                meta_parts.append(f"~{u.get('total', 0)} tokens")
            st.caption(" · ".join(meta_parts))

            # ── 1. Action buttons row (copy / like) ───────────────────────
            ab1, ab2, _spacer = st.columns([1, 1, 10])
            with ab1:
                st.markdown('<div class="action-btn">', unsafe_allow_html=True)
                if st.button(
                    "📋",
                    key=f"copy_{i}_{hash(message['content']) % 999999}",
                    help="Copy response",
                ):
                    st.session_state[f"copied_{i}"] = True
                    st.toast("Copied to clipboard!", icon="📋")
                st.markdown("</div>", unsafe_allow_html=True)
            with ab2:
                st.markdown('<div class="action-btn">', unsafe_allow_html=True)
                if st.button(
                    "👍",
                    key=f"like_{i}_{hash(message['content']) % 999999}",
                    help="Good response",
                ):
                    st.toast("Thanks for the feedback! 🎉", icon="👍")
                st.markdown("</div>", unsafe_allow_html=True)

            # Copy helper: show content in code block (has native copy icon)
            if st.session_state.get(f"copied_{i}"):
                with st.expander("📄 Copy content", expanded=True):
                    st.code(message["content"], language="markdown")
                st.session_state[f"copied_{i}"] = False

            if show_debug and (message.get("tool_selected") or message.get("tool_plan")):
                with st.expander("Routing details", expanded=False):
                    plan = message.get("tool_plan") or [message.get("tool_selected", "?")]
                    st.write(f"**Tool plan:** {' → '.join(plan)}")
                    st.write(f"Human check: `{message.get('human_feedback')}`")


# ── 9. Edit & resend last message ─────────────────────────────────────────────
user_msgs_list = [m for m in st.session_state.messages if m["role"] == "user"]
if user_msgs_list:
    with st.expander("✏️ Edit & resend last message", expanded=False):
        last_user = user_msgs_list[-1]["content"]
        edited_prompt = st.text_area("Edit:", value=last_user, key="edit_area",
                                     label_visibility="collapsed")
        if st.button("🔄 Resend", key="resend_btn"):
            # Drop the last user+assistant pair from UI state
            msgs = st.session_state.messages
            # Find and remove the last user message and the assistant reply after it
            last_user_idx = max(
                (i for i, m in enumerate(msgs) if m["role"] == "user"), default=None
            )
            if last_user_idx is not None:
                st.session_state.messages = msgs[:last_user_idx]
            st.session_state.pending_prompt = edited_prompt
            st.rerun()


# ── Tool selector bar ─────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    div[data-testid="stHorizontalBlock"] > div {
        padding: 0 0.08rem !important;
        min-width: 0 !important;
    }
    .tool-btn > button {
        font-size: 0.70rem !important;
        padding: 0.18rem 0.3rem !important;
        border-radius: 14px !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        width: 100% !important;
        min-height: 0 !important;
    }
    .tool-btn-active > button {
        font-size: 0.70rem !important;
        padding: 0.18rem 0.3rem !important;
        border-radius: 14px !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        width: 100% !important;
        min-height: 0 !important;
        background: #5865f2 !important;
        border-color: #5865f2 !important;
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Two rows of 7 — short labels so they fit in the centered layout
TOOL_ROWS = [
    [  # Row 1 — common tools
        ("Auto",      "auto"),
        ("SEO",       "seo"),
        ("Code",      "code"),
        ("Research",  "research"),
        ("Write",     "writing"),
        ("Analyse",   "analysis"),
        ("Web",       "web_search"),
    ],
    [  # Row 2 — specialised tools
        ("General",   "general"),
        ("Obsidian",  "obsidian_search"),
        ("Static",    "static_scraping"),
        ("JS",        "js_scraping"),
        ("Shop",      "ecommerce_scraping"),
        ("Mem+",      "vector_insert"),
        ("Mem?",      "vector_search"),
    ],
]

for row in TOOL_ROWS:
    cols = st.columns(len(row))
    for col, (label, key) in zip(cols, row):
        is_active = st.session_state.selected_tool == key
        btn_class = "tool-btn-active" if is_active else "tool-btn"
        with col:
            st.markdown(f'<div class="{btn_class}">', unsafe_allow_html=True)
            if st.button(label, key=f"tool_btn_{key}", use_container_width=True):
                st.session_state.selected_tool = key
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

if st.session_state.selected_tool != "auto":
    all_opts = [t for row in TOOL_ROWS for t in row]
    active_label = next(l for l, k in all_opts if k == st.session_state.selected_tool)
    st.info(f"Tool locked to **{active_label}** — agent will use it directly.")


# ── Prompt input ──────────────────────────────────────────────────────────────
typed_prompt = st.chat_input("Type your request…")

# Merge typed + pending (from edit & resend)
prompt: str | None = typed_prompt or st.session_state.pop("pending_prompt", None)

if prompt:
    history = load_history(st.session_state.session_id, limit=10)
    st.session_state.messages.append({"role": "user", "content": prompt})
    save_message(st.session_state.session_id, "user", prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # ── 10. Typing indicator placeholder ─────────────────────────────────
        typing_ph = st.empty()
        typing_ph.markdown("_Agent is thinking…_ ⏳")

        start_time = time.time()
        result: dict = {}

        try:
            # ── 0. Response cache ─────────────────────────────────────────────
            forced_tool = st.session_state.selected_tool
            use_cache   = forced_tool == "auto"
            cached      = get_cached_response(prompt) if use_cache else None

            if cached:
                typing_ph.markdown(cached)
                st.caption("⚡ Instant — served from cache")
                answer    = cached
                tool_plan = ["cache"]
                elapsed   = time.time() - start_time

            else:
                # ── 1. Fast routing ───────────────────────────────────────────
                graph, initial_state, master_node_fn, human_check_fn, \
                    stream_fn, STREAMABLE = load_agent()

                base_state = {
                    **initial_state,
                    "user_input":   prompt,
                    "chat_history": history or [],
                }
                if forced_tool and forced_tool != "auto":
                    base_state["tool_selected"] = forced_tool
                    base_state["tool_input"]    = prompt

                typing_ph.markdown("_Routing your request…_ 🔍")
                routed_state = master_node_fn(base_state)
                routed_state = human_check_fn(routed_state)

                tool_plan = routed_state.get("tool_plan") or [
                    routed_state.get("tool_selected", "general")
                ]

                # Clear typing indicator before streaming/status
                typing_ph.empty()
                st.caption(f"🔧 {' → '.join(tool_plan)}")

                # ── 2a. Single streamable tool → live token stream ────────────
                if len(tool_plan) == 1 and tool_plan[0] in STREAMABLE:
                    stream = stream_fn(tool_plan[0], prompt)
                    answer = st.write_stream(stream)
                    result = routed_state

                else:
                    # ── 2b. Multi-tool / non-streamable → st.status progress ──
                    config = {"configurable": {
                        "thread_id": st.session_state.session_id
                    }}
                    with st.status("Working…", expanded=True) as status:
                        for tool in tool_plan:
                            st.write(f"⚙️ Running `{tool}`…")
                        result = graph.invoke(routed_state, config=config)
                        st.write("✅ Done!")
                        status.update(label="Complete!", state="complete",
                                      expanded=False)

                    answer = (
                        result.get("final_output")
                        or result.get("tool_output")
                        or ""
                    )
                    if not answer:
                        answer = "The agent ran but produced no output."
                    st.markdown(answer)

                elapsed = time.time() - start_time

                # Cache single-tool auto-routed answers
                if use_cache and len(tool_plan) == 1 and tool_plan[0] != "cache":
                    cache_response(prompt, answer, tool_plan[0])

            # ── 2. Stats caption (timer · words · tokens) ─────────────────────
            words    = len(answer.split())
            chars    = len(answer)
            # ── 7. Done toast (replaces browser notification — works everywhere) ──
            st.toast("Response ready! ✅", icon="🤖")
            tok_data = result.get("token_usage", {}) if isinstance(result, dict) else {}
            meta     = [f"⏱️ {elapsed:.1f}s", f"{words} words · {chars} chars"]
            if tok_data:
                meta.append(f"~{tok_data.get('total', 0)} tokens")
            st.caption(" · ".join(meta))

            # ── 3. Save & update session state ───────────────────────────────
            save_message(
                st.session_state.session_id,
                "assistant",
                answer,
                tool_used=tool_plan[0] if tool_plan else None,
            )

            if show_debug and tool_plan != ["cache"]:
                _res = result if isinstance(result, dict) else {}
                with st.expander("Routing details", expanded=False):
                    st.write(f"**Tool plan:** {' → '.join(tool_plan)}")
                    for tn, out in _res.get("tool_outputs", {}).items():
                        with st.expander(f"**{tn}** output preview:"):
                            st.code((out or "")[:300], language="text")
                    st.write(f"Human check: `{_res.get('human_feedback')}`")
                    if tok_data:
                        st.caption(
                            f"~{tok_data.get('input', 0)} input · "
                            f"~{tok_data.get('output', 0)} output · "
                            f"~{tok_data.get('total', 0)} total tokens"
                        )

            st.session_state.messages.append({
                "role":           "assistant",
                "content":        answer,
                "tool_plan":      tool_plan,
                "tool_selected":  tool_plan[0] if tool_plan else None,
                "human_feedback": (
                    result.get("human_feedback")
                    if isinstance(result, dict) else None
                ),
                "elapsed":        elapsed,
                "token_usage":    tok_data,
            })

            # ── 7. Browser notification ───────────────────────────────────────
            preview = answer[:80].replace('"', "'")
            st.components.v1.html(
                f"""<script>
                (function() {{
                    var msg = "{preview}…";
                    function doNotify() {{
                        new Notification("Apna Agent ✅", {{
                            body: msg,
                            icon: "https://cdn-icons-png.flaticon.com/32/4712/4712035.png"
                        }});
                    }}
                    if (Notification.permission === "granted") {{
                        doNotify();
                    }} else if (Notification.permission !== "denied") {{
                        Notification.requestPermission().then(function(p) {{
                            if (p === "granted") doNotify();
                        }});
                    }}
                }})();
                </script>""",
                height=0,
            )

        except Exception as exc:
            typing_ph.empty()
            error_message = f"Something went wrong: `{exc}`"
            st.error(error_message)
            save_message(st.session_state.session_id, "assistant", error_message)
            if show_debug:
                st.code(traceback.format_exc(), language="text")
            st.session_state.messages.append(
                {"role": "assistant", "content": error_message}
            )
