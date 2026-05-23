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
    "Hey! I'm **Apna Agent** — your AI-powered multi-tool assistant.\n\n"
    "I can help with **SEO writing**, **code**, **research**, **web search**, "
    "**analysis**, **Obsidian notes**, and **web scraping**.\n\n"
    "Pick a tool below or just type — I'll figure out what to use."
)

# Short labels (≤6 chars) — never wrap inside pill buttons
TOOLS_FLAT = [
    ("Auto",   "auto"),
    ("SEO",    "seo"),
    ("Code",   "code"),
    ("Rsrch",  "research"),
    ("Write",  "writing"),
    ("Anlys",  "analysis"),
    ("Web",    "web_search"),
    ("Chat",   "general"),
    ("Obsdn",  "obsidian_search"),
    ("Statc",  "static_scraping"),
    ("JS",     "js_scraping"),
    ("Shop",   "ecommerce_scraping"),
    ("Mem+",   "vector_insert"),
    ("Mem?",   "vector_search"),
]

TOOL_OPTIONS = [
    ("🤖 Auto",               "auto"),
    ("📝 SEO",                "seo"),
    ("💻 Code",               "code"),
    ("🔬 Research",           "research"),
    ("✍️ Writing",            "writing"),
    ("📊 Analysis",           "analysis"),
    ("🌐 Web Search",         "web_search"),
    ("💬 General",            "general"),
    ("🗒️ Obsidian",           "obsidian_search"),
    ("🕸️ Static Scrape",      "static_scraping"),
    ("⚡ JS Scrape",          "js_scraping"),
    ("🛒 E-commerce",         "ecommerce_scraping"),
    ("🧠 Mem+",               "vector_insert"),
    ("🔍 Mem?",               "vector_search"),
]

init_db()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Apna Agent", page_icon="🤖", layout="centered")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, .stApp {
    background:#0f1117 !important;
    color:#e8e8e8;
    font-family:'Inter',sans-serif;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background:#0b0c10 !important;
    border-right:1px solid rgba(255,255,255,0.06) !important;
}
[data-testid="stSidebarContent"] { padding:0.8rem 0.7rem 1rem 0.7rem !important; }

/* Kill Streamlit's default vertical gap inside sidebar */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:0 !important; }
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] { padding:0 !important; margin:0 !important; }
[data-testid="stSidebar"] .stElementContainer { margin:0 !important; padding:0 !important; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { gap:2px !important; }

.sidebar-label {
    font-size:0.55rem; font-weight:600; letter-spacing:0.12em; text-transform:uppercase;
    color:#697080; margin:0.7rem 0 0.25rem 0; font-family:'JetBrains Mono',monospace;
}
.sidebar-meta {
    margin-top: auto;
    padding-top: 0.85rem;
    color:#6f7788;
    font-size:0.64rem;
    font-family:'JetBrains Mono',monospace;
    letter-spacing:0.03em;
}

/* Session Item Container */
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(.del-btn) {
    border-radius: 4px; padding: 0; margin-bottom: 0;
    transition: background 0.15s; align-items: center; background: transparent; border: none;
    gap: 0 !important;
}
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(.del-btn):hover { background: #252525; }
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(button[kind="primary"]) { background: #2a2a2a; }

/* All sidebar buttons — tight */
[data-testid="stSidebar"] .stButton > button {
    background:rgba(255,255,255,0.02) !important; color:#a2abbd !important; border:1px solid rgba(255,255,255,0.07) !important;
    border-radius:10px !important; font-size:0.67rem !important; padding:0.24rem 0.5rem !important;
    font-family:'Inter',sans-serif !important; transition:all 0.1s !important;
    min-height:0 !important; line-height:1.2 !important; height:auto !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background:rgba(255,255,255,0.05) !important; border-color:rgba(255,255,255,0.12) !important; color:#edf1f8 !important;
}

/* Session label buttons */
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(.del-btn) .stButton > button {
    background:transparent !important; border:none !important; box-shadow:none !important;
    color:#97a0b3 !important; font-size:0.75rem !important; padding:0.2rem 0.35rem !important;
    justify-content:flex-start !important; text-align:left !important;
    min-height:0 !important; line-height:1.25 !important; height:auto !important;
}
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(.del-btn) :not(.del-btn) .stButton > button:hover {
    color:#f4f7fb !important; background:transparent !important; border:none !important;
}
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(.del-btn) .stButton > button p {
    overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:145px; margin:0;
}
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(.del-btn) button[kind="primary"],
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(.del-btn) button[kind="primary"] p {
    color:#fff !important; font-weight:600 !important;
}

/* X delete button */
.del-btn .stButton > button {
    background:transparent !important; border:none !important; color:#555 !important;
    padding:0 0.2rem !important; font-size:0.7rem !important; box-shadow:none !important;
}
.del-btn .stButton > button:hover { color:#ff5555 !important; background:transparent !important; }

/* Show X on row hover only */
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(.del-btn) > div:nth-child(2) { opacity:0; transition:opacity 0.15s; }
[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"]:has(.del-btn):hover > div:nth-child(2) { opacity:1; }

[data-testid="stMetric"] { background:#0e0e0e !important; border:1px solid #181818 !important; border-radius:5px !important; padding:0.15rem 0.3rem !important; }
[data-testid="stMetric"] {
    background:rgba(255,255,255,0.025) !important;
    border:1px solid rgba(255,255,255,0.07) !important;
    border-radius:14px !important;
    padding:0.35rem 0.45rem !important;
    backdrop-filter: blur(10px);
}
[data-testid="stMetricLabel"] p { font-size:0.55rem !important; color:#70788a !important; text-transform:uppercase; letter-spacing:0.1em; font-family:'JetBrains Mono',monospace !important; }
[data-testid="stMetricValue"] { font-size:1rem !important; font-weight:700 !important; color:#edf1f8 !important; font-family:'JetBrains Mono',monospace !important; }

[data-testid="stDownloadButton"] > button {
    background:rgba(255,255,255,0.025) !important; color:#98a2b5 !important; border:1px solid rgba(255,255,255,0.07) !important;
    border-radius:10px !important; font-size:0.65rem !important; padding:0.18rem 0.45rem !important;
    font-family:'JetBrains Mono',monospace !important; width:100% !important;
    min-height:0 !important; line-height:1.3 !important;
}
[data-testid="stDownloadButton"] > button:hover { border-color:rgba(255,255,255,0.12) !important; color:#eef2f9 !important; background:rgba(255,255,255,0.045) !important; }

.tool-pill {
    display:inline-block; border:1px solid #181818; border-radius:20px;
    padding:0.05rem 0.3rem; margin:0.04rem; background:#0e0e0e;
    color:#383838; font-size:0.58rem; font-family:'JetBrains Mono',monospace;
}

hr { border-color:#141414 !important; margin:0.2rem 0 !important; }

/* Main */
.block-container { padding-top: 3.2rem !important; max-width: 920px !important; }
.content-column {
    width:100%;
    max-width:760px;
    margin:0 auto;
}
.main-shell {
    min-height: 58vh;
    display:flex;
    flex-direction:column;
    justify-content:center;
    gap:0.45rem;
}
.main-header { font-family:'Inter',sans-serif; font-weight:700; font-size:1.58rem; color:#f5f7fb; letter-spacing:-0.03em; margin:0; padding:0; line-height:1.05; }
.main-sub { font-size:0.58rem; color:#70788b; font-family:'JetBrains Mono',monospace; letter-spacing:0.12em; margin:0.1rem 0 1.1rem 0; text-transform:uppercase; }
.welcome-card {
    background:rgba(255,255,255,0.02);
    border:1px solid rgba(255,255,255,0.08);
    border-radius:18px;
    padding:0.45rem 0.5rem;
    box-shadow:0 20px 40px rgba(0,0,0,0.18);
    backdrop-filter: blur(10px);
    width:100%;
}

/* Chat */
[data-testid="stChatMessage"] { background:rgba(255,255,255,0.02) !important; border:1px solid rgba(255,255,255,0.08) !important; border-radius:16px !important; padding:0.75rem 0.95rem !important; margin-bottom:0.35rem !important; box-shadow:0 14px 28px rgba(0,0,0,0.12) !important; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background:rgba(255,255,255,0.03) !important; border-color:rgba(255,255,255,0.1) !important; }
[data-testid="stChatMessageContent"] p { color:#d6dbe5 !important; line-height:1.68 !important; font-size:0.93rem !important; font-family:'Inter',sans-serif !important; }
[data-testid="stChatMessageContent"] code { background:#171a22 !important; color:#a6d7a6 !important; border-radius:6px !important; padding:0.08em 0.28em !important; font-family:'JetBrains Mono',monospace !important; font-size:0.79em !important; }
[data-testid="stChatMessageContent"] pre { background:#11141b !important; border:1px solid rgba(255,255,255,0.08) !important; border-radius:12px !important; }

/* Chat input */
[data-testid="stChatInput"] {
    padding: 0.9rem 0 1.4rem !important;
    background: transparent !important;
    max-width:760px !important;
    margin:0 auto !important;
}
[data-testid="stChatInput"] > div {
    background: linear-gradient(180deg, #171a23 0%, #12151d 100%) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 20px !important;
    padding: 0.85rem 0.95rem !important;
    box-shadow: 0 14px 32px rgba(0,0,0,0.28) !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease !important;
}
[data-testid="stChatInput"] > div:focus-within {
    border-color: rgba(255,255,255,0.12) !important;
    box-shadow: 0 18px 36px rgba(0,0,0,0.32), 0 0 0 1px rgba(255, 165, 76, 0.16) !important;
    transform: translateY(-1px);
}
[data-testid="stChatInput"] textarea {
    background: #1a1e29 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 14px !important;
    color: #f2f4f8 !important;
    font-family:'Inter',sans-serif !important;
    font-size: 0.92rem !important;
    line-height: 1.5 !important;
    padding: 0.95rem 1rem !important;
    box-shadow: none !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: rgba(255,255,255,0.11) !important;
    box-shadow: inset 0 0 0 1px rgba(255, 165, 76, 0.12) !important;
}
[data-testid="stChatInput"] textarea::placeholder { color:#7d8496 !important; }
[data-testid="stChatInput"] button {
    background: #ff9f43 !important;
    border: 1px solid #ff9f43 !important;
    border-radius: 12px !important;
    color: #20160b !important;
    transition: background 0.15s ease, border-color 0.15s ease, transform 0.15s ease !important;
}
[data-testid="stChatInput"] button:hover {
    background: #ffb35f !important;
    border-color: #ffb35f !important;
    transform: translateY(-1px);
}
[data-testid="stChatInput"] button:disabled {
    background: #2a2e3a !important;
    border-color: #2a2e3a !important;
    color: #7f8799 !important;
}

/* Hide dropdown */
div[data-testid="stSelectbox"] { height:0px !important; min-height:0px !important; opacity:0 !important; overflow:hidden !important; margin:0 !important; padding:0 !important; border:0 !important; }

/* ── Toolbar — pure HTML pills ── */
.toolbar-wrap { display:flex; flex-wrap:wrap; gap:8px; margin:0.4rem 0 0.25rem 0; width:100%; }
.tool-tab {
    font-family:'JetBrains Mono',monospace; font-size:0.67rem;
    padding:0.36rem 0.78rem; border-radius:999px;
    border:1px solid rgba(255,255,255,0.08); background:rgba(255,255,255,0.05); color:#b4bccd;
    cursor:pointer; white-space:nowrap; user-select:none;
    transition:background 0.1s, color 0.1s, border-color 0.1s;
    display:inline-block;
}
.tool-tab:hover { background:rgba(255,255,255,0.08); border-color:rgba(255,255,255,0.12); color:#f0f4fb; }
.tool-tab.active { background:rgba(255,159,67,0.16); border-color:rgba(255,159,67,0.3); color:#ffd2a6; font-weight:600; }
.toolbar-actions { margin:0.2rem 0 0.8rem 0; }
.toolbar-actions .stButton > button {
    background:transparent !important;
    border:1px solid rgba(255,255,255,0.07) !important;
    border-radius:999px !important;
    color:#9aa3b6 !important;
    font-size:0.68rem !important;
    font-family:'JetBrains Mono',monospace !important;
    padding:0.2rem 0.6rem !important;
}
.toolbar-actions .stButton > button:hover {
    background:rgba(255,255,255,0.05) !important;
    border-color:rgba(255,255,255,0.11) !important;
    color:#eef2f9 !important;
}

.tool-lock {
    font-family:'JetBrains Mono',monospace; font-size:0.67rem; color:#c1cadb;
    background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.08); border-left:2px solid rgba(255,159,67,0.85);
    border-radius:10px; padding:0.35rem 0.6rem; margin:0.3rem 0 0.15rem 0;
}

/* Caption */
[data-testid="stCaptionContainer"] p { color:#778094 !important; font-family:'JetBrains Mono',monospace !important; font-size:0.63rem !important; letter-spacing:0.02em; }

/* Action buttons */
.act-btn .stButton > button {
    font-size:0.72rem !important; padding:0.08rem 0.28rem !important;
    min-height:0 !important; line-height:1.2 !important; border-radius:10px !important;
    background:rgba(255,255,255,0.02) !important; border:1px solid rgba(255,255,255,0.07) !important; color:#9ca5b8 !important;
    transition:all 0.1s !important;
}
.act-btn .stButton > button:hover { background:rgba(255,255,255,0.05) !important; border-color:rgba(255,255,255,0.11) !important; color:#eef2f9 !important; }

/* Expander */
[data-testid="stExpander"] { background:rgba(255,255,255,0.02) !important; border:1px solid rgba(255,255,255,0.07) !important; border-radius:12px !important; }
details summary p { color:#95a0b4 !important; font-size:0.72rem !important; font-family:'JetBrains Mono',monospace !important; }

/* Status */
[data-testid="stStatus"] { background:rgba(255,255,255,0.025) !important; border:1px solid rgba(255,255,255,0.08) !important; border-radius:14px !important; color:#b2bbce !important; font-size:0.75rem !important; font-family:'JetBrains Mono',monospace !important; }

/* Toggle */
[data-testid="stToggle"] label p { font-size:0.7rem !important; color:#9ca4b7 !important; font-family:'JetBrains Mono',monospace !important; }

/* Inputs */
[data-testid="stTextInput"] input { background:rgba(255,255,255,0.025) !important; border:1px solid rgba(255,255,255,0.07) !important; border-radius:12px !important; color:#d6dbe7 !important; font-size:0.73rem !important; font-family:'JetBrains Mono',monospace !important; }
[data-testid="stTextInput"] input::placeholder { color:#5d6577 !important; }
[data-testid="stTextArea"] textarea { background:rgba(255,255,255,0.025) !important; border:1px solid rgba(255,255,255,0.07) !important; border-radius:12px !important; color:#d6dbe7 !important; font-size:0.78rem !important; font-family:'JetBrains Mono',monospace !important; }
[data-testid="stTextInput"] input { font-family:'Inter',sans-serif !important; }
[data-testid="stTextArea"] textarea { font-family:'Inter',sans-serif !important; }

/* Toast */
[data-testid="stToast"] { background:#161922 !important; border:1px solid rgba(255,255,255,0.08) !important; color:#c7d0e0 !important; font-size:0.72rem !important; border-radius:12px !important; font-family:'JetBrains Mono',monospace !important; }

/* Scrollbar */
::-webkit-scrollbar { width:3px; height:3px; }
::-webkit-scrollbar-track { background:#0f1117; }
::-webkit-scrollbar-thumb { background:#2a3040; border-radius:4px; }
::-webkit-scrollbar-thumb:hover { background:#394155; }
</style>
""", unsafe_allow_html=True)


# ── Agent loader ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_agent():
    from seo_agent.agent import (
        INITIAL_STATE, graph, master_node,
        human_check, stream_tool_output, _STREAMABLE_TOOLS,
    )
    return graph, INITIAL_STATE, master_node, human_check, stream_tool_output, _STREAMABLE_TOOLS


def reset_chat():
    st.session_state.messages = []


# ── Session state ─────────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    saved = load_history(st.session_state.session_id)
    st.session_state.messages = saved or []
if "selected_tool" not in st.session_state:
    st.session_state.selected_tool = "auto"
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "show_all_tools" not in st.session_state:
    st.session_state.show_all_tools = False


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div style="font-family:Inter,sans-serif;font-weight:700;font-size:1rem;color:#f4f7fb;">🤖 Apna Agent</div>'
        '<div style="font-family:JetBrains Mono,monospace;font-size:0.6rem;color:#6f788b;margin-top:0.12rem;margin-bottom:0.85rem;letter-spacing:0.08em;">multi-tool · langgraph</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-label">Search</div>', unsafe_allow_html=True)
    sq = st.text_input("s", placeholder="Search sessions and messages...", label_visibility="collapsed", key="search_input")

    st.markdown('<div class="sidebar-label">Sessions</div>', unsafe_allow_html=True)
    sessions = get_all_sessions()
    if not sessions:
        st.markdown('<div style="font-size:0.65rem;color:#252525;font-family:JetBrains Mono,monospace;">No sessions yet.</div>', unsafe_allow_html=True)
    else:
        for sid, label in sessions[:7]:
            btn_type = "primary" if sid == st.session_state.session_id else "secondary"
            with st.container():
                c1, c2 = st.columns([5, 1])
                with c1:
                    if st.button(label, key=f"open_{sid}", use_container_width=True, type=btn_type):
                        st.session_state.session_id = sid
                        saved = load_history(sid, limit=50)
                        st.session_state.messages = saved or []
                        st.rerun()
                with c2:
                    st.markdown('<div class="del-btn">', unsafe_allow_html=True)
                    if st.button("✕", key=f"del_{sid}", use_container_width=True, help="Delete"):
                        delete_session(sid)
                        if st.session_state.session_id == sid:
                            st.session_state.session_id = str(uuid.uuid4())
                            reset_chat()
                        st.rerun()
                    st.markdown("</div>", unsafe_allow_html=True)

    nc, cc = st.columns(2)
    with nc:
        if st.button("＋ New", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())
            reset_chat()
            st.rerun()
    with cc:
        if st.button("⌫ Clear", use_container_width=True):
            delete_session(st.session_state.session_id)
            reset_chat()
            st.rerun()

    if sq:
        matches = [m for m in st.session_state.messages if sq.lower() in m["content"].lower()]
        st.markdown(f'<div style="font-size:0.63rem;color:#717b8e;font-family:JetBrains Mono,monospace;">{len(matches)} result(s)</div>', unsafe_allow_html=True)
        for m in matches:
            with st.expander(f"{m['role'][:4]}: {m['content'][:45].replace(chr(10),' ')}…"):
                st.markdown(m["content"].replace(sq, f"**{sq}**"))

    st.divider()
    total_msgs = len(st.session_state.messages)
    user_msgs  = sum(1 for m in st.session_state.messages if m["role"] == "user")
    tools_used = [m.get("tool_selected") for m in st.session_state.messages if m.get("tool_selected") and m.get("tool_selected") != "cache"]
    if tools_used:
        top_tool, top_n = Counter(tools_used).most_common(1)[0]
        top_tool_text = f" · top: {top_tool} ({top_n}×)"
    else:
        top_tool_text = ""

    st.divider()

    if len(st.session_state.messages) > 1:
        st.download_button(
            label="📥 Export chat",
            data="\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages),
            file_name=f"chat_{st.session_state.session_id[:8]}.txt",
            mime="text/plain",
            use_container_width=True,
        )

    st.divider()
    show_debug = st.toggle("Routing details", value=False)
    st.markdown(
        f'<div class="sidebar-meta">Total: {total_msgs} | Asks: {user_msgs}{top_tool_text}</div>',
        unsafe_allow_html=True,
    )


has_user_msgs = any(m["role"] == "user" for m in st.session_state.messages)
visible_tools = TOOLS_FLAT if st.session_state.show_all_tools else TOOLS_FLAT[:6]

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-shell">' if not has_user_msgs else '<div>', unsafe_allow_html=True)
st.markdown('<div class="content-column">', unsafe_allow_html=True)
st.markdown('<h1 class="main-header">Apna Agent</h1>', unsafe_allow_html=True)
st.markdown('<p class="main-sub">langgraph · multi-tool · streaming</p>', unsafe_allow_html=True)

# ── Chat history ──────────────────────────────────────────────────────────────
if not has_user_msgs:
    st.markdown('<div class="welcome-card">', unsafe_allow_html=True)
    with st.chat_message("assistant"):
        st.markdown(WELCOME_MESSAGE)
    st.markdown('</div>', unsafe_allow_html=True)

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            words = len(message["content"].split())
            chars = len(message["content"])
            meta = [f"{words}w · {chars}c"]
            if message.get("elapsed"):
                meta.append(f"⏱ {message['elapsed']:.1f}s")
            if message.get("token_usage"):
                meta.append(f"~{message['token_usage'].get('total',0)} tok")
            if message.get("tool_plan"):
                meta.append("🔧 " + " → ".join(message["tool_plan"]))
            st.caption("  ·  ".join(meta))

            mk = f"{i}_{abs(hash(message['content'])) % 999983}"
            a1, a2, a3, _sp = st.columns([1, 1, 1, 9])
            with a1:
                st.markdown('<div class="act-btn">', unsafe_allow_html=True)
                if st.button("📋", key=f"copy_{mk}", help="Copy"):
                    st.session_state[f"copied_{i}"] = True
                    st.toast("Copied!", icon="📋")
                st.markdown("</div>", unsafe_allow_html=True)
            with a2:
                st.markdown('<div class="act-btn">', unsafe_allow_html=True)
                if st.button("👍", key=f"like_{mk}", help="Good"):
                    st.toast("Thanks!", icon="👍")
                st.markdown("</div>", unsafe_allow_html=True)
            with a3:
                st.markdown('<div class="act-btn">', unsafe_allow_html=True)
                if st.button("👎", key=f"dislike_{mk}", help="Bad"):
                    st.toast("Noted!", icon="📝")
                st.markdown("</div>", unsafe_allow_html=True)

            if st.session_state.get(f"copied_{i}"):
                with st.expander("📄 Copy content", expanded=True):
                    st.code(message["content"], language="markdown")
                st.session_state[f"copied_{i}"] = False

            if show_debug and (message.get("tool_selected") or message.get("tool_plan")):
                with st.expander("routing details", expanded=False):
                    plan = message.get("tool_plan") or [message.get("tool_selected", "?")]
                    st.markdown("`" + "` → `".join(plan) + "`")
                    st.caption(f"human_check: {message.get('human_feedback','n/a')}")


# ── Edit & resend ─────────────────────────────────────────────────────────────
user_msgs_list = [m for m in st.session_state.messages if m["role"] == "user"]
if user_msgs_list:
    with st.expander("✏️ Edit & resend last message", expanded=False):
        edited = st.text_area("edit", value=user_msgs_list[-1]["content"], key="edit_area", label_visibility="collapsed")
        if st.button("🔄 Resend", key="resend_btn"):
            msgs = st.session_state.messages
            last_idx = max((idx for idx, m in enumerate(msgs) if m["role"] == "user"), default=None)
            if last_idx is not None:
                st.session_state.messages = msgs[:last_idx]
            st.session_state.pending_prompt = edited
            st.rerun()


# ── Tool bar ──────────────────────────────────────────────────────────────────
# Rendered as plain HTML pills — no Streamlit button wrapping = no text clipping
sel = st.session_state.selected_tool
toolbar_html = '<div class="toolbar-wrap">'
for label, key in visible_tools:
    cls = "tool-tab active" if sel == key else "tool-tab"
    # On click: update the hidden selectbox, fire change event → Streamlit reruns
    js = (
        f"var s=window.parent.document.querySelectorAll('[data-testid=stSelectbox] select')[0];"
        f"s.value='{key}';"
        f"s.dispatchEvent(new Event('change',{{bubbles:true}}));"
    )
    toolbar_html += f'<span class="{cls}" onclick="{js}">{label}</span>'
toolbar_html += "</div>"
st.markdown(toolbar_html, unsafe_allow_html=True)
st.markdown('<div class="toolbar-actions">', unsafe_allow_html=True)
toggle_label = "Show all tools" if not st.session_state.show_all_tools else "Show fewer tools"
if st.button(toggle_label, key="toggle_tool_visibility"):
    st.session_state.show_all_tools = not st.session_state.show_all_tools
    st.rerun()
st.markdown('</div>', unsafe_allow_html=True)

# Hidden selectbox that JS drives
tool_keys = [k for _, k in TOOLS_FLAT]
picked = st.selectbox(
    "tool_select_hidden",
    options=tool_keys,
    index=tool_keys.index(st.session_state.selected_tool),
    label_visibility="collapsed",
    key="tool_selectbox",
)
if picked != st.session_state.selected_tool:
    st.session_state.selected_tool = picked
    st.rerun()

if st.session_state.selected_tool != "auto":
    lbl = next((l for l, k in TOOLS_FLAT if k == st.session_state.selected_tool), "?")
    st.markdown(f'<div class="tool-lock">🔒 locked to <b>{lbl}</b> — skipping auto-routing</div>', unsafe_allow_html=True)
st.markdown('</div></div>', unsafe_allow_html=True)


# ── Chat input ────────────────────────────────────────────────────────────────
typed_prompt = st.chat_input("Ask anything…")
prompt: str | None = typed_prompt or st.session_state.pop("pending_prompt", None)

if prompt:
    history     = load_history(st.session_state.session_id, limit=10)
    forced_tool = st.session_state.selected_tool

    st.session_state.messages.append({"role": "user", "content": prompt})
    save_message(st.session_state.session_id, "user", prompt)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        typing_ph = st.empty()
        typing_ph.markdown(
            '<span style="color:#1e1e1e;font-family:JetBrains Mono,monospace;letter-spacing:0.3em;">● ● ●</span>',
            unsafe_allow_html=True,
        )
        start_time = time.time()
        result: dict = {}
        tool_plan: list = []
        answer = ""

        try:
            use_cache = forced_tool == "auto"
            cached    = get_cached_response(prompt) if use_cache else None

            if cached:
                typing_ph.markdown(cached)
                st.caption("⚡ cached")
                answer    = cached
                tool_plan = ["cache"]
                elapsed   = time.time() - start_time
            else:
                graph, initial_state, master_node_fn, human_check_fn, stream_fn, STREAMABLE = load_agent()
                base_state = {**initial_state, "user_input": prompt, "chat_history": history or []}
                if forced_tool and forced_tool != "auto":
                    base_state["tool_selected"] = forced_tool
                    base_state["tool_input"]    = prompt

                typing_ph.markdown(
                    '<span style="color:#1e1e1e;font-size:0.72rem;font-family:JetBrains Mono,monospace;">routing…</span>',
                    unsafe_allow_html=True,
                )
                routed_state = master_node_fn(base_state)
                routed_state = human_check_fn(routed_state)
                tool_plan    = routed_state.get("tool_plan") or [routed_state.get("tool_selected", "general")]

                typing_ph.empty()
                st.caption(f"🔧 {' → '.join(tool_plan)}")

                if len(tool_plan) == 1 and tool_plan[0] in STREAMABLE:
                    answer = st.write_stream(stream_fn(tool_plan[0], prompt))
                    result = routed_state
                else:
                    config = {"configurable": {"thread_id": st.session_state.session_id}}
                    with st.status("Running…", expanded=True) as status:
                        for t in tool_plan:
                            st.write(f"⚙️ `{t}`")
                        result = graph.invoke(routed_state, config=config)
                        status.update(label="Done ✓", state="complete", expanded=False)
                    answer = result.get("final_output") or result.get("tool_output") or "No output."
                    st.markdown(answer)

                elapsed = time.time() - start_time
                if use_cache and len(tool_plan) == 1 and tool_plan[0] != "cache":
                    cache_response(prompt, answer, tool_plan[0])

            words    = len(answer.split())
            chars    = len(answer)
            tok_data = result.get("token_usage", {}) if isinstance(result, dict) else {}
            meta     = [f"⏱ {elapsed:.1f}s", f"{words}w · {chars}c"]
            if tok_data:
                meta.append(f"~{tok_data.get('total',0)} tok")
            st.caption("  ·  ".join(meta))
            st.toast("Done ✓", icon="🤖")

            save_message(st.session_state.session_id, "assistant", answer, tool_used=tool_plan[0] if tool_plan else None)

            if show_debug and tool_plan != ["cache"]:
                _res = result if isinstance(result, dict) else {}
                with st.expander("routing details", expanded=False):
                    st.markdown("`" + "` → `".join(tool_plan) + "`")
                    for tn, out in _res.get("tool_outputs", {}).items():
                        with st.expander(f"`{tn}` preview"):
                            st.code((out or "")[:300], language="text")
                    st.caption(f"human_check: {_res.get('human_feedback','n/a')}")

            st.session_state.messages.append({
                "role": "assistant", "content": answer,
                "tool_plan": tool_plan,
                "tool_selected": tool_plan[0] if tool_plan else None,
                "human_feedback": result.get("human_feedback") if isinstance(result, dict) else None,
                "elapsed": elapsed,
                "token_usage": tok_data,
            })

        except Exception as exc:
            typing_ph.empty()
            err = f"Something went wrong: `{exc}`"
            st.error(err)
            save_message(st.session_state.session_id, "assistant", err)
            if show_debug:
                st.code(traceback.format_exc(), language="text")
            st.session_state.messages.append({"role": "assistant", "content": err})
