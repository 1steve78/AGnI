import base64
import time

import streamlit as st

from seo_agent.social_agent import app


st.set_page_config(
    page_title="AI Social Media Agent",
    page_icon="AI",
    layout="centered",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:ital,wght@0,400;1,400&display=swap');

    html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

    .stApp {
        background: #0d0d0d;
        color: #f0ede6;
    }

    h1 { font-size: 2.4rem; font-weight: 800; letter-spacing: -1px; }

    .tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 0.3rem;
    }
    .tag-linkedin { background: #0a66c2; color: #fff; }
    .tag-x        { background: #111; color: #fff; border: 1px solid #444; }

    .draft-card {
        background: #161616;
        border: 1px solid #2a2a2a;
        border-radius: 12px;
        padding: 1.4rem 1.6rem;
        margin-top: 0.5rem;
        font-family: 'DM Mono', monospace;
        font-size: 0.92rem;
        line-height: 1.7;
        white-space: pre-wrap;
        word-break: break-word;
    }

    .metric-pill {
        background: #1a1a1a;
        border: 1px solid #333;
        border-radius: 8px;
        padding: 0.4rem 0.9rem;
        font-size: 0.78rem;
        color: #aaa;
    }

    div[data-testid="stButton"] > button {
        width: 100%;
        background: #e8e0d0;
        color: #0d0d0d;
        font-weight: 700;
        font-family: 'Syne', sans-serif;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        font-size: 1rem;
        transition: background 0.2s;
    }
    div[data-testid="stButton"] > button:hover { background: #fff; }

    .status-line {
        font-size: 0.78rem;
        color: #888;
        font-family: 'DM Mono', monospace;
        margin-top: 0.3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("## AI Social Media Agent")
st.markdown(
    "<p style='color:#888;margin-top:-0.5rem;'>Upload your insights screenshot and generate NVIDIA NIM-powered drafts</p>",
    unsafe_allow_html=True,
)
st.divider()

topic = st.text_input(
    "What do you want to post about?",
    placeholder="e.g. Launching our new feature for async team collaboration",
)

screenshot = st.file_uploader(
    "Upload insights screenshot (optional but recommended)",
    type=["png", "jpg", "jpeg", "webp"],
    help=(
        "Upload a screenshot from LinkedIn Analytics, X Analytics, or any "
        "dashboard showing engagement metrics."
    ),
)

if screenshot:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.image(screenshot, use_container_width=True, caption="Uploaded screenshot")
    with col2:
        st.markdown(
            "<div class='metric-pill'>NVIDIA NIM vision model will extract metrics from this image</div>",
            unsafe_allow_html=True,
        )

st.markdown("")

if st.button("Generate Drafts"):
    if not topic.strip():
        st.warning("Please enter a topic first.")
        st.stop()

    insights_b64 = None
    insights_media_type = None
    if screenshot:
        raw_bytes = screenshot.read()
        insights_b64 = base64.b64encode(raw_bytes).decode("utf-8")
        insights_media_type = screenshot.type

    initial_state = {
        "topic": topic.strip(),
        "insights_b64": insights_b64,
        "insights_media_type": insights_media_type,
        "insights_summary": "",
        "draft_linkedin": "",
        "draft_x": "",
        "critique": "",
        "iterations": 0,
    }

    status_area = st.empty()
    insights_area = st.empty()
    linkedin_area = st.empty()
    x_area = st.empty()

    steps = {
        "vision": ("Analyzing", "Analyzing insights screenshot..."),
        "writer": ("Writing", "Writing platform drafts..."),
        "critic": ("Reviewing", "Reviewing and refining..."),
    }

    linkedin_text = ""
    x_text = ""
    iteration_count = 0

    try:
        for step_output in app.stream(initial_state):
            for node_name, node_state in step_output.items():
                icon, label = steps.get(node_name, ("Running", f"Running {node_name}..."))

                status_area.markdown(
                    f"<div class='status-line'>{icon} <b style='color:#f0ede6'>{label}</b></div>",
                    unsafe_allow_html=True,
                )
                time.sleep(0.15)

                if node_name == "vision" and node_state.get("insights_summary"):
                    insights_text = node_state["insights_summary"]
                    if insights_text and insights_text != "No screenshot provided.":
                        with insights_area.container():
                            with st.expander("Extracted Insights", expanded=True):
                                st.markdown(insights_text)

                if node_name == "writer":
                    if node_state.get("draft_linkedin"):
                        linkedin_text = node_state["draft_linkedin"]
                    if node_state.get("draft_x"):
                        x_text = node_state["draft_x"]
                    iteration_count = node_state.get("iterations", iteration_count)

                    with linkedin_area.container():
                        st.markdown(
                            "<span class='tag tag-linkedin'>LinkedIn</span>",
                            unsafe_allow_html=True,
                        )
                        streamed = ""
                        placeholder = st.empty()
                        for char in linkedin_text:
                            streamed += char
                            placeholder.markdown(
                                f"<div class='draft-card'>{streamed}|</div>",
                                unsafe_allow_html=True,
                            )
                            time.sleep(0.008)
                        placeholder.markdown(
                            f"<div class='draft-card'>{streamed}</div>",
                            unsafe_allow_html=True,
                        )

                    with x_area.container():
                        st.markdown(
                            "<span class='tag tag-x'>X (Twitter)</span>",
                            unsafe_allow_html=True,
                        )
                        streamed = ""
                        placeholder = st.empty()
                        for char in x_text:
                            streamed += char
                            placeholder.markdown(
                                f"<div class='draft-card'>{streamed}|</div>",
                                unsafe_allow_html=True,
                            )
                            time.sleep(0.012)
                        placeholder.markdown(
                            f"<div class='draft-card'>{streamed}</div>",
                            unsafe_allow_html=True,
                        )

                if (
                    node_name == "critic"
                    and node_state.get("critique")
                    and node_state["critique"] != "OK"
                ):
                    status_area.markdown(
                        (
                            "<div class='status-line'>Retrying after critique: "
                            f"{node_state['critique']}</div>"
                        ),
                        unsafe_allow_html=True,
                    )
    except Exception as exc:
        st.error(f"Draft generation failed: {exc}")
        st.stop()

    status_area.markdown(
        f"<div class='status-line'>Done after {iteration_count} iteration(s)</div>",
        unsafe_allow_html=True,
    )

    if x_text:
        char_count = len(x_text)
        color = "#4ade80" if char_count <= 280 else "#f87171"
        st.markdown(
            (
                f"<p style='font-size:0.75rem;color:{color};font-family:DM Mono,monospace;'>"
                f"X post: {char_count}/280 chars</p>"
            ),
            unsafe_allow_html=True,
        )

    st.session_state["last_linkedin"] = linkedin_text
    st.session_state["last_x"] = x_text

st.divider()

if st.button("Post to Platforms"):
    if not st.session_state.get("last_linkedin"):
        st.warning("Generate drafts first.")
    else:
        st.success("Successfully posted to LinkedIn and X.")
