import json
import os
import re
from typing import Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.graph import END, StateGraph

load_dotenv()

DEFAULT_TEXT_MODEL = os.getenv(
    "NVIDIA_TEXT_MODEL", "nvidia/nvidia-nemotron-nano-9b-v2"
)
DEFAULT_VISION_MODEL = os.getenv(
    "NVIDIA_VISION_MODEL", "meta/llama-3.2-11b-vision-instruct"
)


def _require_nvidia_api_key() -> str:
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing NVIDIA_API_KEY. Add it to your .env file before running the app."
        )
    return api_key


def _build_llm(model_name: str) -> ChatNVIDIA:
    return ChatNVIDIA(
        model=model_name,
        nvidia_api_key=_require_nvidia_api_key(),
        temperature=0.2,
        max_tokens=1024,
    )


def _extract_text(response) -> str:
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                chunks.append(part.get("text", ""))
            elif isinstance(part, str):
                chunks.append(part)
        return "\n".join(chunk for chunk in chunks if chunk).strip()
    return str(content).strip()


def _parse_json_payload(raw: str) -> dict:
    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\n?|\n?```$", "", raw.strip())
    return json.loads(cleaned)


class AgentState(TypedDict):
    topic: str
    insights_b64: Optional[str]
    insights_media_type: Optional[str]
    insights_summary: str
    draft_linkedin: str
    draft_x: str
    critique: str
    iterations: int


def vision_node(state: AgentState):
    """Read analytics screenshots with a vision-capable NVIDIA NIM model."""
    if not state.get("insights_b64"):
        return {"insights_summary": "No screenshot provided."}

    llm = _build_llm(DEFAULT_VISION_MODEL)
    prompt = HumanMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "You are a social media analyst. Carefully read this insights "
                    "screenshot and extract all visible KPIs that a content writer "
                    "should know. Include metrics like reach, impressions, engagement, "
                    "top-performing posts, audience demographics, best posting times, "
                    "trends, and anomalies. Return a concise structured summary."
                ),
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": (
                        f"data:{state['insights_media_type']};base64,"
                        f"{state['insights_b64']}"
                    )
                },
            },
        ]
    )
    response = llm.invoke([prompt])
    return {"insights_summary": _extract_text(response)}


def writer_node(state: AgentState):
    """Generate LinkedIn and X drafts informed by the insights summary."""
    llm = _build_llm(DEFAULT_TEXT_MODEL)

    context = ""
    if (
        state.get("insights_summary")
        and state["insights_summary"] != "No screenshot provided."
    ):
        context = f"\n\nAudience insights from screenshot:\n{state['insights_summary']}"

    critique_block = ""
    if state.get("critique") and state["critique"] not in ("", "OK"):
        critique_block = f"\n\nPrevious critique to address:\n{state['critique']}"

    prompt = (
        f"Write social media posts about: {state['topic']}{context}{critique_block}\n\n"
        "Return ONLY valid JSON with exactly two keys:\n"
        '{"linkedin": "<post text>", "x": "<post text under 280 chars>"}\n'
        "No markdown fences. No extra keys."
    )

    response = llm.invoke(prompt)
    data = _parse_json_payload(_extract_text(response))

    return {
        "draft_linkedin": data["linkedin"],
        "draft_x": data["x"],
        "iterations": state["iterations"] + 1,
    }


def critic_node(state: AgentState):
    """Check quality constraints; return critique or OK."""
    issues = []

    if len(state["draft_x"]) > 280:
        issues.append(f"X post is {len(state['draft_x'])} chars; it must be 280 or less.")

    if len(state["draft_linkedin"]) < 100:
        issues.append("LinkedIn post is too short; aim for at least 100 characters.")

    critique = " | ".join(issues) if issues else "OK"
    return {"critique": critique}


def should_loop(state: AgentState) -> str:
    if state["critique"] != "OK" and state["iterations"] < 3:
        return "writer"
    return END


workflow = StateGraph(AgentState)
workflow.add_node("vision", vision_node)
workflow.add_node("writer", writer_node)
workflow.add_node("critic", critic_node)

workflow.set_entry_point("vision")
workflow.add_edge("vision", "writer")
workflow.add_edge("writer", "critic")
workflow.add_conditional_edges("critic", should_loop)

app = workflow.compile()
