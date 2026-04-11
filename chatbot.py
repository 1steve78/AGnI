import json
import os
import re
import requests
import asyncio
import concurrent.futures

from bs4 import BeautifulSoup
from typing import Optional, TypedDict
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.graph import END, START, StateGraph
from mcp.client import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

load_dotenv()


# ── Models ────────────────────────────────────────────────────────────────────

master_model = ChatNVIDIA(model="meta/llama-3.1-70b-instruct")
seo_llm      = ChatNVIDIA(model="meta/llama-3.1-70b-instruct")
code_llm     = ChatNVIDIA(model="deepseek-ai/deepseek-coder")
research_llm = ChatNVIDIA(model="mistralai/mixtral-8x7b-instruct")
fast_llm     = ChatNVIDIA(model="meta/llama-3.1-8b-instruct")


# ── Prompts ───────────────────────────────────────────────────────────────────

ROUTER_PROMPT = """You are a strict AI router.

Your job is to select ONE option from:
- general          → for normal questions, explanations, conversation
- seo              → for SEO content
- code             → for programming or technical implementation
- research         → for factual, detailed info
- writing          → for blogs, posts, content
- analysis         → for insights, breakdowns
- webscraping      → if a URL is provided
- obsidian_search  → for personal notes, saving, retrieving, memory

Rules:
- If user wants to save, remember, store, create a note, add to vault → obsidian_search
- If user refers to "my notes", "my data", "my vault", "obsidian" → obsidian_search
- If a URL is present → webscraping
- If coding → code
- If general knowledge or conversation → general

Respond with ONLY ONE WORD (the tool name). No explanation.

User: {user_input}"""

REVIEW_PROMPT = """You are a strict quality reviewer.

User request:
{user_input}

Tool used:
{tool_selected}

Tool output:
{tool_output}

Evaluate:
- Does this fully solve the user's request?
- Is it correct and useful?

Respond with ONLY ONE WORD:
- "accept" → if the answer is good
- "retry"  → if incomplete, wrong, or low quality

Be critical. Do not be lenient."""

RETRY_PROMPT = """The previous tool output was not good enough.

User request:
{user_input}

Previous tool used:
{tool_selected}

Previous output:
{tool_output}

Your task:
Improve the input to the tool so it produces a better result.

Return ONLY the improved input text. No explanation."""


# ── Agent state ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    user_input:        str
    tool_selected:     Optional[str]
    tool_input:        Optional[str]
    tool_output:       Optional[str]
    needs_human_input: bool
    human_feedback:    Optional[str]
    final_output:      Optional[str]
    needs_tool:        bool
    retry_count:       int
    review_decision:   Optional[str]


# ── Obsidian MCP helpers ──────────────────────────────────────────────────────

async def call_mcp_tool(tool_name: str, args: dict) -> str:
    params = StdioServerParameters(command="python", args=["server.py"])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, args)
            return result.content[0].text


async def smart_obsidian(input_text: str) -> str:
    response = fast_llm.invoke(
        f"""You are an Obsidian vault assistant. Based on the user request,
decide which tool to call and extract the arguments.

User request: {input_text}

Available tools:
- search_notes : args: {{"query": "..."}}
- read_note    : args: {{"path": "..."}}
- create_note  : args: {{"path": "...", "content": "..."}}
- edit_note    : args: {{"path": "...", "content": "...", "mode": "append" or "replace"}}

Respond ONLY with valid JSON like:
{{"tool": "create_note", "args": {{"path": "Ideas/MCP-thoughts", "content": "..."}}}}

No explanation. No markdown. Just JSON."""
    )
    raw = response.content.strip()
    raw = re.sub(r"```json|```", "", raw).strip()
    parsed = json.loads(raw)
    return await call_mcp_tool(parsed["tool"], parsed["args"])


def obsidian_tool(input_text: str) -> str:
    """Streamlit-safe async wrapper."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, smart_obsidian(input_text))
                return future.result()
        else:
            return loop.run_until_complete(smart_obsidian(input_text))
    except Exception as e:
        return f"Obsidian error: {e}"


# ── Other tools ───────────────────────────────────────────────────────────────

def webscraping_tool(input_text: str) -> str:
    urls = re.findall(r"https?://\S+", input_text)
    if not urls:
        return "No URL found in input. Please provide a URL to scrape."
    url = urls[0]
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)[:4000]
    except Exception as e:
        return f"Scraping failed for {url}: {e}"

def seo_tool(input_text: str) -> str:
    return seo_llm.invoke(
        f"Generate SEO-optimized content based on the following input:\n\n{input_text}\n\n"
        "Focus on incorporating relevant keywords and structuring the content for maximum search engine visibility."
    ).content

def code_tool(input_text: str) -> str:
    return code_llm.invoke(
        f"Generate code snippets or technical content based on the following input:\n\n{input_text}\n\n"
        "Focus on providing clear, well-documented code that addresses the user's request."
    ).content

def research_tool(input_text: str) -> str:
    return research_llm.invoke(
        f"Conduct research and provide insights based on the following input:\n\n{input_text}\n\n"
        "Focus on gathering relevant information, statistics, and references to support the user's request."
    ).content

def writing_tool(input_text: str) -> str:
    return fast_llm.invoke(
        f"Generate high-quality written content based on the following input:\n\n{input_text}\n\n"
        "Focus on creating engaging, well-structured content that meets the user's needs."
    ).content

def analysis_tool(input_text: str) -> str:
    return fast_llm.invoke(
        f"Analyze the following and provide key insights:\n\n{input_text}\n\n"
        "Identify patterns, summarise findings, and highlight actionable takeaways."
    ).content

def general_tool(input_text: str) -> str:
    return fast_llm.invoke(input_text).content


TOOLS = {
    "seo":             seo_tool,
    "code":            code_tool,
    "research":        research_tool,
    "writing":         writing_tool,
    "analysis":        analysis_tool,
    "webscraping":     webscraping_tool,
    "obsidian_search": obsidian_tool,
    "general":         general_tool,
}


# ── Keyword pre-router ────────────────────────────────────────────────────────

OBSIDIAN_KEYWORDS = [
    "obsidian", "my vault", "my notes", "my note",
    "save this", "remember this", "note this", "store this",
    "create a note", "add a note", "read note", "edit note",
    "append to", "add to my", "i wrote",
    "projects/", "ideas/", "daily/", ".md",
]

def precheck_obsidian(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in OBSIDIAN_KEYWORDS)


# ── Graph nodes ───────────────────────────────────────────────────────────────

def master_node(state: AgentState) -> AgentState:
    user_input = state["user_input"]

    # Fast path: keyword match bypasses LLM entirely
    if precheck_obsidian(user_input):
        state["tool_selected"] = "obsidian_search"
        state["tool_input"]    = user_input
        state["needs_tool"]    = True
        return state

    # Slow path: LLM router
    response = master_model.invoke(ROUTER_PROMPT.format(user_input=user_input))
    tool = response.content.strip().lower()

    # Normalise: LLM may return "obsidian" without the suffix
    if tool == "obsidian":
        tool = "obsidian_search"

    # Fallback for hallucinated tool names
    if tool not in TOOLS:
        tool = "research"

    state["tool_selected"] = tool
    state["tool_input"]    = user_input
    state["needs_tool"]    = True   # general_tool also runs through execute_tool
    return state


def route_after_master(state: AgentState) -> str:
    # Skip human_check for general queries (no side effects)
    if state["tool_selected"] == "general":
        return "execute_tool"
    return "human_check"


def human_check(state: AgentState) -> AgentState:
    """Auto-approves. Replace body with LangGraph interrupt() for real HITL."""
    state["human_feedback"]    = "approved"
    state["needs_human_input"] = False
    return state


def execute_tool(state: AgentState) -> AgentState:
    tool_func = TOOLS.get(state["tool_selected"])
    if not tool_func:
        state["tool_output"] = f"Error: Unknown tool '{state['tool_selected']}'"
    else:
        try:
            state["tool_output"] = tool_func(state["tool_input"])
        except Exception as e:
            state["tool_output"] = f"Tool error: {e}"
    return state


def master_review(state: AgentState) -> AgentState:
    # BUG FIX: original used undefined local variables instead of state fields
    review = master_model.invoke(
        REVIEW_PROMPT.format(
            user_input=state["user_input"],
            tool_selected=state["tool_selected"],
            tool_output=state["tool_output"],
        )
    ).content.strip().lower()

    # Guard against unexpected LLM output
    state["review_decision"] = review if review in ("accept", "retry") else "accept"
    return state


def route_after_review(state: AgentState) -> str:
    if state["review_decision"] == "retry" and state["retry_count"] < 2:
        return "retry_node"
    return "finalize"


def retry_node(state: AgentState) -> AgentState:
    """Intelligently refines tool input before retrying — not a blind repeat."""
    improved_input = master_model.invoke(
        RETRY_PROMPT.format(
            user_input=state["user_input"],
            tool_selected=state["tool_selected"],
            tool_output=state["tool_output"],
        )
    ).content.strip()

    state["tool_input"]  = improved_input
    state["retry_count"] = state["retry_count"] + 1
    return state


def finalize_node(state: AgentState) -> AgentState:
    tool   = state.get("tool_selected") or "general"
    output = state.get("tool_output") or ""
    state["final_output"] = f"**Tool used:** {tool}\n\n{output}"
    return state


# ── Build graph ───────────────────────────────────────────────────────────────

builder = StateGraph(AgentState)

builder.add_node("master",        master_node)
builder.add_node("human_check",   human_check)
builder.add_node("execute_tool",  execute_tool)
builder.add_node("master_review", master_review)
builder.add_node("retry_node",    retry_node)
builder.add_node("finalize",      finalize_node)

builder.add_edge(START, "master")
builder.add_conditional_edges("master",        route_after_master)
builder.add_edge("human_check",   "execute_tool")
builder.add_edge("execute_tool",  "master_review")
builder.add_conditional_edges("master_review", route_after_review)
builder.add_edge("retry_node",    "execute_tool")  # retry loops back to execute
builder.add_edge("finalize",      END)

graph = builder.compile()


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    result = graph.invoke({
        "user_input":        "Search my obsidian notes for MCP",
        "tool_selected":     None,
        "tool_input":        None,
        "tool_output":       None,
        "needs_human_input": False,
        "human_feedback":    None,
        "final_output":      None,
        "needs_tool":        False,
        "retry_count":       0,
        "review_decision":   None,
    })
    print(result["final_output"])