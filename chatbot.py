import json
import os
import re
import requests
from bs4 import BeautifulSoup
from typing import Optional, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA          # FIX 1: clean import
from langgraph.graph import END, START, StateGraph            # FIX 1: import START

load_dotenv()

def webscraping_tool(input_text: str) -> str:
    """
    Extracts the URL from input_text, scrapes the page,
    and returns clean text for the LLM to reason over.
    """
    import re
    urls = re.findall(r"https?://\S+", input_text)
    if not urls:
        return "No URL found in input. Please provide a URL to scrape."

    url = urls[0]
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        # Trim to avoid blowing the context window
        return text[:4000]

    except Exception as e:
        return f"Scraping failed for {url}: {e}"



# FIX 2: renamed to master_model to avoid collision with the node function below
master_model = ChatNVIDIA(model="meta/llama-3.1-70b-instruct")

seo_llm      = ChatNVIDIA(model="meta/llama-3.1-70b-instruct")
code_llm     = ChatNVIDIA(model="deepseek-ai/deepseek-coder")
research_llm = ChatNVIDIA(model="mistralai/mixtral-8x7b-instruct")
fast_llm     = ChatNVIDIA(model="meta/llama-3.1-8b-instruct")

class AgentState(TypedDict):
    user_input: str
    tool_selected: Optional[str]
    tool_input: Optional[str]
    tool_output: Optional[str]
    needs_human_input: bool
    human_feedback: Optional[str]
    final_output: Optional[str]


# ── Tool functions ────────────────────────────────────────────────────────────

def seo_tool(input_text: str) -> str:
    response = seo_llm.invoke(
        f"Generate SEO-optimized content based on the following input:\n\n{input_text}\n\n"
        "Focus on incorporating relevant keywords and structuring the content for maximum search engine visibility."
    )
    return response.content

def code_tool(input_text: str) -> str:
    response = code_llm.invoke(
        f"Generate code snippets or technical content based on the following input:\n\n{input_text}\n\n"
        "Focus on providing clear, well-documented code that addresses the user's request."
    )
    return response.content

def research_tool(input_text: str) -> str:
    response = research_llm.invoke(
        f"Conduct research and provide insights based on the following input:\n\n{input_text}\n\n"
        "Focus on gathering relevant information, statistics, and references to support the user's request."
    )
    return response.content

def writing_tool(input_text: str) -> str:
    response = fast_llm.invoke(
        f"Generate high-quality written content based on the following input:\n\n{input_text}\n\n"
        "Focus on creating engaging, well-structured content that meets the user's needs."
    )
    return response.content

def analysis_tool(input_text: str) -> str:           # FIX 5: was listed in prompt but missing
    response = fast_llm.invoke(
        f"Analyze the following and provide key insights:\n\n{input_text}\n\n"
        "Identify patterns, summarise findings, and highlight actionable takeaways."
    )
    return response.content

TOOLS = {
    "seo":           seo_tool,
    "code":          code_tool,
    "research":      research_tool,
    "writing":       writing_tool,
    "analysis":      analysis_tool,
    "webscraping":   webscraping_tool,   # <-- add this
}


# ── Graph nodes ───────────────────────────────────────────────────────────────

def master_node(state: AgentState) -> AgentState:    # FIX 2: renamed from master_llm
    response = master_model.invoke(                   # FIX 2: uses master_model
        f"""Decide the best tool for this task:
{state['user_input']}

Available tools: seo, code, research, writing, analysis

Return only the tool name."""
    )
    state["tool_selected"]    = response.content.strip().lower()
    state["tool_input"]       = state["user_input"]
    state["needs_human_input"] = True
    return state

def human_check(state: AgentState) -> AgentState:    # FIX 3: was referenced but never defined
    """
    Pause point for human-in-the-loop review.
    In a real deployment you'd integrate LangGraph's interrupt mechanism here.
    For now we auto-approve so the graph can run end-to-end.
    """
    print(f"\n[human_check] Tool selected: {state['tool_selected']}")
    print(f"[human_check] Input preview : {state['tool_input'][:120]}")
    # Replace the line below with actual interrupt logic if needed:
    state["human_feedback"]   = "approved"
    state["needs_human_input"] = False
    return state

def execute_tool(state: AgentState) -> AgentState:
    tool_func = TOOLS.get(state["tool_selected"])
    if not tool_func:
        state["tool_output"] = f"Error: Unknown tool '{state['tool_selected']}'"
    else:
        state["tool_output"] = tool_func(state["tool_input"])
    return state

def finalize_node(state: AgentState) -> AgentState:  # FIX 3: was referenced but never defined
    """Compose the final output from the tool result."""
    state["final_output"] = (
        f"Tool used : {state['tool_selected']}\n\n"
        f"{state['tool_output']}"
    )
    print("\n=== Final output ===")
    print(state["final_output"])
    return state


# ── Build graph ───────────────────────────────────────────────────────────────

builder = StateGraph(AgentState)

builder.add_node("master",       master_node)    # FIX 2: use renamed function
builder.add_node("human_check",  human_check)    # FIX 3: now defined above
builder.add_node("execute_tool", execute_tool)
builder.add_node("finalize",     finalize_node)  # FIX 3: now defined above

builder.add_edge(START,          "master")       # FIX 1: START now imported
builder.add_edge("master",       "human_check")  # FIX 4: missing edges added
builder.add_edge("human_check",  "execute_tool")
builder.add_edge("execute_tool", "finalize")
builder.add_edge("finalize",     END)

graph = builder.compile()                        # FIX 4: was missing entirely


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    result = graph.invoke({
        "user_input":       "Write a blog post about the benefits of meditation",
        "tool_selected":    None,
        "tool_input":       None,
        "tool_output":      None,
        "needs_human_input": False,
        "human_feedback":   None,
        "final_output":     None,
    })
    print(result["final_output"])