import asyncio
import concurrent.futures
import json
import os, re
import sys
import uuid
from typing import Optional, TypedDict
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.graph import END, START, StateGraph
from mcp.client.session import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters
from tavily import TavilyClient
from langgraph.checkpoint.memory import MemorySaver

# ── Import your scraper modules ───────────────────────────────────────────────
from seo_agent.scraping import scrape_many, scrape_js_pages, scrape_products
from seo_agent.utils.file_helpers import save_json, save_csv
from seo_agent.vector_db import search_vector_db, add_to_vector_db

load_dotenv()

# ── Models ────────────────────────────────────────────────────────────────────
DEFAULT_TEXT_MODEL = os.getenv(
    "NVIDIA_TEXT_MODEL", "nvidia/nvidia-nemotron-nano-9b-v2"
)

MASTER_MODEL = os.getenv("NVIDIA_MASTER_MODEL", DEFAULT_TEXT_MODEL)
SEO_MODEL = os.getenv("NVIDIA_SEO_MODEL", DEFAULT_TEXT_MODEL)
CODE_MODEL = os.getenv("NVIDIA_CODE_MODEL", DEFAULT_TEXT_MODEL)
RESEARCH_MODEL = os.getenv("NVIDIA_RESEARCH_MODEL", DEFAULT_TEXT_MODEL)
FAST_MODEL = os.getenv("NVIDIA_FAST_MODEL", DEFAULT_TEXT_MODEL)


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
        max_tokens=2048,
    )


def _safe_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"))


master_model = _build_llm(MASTER_MODEL)
seo_llm      = _build_llm(SEO_MODEL)
code_llm     = _build_llm(CODE_MODEL)
research_llm = _build_llm(RESEARCH_MODEL)
fast_llm     = _build_llm(FAST_MODEL)


# ── State ─────────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    user_input:        str
    chat_history:      list
    tool_selected:     Optional[str]
    tool_input:        Optional[str]
    tool_output:       Optional[str]
    needs_human_input: bool
    human_feedback:    Optional[str]
    final_output:      Optional[str]


# ── LLM-based tools ───────────────────────────────────────────────────────────
def seo_tool(input_text: str) -> str:
    return seo_llm.invoke(
        f"Generate SEO-optimized content for:\n\n{input_text}\n\n"
        "Focus on keywords and structure for maximum search visibility."
    ).content

def code_tool(input_text: str) -> str:
    return code_llm.invoke(
        f"Generate well-documented code for:\n\n{input_text}"
    ).content

def research_tool(input_text: str) -> str:
    return research_llm.invoke(
        f"Research and provide insights on:\n\n{input_text}\n\n"
        "Include statistics and references."
    ).content

def writing_tool(input_text: str) -> str:
    return fast_llm.invoke(
        f"Generate high-quality written content for:\n\n{input_text}"
    ).content

def analysis_tool(input_text: str) -> str:
    return fast_llm.invoke(
        f"Analyze the following and provide key insights:\n\n{input_text}\n\n"
        "Identify patterns and highlight actionable takeaways."
    ).content


# ── Scraping tools ────────────────────────────────────────────────────────────

async def call_mcp_tool(tool_name: str, args: dict) -> str:
    params = StdioServerParameters(command=sys.executable, args=["-m", "seo_agent.mcp_server"])
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, args)
            return result.content[0].text


async def smart_obsidian(input_text: str) -> str:
    response = fast_llm.invoke(
        f"""You are an Obsidian vault assistant. Based on the user request,
decide which tool to call and extract the arguments.

User request: {input_text}

Available tools:
- search_notes : args: {{"query": "...", "max_results": 10}}
- read_note    : args: {{"path": "..."}}
- create_note  : args: {{"path": "...", "content": "..."}}
- edit_note    : args: {{"path": "...", "content": "...", "mode": "append" or "replace"}}
- finance_tracker : args: {{"action": "add_expense"|"list_expenses"|"analyze"|"savings_tips", "amount": 100, "category": "food", "description": "pizza", "date": "YYYY-MM-DD", "month": "YYYY-MM"}}
- self_improve : args: {{"action": "log_failure"|"log_success"|"review"|"suggest_improvements"|"clear_log", "task": "...", "outcome": "...", "context": "...", "fix_applied": "..."}}
- email_automation : args: {{"action": "read_inbox"|"draft_reply"|"send_email"|"classify_priority"|"add_followup"|"list_followups", "limit": 10, "to": "...", "subject": "...", "body": "...", "original_email": "...", "tone": "formal", "followup_note": "...", "followup_date": "YYYY-MM-DD"}}

Respond ONLY with valid JSON like:
{{"tool": "create_note", "args": {{"path": "Ideas/MCP-thoughts", "content": "..."}}}}

No explanation. No markdown. Just JSON."""
    )

    raw = re.sub(r"```json|```", "", response.content).strip()
    parsed = json.loads(raw)
    return await call_mcp_tool(parsed["tool"], parsed["args"])


def obsidian_tool(input_text: str) -> str:
    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None and loop.is_running():
            with concurrent.futures.ThreadPoolExecutor() as pool:
                def _run_in_new_loop():
                    new_loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(new_loop)
                    return new_loop.run_until_complete(smart_obsidian(input_text))
                future = pool.submit(_run_in_new_loop)
                return future.result()
        else:
            return asyncio.run(smart_obsidian(input_text))
    except Exception as exc:
        return f"Obsidian error: {exc}"


def general_tool(input_text: str) -> str:
    return fast_llm.invoke(
        f"You are a helpful assistant. Respond naturally to:\n\n{input_text}"
    ).content


def _build_tavily_client() -> TavilyClient:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing TAVILY_API_KEY. Add it to your .env file to use web search."
        )
    return TavilyClient(api_key=api_key)


def web_search_tool(input_text: str) -> str:
    try:
        results = _build_tavily_client().search(
            query=input_text,
            search_depth="advanced",
            max_results=5,
            include_answer=True,
        )

        context = ""
        for result in results.get("results", []):
            url = result.get("url", "")
            title = result.get("title", "")
            content = result.get("content", "")
            context += (
                f"\n\nSource: {url}\n"
                f"Title: {title}\n"
                f"Content: {content[:500]}"
            )

        prompt = f"""Using the following recent web search results, answer this question:

Question: {input_text}

Tavily Summary: {results.get("answer", "")}

Sources:
{context}

Give a clear, up-to-date, well-structured answer. Mention sources where relevant."""

        return fast_llm.invoke(prompt).content
    except Exception as e:
        return f"Web search failed: {e}"


def vector_insert_tool(input_text: str) -> str:
    """Inserts important facts or context into the vector memory database."""
    try:
        # We save it with a randomly generated UUID
        add_to_vector_db(
            texts=[input_text], 
            metadatas=[{"source": "agent_memory"}], 
            ids=[str(uuid.uuid4())]
        )
        return f"Successfully saved to Vector Memory: {input_text}"
    except Exception as e:
        return f"Failed to save to vector db: {e}"


def vector_search_tool(input_text: str) -> str:
    """Searches the vector memory database for relevant semantic documents."""
    try:
        results = search_vector_db(input_text, n_results=3)
        if not results:
            return "No relevant memories found in the vector database."
        
        output = "Found the following memories/documents:\n"
        for r in results:
            output += f"- {r['document']} (Score: {r['distance']})\n"
        return output
    except Exception as e:
        return f"Vector search failed: {e}"


def _extract_urls(text: str) -> list[str]:
    """Pull all URLs out of the user's input text."""
    return re.findall(r"https?://[^\s,]+", text)

def _trim(text: str, limit: int = 4000) -> str:
    """Keep output within LLM context limits."""
    return text[:limit] + "\n...[trimmed]" if len(text) > limit else text


def static_scraping_tool(input_text: str) -> str:
    """
    Scrapes one or more static (plain HTML) URLs found in input_text.
    Falls back to a demo URL if none provided.
    Saves raw results to output/static_results.json and returns
    a trimmed text summary for the LLM.
    """
    urls = _extract_urls(input_text) or ["https://news.ycombinator.com"]
    results = scrape_many(urls)
    save_json(results, "static_results.json")

    summary = ""
    for r in results:
        summary += f"\n\n## {r['url']}\nTitle: {r['title']}\n"
        summary += "\n".join(r["paragraphs"][:10])   # first 10 paragraphs

    return _trim(summary)


def js_scraping_tool(input_text: str) -> str:
    """
    Scrapes JS-rendered pages (React/Vue SPAs) found in input_text.
    Saves raw results to output/js_results.json.
    """
    urls = _extract_urls(input_text) or ["https://quotes.toscrape.com/js/"]
    results = scrape_js_pages(urls)
    save_json(results, "js_results.json")

    summary = ""
    for r in results:
        summary += f"\n\n## {r['url']}\nTitle: {r['title']}\n"
        summary += "\n".join(r["paragraphs"][:10])

    return _trim(summary)


def ecommerce_scraping_tool(input_text: str) -> str:
    """
    Scrapes product listings from an e-commerce page URL in input_text.
    Saves results to output/products.csv and returns a plain-text summary.
    """
    urls = _extract_urls(input_text)
    base_url = urls[0] if urls else "https://books.toscrape.com/catalogue"

    # Parse optional page count from input, e.g. "scrape 5 pages"
    page_match = re.search(r"(\d+)\s*page", input_text, re.IGNORECASE)
    pages = int(page_match.group(1)) if page_match else 2

    products = scrape_products(base_url, pages=pages)
    save_csv(products, "products.csv")

    if not products:
        return "No products found. Check the URL and CSS selectors."

    lines = [f"{p['name']} | {p['price']} | rating: {p['rating']}" for p in products[:20]]
    return f"Scraped {len(products)} products:\n\n" + "\n".join(lines)


# ── Tool registry ─────────────────────────────────────────────────────────────
TOOLS = {
    "obsidian_search":    obsidian_tool,
    "seo":                seo_tool,
    "code":               code_tool,
    "research":           research_tool,
    "writing":            writing_tool,
    "analysis":           analysis_tool,
    "web_search":         web_search_tool,
    "general":            general_tool,
    "static_scraping":    static_scraping_tool,
    "js_scraping":        js_scraping_tool,
    "ecommerce_scraping": ecommerce_scraping_tool,
    "vector_insert":      vector_insert_tool,
    "vector_search":      vector_search_tool,
}


OBSIDIAN_KEYWORDS = [
    "obsidian",
    "my vault",
    "my notes",
    "my note",
    "save this",
    "remember this",
    "note this",
    "store this",
    "create a note",
    "add a note",
    "read note",
    "edit note",
    "append to",
    "add to my",
    "i wrote",
    "projects/",
    "ideas/",
    "daily/",
    ".md",
    "expense",
    "expenses",
    "spend",
    "spent",
    "finance",
    "savings",
    "budget",
    "email",
    "inbox",
    "send an email",
    "reply to email",
    "follow-up",
    "log failure",
    "log success",
    "improve agent",
    "review logs"
]


def precheck_obsidian(text: str) -> bool:
    lower = text.lower()
    return any(keyword in lower for keyword in OBSIDIAN_KEYWORDS)


# ── Graph nodes ───────────────────────────────────────────────────────────────

def master_node(state: AgentState) -> AgentState:
    # If the user pinned a specific tool from the UI, skip LLM routing
    if state.get("tool_selected") and state["tool_selected"] in TOOLS:
        state["tool_input"]        = state["tool_input"] or state["user_input"]
        state["needs_human_input"] = True
        return state

    if precheck_obsidian(state["user_input"]):
        state["tool_selected"] = "obsidian_search"
        state["tool_input"] = state["user_input"]
        state["needs_human_input"] = True
        return state

    history_text = ""
    for message in state.get("chat_history", [])[-6:]:
        role = message.get("role", "").upper()
        content = message.get("content", "")
        history_text += f"{role}: {content}\n"

    response = master_model.invoke(
        f"""You are a task router. Here is the conversation so far:

{history_text}

New request: {state['user_input']}

Available tools:
- obsidian_search   : handle Obsidian vault AND finance tracking, email automation, self-improvement logs
- seo               : write SEO-optimized content
- code              : generate or explain code
- research          : gather facts and in-depth analysis from model knowledge
- writing           : general writing tasks
- analysis          : analyse data or text
- web_search        : search the web for recent or current information, news, prices, events
- general           : greetings, small talk, simple generic questions, anything that does not fit above
- static_scraping   : scrape plain HTML websites (provide URL)
- js_scraping       : scrape JavaScript-rendered websites (provide URL)
- ecommerce_scraping: scrape product listings (provide URL + optional page count)
- vector_insert     : save important facts, context, or instructions into semantic long-term memory
- vector_search     : search the semantic long-term memory for previously saved facts or context

Rules:
- Use obsidian_search when the user mentions notes, vault, finance, expenses, budget, emails, inbox, or agent self-improvement logging
- Use vector_insert to explicitly memorize facts the user wants you to remember.
- Use vector_search when the user asks you to recall something from memory or past context.
- Use web_search when the user asks about anything recent, current, latest, live, today, news, prices, or time-sensitive
- Use general for hi, hello, how are you, what can you do, or vague messages
Reply with ONLY the tool name, nothing else."""
    )

    tool = response.content.strip().lower()
    if tool == "obsidian":
        tool = "obsidian_search"
    if tool not in TOOLS:
        tool = "general"

    state["tool_selected"]     = tool
    state["tool_input"]        = state["user_input"]
    state["needs_human_input"] = True
    return state


def human_check(state: AgentState) -> AgentState:
    print(f"\n[human_check] Tool selected : {state['tool_selected']}")
    print(f"[human_check] Input preview : {state['tool_input'][:120]}")
    # Replace with LangGraph interrupt() for real human-in-the-loop
    state["human_feedback"]    = "approved"
    state["needs_human_input"] = False
    return state


def execute_tool(state: AgentState) -> AgentState:
    tool_func = TOOLS.get(state["tool_selected"])
    if not tool_func:
        state["tool_output"] = f"Error: unknown tool '{state['tool_selected']}'"
    else:
        try:
            state["tool_output"] = tool_func(state["tool_input"])
        except Exception as e:
            state["tool_output"] = f"Tool error: {e}"
    return state


def summarise_node(state: AgentState) -> AgentState:
    """
    For scraping tools, pass the raw scraped text back through an LLM
    so the final answer is readable prose, not a data dump.
    """
    scraping_tools = {"static_scraping", "js_scraping", "ecommerce_scraping"}

    if state["tool_selected"] in scraping_tools:
        response = fast_llm.invoke(
            f"Summarise the following scraped content clearly and concisely:\n\n"
            f"{state['tool_output'][:3000]}"
        )
        state["final_output"] = response.content
    else:
        state["final_output"] = state["tool_output"]

    return state


def finalize_node(state: AgentState) -> AgentState:
    print("\n=== Agent output ===")
    _safe_print(state["final_output"])
    return state


# ── Build graph ───────────────────────────────────────────────────────────────
builder = StateGraph(AgentState)

builder.add_node("master",       master_node)
builder.add_node("human_check",  human_check)
builder.add_node("execute_tool", execute_tool)
builder.add_node("summarise",    summarise_node)
builder.add_node("finalize",     finalize_node)

builder.add_edge(START,          "master")
builder.add_edge("master",       "human_check")
builder.add_edge("human_check",  "execute_tool")
builder.add_edge("execute_tool", "summarise")
builder.add_edge("summarise",    "finalize")
builder.add_edge("finalize",     END)

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


# ── Run ───────────────────────────────────────────────────────────────────────
INITIAL_STATE: AgentState = {
    "user_input":        "",
    "chat_history":      [],
    "tool_selected":     None,
    "tool_input":        None,
    "tool_output":       None,
    "needs_human_input": False,
    "human_feedback":    None,
    "final_output":      None,
}

if __name__ == "__main__":
    examples = [
        "Scrape https://news.ycombinator.com and give me the top stories",
        "Scrape product listings from https://books.toscrape.com/catalogue for 2 pages",
        "Scrape the JS page https://quotes.toscrape.com/js/ and summarise the quotes",
        "Write a blog post about the future of AI agents",
        "Write Python code for a binary search tree",
    ]

    for user_input in examples:
        print(f"\n{'='*60}")
        print(f"Input: {user_input}")
        state = {**INITIAL_STATE, "user_input": user_input}
        result = graph.invoke(state)
