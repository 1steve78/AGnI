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

# ── File helpers (always needed) ──────────────────────────────────────────────
from seo_agent.utils.file_helpers import save_json, save_csv
from seo_agent.vector_db import search_vector_db, add_to_vector_db
from seo_agent.skills import SkillRouter, SkillStore
# NOTE: scraper imports are lazy (inside each tool function) to avoid
# loading Playwright/BS4 at startup and shave ~2s off cold-start time.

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
    tool_plan:         list           # list of tools to run, e.g. ["web_search", "seo"]
    tool_outputs:      dict           # {tool_name: output_text}
    tool_selected:     Optional[str]  # kept for UI forced-tool compatibility
    tool_input:        Optional[str]
    tool_output:       Optional[str]  # last tool output (backward compat)
    needs_human_input: bool
    human_feedback:    Optional[str]
    final_output:      Optional[str]
    token_usage:       dict           # {"input": int, "output": int, "total": int}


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
    from seo_agent.scraping import scrape_many   # lazy import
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
    from seo_agent.scraping import scrape_js_pages   # lazy import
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
    from seo_agent.scraping import scrape_products   # lazy import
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
skill_store = SkillStore(tools=TOOLS)
skill_router = SkillRouter(skill_store)

# ── Streaming helper (used by Streamlit for single-tool calls) ──────────────────

# Tools that can stream tokens directly from the LLM
_STREAMABLE_TOOLS = {"seo", "code", "research", "writing", "analysis", "general"}

_STREAM_PROMPTS = {
    "seo":      lambda t: f"Generate SEO-optimized content for:\n\n{t}\n\nFocus on keywords and structure for maximum search visibility.",
    "code":     lambda t: f"Generate well-documented code for:\n\n{t}",
    "research": lambda t: f"Research and provide insights on:\n\n{t}\n\nInclude statistics and references.",
    "writing":  lambda t: f"Generate high-quality written content for:\n\n{t}",
    "analysis": lambda t: f"Analyze the following and provide key insights:\n\n{t}\n\nIdentify patterns and highlight actionable takeaways.",
    "general":  lambda t: f"You are a helpful assistant. Respond naturally to:\n\n{t}",
}

_STREAM_LLMS = {
    "seo":      lambda: seo_llm,
    "code":     lambda: code_llm,
    "research": lambda: research_llm,
    "writing":  lambda: fast_llm,
    "analysis": lambda: fast_llm,
    "general":  lambda: fast_llm,
}


def stream_tool_output(tool_name: str, input_text: str):
    """
    Return a token-stream iterator for LLM-backed tools.
    Returns None for non-streamable tools (scraping, web_search, obsidian).
    Pass the return value straight to st.write_stream().
    """
    if tool_name not in _STREAMABLE_TOOLS:
        return None
    llm    = _STREAM_LLMS[tool_name]()
    prompt = _STREAM_PROMPTS[tool_name](input_text)
    return llm.stream(prompt)


# ── Parallel execution pool ─────────────────────────────────────────────────────
_tool_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)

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
    # ── Forced tool from UI: wrap in a single-item plan ──────────────────────
    if state.get("tool_selected") and state["tool_selected"] in TOOLS:
        state["tool_plan"]         = [state["tool_selected"]]
        state["tool_input"]        = state["tool_input"] or state["user_input"]
        state["needs_human_input"] = True
        return state

    # ── Adaptive skill route ─────────────────────────────────────────────────
    skill_store.record_input(state["user_input"])
    skill = skill_router.route(state["user_input"], {"chat_history": state.get("chat_history", [])})
    if skill:
        state["tool_plan"]         = [skill.name]
        state["tool_selected"]     = skill.name
        state["tool_input"]        = state["user_input"]
        state["needs_human_input"] = True
        return state

    # ── Obsidian fast-path ────────────────────────────────────────────────────
    if precheck_obsidian(state["user_input"]):
        state["tool_plan"]         = ["obsidian_search"]
        state["tool_selected"]     = "obsidian_search"
        state["tool_input"]        = state["user_input"]
        state["needs_human_input"] = True
        return state

    # ── LLM-based multi-tool planner ─────────────────────────────────────────
    history_text = ""
    for message in state.get("chat_history", [])[-6:]:
        role    = message.get("role", "").upper()
        content = message.get("content", "")
        history_text += f"{role}: {content}\n"

    response = master_model.invoke(
        f"""You are a task planner. Given the request, decide which tools to use and in what order.

Conversation so far:
{history_text}

New request: {state['user_input']}

Available tools:
- seo               : write SEO-optimized content
- code              : generate or explain code
- research          : in-depth analysis from model knowledge
- writing           : general writing tasks
- analysis          : analyse data or text
- web_search        : fetch recent/current information from the web
- general           : greetings, small talk, vague messages
- obsidian_search   : Obsidian vault, notes, finance, email, self-improvement logs
- static_scraping   : scrape plain HTML pages (needs URL)
- js_scraping       : scrape JS-rendered pages (needs URL)
- ecommerce_scraping: scrape product listings (needs URL)
- vector_insert     : save facts into semantic long-term memory
- vector_search     : recall facts from semantic long-term memory

Rules:
- For simple requests return ONE tool
- For complex requests return MULTIPLE tools in execution order (max 3)
- Use web_search FIRST if recent data is needed before writing
- Use obsidian_search for anything about notes, vault, finance, expenses, email, inbox, self-improvement
- Use vector_insert/vector_search for explicit memory save/recall
- Use general for hi/hello/how are you
- Output MUST be valid JSON: {{"tools": ["tool1", "tool2"]}}

Return ONLY the JSON, nothing else."""
    )

    # ── Parse the plan safely ─────────────────────────────────────────────────
    try:
        raw  = re.sub(r"```json|```", "", response.content).strip()
        plan = json.loads(raw).get("tools", [])
        plan = [t for t in plan if t in TOOLS][:3]   # validate & cap at 3
        if not plan:
            plan = ["general"]
    except Exception:
        plan = ["general"]

    state["tool_plan"]         = plan
    state["tool_selected"]     = plan[0]        # backward compat
    state["tool_input"]        = state["user_input"]
    state["needs_human_input"] = True
    return state


def human_check(state: AgentState) -> AgentState:
    plan = state.get("tool_plan") or [state.get("tool_selected", "?")]
    print(f"\n[human_check] Tool plan    : {' → '.join(plan)}")
    print(f"[human_check] Input preview: {(state.get('tool_input') or '')[:120]}")
    # Replace with LangGraph interrupt() for real human-in-the-loop
    state["human_feedback"]    = "approved"
    state["needs_human_input"] = False
    return state


def execute_tool(state: AgentState) -> AgentState:
    """Legacy single-tool executor — kept for safety; not used in main graph."""
    tool_func = TOOLS.get(state["tool_selected"])
    if not tool_func:
        state["tool_output"] = f"Error: unknown tool '{state['tool_selected']}'"
    else:
        try:
            state["tool_output"] = tool_func(state["tool_input"])
        except Exception as e:
            state["tool_output"] = f"Tool error: {e}"
    return state


def execute_tools(state: AgentState) -> AgentState:
    """
    Smart parallel executor:
    - Tools that MUST run first (web_search) execute sequentially.
    - All remaining independent tools run in parallel via ThreadPoolExecutor.
    - If only one tool in the plan, runs it directly (no overhead).
    """
    plan:   list = state.get("tool_plan") or []
    inp:    str  = state.get("tool_input") or state["user_input"]
    outputs: dict = {}

    # Tools that must complete before others (they produce context for the rest)
    MUST_RUN_FIRST = {"web_search"}

    # ── 1. Run sequential-first tools ──────────────────────────────────────────
    first_tools     = [t for t in plan if t in MUST_RUN_FIRST]
    remaining_tools = [t for t in plan if t not in MUST_RUN_FIRST]
    enriched_input  = inp

    for tool_name in first_tools:
        tool_func = TOOLS.get(tool_name)
        if not tool_func:
            outputs[tool_name] = f"Error: unknown tool '{tool_name}'"
            continue
        try:
            print(f"[execute_tools] Sequential: {tool_name}")
            result             = tool_func(inp)
            outputs[tool_name] = result
            # Enrich context for downstream parallel tools
            enriched_input = (
                f"Original request: {state['user_input']}\n\n"
                f"Web search results:\n{result[:2000]}\n\n"
                f"Now continue with the next task."
            )
        except Exception as e:
            outputs[tool_name] = f"Tool error in {tool_name}: {e}"

    # ── 2. Run remaining tools in parallel ───────────────────────────────────
    if remaining_tools:
        context = enriched_input  # snapshot; each thread reads, never writes

        def _run(tool_name: str) -> tuple[str, str]:
            tf = TOOLS.get(tool_name)
            if not tf:
                return tool_name, f"Error: unknown tool '{tool_name}'"
            try:
                print(f"[execute_tools] Parallel:   {tool_name}")
                return tool_name, tf(context)
            except Exception as e:
                return tool_name, f"Tool error in {tool_name}: {e}"

        futures = {
            _tool_executor.submit(_run, t): t for t in remaining_tools
        }
        for future in concurrent.futures.as_completed(futures):
            name, result = future.result()
            outputs[name] = result

    state["tool_outputs"] = outputs
    # Preserve insertion order for synthesise_node
    state["tool_output"]  = (outputs.get(plan[-1], "") if plan else "")
    return state


def synthesise_node(state: AgentState) -> AgentState:
    """
    Single tool  → clean up scraping noise; pass other tools straight through.
    Multiple tools → ask the LLM to merge all outputs into one cohesive answer.
    """
    outputs = state.get("tool_outputs") or {}
    plan    = state.get("tool_plan")    or [state.get("tool_selected", "")]

    # ── Single tool ───────────────────────────────────────────────────────────
    if len(plan) == 1:
        tool = plan[0]
        if tool in {"static_scraping", "js_scraping", "ecommerce_scraping"}:
            response = fast_llm.invoke(
                f"Summarise this scraped content clearly:\n\n{outputs.get(tool, '')[:3000]}"
            )
            state["final_output"] = response.content
        else:
            state["final_output"] = outputs.get(tool) or state.get("tool_output") or ""
        return state

    # ── Multiple tools — synthesise ───────────────────────────────────────────
    combined = ""
    for tool_name, output in outputs.items():
        combined += f"\n\n### {tool_name.upper()} OUTPUT ###\n{output[:1500]}"

    response = fast_llm.invoke(
        f"""The user asked: {state['user_input']}

Multiple tools produced these outputs:
{combined}

Synthesise everything into one clear, cohesive, well-structured final answer.
Do not mention the tool names. Just give the best possible response."""
    )
    state["final_output"] = response.content
    return state


def finalize_node(state: AgentState) -> AgentState:
    print("\n=== Agent output ===")
    _safe_print(state["final_output"])
    # Rough token estimate (1 token ≈ 4 chars)
    inp_tok = len(state["user_input"]) // 4
    out_tok = len(state.get("final_output") or "") // 4
    state["token_usage"] = {
        "input":  inp_tok,
        "output": out_tok,
        "total":  inp_tok + out_tok,
    }
    return state


# ── Build graph ───────────────────────────────────────────────────────────────
builder = StateGraph(AgentState)

builder.add_node("master",        master_node)
builder.add_node("human_check",   human_check)
builder.add_node("execute_tools", execute_tools)   # multi-tool sequential executor
builder.add_node("synthesise",    synthesise_node)  # merges outputs
builder.add_node("finalize",      finalize_node)

builder.add_edge(START,            "master")
builder.add_edge("master",         "human_check")
builder.add_edge("human_check",    "execute_tools")
builder.add_edge("execute_tools",  "synthesise")
builder.add_edge("synthesise",     "finalize")
builder.add_edge("finalize",       END)

memory = MemorySaver()
graph  = builder.compile(checkpointer=memory)


# ── Run ───────────────────────────────────────────────────────────────────────
INITIAL_STATE: AgentState = {
    "user_input":        "",
    "chat_history":      [],
    "tool_plan":         [],
    "tool_outputs":      {},
    "tool_selected":     None,
    "tool_input":        None,
    "tool_output":       None,
    "needs_human_input": False,
    "human_feedback":    None,
    "final_output":      None,
    "token_usage":       {},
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
