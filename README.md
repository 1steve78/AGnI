<div align="center">

![AGNI — Autonomous Generative Neural Intelligence](assets/agni_hero.png)

# AGNI
### Autonomous Generative Neural Intelligence

> *An elite multi-tool AI operations system built with LangGraph, NVIDIA NIM, and a premium terminal UI.*

[![Python](https://img.shields.io/badge/Python-3.11+-FF7A1A?style=flat-square&logo=python&logoColor=white)]()
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Tool-D9A441?style=flat-square)]()
[![TUI](https://img.shields.io/badge/Interface-Textual%20TUI-7B7B84?style=flat-square)]()

</div>

---

## Features

| Category | Capability |
|---|---|
| 🤖 Routing | LangGraph master node selects the best tool via LLM, or skips routing when you pin a tool manually |
| 📝 SEO | SEO-optimised content generation |
| 💻 Code | Code generation and explanation |
| 🔬 Research | In-depth research and fact synthesis |
| ✍️ Writing | General writing tasks |
| 📊 Analysis | Data and text analysis with actionable insights |
| 🌐 Web Search | Live web search via Tavily |
| 🗒️ Obsidian Notes | Read, search, create, and edit notes in your Obsidian vault via a local MCP server |
| 💸 Finance Tracker | Log expenses, analyse monthly spending, get savings tips (stored in vault) |
| 📧 Email Automation | Read inbox, draft replies, send emails, classify priority, manage follow-ups |
| 🧠 Self-Improve | Log agent successes/failures and generate improvement suggestions |
| 🕸️ Static Scraping | Scrape plain HTML pages with BeautifulSoup |
| ⚡ JS Scraping | Scrape JavaScript-rendered SPAs with Playwright |
| 🛒 E-commerce Scraping | Scrape product listings across multiple pages |
| 🧠 Vector Memory | Semantic long-term memory via ChromaDB (insert + search) |
| 💾 Chat Persistence | Conversation history saved in SQLite, resumable across sessions |

---

## Project Structure

```text
.
├── streamlit_chatbot.py       # Main Streamlit chat UI
├── streamlit_social.py        # Social-focused agent UI variant
├── seo_agent/
│   ├── agent.py               # LangGraph graph, tool registry, routing logic
│   ├── mcp_server.py          # Local MCP server (Obsidian, finance, email, self-improve)
│   ├── social_agent.py        # Social media specialised agent
│   ├── storage.py             # SQLite session + chat history helpers
│   ├── vector_db.py           # ChromaDB vector store helpers
│   ├── config.py              # Shared configuration
│   ├── scraping/              # Static, JS, and e-commerce scrapers
│   └── utils/                 # File helpers (JSON/CSV export)
├── output/                    # Scraped data exports (git-ignored)
├── chroma_db/                 # Local vector database (git-ignored)
├── chat_memory.db             # SQLite chat history (git-ignored)
├── .env                       # Your secrets (git-ignored)
├── .env.example               # Environment variable template
└── requirements.txt
```

---

## Requirements

- Python **3.11+**
- [NVIDIA API key](https://build.nvidia.com/) for all LLM-powered tools
- [Tavily API key](https://tavily.com/) for live web search
- Obsidian vault path (optional, for note tools)
- Gmail app password (optional, for email automation)

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Playwright browsers (required for JS scraping)
playwright install chromium

# 4. Copy and fill in environment variables
copy .env.example .env
```

### Environment Variables (`.env`)

```env
# ── Required ──────────────────────────────────────────────
NVIDIA_API_KEY=nvapi-...

# ── Optional model overrides (all default to NVIDIA_TEXT_MODEL) ──
NVIDIA_TEXT_MODEL=nvidia/nvidia-nemotron-nano-9b-v2
NVIDIA_MASTER_MODEL=
NVIDIA_SEO_MODEL=
NVIDIA_CODE_MODEL=
NVIDIA_RESEARCH_MODEL=
NVIDIA_FAST_MODEL=

# ── Web search ────────────────────────────────────────────
TAVILY_API_KEY=tvly-...

# ── Obsidian MCP server ───────────────────────────────────
OBSIDIAN_VAULT=C:/Users/YourName/obsidian-vault

# ── Email automation (Gmail recommended) ─────────────────
EMAIL_USER=you@gmail.com
EMAIL_PASS=your_app_password   # Use a Gmail App Password, not your main password
IMAP_HOST=imap.gmail.com
IMAP_PORT=993
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
```

---

## Run

```bash
streamlit run streamlit_chatbot.py
```

The app starts at **http://localhost:8501**.

---

## Using the Tool Selector

The chat UI includes a **tool picker bar** above the input box:

- **🤖 Auto** *(default)* — the agent reads your message and routes it to the best tool automatically using the LLM master node.
- **Any other tool** — clicking a tool pill locks the agent to that tool for every subsequent message. A blue banner confirms which tool is active.
- Click **🤖 Auto** again to return to automatic routing.

This lets you bypass routing entirely when you know exactly what you want (e.g., always use `💻 Code` for a coding session).

---

## Chat Sessions

- Sessions are stored in `chat_memory.db` (SQLite).
- Past sessions appear in the sidebar; click a date to resume.
- Use **New Chat** to start a fresh session.
- Use **Del** next to a session to remove it.

---

## Obsidian MCP Server

The MCP server (`seo_agent/mcp_server.py`) runs as a subprocess and exposes these tools to the agent:

| Tool | Description |
|---|---|
| `list_notes` | List all `.md` files in the vault |
| `read_note` | Read a note by path |
| `search_notes` | Full-text search across all notes |
| `create_note` | Create a new note |
| `edit_note` | Append to or replace a note |
| `finance_tracker` | Log/view expenses, analyze spending, savings tips |
| `self_improve` | Log and review agent failures/successes |
| `email_automation` | Read inbox, draft/send emails, follow-up reminders |

---

## Scraping

Scraped data is saved to the `output/` directory:

| Tool | Output file |
|---|---|
| Static scraping | `output/static_results.json` |
| JS scraping | `output/js_results.json` |
| E-commerce scraping | `output/products.csv` |

Include a URL in your message and the agent will scrape it. For e-commerce, you can say *"scrape 3 pages"* to control depth.

---

## Vector Memory

The agent can store and retrieve facts semantically across sessions:

- **Vector Insert** — *"Remember that my target keyword is 'AI agents'"*
- **Vector Search** — *"What do you remember about my keywords?"*

Data is stored locally in `chroma_db/` using ChromaDB with sentence-transformer embeddings.

---

## Git Ignore

The following are excluded from version control:

```
.env
venv/
output/
chroma_db/
chat_memory.db
*.log
__pycache__/
```

---

## Push to GitHub

```bash
git add .
git commit -m "feat: initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

Or with GitHub CLI:

```bash
gh repo create YOUR_REPO --public --source . --remote origin --push
```
