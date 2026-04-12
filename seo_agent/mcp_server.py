"""
Obsidian MCP Server — Enhanced Edition
A local MCP server that lets Claude read, search, create, and edit notes
in your Obsidian vault.

New tools added:
  • finance_tracker   — log/analyze expenses and get savings suggestions
  • self_improve      — log agent failures and suggest workflow improvements
  • email_automation  — read, draft, send emails with priority + follow-up
"""

import os
import json
import glob
import asyncio
import smtplib
import imaplib
import email as email_lib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────
DEFAULT_VAULT = os.path.expanduser("~/obsidian-vault")
VAULT_PATH    = Path(os.environ.get("OBSIDIAN_VAULT", DEFAULT_VAULT))

# Finance tracker — stored as a JSON file inside the vault
FINANCE_FILE  = VAULT_PATH / ".mcp_finance.json"

# Self-improve agent log
AGENT_LOG_FILE = VAULT_PATH / ".mcp_agent_log.json"

# Email config (set via env vars or .env)
EMAIL_USER    = os.environ.get("EMAIL_USER", "")
EMAIL_PASS    = os.environ.get("EMAIL_PASS", "")
IMAP_HOST     = os.environ.get("IMAP_HOST", "imap.gmail.com")
IMAP_PORT     = int(os.environ.get("IMAP_PORT", 993))
SMTP_HOST     = os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT     = int(os.environ.get("SMTP_PORT", 587))

app = Server("obsidian-mcp")


# ── Helpers ───────────────────────────────────────────────────────────────────

def resolve_note_path(name: str) -> Path:
    if not name.endswith(".md"):
        name += ".md"
    path = VAULT_PATH / name
    path.resolve().relative_to(VAULT_PATH.resolve())
    return path


def all_markdown_files() -> list[Path]:
    return [Path(p) for p in glob.glob(str(VAULT_PATH / "**" / "*.md"), recursive=True)]


def load_json_file(fp: Path, default):
    if fp.exists():
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def save_json_file(fp: Path, data) -> None:
    fp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ── Tool Definitions ──────────────────────────────────────────────────────────

@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        # ── Original tools ────────────────────────────────────────────────────
        Tool(
            name="list_notes",
            description=(
                "List all Markdown notes in the Obsidian vault. "
                "Optionally filter to a subfolder."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "subfolder": {
                        "type": "string",
                        "description": "Optional subfolder to restrict listing (e.g. 'Projects')",
                    }
                },
            },
        ),
        Tool(
            name="read_note",
            description="Read the full contents of a note by its path relative to the vault root.",
            inputSchema={
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the note, e.g. 'Daily/2025-01-01'",
                    }
                },
            },
        ),
        Tool(
            name="search_notes",
            description="Full-text search across all notes. Returns matching file paths and lines.",
            inputSchema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "description": "Text to search for (case-insensitive)"},
                    "max_results": {"type": "integer", "default": 10},
                },
            },
        ),
        Tool(
            name="create_note",
            description="Create a new note. Fails if it already exists unless overwrite=true.",
            inputSchema={
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path":      {"type": "string"},
                    "content":   {"type": "string"},
                    "overwrite": {"type": "boolean", "default": False},
                },
            },
        ),
        Tool(
            name="edit_note",
            description="Edit an existing note — replace its content or append to it.",
            inputSchema={
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path":    {"type": "string"},
                    "content": {"type": "string"},
                    "mode":    {"type": "string", "enum": ["replace", "append"], "default": "replace"},
                },
            },
        ),

        # ── 💸 Finance Tracker ────────────────────────────────────────────────
        Tool(
            name="finance_tracker",
            description=(
                "Track personal expenses, analyze spending patterns, and get savings suggestions. "
                "Actions: 'add_expense', 'list_expenses', 'analyze', 'savings_tips'."
            ),
            inputSchema={
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add_expense", "list_expenses", "analyze", "savings_tips"],
                        "description": "What to do.",
                    },
                    "amount": {
                        "type": "number",
                        "description": "Expense amount (required for add_expense).",
                    },
                    "category": {
                        "type": "string",
                        "description": (
                            "Expense category, e.g. food, transport, entertainment, utilities, "
                            "health, shopping, education, other. Required for add_expense."
                        ),
                    },
                    "description": {
                        "type": "string",
                        "description": "Short description of the expense.",
                    },
                    "date": {
                        "type": "string",
                        "description": "Date as YYYY-MM-DD. Defaults to today.",
                    },
                    "month": {
                        "type": "string",
                        "description": "Filter by month YYYY-MM for list/analyze (optional).",
                    },
                },
            },
        ),

        # ── 🧠 Self-Improving Agent ───────────────────────────────────────────
        Tool(
            name="self_improve",
            description=(
                "Log agent failures or inefficiencies, review logs to identify patterns, "
                "and get actionable suggestions for improving prompts or workflows. "
                "Actions: 'log_failure', 'log_success', 'review', 'suggest_improvements', 'clear_log'."
            ),
            inputSchema={
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["log_failure", "log_success", "review", "suggest_improvements", "clear_log"],
                    },
                    "task": {
                        "type": "string",
                        "description": "The task that was attempted.",
                    },
                    "outcome": {
                        "type": "string",
                        "description": "What happened (error message, unexpected result, etc.).",
                    },
                    "context": {
                        "type": "string",
                        "description": "Any extra context — tool used, prompt snippet, environment, etc.",
                    },
                    "fix_applied": {
                        "type": "string",
                        "description": "For log_success: what fix was applied that worked.",
                    },
                },
            },
        ),

        # ── 📧 Email Automation ───────────────────────────────────────────────
        Tool(
            name="email_automation",
            description=(
                "Read emails from your inbox, draft replies, send emails, classify priority, "
                "and manage follow-up reminders. "
                "Actions: 'read_inbox', 'draft_reply', 'send_email', 'classify_priority', 'add_followup', 'list_followups'."
            ),
            inputSchema={
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "read_inbox",
                            "draft_reply",
                            "send_email",
                            "classify_priority",
                            "add_followup",
                            "list_followups",
                        ],
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Number of emails to fetch for read_inbox (default 10).",
                        "default": 10,
                    },
                    "to": {"type": "string", "description": "Recipient email address."},
                    "subject": {"type": "string", "description": "Email subject."},
                    "body": {"type": "string", "description": "Email body (plain text or markdown)."},
                    "original_email": {
                        "type": "string",
                        "description": "Paste the original email text for draft_reply or classify_priority.",
                    },
                    "tone": {
                        "type": "string",
                        "enum": ["formal", "friendly", "brief"],
                        "description": "Tone for draft_reply.",
                        "default": "formal",
                    },
                    "followup_note": {
                        "type": "string",
                        "description": "Note to store with the follow-up reminder.",
                    },
                    "followup_date": {
                        "type": "string",
                        "description": "Follow-up date YYYY-MM-DD.",
                    },
                },
            },
        ),
    ]


# ── Tool Handlers ─────────────────────────────────────────────────────────────

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:

    # ── list_notes ────────────────────────────────────────────────────────────
    if name == "list_notes":
        subfolder = arguments.get("subfolder", "")
        base = VAULT_PATH / subfolder if subfolder else VAULT_PATH
        files = [Path(p) for p in glob.glob(str(base / "**" / "*.md"), recursive=True)]
        if not files:
            return [TextContent(type="text", text="No notes found.")]
        rel_paths = sorted(str(f.relative_to(VAULT_PATH)) for f in files)
        return [TextContent(type="text", text="\n".join(rel_paths))]

    # ── read_note ─────────────────────────────────────────────────────────────
    elif name == "read_note":
        path = resolve_note_path(arguments["path"])
        if not path.exists():
            return [TextContent(type="text", text=f"Error: Note not found at '{path.relative_to(VAULT_PATH)}'")]
        return [TextContent(type="text", text=path.read_text(encoding="utf-8"))]

    # ── search_notes ──────────────────────────────────────────────────────────
    elif name == "search_notes":
        query = arguments["query"].lower()
        max_results = int(arguments.get("max_results", 10))
        results = []
        for md_file in all_markdown_files():
            try:
                lines = md_file.read_text(encoding="utf-8").splitlines()
            except Exception:
                continue
            matched = [f"  L{i+1}: {l.strip()}" for i, l in enumerate(lines) if query in l.lower()]
            if matched:
                results.append(f"### {md_file.relative_to(VAULT_PATH)}\n" + "\n".join(matched[:5]))
            if len(results) >= max_results:
                break
        if not results:
            return [TextContent(type="text", text=f"No notes matched '{arguments['query']}'.")]
        return [TextContent(type="text", text=f"Found {len(results)} note(s):\n\n" + "\n\n".join(results))]

    # ── create_note ───────────────────────────────────────────────────────────
    elif name == "create_note":
        path = resolve_note_path(arguments["path"])
        overwrite = arguments.get("overwrite", False)
        if path.exists() and not overwrite:
            return [TextContent(type="text", text=f"Error: Note already exists. Use overwrite=true to replace.")]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(arguments["content"], encoding="utf-8")
        return [TextContent(type="text", text=f"Created note: {path.relative_to(VAULT_PATH)}")]

    # ── edit_note ─────────────────────────────────────────────────────────────
    elif name == "edit_note":
        path = resolve_note_path(arguments["path"])
        if not path.exists():
            return [TextContent(type="text", text=f"Error: Note not found.")]
        mode = arguments.get("mode", "replace")
        if mode == "append":
            existing = path.read_text(encoding="utf-8")
            path.write_text(existing + "\n" + arguments["content"], encoding="utf-8")
            return [TextContent(type="text", text=f"Appended to note: {path.relative_to(VAULT_PATH)}")]
        else:
            path.write_text(arguments["content"], encoding="utf-8")
            return [TextContent(type="text", text=f"Replaced content of note: {path.relative_to(VAULT_PATH)}")]

    # ── 💸 finance_tracker ────────────────────────────────────────────────────
    elif name == "finance_tracker":
        action = arguments["action"]
        data   = load_json_file(FINANCE_FILE, {"expenses": []})

        if action == "add_expense":
            amount   = arguments.get("amount")
            category = arguments.get("category", "other").lower()
            desc     = arguments.get("description", "")
            date_str = arguments.get("date", datetime.today().strftime("%Y-%m-%d"))
            if amount is None:
                return [TextContent(type="text", text="Error: 'amount' is required for add_expense.")]
            entry = {
                "id":          len(data["expenses"]) + 1,
                "date":        date_str,
                "amount":      round(float(amount), 2),
                "category":    category,
                "description": desc,
            }
            data["expenses"].append(entry)
            save_json_file(FINANCE_FILE, data)
            return [TextContent(type="text", text=f"✅ Logged expense #{entry['id']}: ₹{amount:.2f} [{category}] — {desc} on {date_str}")]

        elif action == "list_expenses":
            month  = arguments.get("month", "")
            items  = data["expenses"]
            if month:
                items = [e for e in items if e["date"].startswith(month)]
            if not items:
                return [TextContent(type="text", text="No expenses found.")]
            lines = [f"ID  | Date       | Amount  | Category      | Description"]
            lines.append("-" * 65)
            for e in items:
                lines.append(f"{e['id']:<4}| {e['date']} | ₹{e['amount']:<7.2f}| {e['category']:<14}| {e['description']}")
            total = sum(e["amount"] for e in items)
            lines.append("-" * 65)
            lines.append(f"Total: ₹{total:.2f}  ({len(items)} entries)")
            return [TextContent(type="text", text="\n".join(lines))]

        elif action == "analyze":
            month = arguments.get("month", datetime.today().strftime("%Y-%m"))
            items = [e for e in data["expenses"] if e["date"].startswith(month)]
            if not items:
                return [TextContent(type="text", text=f"No expenses recorded for {month}.")]
            by_cat: dict = defaultdict(float)
            for e in items:
                by_cat[e["category"]] += e["amount"]
            total  = sum(by_cat.values())
            lines  = [f"📊 Spending Analysis — {month}", f"Total: ₹{total:.2f}", ""]
            sorted_cats = sorted(by_cat.items(), key=lambda x: -x[1])
            for cat, amt in sorted_cats:
                pct = (amt / total * 100) if total else 0
                bar = "█" * int(pct / 5)
                lines.append(f"  {cat:<14} ₹{amt:<8.2f} {pct:5.1f}%  {bar}")
            return [TextContent(type="text", text="\n".join(lines))]

        elif action == "savings_tips":
            month = arguments.get("month", datetime.today().strftime("%Y-%m"))
            items = [e for e in data["expenses"] if e["date"].startswith(month)]
            by_cat: dict = defaultdict(float)
            for e in items:
                by_cat[e["category"]] += e["amount"]
            tips  = ["💡 Savings Suggestions based on your spending:\n"]
            thresholds = {
                "food":          (3000, "Consider meal-prepping at home to cut food costs."),
                "entertainment": (1500, "Look for free or low-cost entertainment alternatives."),
                "shopping":      (2000, "Try a 24-hour rule before making non-essential purchases."),
                "transport":     (1500, "Explore monthly transit passes or carpooling."),
                "utilities":     (1000, "Review subscriptions — cancel ones you rarely use."),
            }
            found = False
            for cat, (limit, tip) in thresholds.items():
                if by_cat.get(cat, 0) > limit:
                    tips.append(f"  🔸 {cat.capitalize()} (₹{by_cat[cat]:.2f}): {tip}")
                    found = True
            if not found:
                tips.append("  ✅ Great job! Your spending looks balanced this month.")
            tips.append("\n📌 General tips:")
            tips.append("  • Aim to save at least 20% of income (50/30/20 rule).")
            tips.append("  • Build a 3–6 month emergency fund before investing.")
            tips.append("  • Review and log expenses weekly to stay on track.")
            return [TextContent(type="text", text="\n".join(tips))]

        return [TextContent(type="text", text=f"Unknown finance action: {action}")]

    # ── 🧠 self_improve ───────────────────────────────────────────────────────
    elif name == "self_improve":
        action = arguments["action"]
        log    = load_json_file(AGENT_LOG_FILE, {"entries": []})

        if action in ("log_failure", "log_success"):
            entry = {
                "id":          len(log["entries"]) + 1,
                "timestamp":   datetime.now().isoformat(timespec="seconds"),
                "type":        "failure" if action == "log_failure" else "success",
                "task":        arguments.get("task", ""),
                "outcome":     arguments.get("outcome", ""),
                "context":     arguments.get("context", ""),
                "fix_applied": arguments.get("fix_applied", ""),
            }
            log["entries"].append(entry)
            save_json_file(AGENT_LOG_FILE, log)
            emoji = "❌" if action == "log_failure" else "✅"
            return [TextContent(type="text", text=f"{emoji} Logged {entry['type']} #{entry['id']}: {entry['task']}")]

        elif action == "review":
            entries = log["entries"]
            if not entries:
                return [TextContent(type="text", text="No log entries yet. Start using 'log_failure' and 'log_success'.")]
            failures = [e for e in entries if e["type"] == "failure"]
            successes = [e for e in entries if e["type"] == "success"]
            lines = [f"🧠 Agent Self-Improvement Log — {len(entries)} total entries",
                     f"   Failures: {len(failures)}  |  Successes: {len(successes)}\n"]
            lines.append("Recent entries:")
            for e in entries[-10:]:
                tag = "❌" if e["type"] == "failure" else "✅"
                lines.append(f"  {tag} [{e['timestamp']}] #{e['id']} — {e['task']}")
                if e["outcome"]:
                    lines.append(f"       Outcome: {e['outcome']}")
                if e["fix_applied"]:
                    lines.append(f"       Fix: {e['fix_applied']}")
            return [TextContent(type="text", text="\n".join(lines))]

        elif action == "suggest_improvements":
            failures = [e for e in log["entries"] if e["type"] == "failure"]
            if not failures:
                return [TextContent(type="text", text="No failures logged yet — nothing to improve from!")]
            # Group failures by keyword patterns in task names
            task_freq: dict = defaultdict(int)
            for f in failures:
                key = f["task"].lower().split()[0] if f["task"] else "unknown"
                task_freq[key] += 1
            top = sorted(task_freq.items(), key=lambda x: -x[1])[:5]
            lines = ["🛠️  Suggested Improvements (based on failure patterns):\n"]
            for task_key, count in top:
                lines.append(f"  • '{task_key}' failed {count}x — consider:")
                lines.append(f"      - Add explicit validation / error-handling for this task type.")
                lines.append(f"      - Break the task into smaller subtasks.")
                lines.append(f"      - Review and tighten the prompt for '{task_key}' workflows.")
            lines.append("\n📋 General Run→Review→Fix advice:")
            lines.append("  1. After every 5 failures, review patterns with 'review'.")
            lines.append("  2. Document working fixes with 'log_success' + fix_applied.")
            lines.append("  3. Update your prompt templates based on recurring failure contexts.")
            return [TextContent(type="text", text="\n".join(lines))]

        elif action == "clear_log":
            save_json_file(AGENT_LOG_FILE, {"entries": []})
            return [TextContent(type="text", text="🗑️ Agent log cleared.")]

        return [TextContent(type="text", text=f"Unknown self_improve action: {action}")]

    # ── 📧 email_automation ───────────────────────────────────────────────────
    elif name == "email_automation":
        action = arguments["action"]

        # follow-up reminders are stored in the vault as a JSON note
        followup_file = VAULT_PATH / ".mcp_followups.json"

        if action == "read_inbox":
            if not EMAIL_USER or not EMAIL_PASS:
                return [TextContent(type="text", text=(
                    "Error: EMAIL_USER and EMAIL_PASS environment variables are not set.\n"
                    "Add them to your .env file:\n  EMAIL_USER=you@gmail.com\n  EMAIL_PASS=your_app_password"
                ))]
            limit = int(arguments.get("limit", 10))
            try:
                mail = imaplib.IMAP4_SSL(IMAP_HOST, IMAP_PORT)
                mail.login(EMAIL_USER, EMAIL_PASS)
                mail.select("INBOX")
                _, data = mail.search(None, "ALL")
                ids    = data[0].split()[-limit:]
                emails = []
                for eid in reversed(ids):
                    _, msg_data = mail.fetch(eid, "(RFC822)")
                    raw  = msg_data[0][1]
                    msg  = email_lib.message_from_bytes(raw)
                    body = ""
                    if msg.is_multipart():
                        for part in msg.walk():
                            if part.get_content_type() == "text/plain":
                                body = part.get_payload(decode=True).decode(errors="replace")
                                break
                    else:
                        body = msg.get_payload(decode=True).decode(errors="replace")
                    emails.append(
                        f"From:    {msg['From']}\n"
                        f"Subject: {msg['Subject']}\n"
                        f"Date:    {msg['Date']}\n"
                        f"---\n{body[:300]}{'...' if len(body) > 300 else ''}\n"
                    )
                mail.logout()
                return [TextContent(type="text", text=f"📬 Last {len(emails)} emails:\n\n" + "\n\n".join(emails))]
            except Exception as ex:
                return [TextContent(type="text", text=f"Error reading inbox: {ex}")]

        elif action == "draft_reply":
            original = arguments.get("original_email", "")
            tone     = arguments.get("tone", "formal")
            if not original:
                return [TextContent(type="text", text="Error: 'original_email' is required for draft_reply.")]
            templates = {
                "formal":   ("Dear {sender},\n\nThank you for your email regarding '{subject}'.\n\n"
                             "[Your reply here]\n\nBest regards,\n{user}"),
                "friendly": ("Hi {sender},\n\nThanks for reaching out about '{subject}'!\n\n"
                             "[Your reply here]\n\nCheers,\n{user}"),
                "brief":    ("Hi,\n\nRe: '{subject}'\n\n[Reply]\n\n— {user}"),
            }
            # Extract sender/subject from pasted email text (best-effort)
            sender  = "there"
            subject = "your message"
            for line in original.splitlines():
                if line.lower().startswith("from:"):
                    sender = line.split(":", 1)[-1].strip()
                if line.lower().startswith("subject:"):
                    subject = line.split(":", 1)[-1].strip()
            draft = templates.get(tone, templates["formal"]).format(
                sender=sender, subject=subject, user=EMAIL_USER or "Your Name"
            )
            return [TextContent(type="text", text=f"✏️  Draft reply ({tone}):\n\n{draft}")]

        elif action == "send_email":
            if not EMAIL_USER or not EMAIL_PASS:
                return [TextContent(type="text", text="Error: EMAIL_USER and EMAIL_PASS not set.")]
            to      = arguments.get("to", "")
            subject = arguments.get("subject", "(no subject)")
            body    = arguments.get("body", "")
            if not to:
                return [TextContent(type="text", text="Error: 'to' (recipient) is required for send_email.")]
            try:
                msg = MIMEMultipart()
                msg["From"]    = EMAIL_USER
                msg["To"]      = to
                msg["Subject"] = subject
                msg.attach(MIMEText(body, "plain"))
                with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
                    server.starttls()
                    server.login(EMAIL_USER, EMAIL_PASS)
                    server.send_message(msg)
                return [TextContent(type="text", text=f"✅ Email sent to {to} — Subject: {subject}")]
            except Exception as ex:
                return [TextContent(type="text", text=f"Error sending email: {ex}")]

        elif action == "classify_priority":
            original = arguments.get("original_email", "")
            if not original:
                return [TextContent(type="text", text="Error: 'original_email' is required for classify_priority.")]
            text_lower = original.lower()
            # Simple keyword-based classifier
            high_kw   = ["urgent", "asap", "immediately", "deadline", "critical", "important", "action required", "by today"]
            medium_kw = ["please review", "when you get a chance", "follow up", "let me know", "update", "reminder"]
            is_high   = any(kw in text_lower for kw in high_kw)
            is_medium = any(kw in text_lower for kw in medium_kw)
            priority  = "🔴 HIGH" if is_high else ("🟡 MEDIUM" if is_medium else "🟢 LOW")
            matched   = [kw for kw in (high_kw + medium_kw) if kw in text_lower]
            note = (f"Priority: {priority}\n"
                    f"Matched keywords: {', '.join(matched) if matched else 'none'}\n\n"
                    f"Suggestion: {'Reply within the hour.' if is_high else 'Reply within 24h.' if is_medium else 'Reply within 3 days.'}")
            return [TextContent(type="text", text=note)]

        elif action == "add_followup":
            followups = load_json_file(followup_file, {"followups": []})
            entry = {
                "id":   len(followups["followups"]) + 1,
                "note": arguments.get("followup_note", ""),
                "date": arguments.get("followup_date", (datetime.today() + timedelta(days=3)).strftime("%Y-%m-%d")),
                "created": datetime.today().strftime("%Y-%m-%d"),
                "done": False,
            }
            followups["followups"].append(entry)
            save_json_file(followup_file, followups)
            return [TextContent(type="text", text=f"🔔 Follow-up #{entry['id']} added for {entry['date']}: {entry['note']}")]

        elif action == "list_followups":
            followups = load_json_file(followup_file, {"followups": []})
            pending   = [f for f in followups["followups"] if not f["done"]]
            if not pending:
                return [TextContent(type="text", text="✅ No pending follow-ups.")]
            today = datetime.today().strftime("%Y-%m-%d")
            lines = ["🔔 Pending Follow-ups:\n"]
            for f in sorted(pending, key=lambda x: x["date"]):
                overdue = "⚠️ OVERDUE " if f["date"] < today else ""
                lines.append(f"  #{f['id']} {overdue}[due: {f['date']}] — {f['note']}")
            return [TextContent(type="text", text="\n".join(lines))]

        return [TextContent(type="text", text=f"Unknown email action: {action}")]

    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


# ── Entry Point ───────────────────────────────────────────────────────────────

async def main():
    if not VAULT_PATH.exists():
        raise RuntimeError(
            f"Vault path does not exist: {VAULT_PATH}\n"
            "Set the OBSIDIAN_VAULT environment variable to your vault folder."
        )
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())