"""
widgets.py — AGNI Custom Textual Widgets
Defines: ChatMessage, ToolExecutionTimeline, ClockLabel, StartupSplash
"""

import re
from datetime import datetime
from typing import List, Optional

from textual.app import App
from textual.containers import Container
from textual.widgets import Button, Label, ListItem, ListView, Static


# ── Status Pipeline Labels ──────────────────────────────────────────────────────
PIPELINE_STAGES = {
    "routing":    ("⚡", "Routing"),
    "searching":  ("🌐", "Searching"),
    "analyzing":  ("📈", "Analyzing"),
    "recalling":  ("🧠", "Recalling Memory"),
    "synthesize": ("🜂", "Synthesizing"),
    "complete":   ("✦", "Complete"),
}


# ── Chat Message Bubble Widget ──────────────────────────────────────────────────
class ChatMessage(Static):
    """
    Renders a single chat bubble (user / assistant / system).
    Supports live streaming via append_content().
    """

    def __init__(
        self,
        role: str,
        content: str,
        tool_plan: Optional[List[str]] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.role = role
        self.content = content
        self.tool_plan = tool_plan or []

    def on_mount(self) -> None:
        self.render_message()

    # ── Public API ──────────────────────────────────────────────────────────────

    def append_content(self, text: str) -> None:
        """Append streamed token text and re-render."""
        self.content += text
        self.render_message()

    # ── Markdown Cleaning ───────────────────────────────────────────────────────

    def _close_open_markers(self, body: str) -> str:
        """
        Temporarily close unclosed markdown markers so Rich doesn't
        choke on incomplete streamed text.
        """
        if body.count("```") % 2 == 1:
            body += "\n```"
        if body.count("**") % 2 == 1:
            body += "**"
        # Only close lone * that isn't part of **
        if re.sub(r"\*\*", "", body).count("*") % 2 == 1:
            body += "*"
        if body.count("_") % 2 == 1:
            body += "_"
        if body.count("`") % 2 == 1:
            body += "`"
        return body

    def clean_markdown(self, body: str) -> str:
        """Convert markdown syntax to Rich markup for terminal rendering."""
        body = self._close_open_markers(body)

        # Code blocks → indented dim block
        def _fmt_code_block(match: re.Match) -> str:
            lines = match.group(2).strip().split("\n")
            formatted = "\n".join(f"  │ [dim]{ln}[/dim]" for ln in lines)
            return f"\n{formatted}\n"

        body = re.sub(r"```([a-zA-Z]*)\n(.*?)```", _fmt_code_block, body, flags=re.DOTALL)

        # Inline code
        body = re.sub(r"`([^`\n]+)`", r"[reverse] \1 [/reverse]", body)

        # Headings (h1–h6)
        body = re.sub(
            r"^#{1,6}\s+(.*)$",
            r"[b][yellow]\1[/yellow][/b]",
            body,
            flags=re.MULTILINE,
        )

        # Bold-italic → bold → italic (order matters)
        body = re.sub(r"\*\*\*(.*?)\*\*\*", r"[b][i]\1[/i][/b]", body)
        body = re.sub(r"\*\*(.*?)\*\*", r"[b]\1[/b]", body)
        body = re.sub(r"\*(.*?)\*", r"[i]\1[/i]", body)
        body = re.sub(r"_(.*?)_", r"[i]\1[/i]", body)

        # Horizontal rules
        body = re.sub(r"^\s*[-*_]{3,}\s*$", "─" * 40, body, flags=re.MULTILINE)

        # Blockquotes
        body = re.sub(r"^\s*>\s*(.*)$", r"  │ [dim]\1[/dim]", body, flags=re.MULTILINE)

        # Unordered lists
        body = re.sub(r"^\s*[-*+]\s+", "  • ", body, flags=re.MULTILINE)

        # Ordered lists
        body = re.sub(r"^\s*(\d+)\.\s+", r"  \1. ", body, flags=re.MULTILINE)

        return body

    # ── Rendering ───────────────────────────────────────────────────────────────

    def render_message(self) -> None:
        timestamp = datetime.now().strftime("%H:%M")

        if self.role == "user":
            self.add_class("user")
            header_text = f"👤 You  •  {timestamp}"
            header_style = "msg-header user"

        elif self.role == "assistant":
            self.add_class("assistant")
            badges = (
                "  " + " ".join(f"[dim][ {t.upper()} ][/dim]" for t in self.tool_plan)
                if self.tool_plan
                else ""
            )
            header_text = f"🜂 AGNI{badges}  •  {timestamp}"
            header_style = "msg-header assistant"

        else:  # system
            self.add_class("system")
            header_text = f"⚙ SYSTEM  •  {timestamp}"
            header_style = "msg-header system"

        body = self.clean_markdown(self.content)
        self.update(f"[{header_style}]{header_text}[/]\n\n{body}")


# ── Operations Timeline / Event Feed Widget ─────────────────────────────────────
class ToolExecutionTimeline(Static):
    """
    Append-only log widget for the right-hand event feed panel.
    Supports log categories: start | end | error | info
    """

    # Map stage key → pipeline label for richer display
    STAGE_ICONS = {
        "start":   ("⚡", "start"),
        "end":     ("✦", "end"),
        "error":   ("✕", "error"),
        "info":    ("●", "info"),
        "routing": ("⚡", "start"),
        "search":  ("🌐", "info"),
        "recall":  ("🧠", "info"),
        "synth":   ("🜂", "info"),
    }

    _MAX_LOGS = 120

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._logs: List[str] = []

    def add_log(self, text: str, category: str = "info") -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        icon, style = self.STAGE_ICONS.get(category, ("●", "info"))
        entry = f"[{style}]{icon} [{timestamp}] {text}[/]"

        self._logs.append(entry)

        # Trim to avoid memory / render lag
        if len(self._logs) > self._MAX_LOGS:
            self._logs = self._logs[-self._MAX_LOGS :]

        self.update("\n".join(self._logs))
        self._try_scroll_end()

    def _try_scroll_end(self) -> None:
        try:
            app = App.get_running_app()
            if app:
                scroll = app.query_one("#timeline-scroll")
                app.call_after_refresh(scroll.scroll_end, animate=False)
        except Exception:
            pass


# ── Live Clock Label ─────────────────────────────────────────────────────────────
class ClockLabel(Label):
    """Auto-updating HH:MM:SS clock label, refreshed every second."""

    def on_mount(self) -> None:
        self.set_interval(1, self._tick)
        self._tick()

    def _tick(self) -> None:
        self.update(datetime.now().strftime("%H:%M:%S"))


# ── Startup Splash Screen Container ─────────────────────────────────────────────
class StartupSplash(Container):
    """Full-screen animated boot splash rendered before the main layout."""

    _FLAME = (
        "                  [#7B7B84]┌───────────────────────────────────────┐[/]\n"
        "                  [#7B7B84]│   AGNI OPERATIONAL REACTOR CORE v0.1  │[/]\n"
        "                  [#7B7B84]└───────────────────────────────────────┘[/]\n"
        "                                     [bold #7B7B84]::[/]\n"
        "                                    [bold #7B7B84]::::[/]\n"
        "                                   [bold #8B1A1A]::;::[/]\n"
        "                                  [bold #8B1A1A]::;|;::[/]\n"
        "                                 [bold #E4572E].::|#|::.[/]\n"
        "                                [bold #E4572E].::|###|::.[/]\n"
        "                               [bold #E4572E].::|#####|::.[/]\n"
        "                              [bold #FF7A1A].::|##███##|::.[/]\n"
        "                             [bold #FF7A1A].::|##█████##|::.[/]\n"
        "                            [bold #D9A441].::|##██▓▓▓██##|::.[/]\n"
        "                           [bold #D9A441].::|##██▓▒▒▒▓██##|::.[/]\n"
        "                          [bold #D9A441].::|##██▓▒╬╬╬▒▓██##|::.[/]\n"
        "                         [bold #D9A441].::|##██▓▒╬║║║╬▒▓██##|::.[/]\n"
        "                        [bold #D9A441]╬═║║██▓▒╬║███║╬▒▓██║║═╬[/]\n"
        "                         [bold #FF7A1A]╚═╬╬██▓▒╬║█████║╬▒▓██╬╬═╝[/]\n"
        "                          [bold #FF7A1A]╚═╬╬█▓▒╬╬▓▓▓▓▓╬╬▒▓█╬╬═╝[/]\n"
        "                           [bold #E4572E]╚═╬╬█▒▒╬╬▒▒▒▒▒╬╬▒█╬╬═╝[/]\n"
        "                            [bold #8B1A1A]╚═╬█████████████╬═╝[/]\n"
        "                             [bold #8B1A1A]╚═╬═══════════╬═╝[/]\n"
        "                               [bold #8B1A1A]╚═══════════╝[/]"
    )

    _LOGO = (
        "[bold #FF7A1A] █████╗  ██████╗ ███╗   ██╗██╗[/]\n"
        "[bold #FF7A1A]██╔══██╗██╔════╝ ████╗  ██║██║[/]\n"
        "[bold #D9A441]███████║██║  ███╗██╔██╗ ██║██║[/]\n"
        "[bold #D9A441]██╔══██║██║   ██║██║╚██╗██║██║[/]\n"
        "[bold #7B7B84]██║  ██║╚██████╔╝██║ ╚████║██║[/]\n"
        "[bold #7B7B84]╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝[/]"
    )

    def compose(self):
        yield Label(self._FLAME, id="splash-flame")
        yield Label(self._LOGO, id="splash-logo")
        yield Label(
            "[#26262B]═══════════════════════════════════════[/]",
            id="splash-divider",
        )
        yield Label(
            "[bold #7B7B84]A U T O N O M O U S   G E N E R A T I V E   N E U R A L   I N T E L L I G E N C E[/]",
            id="splash-tagline",
        )
        yield Label("", id="splash-spacer")
        yield Label("[#7B7B84]Initializing runtime...[/]", id="splash-status")