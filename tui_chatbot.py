import os
import sys

# ── Force Hugging Face Offline Mode (Eliminates slow startup weight checks) ──
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import asyncio
import re
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv

# Ensure the root directory is in python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

# Load environmental variables
load_dotenv()

# Textual imports
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Header, Input, Label, ListItem, ListView, Static

# Agent & SQLite Storage imports
from seo_agent.agent import (
    INITIAL_STATE,
    _STREAMABLE_TOOLS,
    graph,
    master_node,
    stream_tool_output,
)
from seo_agent.storage import (
    cache_response,
    delete_session,
    get_all_sessions,
    get_cached_response,
    init_db,
    load_history,
    save_message,
)

# Initialize SQLite database
init_db()


# ── Event Bus (Pub/Sub) ────────────────────────────────────────────────────────
class EventBus:
    _listeners: List[Callable[[str, Any], None]] = []

    @classmethod
    def subscribe(cls, listener: Callable[[str, Any], None]) -> None:
        cls._listeners.append(listener)

    @classmethod
    def unsubscribe(cls, listener: Callable[[str, Any], None]) -> None:
        if listener in cls._listeners:
            cls._listeners.remove(listener)

    @classmethod
    def publish(cls, event_type: str, data: Any = None) -> None:
        for listener in cls._listeners:
            try:
                listener(event_type, data)
            except Exception:
                pass


# ── Dynamic Tool Wrapping ──────────────────────────────────────────────────────
_tools_wrapped = False

def wrap_tools_for_tui() -> None:
    global _tools_wrapped
    if _tools_wrapped:
        return

    from seo_agent.agent import TOOLS

    original_tools = dict(TOOLS)
    for name, func in original_tools.items():

        def make_wrapped(t_name: str, original_func: Callable[[str], str]) -> Callable[[str], str]:
            def wrapped(input_text: str) -> str:
                EventBus.publish("tool_start", {"tool": t_name, "input": input_text})
                start_time = time.time()
                try:
                    res = original_func(input_text)
                    elapsed = time.time() - start_time
                    EventBus.publish(
                        "tool_end",
                        {"tool": t_name, "success": True, "elapsed": elapsed},
                    )
                    return res
                except Exception as e:
                    elapsed = time.time() - start_time
                    EventBus.publish(
                        "tool_end",
                        {"tool": t_name, "success": False, "error": str(e), "elapsed": elapsed},
                    )
                    raise e

            return wrapped

        TOOLS[name] = make_wrapped(name, func)
    
    _tools_wrapped = True


wrap_tools_for_tui()


# ── Custom Chat Message Widget ───────────────────────────────────────────────
class ChatMessage(Static):
    def __init__(self, role: str, content: str, tool_plan: Optional[List[str]] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.role = role
        self.content = content
        self.tool_plan = tool_plan or []

    def on_mount(self) -> None:
        self.render_message()

    def append_content(self, text: str) -> None:
        self.content += text
        self.render_message()

    def clean_markdown(self, body: str) -> str:
        # Handle streaming incomplete markers temporarily to avoid rendering broken symbols
        temp_body = body
        if temp_body.count("```") % 2 == 1:
            temp_body += "\n```"
        if temp_body.count("**") % 2 == 1:
            temp_body += "**"
        if temp_body.count("*") % 2 == 1:
            temp_body += "*"
        if temp_body.count("_") % 2 == 1:
            temp_body += "_"
        if temp_body.count("`") % 2 == 1:
            temp_body += "`"

        # 1. Code blocks (triple backticks) - clean border/block style
        def replace_code_block(match):
            code = match.group(2)
            lines = code.strip().split("\n")
            formatted_lines = [f"  │ [dim]{line}[/dim]" for line in lines]
            return "\n" + "\n".join(formatted_lines) + "\n"
            
        temp_body = re.sub(r"```([a-zA-Z]*)\n(.*?)```", replace_code_block, temp_body, flags=re.DOTALL)

        # 2. Inline code (single backticks) - reverse highlight
        temp_body = re.sub(r"`([^`\n]+)`", r"[reverse] \1 [/reverse]", temp_body)

        # 3. Headings
        temp_body = re.sub(r"^#{1,6}\s+(.*)$", r"[b][yellow]\1[/yellow][/b]", temp_body, flags=re.MULTILINE)

        # 4. Bold-italic/Bold/Italic
        temp_body = re.sub(r"\*\*\*(.*?)\*\*\*", r"[b][i]\1[/i][/b]", temp_body)
        temp_body = re.sub(r"\*\*(.*?)\*\*", r"[b]\1[/b]", temp_body)
        temp_body = re.sub(r"\*(.*?)\*", r"[i]\1[/i]", temp_body)
        temp_body = re.sub(r"_(.*?)_", r"[i]\1[/i]", temp_body)

        # 5. Horizontal rules
        temp_body = re.sub(r"^\s*[-*_]{3,}\s*$", "─" * 40, temp_body, flags=re.MULTILINE)

        # 6. Blockquotes
        temp_body = re.sub(r"^\s*>\s*(.*)$", r"  │ [dim]\1[/dim]", temp_body, flags=re.MULTILINE)

        # 7. Bullet points - clean bullets
        temp_body = re.sub(r"^\s*[-*+]\s+", "  • ", temp_body, flags=re.MULTILINE)

        # 8. Numbered lists - indented
        temp_body = re.sub(r"^\s*(\d+)\.\s+", r"  \1. ", temp_body, flags=re.MULTILINE)

        return temp_body

    def render_message(self) -> None:
        timestamp = datetime.now().strftime("%H:%M")
        
        # Color coding classes based on role
        if self.role == "user":
            self.add_class("user")
            header_text = f"👤 User  •  {timestamp}"
            header_style = "msg-header user"
        elif self.role == "assistant":
            self.add_class("assistant")
            badge_str = " ".join([f"[{t.upper()}]" for t in self.tool_plan]) if self.tool_plan else ""
            header_text = f"🜂 AGNI  {badge_str}  •  {timestamp}"
            header_style = "msg-header assistant"
        else:
            self.add_class("system")
            header_text = f"⚙️ SYSTEM  •  {timestamp}"
            header_style = "msg-header system"

        # Clean raw signs/symbols and format beautifully
        body = self.clean_markdown(self.content)
        
        self.update(f"[{header_style}]{header_text}[/]\n\n{body}")


# ── Operations Timeline Widget ───────────────────────────────────────────────
class ToolExecutionTimeline(Static):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._logs: List[str] = []

    def add_log(self, text: str, category: str = "info") -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        if category == "start":
            style = "start"
            prefix = "⚡ "
        elif category == "end":
            style = "end"
            prefix = "✦ "
        elif category == "error":
            style = "error"
            prefix = "✕ "
        else:
            style = "info"
            prefix = "● "

        log_entry = f"[{style}]{prefix}[{timestamp}] {text}[/]"
        self._logs.append(log_entry)
        
        # Prevent log overflow lag
        if len(self._logs) > 100:
            self._logs.pop(0)
            
        # Update with all logs joined by newlines
        self.update("\n".join(self._logs))
        # Scroll the parent VerticalScroll to bottom after render
        try:
            from textual.app import App
            app = App.get_running_app()
            if app:
                scroll = app.query_one("#timeline-scroll")
                app.call_after_refresh(scroll.scroll_end, animate=False)
        except Exception:
            pass


# ── VSCode-Style Command Palette Modal Screen ───────────────────────────────────
class CommandPaletteModal(ModalScreen[str]):
    def compose(self) -> ComposeResult:
        commands = [
            ("🆕 /new      - Start a new conversation", "/new"),
            ("🧹 /clear    - Clear current conversation history", "/clear"),
            ("📥 /export   - Export current chat history to .txt file", "/export"),
            ("🔒 /tools    - Toggle active tool mode", "/tools"),
            ("❌ /quit      - Terminate Apna Agent TUI session", "/quit"),
        ]

        with Container(id="command-dialog"):
            yield Label("🎛️ AI OPERATIONAL COMMANDS", id="command-title")
            with ListView(id="command-list"):
                for label, value in commands:
                    yield ListItem(Label(label), id=f"cmd_{value.replace('/', '')}")
            yield Button("Cancel", variant="error", id="cmd-cancel")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        cmd_id = event.item.id
        if cmd_id:
            cmd = "/" + cmd_id.replace("cmd_", "")
            self.dismiss(cmd)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cmd-cancel":
            self.dismiss("")

# ── Splash Screen Widget ────────────────────────────────────────────────────────
class StartupSplash(Container):
    def compose(self) -> ComposeResult:
        flame = (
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
        logo = (
            "[bold #FF7A1A] █████╗  ██████╗ ███╗   ██╗██╗[/]\n"
            "[bold #FF7A1A]██╔══██╗██╔════╝ ████╗  ██║██║[/]\n"
            "[bold #D9A441]███████║██║  ███╗██╔██╗ ██║██║[/]\n"
            "[bold #D9A441]██╔══██║██║   ██║██║╚██╗██║██║[/]\n"
            "[bold #7B7B84]██║  ██║╚██████╔╝██║ ╚████║██║[/]\n"
            "[bold #7B7B84]╚═╝  ╚═╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝[/]"
        )
        yield Label(flame, id="splash-flame")
        yield Label(logo, id="splash-logo")
        yield Label("[#26262B]═══════════════════════════════════════[/]", id="splash-divider")
        yield Label(
            "[bold #7B7B84]A U T O N O M O U S   G E N E R A T I V E   N E U R A L   I N T E L L I G E N C E[/]",
            id="splash-tagline"
        )
        yield Label("", id="splash-spacer")
        yield Label("[#26262B]Initializing runtime...[/]", id="splash-status")

# ── Custom Clock Widget ─────────────────────────────────────────────────────────
class ClockLabel(Label):
    def on_mount(self) -> None:
        self.set_interval(1, self.update_time)
        self.update_time()

    def update_time(self) -> None:
        self.update(datetime.now().strftime("%H:%M:%S"))

# ── Main Apna Agent TUI Application ─────────────────────────────────────────────
class ApnaAgentApp(App):
    CSS_PATH = "tui_styles.tcss"

    BINDINGS = [
        Binding("ctrl+n", "new_session", "New Chat", show=True),
        Binding("ctrl+k", "command_palette", "Command Palette", show=True),
        Binding("ctrl+l", "clear_messages", "Clear Session", show=True),
        Binding("ctrl+q", "quit", "Exit Console", show=True),
    ]

    session_id = reactive(str(uuid.uuid4()))
    selected_tool = reactive("auto")

    def compose(self) -> ComposeResult:
        # Overlay Splash Screen initially
        yield StartupSplash(id="splash-screen")
        
        # 3-Column Mission Control Layout (hidden during splash)
        with Container(id="console-layout"):
            
            # Column 1: Operational Sidebar
            with Vertical(id="sidebar"):
                yield Label("AGNI", classes="sidebar-title")
                yield Label("operations forge", classes="sidebar-sub")
                
                yield Label("ACTIVE CHAT SESSIONS", classes="sidebar-section-header")
                yield ListView(id="session-list")
                
                with Horizontal(id="sidebar-actions"):
                    yield Button("＋ New", classes="sidebar-btn new", id="btn-new")
                    yield Button("✕ Clear", classes="sidebar-btn clear", id="btn-clear")
                
                with Vertical(id="stats-panel"):
                    yield Label("SYSTEM TELEMETRY", id="stats-title")
                    self.lbl_stats_session = Label("Session: n/a", id="lbl-session")
                    self.lbl_stats_msgs    = Label("Total Messages: 0", id="lbl-msgs")
                    self.lbl_stats_mode    = Label("Tool Mode: auto", id="lbl-mode")
                    yield self.lbl_stats_session
                    yield self.lbl_stats_msgs
                    yield self.lbl_stats_mode

            # Column 2: Core Chat Area
            with Vertical(id="chat-column"):
                with Horizontal(id="chat-header"):
                    yield Label("AGNI v0.1 | ● SYSTEM ACTIVE", id="chat-header-title")
                    yield ClockLabel(id="chat-header-clock")
                
                with VerticalScroll(id="chat-messages"):
                    # Chat message widgets will go here
                    pass

                # Tool selection pills bar
                with Horizontal(id="tool-selector"):
                    yield Label("LOCK TOOL:", classes="tool-selector-label")
                    with Horizontal(id="tool-tabs-container"):
                        tools = [
                            ("Auto", "auto"),
                            ("SEO", "seo"),
                            ("Code", "code"),
                            ("Rsrch", "research"),
                            ("Write", "writing"),
                            ("Web", "web_search"),
                            ("Obsdn", "obsidian_search"),
                            ("Statc", "static_scraping"),
                            ("JS", "js_scraping"),
                            ("Shop", "ecommerce_scraping"),
                        ]
                        for label, value in tools:
                            active_class = "active" if value == self.selected_tool else ""
                            yield Button(label, id=f"tab_{value}", classes=f"tool-tab-btn {active_class}")

                # Prompt Input Bar
                with Horizontal(id="input-container"):
                    yield Input(placeholder="Type prompt or command (Ctrl+K)...", id="chat-input")

            # Column 3: Operational Steps Timeline
            with Vertical(id="timeline-panel"):
                yield Label("EVENT FEED", classes="timeline-title")
                yield Label("agent routing & telemetry", classes="timeline-sub")
                with VerticalScroll(id="timeline-scroll"):
                    yield ToolExecutionTimeline(id="timeline-list")

        yield Footer()

    async def on_mount(self) -> None:
        # Hide layout initially
        self.query_one("#console-layout").display = False
        
        # Run Splash Sequence
        splash_status = self.query_one("#splash-status", Label)
        await asyncio.sleep(0.35)
        splash_status.update("[#FF7A1A]▶  Initializing LangGraph runtime...[/]")
        await asyncio.sleep(0.35)
        splash_status.update("[#FF7A1A]▶  Loading tool registry...[/]")
        await asyncio.sleep(0.35)
        splash_status.update("[#D9A441]▶  Connecting memory core...[/]")
        await asyncio.sleep(0.35)
        splash_status.update("[#D9A441]▶  Warming event bus...[/]")
        await asyncio.sleep(0.35)
        splash_status.update("[bold #FF7A1A]●  AGNI ONLINE[/]")
        await asyncio.sleep(0.5)
        
        # Remove splash and show layout
        self.query_one("#splash-screen").remove()
        self.query_one("#console-layout").display = True

        # Subscribe TUI to event bus
        EventBus.subscribe(self.on_event_bus_event)
        
        # Load active sessions into list
        self.reload_sessions_list()
        
        # Timeline initialization
        self.timeline.add_log("AGNI Operations Console successfully initialized.", "info")
        self.timeline.add_log("Decoupled Event Bus operational.", "info")
        
        # Start a welcome message or load last history
        self.load_active_session_chat()

    def on_unmount(self) -> None:
        # Clean subscription
        EventBus.unsubscribe(self.on_event_bus_event)

    # ── Telemetry and UI Helpers ────────────────────────────────────────────────
    @property
    def chat_messages_box(self) -> VerticalScroll:
        return self.query_one("#chat-messages", VerticalScroll)

    @property
    def timeline(self) -> ToolExecutionTimeline:
        return self.query_one("#timeline-list", ToolExecutionTimeline)

    @property
    def timeline_scroll(self) -> VerticalScroll:
        return self.query_one("#timeline-scroll", VerticalScroll)

    @property
    def session_list(self) -> ListView:
        return self.query_one("#session-list", ListView)

    @property
    def chat_input(self) -> Input:
        return self.query_one("#chat-input", Input)

    # ── Database & History Renders ──────────────────────────────────────────────
    def reload_sessions_list(self) -> None:
        sessions = get_all_sessions()
        self.session_list.clear()

        # If no session list exists, insert current active session
        if not sessions:
            self.session_list.append(ListItem(Label("▌ 🔥 New Chat..."), name=f"sess_{self.session_id}"))
            return

        for sid, label in sessions[:15]:
            prefix = "▌ 🔥 " if sid == self.session_id else "    "
            item = ListItem(Label(f"{prefix}{label}"), name=f"sess_{sid}")
            if sid == self.session_id:
                item.add_class("active")
            self.session_list.append(item)

    def watch_session_id(self, new_val: str) -> None:
        self.lbl_stats_session.update(f"Session: {new_val[:8]}")

    def watch_selected_tool(self, new_val: str) -> None:
        self.lbl_stats_mode.update(f"Tool Mode: {new_val}")
        # Update tab styles
        for tab in self.query(".tool-tab-btn"):
            tab.remove_class("active")
            if tab.id == f"tab_{new_val}":
                tab.add_class("active")

    def load_active_session_chat(self) -> None:
        history = load_history(self.session_id, limit=50)
        
        # Clear chat container
        self.chat_messages_box.remove_children()

        if not history:
            welcome_text = (
                "Welcome to the AGNI AI Operations Forge.\n\n"
                "I can assist you with SEO auditing, writing, scraping, note-taking, and web research.\n"
                "Use the tool selector below to lock me to a specific tool or let Auto routing decide."
            )
            self.chat_messages_box.mount(ChatMessage(role="assistant", content=welcome_text))
            self.lbl_stats_msgs.update("Total Messages: 1")
            return

        for msg in history:
            self.chat_messages_box.mount(
                ChatMessage(
                    role=msg["role"],
                    content=msg["content"],
                    tool_plan=[msg["tool_selected"]] if msg.get("tool_selected") else None,
                )
            )
        
        self.lbl_stats_msgs.update(f"Total Messages: {len(history)}")
        self.chat_messages_box.scroll_end()

    # ── Event Bus Threadsafe Pump ──────────────────────────────────────────────
    def on_event_bus_event(self, event_type: str, data: Any) -> None:
        # Safely marshal thread transitions from graph executors to Textual Main Event Loop
        self.call_from_thread(self.process_ui_event, event_type, data)

    def process_ui_event(self, event_type: str, data: Any) -> None:
        if event_type == "tool_start":
            self.timeline.add_log(f"Running tool: {data['tool']}...", "start")
        elif event_type == "tool_end":
            if data["success"]:
                self.timeline.add_log(
                    f"Tool {data['tool']} finished in {data['elapsed']:.1f}s", "end"
                )
            else:
                self.timeline.add_log(
                    f"Tool {data['tool']} error: {data['error'][:40]}...", "error"
                )
        elif event_type == "routing_start":
            self.timeline.add_log("Master routing query via LangGraph...", "info")
        elif event_type == "routing_decision":
            plan = data.get("plan", [])
            self.timeline.add_log(f"Master plan selected: {' → '.join(plan) if plan else 'general'}", "info")
        elif event_type == "synthesise_start":
            self.timeline.add_log("Synthesising response content...", "info")
        elif event_type == "synthesise_end":
            self.timeline.add_log("Synthesis successfully complete.", "end")
        elif event_type == "token_stream":
            # If we are streaming tokens live to the active widget
            children = self.chat_messages_box.children
            if children:
                last_widget = children[-1]
                if isinstance(last_widget, ChatMessage) and last_widget.role == "assistant":
                    last_widget.append_content(data)
                    self.chat_messages_box.scroll_end()

    # ── TUI Keybindings Actions ────────────────────────────────────────────────
    def action_new_session(self) -> None:
        self.session_id = str(uuid.uuid4())
        self.load_active_session_chat()
        self.reload_sessions_list()
        self.timeline.add_log(f"Switched to a fresh chat session: {self.session_id[:8]}", "info")
        self.chat_input.focus()

    def action_clear_messages(self) -> None:
        delete_session(self.session_id)
        self.load_active_session_chat()
        self.reload_sessions_list()
        self.timeline.add_log("Chat history cleared for current session.", "info")

    def action_command_palette(self) -> None:
        def handle_command(cmd: str) -> None:
            if not cmd:
                return
            
            if cmd == "/new":
                self.action_new_session()
            elif cmd == "/clear":
                self.action_clear_messages()
            elif cmd == "/quit":
                self.exit()
            elif cmd == "/export":
                self.export_active_chat()
            elif cmd == "/tools":
                self.timeline.add_log("Use bottom tabs or click a tool to toggle lock mode.", "info")
            else:
                self.timeline.add_log(f"Unknown command palette: {cmd}", "error")

        self.push_screen(CommandPaletteModal(), handle_command)

    def export_active_chat(self) -> None:
        history = load_history(self.session_id, limit=100)
        if not history:
            self.timeline.add_log("Cannot export: Active conversation history is empty.", "error")
            return
            
        try:
            os.makedirs("output", exist_ok=True)
            filepath = f"output/chat_{self.session_id[:8]}.txt"
            with open(filepath, "w", encoding="utf-8") as f:
                for m in history:
                    f.write(f"{m['role'].upper()}: {m['content']}\n\n")
            self.timeline.add_log(f"Chat history successfully exported to {filepath}", "end")
        except Exception as e:
            self.timeline.add_log(f"Failed to export chat: {e}", "error")

    # ── TUI Interactive Component Event Listeners ───────────────────────────────
    def on_list_view_selected(self, event: ListView.Selected) -> None:
        item_id = event.item.name
        if item_id and item_id.startswith("sess_"):
            selected_session = item_id.replace("sess_", "")
            if selected_session != self.session_id:
                self.session_id = selected_session
                self.load_active_session_chat()
                self.timeline.add_log(f"Loaded existing session: {self.session_id[:8]}", "info")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if not btn_id:
            return

        if btn_id == "btn-new":
            self.action_new_session()
        elif btn_id == "btn-clear":
            self.action_clear_messages()
        elif btn_id.startswith("tab_"):
            new_tool = btn_id.replace("tab_", "")
            self.selected_tool = new_tool
            self.timeline.add_log(f"Locked agent tool mode: {new_tool}", "info")
            self.chat_input.focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        prompt = event.value.strip()
        if not prompt:
            return

        # Clear input field
        self.chat_input.value = ""

        # Check for inline slash command
        if prompt.startswith("/"):
            if prompt == "/new":
                self.action_new_session()
            elif prompt == "/clear":
                self.action_clear_messages()
            elif prompt == "/quit":
                self.exit()
            elif prompt == "/export":
                self.export_active_chat()
            else:
                self.timeline.add_log(f"Unknown inline command: {prompt}", "error")
            return

        # Process user prompt
        self.timeline.add_log(f"Processing query: {prompt[:30]}...", "info")
        
        # Save & display User Message
        save_message(self.session_id, "user", prompt)
        self.chat_messages_box.mount(ChatMessage(role="user", content=prompt))
        self.chat_messages_box.scroll_end()
        
        # Dispatch background work worker task to run the agent runtime asynchronously
        self.run_agent_worker(prompt)

    # ── Smart Async Background Worker ───────────────────────────────────────────
    @work(exclusive=True)
    async def run_agent_worker(self, prompt: str) -> None:
        try:
            # First, check database cache response
            use_cache = self.selected_tool == "auto"
            cached = get_cached_response(prompt) if use_cache else None

            if cached:
                self.timeline.add_log("⚡ Cache hit! Response retrieved instantly.", "end")
                
                # Mount agent response and save to DB
                save_message(self.session_id, "assistant", cached, tool_used="cache")
                self.chat_messages_box.mount(ChatMessage(role="assistant", content=cached, tool_plan=["cache"]))
                self.chat_messages_box.scroll_end()
                
                # Reload sidebars
                self.reload_sessions_list()
                return

            # Check if locked tool is directly streamable
            is_streamable = self.selected_tool in _STREAMABLE_TOOLS
            
            if is_streamable:
                EventBus.publish("tool_start", {"tool": self.selected_tool, "input": prompt})
                
                # Mount empty assistant message
                msg_widget = ChatMessage(role="assistant", content="", tool_plan=[self.selected_tool])
                self.chat_messages_box.mount(msg_widget)
                self.chat_messages_box.scroll_end()
                
                # Fetch stream generator (blocking, so run in executor)
                loop = asyncio.get_running_loop()
                def fetch_stream():
                    return stream_tool_output(self.selected_tool, prompt)
                
                stream = await loop.run_in_executor(None, fetch_stream)
                
                start_time = time.time()
                full_response = ""
                
                if stream:
                    for chunk in stream:
                        chunk_text = getattr(chunk, "content", str(chunk))
                        full_response += chunk_text
                        EventBus.publish("token_stream", chunk_text)
                        # Yield control back to TUI render loop
                        await asyncio.sleep(0.01)
                
                elapsed = time.time() - start_time
                EventBus.publish("tool_end", {"tool": self.selected_tool, "success": True, "elapsed": elapsed})
                
                # Save to database
                save_message(self.session_id, "assistant", full_response, tool_used=self.selected_tool)
                
                # Cache response
                if use_cache:
                    cache_response(prompt, full_response, self.selected_tool)
                    
            else:
                # auto-routing or complex multi-tool execution
                EventBus.publish("routing_start")
                
                # Prepare graph inputs
                history = load_history(self.session_id, limit=10)
                # Filter out active user message from history before running
                if history and history[-1]["role"] == "user":
                    history = history[:-1]
                    
                base_state = {**INITIAL_STATE, "user_input": prompt, "chat_history": history or []}
                if self.selected_tool != "auto":
                    base_state["tool_selected"] = self.selected_tool
                    base_state["tool_input"] = prompt
                
                # Execute LangGraph steps
                config = {"configurable": {"thread_id": self.session_id}}
                loop = asyncio.get_running_loop()
                
                def run_graph_stream():
                    # Yield steps from the compiled LangGraph
                    return list(graph.stream(base_state, config=config, stream_mode="updates"))
                
                # Run the stream collection inside thread pool executor
                steps = await loop.run_in_executor(None, run_graph_stream)
                
                final_output = "No output could be compiled."
                tool_plan = ["general"]
                
                # Parse LangGraph updates output
                for step in steps:
                    for node_name, node_output in step.items():
                        if node_name == "master":
                            tool_plan = node_output.get("tool_plan") or [node_output.get("tool_selected", "general")]
                            EventBus.publish("routing_decision", {"plan": tool_plan})
                        elif node_name == "synthesise":
                            final_output = node_output.get("final_output") or node_output.get("tool_output") or final_output
                            EventBus.publish("synthesise_end")
                
                # Mount agent final synthesised output
                save_message(self.session_id, "assistant", final_output, tool_used=tool_plan[0])
                self.chat_messages_box.mount(ChatMessage(role="assistant", content=final_output, tool_plan=tool_plan))
                self.chat_messages_box.scroll_end()
                
                # Cache response
                if use_cache:
                    cache_response(prompt, final_output, tool_plan[0])
            
            # Reload sidebars and telemetry
            self.reload_sessions_list()
            history_len = len(load_history(self.session_id, limit=100))
            self.lbl_stats_msgs.update(f"Total Messages: {history_len}")
            
        except Exception as exc:
            err_msg = f"TUI execution failure: {exc}"
            self.timeline.add_log(err_msg, "error")
            self.chat_messages_box.mount(ChatMessage(role="system", content=err_msg))
            self.chat_messages_box.scroll_end()


# ── Executable Entrypoint ─────────────────────────────────────────────────────
if __name__ == "__main__":
    app = ApnaAgentApp()
    app.run()
