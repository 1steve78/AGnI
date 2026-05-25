"""
app.py — AGNI Main TUI Application
Houses ApnaAgentApp: layout, reactive state, event handling, agent worker.
"""

import asyncio
import os
import uuid
from typing import Any

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.reactive import reactive
from textual.widgets import Button, Footer, Input, Label, ListItem, ListView

from ui.events import EventBus
from ui.screens import CommandPaletteModal
from ui.widgets import ChatMessage, ClockLabel, StartupSplash, ToolExecutionTimeline

# Agent imports (project-specific — adjust paths as needed)
from seo_agent.agent import INITIAL_STATE, _STREAMABLE_TOOLS, graph, stream_tool_output  # type: ignore
from seo_agent.storage import (  # type: ignore
    cache_response,
    delete_session,
    get_all_sessions,
    get_cached_response,
    init_db,
    load_history,
    save_message,
)

# ── Tool definitions for the selector bar ──────────────────────────────────────
TOOL_TABS = [
    ("AUTO",    "auto"),
    ("SEO",     "seo"),
    ("CODE",    "code"),
    ("RESEARCH","research"),
    ("WRITE",   "writing"),
    ("WEB",     "web_search"),
    ("OBSDN",   "obsidian_search"),
    ("SCRAPE",  "static_scraping"),
    ("JS",      "js_scraping"),
    ("SHOP",    "ecommerce_scraping"),
]

WELCOME_TEXT = (
    "Welcome to the [b]AGNI[/b] AI Operations Forge.\n\n"
    "I can assist with SEO auditing, writing, research, web scraping, "
    "note-taking, and code generation.\n\n"
    "Use the [b]tool selector[/b] below to lock me to a specific skill, "
    "or leave it on [b]AUTO[/b] to let the router decide.\n\n"
    "Press [b]Ctrl+K[/b] to open the command palette."
)


# ── Main Application ─────────────────────────────────────────────────────────────
class ApnaAgentApp(App):
    CSS_PATH = "tui_styles.tcss"

    BINDINGS = [
        Binding("ctrl+n", "new_session",      "New Chat",        show=True),
        Binding("ctrl+k", "command_palette",   "Commands",        show=True),
        Binding("ctrl+l", "clear_messages",    "Clear",           show=True),
        Binding("ctrl+q", "quit",              "Exit",            show=True),
    ]

    # ── Reactive State ──────────────────────────────────────────────────────────
    session_id:    reactive[str] = reactive(lambda: str(uuid.uuid4()))
    selected_tool: reactive[str] = reactive("auto")

    # ── Layout ──────────────────────────────────────────────────────────────────
    def compose(self) -> ComposeResult:
        # Boot splash — shown until on_mount completes its sequence
        yield StartupSplash(id="splash-screen")

        # Main 3-column layout (hidden during splash)
        with Container(id="console-layout"):

            # ── Column 1: Sidebar ─────────────────────────────────────────────
            with Vertical(id="sidebar"):
                yield Label("🜂 AGNI",             classes="sidebar-title")
                yield Label("Operations Forge",     classes="sidebar-sub")
                yield Label("SESSIONS",             classes="sidebar-section-header")
                yield ListView(id="session-list")

                with Horizontal(id="sidebar-actions"):
                    yield Button("＋ New",   classes="sidebar-btn new",   id="btn-new")
                    yield Button("✕ Clear",  classes="sidebar-btn clear", id="btn-clear")

                with Vertical(id="stats-panel"):
                    yield Label("SYSTEM TELEMETRY", id="stats-title")
                    self.lbl_stats_session = Label("Session: —",       id="lbl-session")
                    self.lbl_stats_msgs    = Label("Messages: 0",      id="lbl-msgs")
                    self.lbl_stats_mode    = Label("Tool: auto",       id="lbl-mode")
                    yield self.lbl_stats_session
                    yield self.lbl_stats_msgs
                    yield self.lbl_stats_mode

            # ── Column 2: Chat Area ───────────────────────────────────────────
            with Vertical(id="chat-column"):

                with Horizontal(id="chat-header"):
                    yield Label("AGNI v0.1  ●  ONLINE", id="chat-header-title")
                    yield ClockLabel(id="chat-header-clock")

                # Scrollable message feed
                with VerticalScroll(id="chat-messages"):
                    pass  # Populated dynamically

                # Pipeline status strip
                with Horizontal(id="status-pipeline"):
                    stages = [
                        ("⚡", "Routing"),
                        ("🌐", "Searching"),
                        ("📈", "Analyzing"),
                        ("🧠", "Recalling"),
                        ("🜂", "Synthesizing"),
                        ("✦", "Complete"),
                    ]
                    for icon, label in stages:
                        yield Label(
                            f"{icon} {label}",
                            classes="pipeline-stage",
                            id=f"stage-{label.lower()}",
                        )

                # Tool selector bar
                with Horizontal(id="tool-selector"):
                    yield Label("LOCK TOOL:", classes="tool-selector-label")
                    with Horizontal(id="tool-tabs-container"):
                        for label_text, value in TOOL_TABS:
                            is_active = value == self.selected_tool
                            yield Button(
                                label_text,
                                id=f"tab_{value}",
                                classes="tool-tab-btn" + (" active" if is_active else ""),
                            )

                # Input bar
                with Horizontal(id="input-container"):
                    yield Input(
                        placeholder="⌘  Type a prompt or /command  (Ctrl+K for palette)...",
                        id="chat-input",
                    )

            # ── Column 3: Event Feed ──────────────────────────────────────────
            with Vertical(id="timeline-panel"):
                yield Label("EVENT FEED",               classes="timeline-title")
                yield Label("agent routing · telemetry", classes="timeline-sub")
                with VerticalScroll(id="timeline-scroll"):
                    yield ToolExecutionTimeline(id="timeline-list")

        yield Footer()

    # ── Boot Sequence ────────────────────────────────────────────────────────────
    async def on_mount(self) -> None:
        # Ensure DB is ready
        init_db()

        # Hide main layout during splash
        self.query_one("#console-layout").display = False

        # Animated boot messages
        splash_status = self.query_one("#splash-status", Label)
        boot_messages = [
            (0.30, "[#FF7A1A]▶  Initializing LangGraph runtime...[/]"),
            (0.30, "[#FF7A1A]▶  Loading tool registry...[/]"),
            (0.30, "[#D9A441]▶  Connecting memory core...[/]"),
            (0.30, "[#D9A441]▶  Warming event bus...[/]"),
            (0.50, "[bold #FF7A1A]●  AGNI ONLINE[/]"),
        ]
        for delay, msg in boot_messages:
            await asyncio.sleep(delay)
            splash_status.update(msg)

        await asyncio.sleep(0.4)

        # Swap splash → main layout
        self.query_one("#splash-screen").remove()
        self.query_one("#console-layout").display = True

        # Wire up event bus
        EventBus.subscribe(self._on_bus_event)

        # Populate sidebar and chat
        self._reload_sessions_list()
        self._load_session_chat()

        self.timeline.add_log("AGNI Operations Console initialized.", "info")
        self.timeline.add_log("Event bus live.", "info")
        self.chat_input.focus()

    def on_unmount(self) -> None:
        EventBus.unsubscribe(self._on_bus_event)

    # ── Convenience Properties ───────────────────────────────────────────────────
    @property
    def chat_messages_box(self) -> VerticalScroll:
        return self.query_one("#chat-messages", VerticalScroll)

    @property
    def timeline(self) -> ToolExecutionTimeline:
        return self.query_one("#timeline-list", ToolExecutionTimeline)

    @property
    def session_list(self) -> ListView:
        return self.query_one("#session-list", ListView)

    @property
    def chat_input(self) -> Input:
        return self.query_one("#chat-input", Input)

    # ── Reactive Watchers ────────────────────────────────────────────────────────
    def watch_session_id(self, new_val: str) -> None:
        self.lbl_stats_session.update(f"Session: {new_val[:8]}")

    def watch_selected_tool(self, new_val: str) -> None:
        self.lbl_stats_mode.update(f"Tool: {new_val}")
        for tab in self.query(".tool-tab-btn"):
            tab.remove_class("active")
        try:
            self.query_one(f"#tab_{new_val}").add_class("active")
        except Exception:
            pass

    # ── Session / History Helpers ────────────────────────────────────────────────
    def _reload_sessions_list(self) -> None:
        self.session_list.clear()
        sessions = get_all_sessions()

        if not sessions:
            self.session_list.append(
                ListItem(Label("▌ 🔥 New Chat"), name=f"sess_{self.session_id}")
            )
            return

        for sid, label in sessions[:15]:
            prefix = "▌ 🔥 " if sid == self.session_id else "   "
            item = ListItem(Label(f"{prefix}{label}"), name=f"sess_{sid}")
            if sid == self.session_id:
                item.add_class("active")
            self.session_list.append(item)

    def _load_session_chat(self) -> None:
        """Clear the chat area and render messages from the active session."""
        self.chat_messages_box.remove_children()
        history = load_history(self.session_id, limit=50)

        if not history:
            self.chat_messages_box.mount(
                ChatMessage(role="assistant", content=WELCOME_TEXT)
            )
            self.lbl_stats_msgs.update("Messages: 1")
            return

        for msg in history:
            self.chat_messages_box.mount(
                ChatMessage(
                    role=msg["role"],
                    content=msg["content"],
                    tool_plan=[msg["tool_selected"]] if msg.get("tool_selected") else None,
                )
            )

        self.lbl_stats_msgs.update(f"Messages: {len(history)}")
        self.call_after_refresh(self.chat_messages_box.scroll_end, animate=False)

    def _export_chat(self) -> None:
        history = load_history(self.session_id, limit=200)
        if not history:
            self.timeline.add_log("Nothing to export — session is empty.", "error")
            return
        try:
            os.makedirs("output", exist_ok=True)
            path = f"output/chat_{self.session_id[:8]}.txt"
            with open(path, "w", encoding="utf-8") as f:
                for m in history:
                    f.write(f"[{m['role'].upper()}]\n{m['content']}\n\n")
            self.timeline.add_log(f"Exported to {path}", "end")
        except OSError as exc:
            self.timeline.add_log(f"Export failed: {exc}", "error")

    # ── Event Bus Bridge ─────────────────────────────────────────────────────────
    def _on_bus_event(self, event_type: str, data: Any) -> None:
        """Called from background thread — marshal into Textual main loop."""
        self.call_from_thread(self._handle_ui_event, event_type, data)

    def _handle_ui_event(self, event_type: str, data: Any) -> None:
        """Process agent telemetry events and update TUI widgets."""
        if event_type == "tool_start":
            tool = data.get("tool", "?")
            self.timeline.add_log(f"Running: {tool}", "start")
            self._highlight_pipeline_stage("routing")

        elif event_type == "tool_end":
            tool    = data.get("tool", "?")
            elapsed = data.get("elapsed", 0.0)
            if data.get("success"):
                self.timeline.add_log(f"{tool} done in {elapsed:.1f}s", "end")
                self._highlight_pipeline_stage("complete")
            else:
                err = str(data.get("error", ""))[:50]
                self.timeline.add_log(f"{tool} error: {err}", "error")

        elif event_type == "routing_start":
            self.timeline.add_log("Routing via LangGraph...", "routing")
            self._highlight_pipeline_stage("routing")

        elif event_type == "routing_decision":
            plan = data.get("plan", [])
            plan_str = " → ".join(plan) if plan else "general"
            self.timeline.add_log(f"Plan: {plan_str}", "info")

        elif event_type == "synthesise_start":
            self.timeline.add_log("Synthesising response...", "synth")
            self._highlight_pipeline_stage("synthesizing")

        elif event_type == "synthesise_end":
            self.timeline.add_log("Synthesis complete.", "end")
            self._highlight_pipeline_stage("complete")

        elif event_type == "token_stream":
            # Live-append streamed tokens to the last assistant bubble
            children = list(self.chat_messages_box.children)
            if children:
                last = children[-1]
                if isinstance(last, ChatMessage) and last.role == "assistant":
                    last.append_content(data)
                    self.call_after_refresh(
                        self.chat_messages_box.scroll_end, animate=False
                    )

    def _highlight_pipeline_stage(self, stage_name: str) -> None:
        """Visually activate a status pipeline stage label."""
        for stage in self.query(".pipeline-stage"):
            stage.remove_class("active-stage")
        try:
            self.query_one(f"#stage-{stage_name.lower()}").add_class("active-stage")
        except Exception:
            pass

    # ── Keybinding Actions ───────────────────────────────────────────────────────
    def action_new_session(self) -> None:
        self.session_id = str(uuid.uuid4())
        self._load_session_chat()
        self._reload_sessions_list()
        self.timeline.add_log(f"New session: {self.session_id[:8]}", "info")
        self.chat_input.focus()

    def action_clear_messages(self) -> None:
        delete_session(self.session_id)
        self._load_session_chat()
        self._reload_sessions_list()
        self.timeline.add_log("Session cleared.", "info")

    def action_command_palette(self) -> None:
        def _dispatch(cmd: str) -> None:
            if not cmd:
                return
            if cmd == "/new":
                self.action_new_session()
            elif cmd == "/clear":
                self.action_clear_messages()
            elif cmd == "/quit":
                self.exit()
            elif cmd == "/export":
                self._export_chat()
            elif cmd == "/tools":
                self.timeline.add_log("Use bottom tool tabs to lock a mode.", "info")
            else:
                self.timeline.add_log(f"Unknown command: {cmd}", "error")

        self.push_screen(CommandPaletteModal(), _dispatch)

    # ── Widget Event Handlers ────────────────────────────────────────────────────
    def on_list_view_selected(self, event: ListView.Selected) -> None:
        name = event.item.name
        if name and name.startswith("sess_"):
            sid = name.removeprefix("sess_")
            if sid != self.session_id:
                self.session_id = sid
                self._load_session_chat()
                self._reload_sessions_list()
                self.timeline.add_log(f"Loaded session: {sid[:8]}", "info")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id or ""

        if btn_id == "btn-new":
            self.action_new_session()
        elif btn_id == "btn-clear":
            self.action_clear_messages()
        elif btn_id.startswith("tab_"):
            self.selected_tool = btn_id.removeprefix("tab_")
            self.timeline.add_log(f"Tool locked: {self.selected_tool}", "info")
            self.chat_input.focus()

    def on_input_submitted(self, event) -> None:
        prompt = event.value.strip()
        if not prompt:
            return

        self.chat_input.value = ""

        # Handle slash commands typed directly into the input
        if prompt.startswith("/"):
            self._handle_slash_command(prompt)
            return

        self.timeline.add_log(f"Query: {prompt[:40]}…", "info")
        save_message(self.session_id, "user", prompt)
        self.chat_messages_box.mount(ChatMessage(role="user", content=prompt))
        self.call_after_refresh(self.chat_messages_box.scroll_end, animate=False)
        self._run_agent(prompt)

    def _handle_slash_command(self, cmd: str) -> None:
        dispatch = {
            "/new":    self.action_new_session,
            "/clear":  self.action_clear_messages,
            "/quit":   self.exit,
            "/export": self._export_chat,
        }
        action = dispatch.get(cmd)
        if action:
            action()
        else:
            self.timeline.add_log(f"Unknown command: {cmd}", "error")

    # ── Background Agent Worker ──────────────────────────────────────────────────
    @work(exclusive=True)
    async def _run_agent(self, prompt: str) -> None:
        """
        Runs the agent pipeline in a background worker thread.
        Handles:
          1. Cache hit → instant reply
          2. Streamable tool → live token streaming
          3. Multi-step LangGraph execution → synthesised final output
        """
        try:
            use_cache = self.selected_tool == "auto"

            # 1. Cache lookup
            cached = get_cached_response(prompt) if use_cache else None
            if cached:
                self.timeline.add_log("⚡ Cache hit.", "end")
                save_message(self.session_id, "assistant", cached, tool_used="cache")
                self.chat_messages_box.mount(
                    ChatMessage(role="assistant", content=cached, tool_plan=["cache"])
                )
                self.call_after_refresh(self.chat_messages_box.scroll_end, animate=False)
                self._reload_sessions_list()
                return

            # 2. Direct streaming tool
            if self.selected_tool in _STREAMABLE_TOOLS:
                await self._run_streaming_tool(prompt, use_cache)

            # 3. LangGraph multi-step routing
            else:
                await self._run_graph(prompt, use_cache)

            # Refresh stats
            self._reload_sessions_list()
            count = len(load_history(self.session_id, limit=200))
            self.lbl_stats_msgs.update(f"Messages: {count}")

        except Exception as exc:
            msg = f"Worker error: {exc}"
            self.timeline.add_log(msg, "error")
            self.chat_messages_box.mount(ChatMessage(role="system", content=msg))
            self.call_after_refresh(self.chat_messages_box.scroll_end, animate=False)

    async def _run_streaming_tool(self, prompt: str, use_cache: bool) -> None:
        EventBus.publish("tool_start", {"tool": self.selected_tool, "input": prompt})

        msg_widget = ChatMessage(role="assistant", content="", tool_plan=[self.selected_tool])
        self.chat_messages_box.mount(msg_widget)
        self.call_after_refresh(self.chat_messages_box.scroll_end, animate=False)

        loop = asyncio.get_running_loop()
        stream = await loop.run_in_executor(
            None, lambda: stream_tool_output(self.selected_tool, prompt)
        )

        import time
        t0 = time.perf_counter()
        full_response = ""

        if stream:
            for chunk in stream:
                chunk_text = getattr(chunk, "content", str(chunk))
                full_response += chunk_text
                EventBus.publish("token_stream", chunk_text)
                await asyncio.sleep(0.01)

        elapsed = time.perf_counter() - t0
        EventBus.publish("tool_end", {"tool": self.selected_tool, "success": True, "elapsed": elapsed})

        save_message(self.session_id, "assistant", full_response, tool_used=self.selected_tool)
        if use_cache:
            cache_response(prompt, full_response, self.selected_tool)

    async def _run_graph(self, prompt: str, use_cache: bool) -> None:
        EventBus.publish("routing_start")

        history = load_history(self.session_id, limit=10)
        # Exclude the current user turn (already saved before this worker ran)
        if history and history[-1]["role"] == "user":
            history = history[:-1]

        base_state = {
            **INITIAL_STATE,
            "user_input":   prompt,
            "chat_history": history or [],
        }
        if self.selected_tool != "auto":
            base_state["tool_selected"] = self.selected_tool
            base_state["tool_input"]    = prompt

        config = {"configurable": {"thread_id": self.session_id}}
        loop   = asyncio.get_running_loop()

        steps = await loop.run_in_executor(
            None,
            lambda: list(graph.stream(base_state, config=config, stream_mode="updates")),
        )

        final_output = "No output was produced."
        tool_plan    = ["general"]

        for step in steps:
            for node_name, node_output in step.items():
                if node_name == "master":
                    tool_plan = node_output.get("tool_plan") or [
                        node_output.get("tool_selected", "general")
                    ]
                    EventBus.publish("routing_decision", {"plan": tool_plan})

                elif node_name == "synthesise":
                    final_output = (
                        node_output.get("final_output")
                        or node_output.get("tool_output")
                        or final_output
                    )
                    EventBus.publish("synthesise_end")

        save_message(self.session_id, "assistant", final_output, tool_used=tool_plan[0])
        self.chat_messages_box.mount(
            ChatMessage(role="assistant", content=final_output, tool_plan=tool_plan)
        )
        self.call_after_refresh(self.chat_messages_box.scroll_end, animate=False)

        if use_cache:
            cache_response(prompt, final_output, tool_plan[0])