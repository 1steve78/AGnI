"""
screens.py — AGNI Modal Screens
Defines: CommandPaletteModal
"""

from textual.app import ComposeResult
from textual.containers import Container
from textual.screen import ModalScreen
from textual.widgets import Button, Label, ListItem, ListView


# ── VSCode-Style Command Palette ────────────────────────────────────────────────
class CommandPaletteModal(ModalScreen[str]):
    """
    Ctrl+K command palette overlay.
    Returns the selected slash-command string via dismiss().
    """

    COMMANDS = [
        ("🆕  /new      — Start a new conversation",          "/new"),
        ("🧹  /clear    — Clear current conversation",         "/clear"),
        ("📥  /export   — Export chat history to .txt",        "/export"),
        ("🔧  /tools    — View tool lock options",             "/tools"),
        ("❌  /quit     — Exit AGNI TUI",                      "/quit"),
    ]

    def compose(self) -> ComposeResult:
        with Container(id="command-dialog"):
            yield Label("⌘  COMMAND PALETTE", id="command-title")
            yield Label("Type or select a command", id="command-hint")
            with ListView(id="command-list"):
                for label_text, value in self.COMMANDS:
                    item_id = f"cmd_{value.lstrip('/')}"
                    yield ListItem(Label(label_text), id=item_id)
            yield Button("✕  Cancel", variant="error", id="cmd-cancel")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if event.item.id:
            # Reconstruct the slash command from the item id
            cmd = "/" + event.item.id.replace("cmd_", "", 1)
            self.dismiss(cmd)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cmd-cancel":
            self.dismiss("")