"""
Obsidian MCP Server
A local MCP server that lets Claude read, search, create, and edit notes
in your Obsidian vault.
"""

import os
import glob
import asyncio
from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

load_dotenv()
# ── Configuration ────────────────────────────────────────────────────────────
# Set your vault path here, or pass OBSIDIAN_VAULT env variable at runtime.

DEFAULT_VAULT = os.path.expanduser("~/obsidian-vault")
VAULT_PATH = Path(os.environ.get("OBSIDIAN_VAULT", DEFAULT_VAULT))

app = Server("obsidian-mcp")


# ── Helpers ───────────────────────────────────────────────────────────────────

def resolve_note_path(name: str) -> Path:
    """Resolve a note name/path to an absolute path inside the vault."""
    if not name.endswith(".md"):
        name += ".md"
    path = VAULT_PATH / name
    # Safety: make sure we stay inside the vault
    path.resolve().relative_to(VAULT_PATH.resolve())
    return path


def all_markdown_files() -> list[Path]:
    return [Path(p) for p in glob.glob(str(VAULT_PATH / "**" / "*.md"), recursive=True)]


# ── Tool Definitions ──────────────────────────────────────────────────────────

@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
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
                        "description": "Relative path to the note, e.g. 'Daily/2025-01-01' or 'Projects/MyProject'",
                    }
                },
            },
        ),
        Tool(
            name="search_notes",
            description="Full-text search across all notes in the vault. Returns matching file paths and the lines that matched.",
            inputSchema={
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Text to search for (case-insensitive)",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of matching notes to return (default 10)",
                        "default": 10,
                    },
                },
            },
        ),
        Tool(
            name="create_note",
            description="Create a new note in the vault. Fails if the note already exists unless overwrite=true.",
            inputSchema={
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path for the new note, e.g. 'Projects/NewIdea'",
                    },
                    "content": {
                        "type": "string",
                        "description": "Markdown content to write into the note",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "If true, overwrite an existing note. Default false.",
                        "default": False,
                    },
                },
            },
        ),
        Tool(
            name="edit_note",
            description="Edit an existing note — either replace its full content or append to it.",
            inputSchema={
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the note to edit",
                    },
                    "content": {
                        "type": "string",
                        "description": "New content or text to append",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["replace", "append"],
                        "description": "'replace' overwrites the note; 'append' adds to the end. Default 'replace'.",
                        "default": "replace",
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
        files = [
            Path(p)
            for p in glob.glob(str(base / "**" / "*.md"), recursive=True)
        ]
        if not files:
            return [TextContent(type="text", text="No notes found.")]
        rel_paths = sorted(str(f.relative_to(VAULT_PATH)) for f in files)
        return [TextContent(type="text", text="\n".join(rel_paths))]

    # ── read_note ─────────────────────────────────────────────────────────────
    elif name == "read_note":
        path = resolve_note_path(arguments["path"])
        if not path.exists():
            return [TextContent(type="text", text=f"Error: Note not found at '{path.relative_to(VAULT_PATH)}'")]
        content = path.read_text(encoding="utf-8")
        return [TextContent(type="text", text=content)]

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
            matched_lines = [
                f"  L{i+1}: {line.strip()}"
                for i, line in enumerate(lines)
                if query in line.lower()
            ]
            if matched_lines:
                rel = str(md_file.relative_to(VAULT_PATH))
                results.append(f"### {rel}\n" + "\n".join(matched_lines[:5]))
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
            return [TextContent(type="text", text=f"Error: Note already exists at '{path.relative_to(VAULT_PATH)}'. Use overwrite=true to replace it.")]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(arguments["content"], encoding="utf-8")
        return [TextContent(type="text", text=f"Created note: {path.relative_to(VAULT_PATH)}")]

    # ── edit_note ─────────────────────────────────────────────────────────────
    elif name == "edit_note":
        path = resolve_note_path(arguments["path"])
        if not path.exists():
            return [TextContent(type="text", text=f"Error: Note not found at '{path.relative_to(VAULT_PATH)}'")]
        mode = arguments.get("mode", "replace")
        if mode == "append":
            existing = path.read_text(encoding="utf-8")
            path.write_text(existing + "\n" + arguments["content"], encoding="utf-8")
            return [TextContent(type="text", text=f"Appended to note: {path.relative_to(VAULT_PATH)}")]
        else:
            path.write_text(arguments["content"], encoding="utf-8")
            return [TextContent(type="text", text=f"Replaced content of note: {path.relative_to(VAULT_PATH)}")]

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
