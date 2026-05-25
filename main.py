#!/usr/bin/env python3
"""
main.py — AGNI TUI Entry Point

Run with:
    python main.py
"""

import os
import sys

# ── HuggingFace offline mode — eliminates slow startup weight checks ──────────
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from dotenv import load_dotenv
load_dotenv()

# Instrument agent tools with EventBus hooks before app launches
from ui.tool_wrapper import wrap_tools_for_tui
wrap_tools_for_tui()

from ui.app import ApnaAgentApp


if __name__ == "__main__":
    ApnaAgentApp().run()