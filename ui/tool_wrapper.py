"""
tool_wrapper.py — AGNI Dynamic Tool Instrumentation
Wraps each agent tool with EventBus publish hooks for live TUI telemetry.
"""

import time
from typing import Callable

from ui.events import EventBus


_tools_wrapped: bool = False


def wrap_tools_for_tui() -> None:
    """
    Monkey-patches every entry in seo_agent.agent.TOOLS with a wrapper that:
      • publishes tool_start before execution
      • publishes tool_end with elapsed time on success or error
    Idempotent — safe to call multiple times.
    """
    global _tools_wrapped
    if _tools_wrapped:
        return

    # Lazy import to avoid circular dependencies at module load time
    from seo_agent.agent import TOOLS  # type: ignore

    originals = dict(TOOLS)

    for name, func in originals.items():
        TOOLS[name] = _make_wrapped_tool(name, func)

    _tools_wrapped = True


def _make_wrapped_tool(
    tool_name: str,
    original_func: Callable[[str], str],
) -> Callable[[str], str]:
    """Factory: returns an instrumented version of a single tool function."""

    def wrapped(input_text: str) -> str:
        EventBus.publish("tool_start", {"tool": tool_name, "input": input_text})
        t0 = time.perf_counter()
        try:
            result = original_func(input_text)
            elapsed = time.perf_counter() - t0
            EventBus.publish(
                "tool_end",
                {"tool": tool_name, "success": True, "elapsed": elapsed},
            )
            return result
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            EventBus.publish(
                "tool_end",
                {"tool": tool_name, "success": False, "error": str(exc), "elapsed": elapsed},
            )
            raise

    wrapped.__name__ = f"wrapped_{tool_name}"
    return wrapped