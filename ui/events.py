"""
events.py — AGNI Decoupled Pub/Sub Event Bus
Handles thread-safe event communication between agent workers and the TUI.
"""

from typing import Any, Callable, List


class EventBus:
    """
    Lightweight publish-subscribe event bus.
    Listeners are called synchronously — use call_from_thread on the TUI side
    to safely marshal cross-thread updates into the Textual main loop.
    """

    _listeners: List[Callable[[str, Any], None]] = []

    @classmethod
    def subscribe(cls, listener: Callable[[str, Any], None]) -> None:
        """Register a listener function for all events."""
        if listener not in cls._listeners:
            cls._listeners.append(listener)

    @classmethod
    def unsubscribe(cls, listener: Callable[[str, Any], None]) -> None:
        """Remove a previously registered listener."""
        try:
            cls._listeners.remove(listener)
        except ValueError:
            pass

    @classmethod
    def publish(cls, event_type: str, data: Any = None) -> None:
        """
        Broadcast an event to all subscribers.
        Swallows individual listener exceptions to preserve bus stability.
        """
        for listener in cls._listeners:
            try:
                listener(event_type, data)
            except Exception:
                pass