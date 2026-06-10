"""In-memory conversation history store.

Keeps a bounded window of recent turns per ``session_id`` so the contextual
query rewriter can resolve follow-up questions. This is intentionally simple
(process-local, non-persistent) - swap for Redis/DB if multi-replica history is
required.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque

_MAX_TURNS = 12  # keep the last N messages (user + assistant) per session


class SessionStore:
    """Thread-safe bounded history store keyed by session id."""

    def __init__(self, max_turns: int = _MAX_TURNS) -> None:
        self._max_turns = max_turns
        self._sessions: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_turns))
        self._lock = threading.Lock()

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        with self._lock:
            return list(self._sessions[session_id])

    def append(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            self._sessions[session_id].append({"role": role, "content": content})

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


_store_singleton: SessionStore | None = None


def get_session_store() -> SessionStore:
    global _store_singleton
    if _store_singleton is None:
        _store_singleton = SessionStore()
    return _store_singleton
