"""Per-browser chat history, kept server-side in memory and keyed by a cookie.

Single household, single process: an in-memory LRU is enough. History is lost on restart,
which is fine for a chat about manuals.
"""

from __future__ import annotations

import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from companion.llm.base import Message

COOKIE = "companion_chat"


@dataclass
class PendingTurn:
    """A question accepted by ``POST /chat`` and answered by the stream endpoint."""

    question: str
    item_id: str | None


@dataclass
class ChatSession:
    id: str
    history: list[Message] = field(default_factory=list)
    #: The item the conversation is about, so follow-ups ("and the capacity?") stay on it.
    item_id: str | None = None
    pending: dict[str, PendingTurn] = field(default_factory=dict)
    touched: float = field(default_factory=time.monotonic)

    def add_pending(self, turn: PendingTurn) -> str:
        turn_id = secrets.token_urlsafe(9)
        self.pending[turn_id] = turn
        while len(self.pending) > 5:
            self.pending.pop(next(iter(self.pending)))
        return turn_id

    def record(self, question: str, answer: str, max_messages: int) -> None:
        self.history += [
            Message(role="user", content=question),
            Message(role="assistant", content=answer),
        ]
        del self.history[:-max_messages]


class ChatSessions:
    def __init__(self, *, max_sessions: int = 500, max_messages: int = 20) -> None:
        self.max_sessions = max_sessions
        self.max_messages = max_messages
        self._sessions: OrderedDict[str, ChatSession] = OrderedDict()

    def get(self, session_id: str | None) -> ChatSession | None:
        session = self._sessions.get(session_id or "")
        if session is not None:
            session.touched = time.monotonic()
            self._sessions.move_to_end(session.id)
        return session

    def get_or_create(self, session_id: str | None) -> ChatSession:
        session = self.get(session_id)
        if session is None:
            session = ChatSession(id=secrets.token_urlsafe(18))
            self._sessions[session.id] = session
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        return session

    def reset(self, session_id: str | None) -> None:
        self._sessions.pop(session_id or "", None)
