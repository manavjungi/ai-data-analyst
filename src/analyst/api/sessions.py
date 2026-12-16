import logging
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from analyst.agent import Agent, create_agent
from analyst.config import Settings
from analyst.data.store import DataStore
from analyst.errors import NotFoundError, SessionBusyError
from analyst.llm.client import ChatModel, LLMClient, LLMReply, Message

log = logging.getLogger(__name__)


@dataclass
class Session:
    id: str
    store: DataStore
    agent: Agent
    created_at: float
    last_used: float
    _busy: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def acquire(self) -> None:
        """Claim the session for one request; a concurrent request gets SessionBusyError."""
        if not self._busy.acquire(blocking=False):
            raise SessionBusyError("This session is busy with another request. Try again shortly.")

    def release(self) -> None:
        self._busy.release()

    @contextmanager
    def exclusive(self) -> Iterator["Session"]:
        self.acquire()
        try:
            yield self
        finally:
            self.release()


class SessionManager:
    """In-memory sessions with idle expiry and a cap that evicts the least recently used."""

    def __init__(
        self,
        settings: Settings,
        llm: ChatModel | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._llm = llm
        self._clock = clock
        self._ttl = settings.session_ttl_minutes * 60
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._sessions)

    def create(self) -> Session:
        store = DataStore(
            max_tables=self._settings.max_files_per_session,
            max_rows=self._settings.query_max_rows,
            query_timeout_s=self._settings.query_timeout_s,
            memory_limit=self._settings.db_memory_limit,
        )
        agent = create_agent(store, self._settings, llm=_LazyChatModel(self._shared_llm))
        now = self._clock()
        session = Session(secrets.token_urlsafe(16), store, agent, now, now)
        with self._lock:
            self._evict_expired()
            while len(self._sessions) >= self._settings.max_sessions:
                oldest = min(self._sessions.values(), key=lambda s: s.last_used)
                self._close(oldest.id, reason="capacity")
            self._sessions[session.id] = session
        log.info("session created", extra={"session": session.id[:8], "sessions": len(self)})
        return session

    def get(self, session_id: str) -> Session:
        with self._lock:
            self._evict_expired()
            session = self._sessions.get(session_id)
            if session is None:
                raise NotFoundError("Session not found or expired. Start a new session.")
            session.last_used = self._clock()
            return session

    def delete(self, session_id: str) -> None:
        with self._lock:
            if session_id not in self._sessions:
                raise NotFoundError("Session not found or expired.")
            self._close(session_id, reason="deleted")

    def close_all(self) -> None:
        with self._lock:
            for session_id in list(self._sessions):
                self._close(session_id, reason="shutdown")

    def _shared_llm(self) -> ChatModel:
        if self._llm is None:
            self._llm = LLMClient(self._settings)
        return self._llm

    def _evict_expired(self) -> None:
        cutoff = self._clock() - self._ttl
        for session in [s for s in self._sessions.values() if s.last_used < cutoff]:
            self._close(session.id, reason="expired")

    def _close(self, session_id: str, reason: str) -> None:
        session = self._sessions.pop(session_id)
        session.store.close()
        log.info("session closed", extra={"session": session_id[:8], "reason": reason})


class _LazyChatModel:
    """Defers creating the shared LLM client until the first question is asked."""

    def __init__(self, factory: Callable[[], ChatModel]) -> None:
        self._factory = factory

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMReply:
        return self._factory().chat(messages, tools, tool_choice)
