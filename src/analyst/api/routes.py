import json
import logging
import queue
import threading
from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, UploadFile, status
from fastapi.responses import StreamingResponse

from analyst.api.schemas import (
    ChatIn,
    ChatOut,
    FileLoaded,
    FileRejected,
    HealthOut,
    SessionOut,
    TableOut,
    UploadOut,
)
from analyst.api.serialize import chat_out, table_out
from analyst.api.sessions import Session, SessionManager
from analyst.config import Settings
from analyst.data.validation import validate_csv
from analyst.errors import AnalystError, CSVValidationError, DataStoreError

log = logging.getLogger(__name__)
router = APIRouter()


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_sessions(request: Request) -> SessionManager:
    return request.app.state.sessions


def get_session(
    session_id: str, sessions: Annotated[SessionManager, Depends(get_sessions)]
) -> Session:
    return sessions.get(session_id)


SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionsDep = Annotated[SessionManager, Depends(get_sessions)]
SessionDep = Annotated[Session, Depends(get_session)]


@router.get("/health", tags=["system"])
def health(settings: SettingsDep, sessions: SessionsDep) -> HealthOut:
    return HealthOut(status="ok", model=settings.llm_model, sessions=len(sessions))


@router.post("/sessions", status_code=status.HTTP_201_CREATED, tags=["sessions"])
def create_session(sessions: SessionsDep) -> SessionOut:
    return _session_out(sessions.create())


@router.get("/sessions/{session_id}", tags=["sessions"])
def read_session(session: SessionDep) -> SessionOut:
    return _session_out(session)


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["sessions"])
def delete_session(session_id: str, sessions: SessionsDep) -> None:
    sessions.delete(session_id)


@router.post("/sessions/{session_id}/reset", tags=["sessions"])
def reset_conversation(session: SessionDep) -> SessionOut:
    with session.exclusive():
        session.agent.reset()
    return _session_out(session)


@router.post("/sessions/{session_id}/files", tags=["data"])
def upload_files(
    session: SessionDep, settings: SettingsDep, files: Annotated[list[UploadFile], File()]
) -> UploadOut:
    """Validate and load CSV files. Each file succeeds or fails on its own."""
    loaded, rejected = [], []
    with session.exclusive():
        for upload in files:
            filename = upload.filename or "upload.csv"
            raw = upload.file.read(settings.max_upload_bytes + 1)
            try:
                validated = validate_csv(filename, raw, settings.max_upload_bytes)
                info = session.store.add_table(validated)
            except (CSVValidationError, DataStoreError) as e:
                rejected.append(FileRejected(filename=filename, error=str(e)))
                continue
            loaded.append(
                FileLoaded(filename=filename, table=table_out(info), warnings=validated.warnings)
            )
    log.info("files uploaded", extra={"loaded": len(loaded), "rejected": len(rejected)})
    return UploadOut(loaded=loaded, rejected=rejected, tables=_tables(session))


@router.post("/sessions/{session_id}/samples", tags=["data"])
def load_samples(session: SessionDep, settings: SettingsDep) -> UploadOut:
    """Load the bundled sample datasets into the session."""
    loaded, rejected = [], []
    with session.exclusive():
        loaded_names = {t.source_file for t in session.store.tables}
        for path in sorted(settings.samples_dir.glob("*.csv")):
            if path.name in loaded_names:
                continue
            try:
                validated = validate_csv(path.name, path.read_bytes(), settings.max_upload_bytes)
                info = session.store.add_table(validated)
            except (CSVValidationError, DataStoreError) as e:
                rejected.append(FileRejected(filename=path.name, error=str(e)))
                continue
            loaded.append(
                FileLoaded(filename=path.name, table=table_out(info), warnings=validated.warnings)
            )
    return UploadOut(loaded=loaded, rejected=rejected, tables=_tables(session))


@router.delete(
    "/sessions/{session_id}/tables/{table}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["data"],
)
def delete_table(table: str, session: SessionDep) -> None:
    with session.exclusive():
        session.store.drop_table(table)


@router.post("/sessions/{session_id}/chat", tags=["chat"])
def chat(body: ChatIn, session: SessionDep) -> ChatOut:
    with session.exclusive():
        response = session.agent.ask(body.question)
    return chat_out(response)


@router.post("/sessions/{session_id}/chat/stream", tags=["chat"])
def chat_stream(body: ChatIn, session: SessionDep) -> StreamingResponse:
    """Server-Sent Events: `progress` events while the agent works, then `result` or `error`."""
    session.acquire()
    events: queue.Queue[tuple[str, dict] | None] = queue.Queue()

    def work() -> None:
        try:
            response = session.agent.ask(
                body.question, on_event=lambda e: events.put(("progress", asdict(e)))
            )
            events.put(("result", chat_out(response).model_dump(mode="json")))
        except AnalystError as e:
            events.put(("error", {"error": str(e), "type": type(e).__name__}))
        except Exception:
            log.exception("streaming chat failed")
            events.put(("error", {"error": "Unexpected server error.", "type": "Exception"}))
        finally:
            session.release()
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream() -> Iterator[str]:
        while (item := events.get()) is not None:
            kind, payload = item
            yield f"event: {kind}\ndata: {json.dumps(payload)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


def _tables(session: Session) -> list[TableOut]:
    return [table_out(t) for t in session.store.tables]


def _session_out(session: Session) -> SessionOut:
    return SessionOut(
        session_id=session.id,
        tables=_tables(session),
        history_messages=len(session.agent.history),
    )
