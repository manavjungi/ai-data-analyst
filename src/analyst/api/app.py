import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from fastapi.responses import JSONResponse

from analyst import __version__
from analyst.api.routes import router
from analyst.api.sessions import SessionManager
from analyst.config import Settings, get_settings
from analyst.errors import AnalystError, LLMError, NotFoundError, SessionBusyError
from analyst.llm.client import ChatModel
from analyst.logging_config import setup_logging

log = logging.getLogger(__name__)

SESSION_IN_PATH = re.compile(r"(/sessions/[^/]{6})[^/]*")

ERROR_STATUS: list[tuple[type[AnalystError], int]] = [
    (NotFoundError, status.HTTP_404_NOT_FOUND),
    (SessionBusyError, status.HTTP_409_CONFLICT),
    (LLMError, status.HTTP_502_BAD_GATEWAY),
    (AnalystError, status.HTTP_400_BAD_REQUEST),
]


def create_app(settings: Settings | None = None, llm: ChatModel | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        app.state.sessions.close_all()

    app = FastAPI(
        title="AI Data Analyst API",
        version=__version__,
        description="Upload CSV files and ask questions about them in natural language.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.sessions = SessionManager(settings, llm=llm)
    app.include_router(router)
    app.middleware("http")(_request_context)
    app.add_exception_handler(AnalystError, _analyst_error)
    app.add_exception_handler(Exception, _unexpected_error)
    return app


async def _request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    log.info(
        "request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": SESSION_IN_PATH.sub(r"\1...", request.url.path),
            "status": response.status_code,
            "latency_ms": int((time.perf_counter() - start) * 1000),
        },
    )
    return response


async def _analyst_error(request: Request, exc: Exception) -> JSONResponse:
    code = next(code for cls, code in ERROR_STATUS if isinstance(exc, cls))
    return _error_response(request, str(exc), code)


async def _unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error", extra={"request_id": _request_id(request)})
    return _error_response(
        request, "Unexpected server error.", status.HTTP_500_INTERNAL_SERVER_ERROR
    )


def _error_response(request: Request, message: str, code: int) -> JSONResponse:
    request_id = _request_id(request)
    return JSONResponse(
        {"error": message, "request_id": request_id},
        status_code=code,
        headers={"x-request-id": request_id} if request_id else None,
    )


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)
