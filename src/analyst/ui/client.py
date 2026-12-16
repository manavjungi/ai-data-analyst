import json
from collections.abc import Callable
from typing import Any

import httpx

ProgressHandler = Callable[[dict[str, Any]], None]


class APIError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class AnalystClient:
    """HTTP client for the AI Data Analyst API. The UI talks to the backend only through this."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def create_session(self) -> dict[str, Any]:
        return self._request("POST", "/sessions")

    def get_session(self, session_id: str) -> dict[str, Any]:
        return self._request("GET", f"/sessions/{session_id}")

    def reset(self, session_id: str) -> dict[str, Any]:
        return self._request("POST", f"/sessions/{session_id}/reset")

    def load_samples(self, session_id: str) -> dict[str, Any]:
        return self._request("POST", f"/sessions/{session_id}/samples")

    def upload(self, session_id: str, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        payload = [("files", (name, content, "text/csv")) for name, content in files]
        return self._request("POST", f"/sessions/{session_id}/files", files=payload)

    def delete_table(self, session_id: str, table: str) -> None:
        self._request("DELETE", f"/sessions/{session_id}/tables/{table}")

    def chat(
        self, session_id: str, question: str, on_progress: ProgressHandler | None = None
    ) -> dict[str, Any]:
        """Ask a question over the streaming endpoint, reporting progress as it arrives."""
        url = f"/sessions/{session_id}/chat/stream"
        try:
            with self._http.stream("POST", url, json={"question": question}) as response:
                if response.status_code >= 400:
                    response.read()
                    raise _api_error(response)
                return _consume_events(response, on_progress)
        except httpx.TransportError as e:
            raise APIError(self._unreachable()) from e

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, url, **kwargs)
        except httpx.TransportError as e:
            raise APIError(self._unreachable()) from e
        if response.status_code >= 400:
            raise _api_error(response)
        return response.json() if response.content else None

    def _unreachable(self) -> str:
        return f"Can't reach the analyst API at {self.base_url}. Is the backend running?"


def _consume_events(
    response: httpx.Response, on_progress: ProgressHandler | None
) -> dict[str, Any]:
    event = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            event = line.removeprefix("event: ")
        elif line.startswith("data: "):
            payload = json.loads(line.removeprefix("data: "))
            if event == "progress" and on_progress:
                on_progress(payload)
            elif event == "result":
                return payload
            elif event == "error":
                raise APIError(payload["error"])
    raise APIError("The response ended before an answer arrived. Please try again.")


def _api_error(response: httpx.Response) -> APIError:
    try:
        message = response.json().get("error") or response.json().get("detail")
    except ValueError:
        message = None
    return APIError(
        str(message or f"Request failed ({response.status_code})."), response.status_code
    )
