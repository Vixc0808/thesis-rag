import json
import os
from collections.abc import Iterator

import requests


class APIError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 0) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.status = status


def base_url() -> str:
    return os.getenv("KB_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _raise_for(response: requests.Response) -> None:
    if response.status_code < 400:
        return
    try:
        data = response.json()
    except ValueError:
        data = {}
    code = data.get("error", f"http_{response.status_code}")
    message = data.get("message", (response.text or "")[:200])
    raise APIError(code, message, response.status_code)


def _request(method: str, path: str, timeout: float = 120.0, **kwargs):
    response = requests.request(method, base_url() + path, timeout=timeout, **kwargs)
    _raise_for(response)
    return response.json()


def health() -> dict:
    return _request("GET", "/health", timeout=10.0)


def list_documents() -> list[dict]:
    return _request("GET", "/documents")


def upload_document(filename: str, data: bytes, content_type: str = "application/octet-stream") -> dict:
    return _request(
        "POST",
        "/documents",
        files={"file": (filename, data, content_type)},
        timeout=600.0,
    )


def delete_document(doc_id: str, delete_file: bool = False) -> dict:
    suffix = "?delete_file=true" if delete_file else ""
    return _request("DELETE", f"/documents/{doc_id}{suffix}")


def chat(
    question: str,
    history: list[dict] | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
) -> dict:
    payload = {
        "question": question,
        "history": history or [],
        "top_k": top_k,
        "min_score": min_score,
    }
    return _request("POST", "/chat", json=payload, timeout=600.0)


def stream_chat(
    question: str,
    history: list[dict] | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
) -> Iterator[dict]:
    payload = {
        "question": question,
        "history": history or [],
        "top_k": top_k,
        "min_score": min_score,
        "stream": True,
    }
    response = requests.post(
        base_url() + "/chat",
        json=payload,
        stream=True,
        timeout=600.0,
    )
    _raise_for(response)
    with response:
        for raw in response.iter_lines(decode_unicode=True):
            if not raw or not raw.startswith("data: "):
                continue
            yield json.loads(raw[6:])


def rebuild() -> dict:
    return _request("POST", "/rebuild", timeout=1800.0)


def reconcile() -> dict:
    return _request("POST", "/reconcile", timeout=600.0)


def get_settings() -> dict:
    return _request("GET", "/settings")


def update_settings(**changes) -> dict:
    payload = {key: value for key, value in changes.items() if value is not None}
    return _request("PUT", "/settings", json=payload)
