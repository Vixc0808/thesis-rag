import pytest

from app.ui import client


class FakeResponse:
    def __init__(self, status_code=200, payload=None, lines=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self._lines = lines or []
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def iter_lines(self, decode_unicode=True):
        yield from self._lines

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_health_ok(monkeypatch):
    monkeypatch.setattr(
        client.requests,
        "request",
        lambda *a, **k: FakeResponse(payload={"status": "ok"}),
    )
    assert client.health()["status"] == "ok"


def test_error_maps_to_api_error(monkeypatch):
    monkeypatch.setattr(
        client.requests,
        "request",
        lambda *a, **k: FakeResponse(
            status_code=503,
            payload={"error": "model_missing", "message": "模型不存在"},
        ),
    )
    with pytest.raises(client.APIError) as excinfo:
        client.chat("问题")
    assert excinfo.value.code == "model_missing"
    assert excinfo.value.status == 503


def test_upload_builds_multipart(monkeypatch):
    captured = {}

    def fake_request(method, url, timeout=120.0, **kwargs):
        captured.update(kwargs)
        return FakeResponse(payload={"chunks": 1})

    monkeypatch.setattr(client.requests, "request", fake_request)
    result = client.upload_document("a.md", b"content", "text/markdown")
    assert result["chunks"] == 1
    assert captured["files"]["file"][0] == "a.md"


def test_delete_uses_query_flag(monkeypatch):
    captured = {}

    def fake_request(method, url, timeout=120.0, **kwargs):
        captured["url"] = url
        return FakeResponse(payload={"deleted": True})

    monkeypatch.setattr(client.requests, "request", fake_request)
    client.delete_document("abc", delete_file=True)
    assert captured["url"].endswith("/documents/abc?delete_file=true")


def test_update_settings_drops_none(monkeypatch):
    captured = {}

    def fake_request(method, url, timeout=120.0, **kwargs):
        captured.update(kwargs)
        return FakeResponse(payload={"top_k": 7})

    monkeypatch.setattr(client.requests, "request", fake_request)
    client.update_settings(top_k=7, min_score=None)
    assert captured["json"] == {"top_k": 7}


def test_update_settings_keeps_empty_string(monkeypatch):
    captured = {}

    def fake_request(method, url, timeout=120.0, **kwargs):
        captured.update(kwargs)
        return FakeResponse(payload={"cloud_api_key": ""})

    monkeypatch.setattr(client.requests, "request", fake_request)
    client.update_settings(cloud_api_key="")
    assert captured["json"] == {"cloud_api_key": ""}


def test_stream_chat_parses_events(monkeypatch):
    lines = [
        'data: {"delta": "答"}',
        "",
        'data: {"done": true, "citations": [{"index": 1}]}',
    ]
    monkeypatch.setattr(
        client.requests,
        "post",
        lambda *a, **k: FakeResponse(lines=lines),
    )
    events = list(client.stream_chat("问题"))
    assert events[0]["delta"] == "答"
    assert events[-1]["done"] is True
    assert events[-1]["citations"][0]["index"] == 1
