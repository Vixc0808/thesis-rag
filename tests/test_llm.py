from types import SimpleNamespace

import httpx
import openai
import pytest

from app.core import llm


def make_backend() -> llm.OllamaBackend:
    return llm.OllamaBackend(model="qwen2.5:7b")


def test_model_missing(monkeypatch):
    def fake_urlopen(*args, **kwargs):
        raise llm.urllib.error.HTTPError("http://x", 404, "Not Found", {}, None)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as excinfo:
        make_backend().chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.code == "model_missing"
    assert "ollama pull qwen2.5:7b" in str(excinfo.value)


def test_http_error(monkeypatch):
    def fake_urlopen(*args, **kwargs):
        raise llm.urllib.error.HTTPError("http://x", 500, "Server Error", {}, None)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as excinfo:
        make_backend().chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.code == "http_error"


def test_ollama_unavailable(monkeypatch):
    def fake_urlopen(*args, **kwargs):
        raise llm.urllib.error.URLError(ConnectionRefusedError(10061, "refused"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as excinfo:
        make_backend().chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.code == "ollama_unavailable"


def test_timeout(monkeypatch):
    def fake_urlopen(*args, **kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as excinfo:
        make_backend().chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.code == "timeout"


def test_stream_error_is_classified(monkeypatch):
    class FailingResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            raise llm.urllib.error.HTTPError("http://x", 404, "Not Found", {}, None)

    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: FailingResponse())
    with pytest.raises(llm.LLMError) as excinfo:
        list(make_backend().stream([{"role": "user", "content": "hi"}]))
    assert excinfo.value.code == "model_missing"


def test_cloud_requires_key():
    with pytest.raises(llm.LLMError) as excinfo:
        llm.CloudBackend(api_key="")
    assert excinfo.value.code == "cloud_not_configured"


def test_unknown_backend():
    settings = SimpleNamespace(
        llm_backend="unknown",
        ollama_base_url="",
        ollama_model="",
        num_ctx=4096,
        temperature=0.2,
        cloud_api_key="",
        cloud_base_url="",
        cloud_model="",
    )
    with pytest.raises(llm.LLMError) as excinfo:
        llm.build_backend(settings)
    assert excinfo.value.code == "unknown_backend"


def _req():
    return httpx.Request("POST", "https://api.example.com/v1/chat/completions")


class _FakeCompletions:
    def __init__(self, result) -> None:
        self._result = result

    def create(self, **kwargs):
        return self._result() if callable(self._result) else self._result


class _FakeClient:
    def __init__(self, result) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(result))


def _cloud(monkeypatch, result) -> llm.CloudBackend:
    backend = llm.CloudBackend(api_key="k")
    monkeypatch.setattr(backend, "_client", lambda: _FakeClient(result))
    return backend


def test_cloud_connection_error(monkeypatch):
    def boom():
        raise openai.APIConnectionError(request=_req())

    with pytest.raises(llm.LLMError) as excinfo:
        _cloud(monkeypatch, boom).chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.code == "cloud_unreachable"


def test_cloud_auth_error(monkeypatch):
    def boom():
        raise openai.AuthenticationError(
            "bad key", response=httpx.Response(401, request=_req()), body=None
        )

    with pytest.raises(llm.LLMError) as excinfo:
        _cloud(monkeypatch, boom).chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.code == "cloud_auth"
    assert "KB_CLOUD_API_KEY" in str(excinfo.value)


def test_cloud_timeout_not_reported_as_unreachable(monkeypatch):
    def boom():
        raise openai.APITimeoutError(request=_req())

    with pytest.raises(llm.LLMError) as excinfo:
        _cloud(monkeypatch, boom).chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.code == "cloud_timeout"


def test_cloud_stream_error_midway(monkeypatch):
    def broken():
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="部"))]
        )
        raise openai.RateLimitError(
            "rate", response=httpx.Response(429, request=_req()), body=None
        )

    with pytest.raises(llm.LLMError) as excinfo:
        list(_cloud(monkeypatch, broken).stream([{"role": "user", "content": "hi"}]))
    assert excinfo.value.code == "cloud_rate_limit"


def test_cloud_bare_api_error_maps_to_cloud_error(monkeypatch):
    def boom():
        raise openai.APIError("boom", request=_req(), body=None)

    with pytest.raises(llm.LLMError) as excinfo:
        _cloud(monkeypatch, boom).chat([{"role": "user", "content": "hi"}])
    assert excinfo.value.code == "cloud_error"
