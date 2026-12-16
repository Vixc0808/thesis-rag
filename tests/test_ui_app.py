from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.ui import client

APP = str(Path(__file__).resolve().parents[1] / "app" / "ui" / "streamlit_app.py")


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()

SETTINGS = {
    "top_k": 5,
    "min_score": 0.35,
    "llm_backend": "ollama",
    "ollama_model": "qwen2.5:7b",
    "embed_model": "BAAI/bge-m3",
}


def healthy():
    return {
        "status": "ok",
        "reasons": [],
        "ollama_model": "qwen2.5:7b",
        "embed_model": "BAAI/bge-m3",
    }


def test_app_renders(monkeypatch):
    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(client, "list_documents", lambda: [])
    monkeypatch.setattr(client, "get_settings", lambda: dict(SETTINGS))

    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "私有文档知识库问答系统"


def test_app_shows_api_error(monkeypatch):
    def boom():
        raise client.APIError("ollama_unavailable", "无法连接", 503)

    monkeypatch.setattr(client, "health", boom)
    monkeypatch.setattr(client, "list_documents", lambda: [])
    monkeypatch.setattr(client, "get_settings", lambda: dict(SETTINGS))

    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.exception
    assert any("ollama_unavailable" in item.value for item in app.error)


def test_empty_state_guidance(monkeypatch):
    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(client, "list_documents", lambda: [])
    monkeypatch.setattr(client, "get_settings", lambda: dict(SETTINGS))

    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.exception
    assert any("知识库为空" in item.value for item in app.markdown)


def test_stats_show_document_count(monkeypatch):
    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(
        client,
        "list_documents",
        lambda: [
            {
                "doc_id": "abc12345",
                "file": "a.md",
                "path": "uploads/a.md",
                "file_hash": "1",
                "chunks": 3,
                "exists": True,
            }
        ],
    )
    monkeypatch.setattr(client, "get_settings", lambda: dict(SETTINGS))

    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.exception
    card_values = " ".join(item.value for item in app.markdown)
    assert "文档数" in card_values
    assert ">1<" in card_values
    assert ">3<" in card_values


def test_settings_form_calls_update(monkeypatch):
    calls = {}

    def fake_update(**changes):
        calls.update(changes)
        return {**SETTINGS, **changes}

    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(client, "list_documents", lambda: [])
    monkeypatch.setattr(client, "get_settings", lambda: dict(SETTINGS))
    monkeypatch.setattr(client, "update_settings", fake_update)

    app = AppTest.from_file(APP).run(timeout=30)
    app.number_input(key="settings_top_k").set_value(7)
    submit = [button for button in app.button if button.label == "保存"][0]
    submit.click().run()
    assert calls["top_k"] == 7


def test_settings_clear_key_sends_empty_string(monkeypatch):
    calls = {}

    def fake_update(**changes):
        calls.update(changes)
        return {**SETTINGS, **changes}

    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(client, "list_documents", lambda: [])
    monkeypatch.setattr(client, "get_settings", lambda: dict(SETTINGS))
    monkeypatch.setattr(client, "update_settings", fake_update)

    app = AppTest.from_file(APP).run(timeout=30)
    app.checkbox(key="settings_clear_key").set_value(True)
    submit = [button for button in app.button if button.label == "保存"][0]
    submit.click().run()

    assert calls["cloud_api_key"] == ""


def test_settings_clear_key_blocked_on_cloud(monkeypatch):
    calls = {}

    def fake_update(**changes):
        calls.update(changes)
        return {**SETTINGS, **changes}

    cloud_settings = {**SETTINGS, "llm_backend": "cloud"}
    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(client, "list_documents", lambda: [])
    monkeypatch.setattr(client, "get_settings", lambda: dict(cloud_settings))
    monkeypatch.setattr(client, "update_settings", fake_update)

    app = AppTest.from_file(APP).run(timeout=30)
    app.checkbox(key="settings_clear_key").set_value(True)
    submit = [button for button in app.button if button.label == "保存"][0]
    submit.click().run()

    assert calls == {}  # 被拦截时 update_settings 完全不被调用，任何设置都不保存
    assert any("不能清空" in item.value for item in app.error)


def test_chat_defaults_follow_backend_settings(monkeypatch):
    runtime = {**SETTINGS, "top_k": 9, "min_score": 0.55}
    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(client, "list_documents", lambda: [])
    monkeypatch.setattr(client, "get_settings", lambda: dict(runtime))

    app = AppTest.from_file(APP).run(timeout=30)

    assert app.number_input(key="chat_top_k").value == 9
    assert app.number_input(key="chat_min_score").value == 0.55


def test_settings_save_syncs_chat_defaults(monkeypatch):
    runtime = dict(SETTINGS)
    calls = {}

    def fake_get_settings():
        return dict(runtime)

    def fake_update(**changes):
        calls.update(changes)
        for key, value in changes.items():
            if value is not None:
                runtime[key] = value
        return dict(runtime)

    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(client, "list_documents", lambda: [])
    monkeypatch.setattr(client, "get_settings", fake_get_settings)
    monkeypatch.setattr(client, "update_settings", fake_update)

    app = AppTest.from_file(APP).run(timeout=30)
    app.number_input(key="settings_top_k").set_value(7)
    app.number_input(key="settings_min_score").set_value(0.4)
    submit = [button for button in app.button if button.label == "保存"][0]
    submit.click().run(timeout=30)

    assert calls["top_k"] == 7
    assert calls["min_score"] == 0.4
    assert app.number_input(key="chat_top_k").value == 7
    assert app.number_input(key="chat_min_score").value == 0.4


def test_stream_error_marks_incomplete_and_skips_history(monkeypatch):
    captured_history = []

    def broken_stream(question, history=None, top_k=None, min_score=None):
        captured_history.append(list(history or []))
        yield {"delta": "半截答案"}
        raise client.APIError("timeout", "生成中断")

    monkeypatch.setattr(client, "health", healthy)
    monkeypatch.setattr(client, "list_documents", lambda: [])
    monkeypatch.setattr(client, "get_settings", lambda: dict(SETTINGS))
    monkeypatch.setattr(client, "stream_chat", broken_stream)

    app = AppTest.from_file(APP).run(timeout=30)
    app.chat_input[0].set_value("第一次问题").run(timeout=30)
    messages = app.session_state["messages"]
    assert messages[-1].get("incomplete") is True
    assert "半截答案" in messages[-1]["content"]

    def ok_stream(question, history=None, top_k=None, min_score=None):
        captured_history.append(list(history or []))
        yield {
            "done": True,
            "answer": "完整回答",
            "citations": [],
            "context_sources": [],
        }

    monkeypatch.setattr(client, "stream_chat", ok_stream)
    app.chat_input[0].set_value("第二次问题").run(timeout=30)

    second_history = captured_history[-1]
    assert all("半截答案" not in item["content"] for item in second_history)
    assert any(item["content"] == "第一次问题" for item in second_history)
    assert any("生成中断" in item.value for item in app.warning)
