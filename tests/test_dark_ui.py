"""Offline smoke tests: multi-conversation state and dark-mode assets."""
from pathlib import Path

from tmu_e0.ui import (
    CSS_PATH, LOGO_PATH, SUGGESTED_QUESTIONS, _active_thread,
    _init_state, _new_chat, _set_thread_title,
)


def test_session_state_starts_with_one_empty_chat():
    state = {}
    _init_state(state)
    assert len(state["tmu_threads"]) == 1
    assert state["tmu_active_thread"] == state["tmu_threads"][0]["id"]
    assert _active_thread(state)["messages"] == []


def test_new_chat_preserves_previous_conversation():
    state = {}
    _init_state(state)
    first = _active_thread(state)
    first["messages"].append({"role": "user", "content": "Học bổng?"})
    ident = _new_chat(state)
    assert ident != first["id"]
    assert len(state["tmu_threads"]) == 2
    assert state["tmu_threads"][1]["messages"][0]["content"] == "Học bổng?"
    assert _active_thread(state)["messages"] == []
    assert _new_chat(state) == ident  # No duplicate of an unused new conversation.


def test_active_thread_recovered_if_state_is_stale():
    state = {"tmu_threads": [], "tmu_active_thread": "old"}
    _init_state(state)
    assert state["tmu_active_thread"] != "old"
    assert len(state["tmu_threads"]) == 1


def test_sidebar_title_only_uses_first_question():
    state = {}
    thread = _active_thread(state)
    q = "Điều kiện xét tốt nghiệp của sinh viên trường Đại học Thương mại?"
    _set_thread_title(thread, q)
    assert thread["title"].endswith("…")
    assert len(thread["title"]) <= 44
    thread["messages"].append({"role": "user", "content": q})
    before = thread["title"]
    _set_thread_title(thread, "Câu hỏi khác")
    assert thread["title"] == before


def test_dark_assets_and_only_e0_design():
    assert LOGO_PATH.is_file()
    css = CSS_PATH.read_text(encoding="utf-8")
    assert "--tmu-bg: #101114" in css
    assert "--tmu-green: #addba2" in css
    assert "stChatInput" in css
    assert "tmu_evidence" in css
    assert len(SUGGESTED_QUESTIONS) == 3
    assert Path(LOGO_PATH).suffix == ".png"
