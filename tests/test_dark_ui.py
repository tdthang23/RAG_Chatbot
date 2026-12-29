"""Offline smoke tests: multi-conversation state and dark-mode assets."""

from tmu_e0.ui import (
    CSS_PATH, APP_NAME, APP_ICON, SUGGESTED_QUESTIONS, _active_thread,
    _init_state, _new_chat, _set_thread_title,
)


def test_session_state_starts_with_one_empty_chat():
    state = {}
    _init_state(state)
    assert len(state["edu_threads"]) == 1
    assert state["edu_active_thread"] == state["edu_threads"][0]["id"]
    assert _active_thread(state)["messages"] == []


def test_new_chat_preserves_previous_conversation():
    state = {}
    _init_state(state)
    first = _active_thread(state)
    first["messages"].append({"role": "user", "content": "Học bổng?"})
    ident = _new_chat(state)
    assert ident != first["id"]
    assert len(state["edu_threads"]) == 2
    assert state["edu_threads"][1]["messages"][0]["content"] == "Học bổng?"
    assert _active_thread(state)["messages"] == []
    assert _new_chat(state) == ident  # No duplicate of an unused new conversation.


def test_active_thread_recovered_if_state_is_stale():
    state = {"edu_threads": [], "edu_active_thread": "old"}
    _init_state(state)
    assert state["edu_active_thread"] != "old"
    assert len(state["edu_threads"]) == 1


def test_sidebar_title_only_uses_first_question():
    state = {}
    thread = _active_thread(state)
    q = "Điều kiện xét tốt nghiệp của sinh viên một trường đại học?"
    _set_thread_title(thread, q)
    assert thread["title"].endswith("…")
    assert len(thread["title"]) <= 44
    thread["messages"].append({"role": "user", "content": q})
    before = thread["title"]
    _set_thread_title(thread, "Câu hỏi khác")
    assert thread["title"] == before


def test_dark_assets_and_only_e0_design():
    assert APP_NAME == "Edu Assist"
    assert APP_ICON == "🎓"
    css = CSS_PATH.read_text(encoding="utf-8")
    assert "--edu-bg: #101114" in css
    assert "--edu-accent: #a9ccff" in css
    assert "stChatInput" in css
    assert "edu_evidence" in css
    assert len(SUGGESTED_QUESTIONS) == 3
    assert all("TMU" not in question for _, question, _ in SUGGESTED_QUESTIONS)


def test_streamlit_welcome_and_missing_corpus(tmp_path, monkeypatch):
    import pytest
    import yaml
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from tmu_e0 import ui

    raw = tmp_path / "raw"
    raw.mkdir()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({
        "source_scope": "moet", "input_dir": str(raw),
        "output_dir": str(tmp_path / "processed"),
        "retrieval": {"qdrant_path": str(tmp_path / "index" / "qdrant")},
        "llm": {"model": "qwen3.5:4b-q4_K_M"},
    }), encoding="utf-8")
    monkeypatch.setattr(ui, "CONFIG_PATH", cfg)
    app = AppTest.from_file(str(ui.ROOT / "main.py"), default_timeout=20).run()
    assert not app.exception
    assert any("Edu Assist" in m.value for m in app.markdown)
    assert any("Kho văn bản chưa có dữ liệu" in x.value for x in app.info)
    assert len([b for b in app.button if b.key and b.key.startswith("edu_suggest_")]) == 3
    app.chat_input[0].set_value("Bộ GD&ĐT quy định gì về tốt nghiệp?").run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert any("Chưa thể trả lời" in m.value for m in app.markdown)
