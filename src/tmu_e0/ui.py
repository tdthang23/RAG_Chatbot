"""Dark Streamlit UI for the E0 student document assistant (Bộ GD&ĐT)."""
from __future__ import annotations

from html import escape
from pathlib import Path
import time
from typing import Any, MutableMapping
from uuid import uuid4

from .evidence import SourceCard, build_source_cards, display_answer, load_documents, safe_source_path
from .io import config as load_config, scoped_passages as load_passages

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"
CSS_PATH = ROOT / "assets" / "dark.css"
APP_NAME = "Edu Assist"
APP_ICON = "🎓"

SUGGESTED_QUESTIONS = (
    ("🎓  Xét tốt nghiệp", "Bộ GD&ĐT quy định điều kiện xét và công nhận tốt nghiệp đại học như thế nào?", "Điều kiện và phạm vi áp dụng"),
    ("📖  Quy chế đào tạo", "Quy chế đào tạo đại học quy định thế nào về đăng ký học phần và cảnh báo học tập?", "Học phần, tín chỉ và kết quả học tập"),
    ("📝  Tuyển sinh đại học", "Bộ GD&ĐT quy định những nguyên tắc xét tuyển đại học nào?", "Nguyên tắc xét tuyển và quyền của thí sinh"),
)


def _stamp(file: Path) -> tuple[int, int] | None:
    try:
        stat = file.stat()
        return stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None


def _prepare_runtime(config_path: Path, _cfg_stamp, _passage_stamp, _index_stamp):
    """Load heavyweight retriever/model clients once per corpus/index revision."""
    cfg = load_config(str(config_path))
    corpus = load_passages(cfg)
    from .retrieval import HybridRetriever
    from .llm import QwenLocalClient
    from .engine import E0Engine

    retriever = HybridRetriever(corpus, cfg)
    try:
        llm = QwenLocalClient(**cfg.get("llm", {}))
    except Exception:
        retriever.close()
        raise
    engine = E0Engine(
        retriever, llm,
        top_k=int(cfg["retrieval"].get("top_k", 5)),
        candidate_k=int(cfg["retrieval"].get("candidate_k", 30)),
    )
    docs = load_documents(Path(cfg["output_dir"]) / "documents.jsonl")
    return engine, retriever, llm, docs


def _new_chat(state: MutableMapping[str, Any], *, force: bool = False) -> str:
    """Create a conversation in local Streamlit session state, never external storage."""
    threads = state.setdefault("edu_threads", [])
    current = state.get("edu_active_thread")
    if not force and current:
        active = next((x for x in threads if x["id"] == current), None)
        if active is not None and not active["messages"]:
            return current
    ident = uuid4().hex
    threads.insert(0, {"id": ident, "title": "Cuộc trò chuyện mới", "messages": []})
    state["edu_active_thread"] = ident
    return ident


def _init_state(state: MutableMapping[str, Any]) -> None:
    threads = state.get("edu_threads")
    if not isinstance(threads, list):
        state["edu_threads"] = []
        threads = state["edu_threads"]
    current = state.get("edu_active_thread")
    if not threads or not any(t.get("id") == current for t in threads):
        _new_chat(state, force=True)


def _active_thread(state: MutableMapping[str, Any]) -> dict:
    _init_state(state)
    return next(t for t in state["edu_threads"] if t["id"] == state["edu_active_thread"])


def _set_thread_title(thread: dict, question: str) -> None:
    """Name a new thread after its first actual question; prevent huge sidebar labels."""
    if not thread.get("messages") and thread.get("title") == "Cuộc trò chuyện mới":
        thread["title"] = question[:43] + ("…" if len(question) > 43 else "")


def _human_meta(cfg: dict) -> str:
    configured = str(cfg.get("llm", {}).get("model") or "Qwen Local")
    return "Qwen3.5-4B · Local" if "qwen3.5" in configured.casefold() else configured


def _top_bar(st, title: str, meta: str, model: str) -> None:
    # All interpolated values are escaped. Do not insert document contents as HTML.
    st.markdown(
        '<div class="edu-top">'
        f'<div><div class="edu-top-title">{escape(title)}</div>'
        f'<div class="edu-top-meta">{escape(meta)}</div></div>'
        '<div class="edu-model-chip"><span class="edu-model-dot"></span>'
        f'{escape(model)}</div></div>',
        unsafe_allow_html=True,
    )


def _sidebar(st, cfg: dict, passage_file: Path, index_file: Path) -> None:
    st.sidebar.markdown(
        '<div class="edu-brand"><div class="edu-logo">🎓</div>'
        '<div><div class="edu-brand-name">Edu Assist</div>'
        '<div class="edu-brand-caption">Trợ lý sinh viên</div></div></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.divider()
    if st.sidebar.button("＋  Cuộc trò chuyện mới", use_container_width=True, type="primary", key="edu_new_chat"):
        _new_chat(st.session_state)
        st.rerun()
    st.sidebar.markdown('<div class="edu-side-section">CUỘC TRÒ CHUYỆN GẦN ĐÂY</div>', unsafe_allow_html=True)
    for item in st.session_state["edu_threads"][:12]:
        selected = item["id"] == st.session_state["edu_active_thread"]
        label = ("▎  " if selected else "▢  ") + item["title"]
        if st.sidebar.button(label, key=f"edu_history_{item['id']}", use_container_width=True):
            st.session_state["edu_active_thread"] = item["id"]
            st.rerun()
    st.sidebar.divider()
    st.sidebar.markdown('<div class="edu-side-status"><span class="edu-online"></span>Nguồn dữ liệu: Bộ GD&ĐT</div>', unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="edu-side-meta">'
        f'Văn bản: {"Đã xử lý" if passage_file.is_file() and passage_file.stat().st_size else "Chưa có dữ liệu"}<br>'
        f'Qdrant: {"Đã tạo index" if index_file.is_file() else "Chưa tạo index"}<br>'
        f'Mô hình: {escape(_human_meta(cfg))}</div>',
        unsafe_allow_html=True,
    )
    with st.sidebar.expander("Cài đặt và kiểm tra", expanded=False):
        st.caption("BGE-M3 + BM25 + RRF + Qdrant Local")
        if st.button("Kiểm tra Ollama", key="edu_check_ollama", use_container_width=True):
            from .llm import QwenLocalClient
            client = QwenLocalClient(**cfg.get("llm", {}))
            try:
                status = client.check_connection()
                if status.get("installed"):
                    st.success("Ollama đang chạy và mô hình đã được tải.")
                else:
                    st.warning("Ollama có phản hồi nhưng chưa có mô hình đã cấu hình.")
            except Exception as exc:
                st.error(f"Không thể kết nối Ollama: {exc}")
            finally:
                client.close()
        if st.button("Tải lại corpus và index", key="edu_clear_resources", use_container_width=True):
            st.cache_resource.clear()
            st.success("Đã làm mới cache. Model sẽ được nạp lại khi gửi câu hỏi tiếp theo.")
        if st.button("Xóa hội thoại này", key="edu_clear_thread", use_container_width=True):
            _active_thread(st.session_state)["messages"] = []
            st.rerun()
    st.sidebar.link_button("Cổng thông tin Bộ GD&ĐT", "https://moet.gov.vn/")
    st.sidebar.caption("Trợ lý độc lập, không phải kênh tư vấn chính thức của Bộ GD&ĐT.")


def _welcome(st) -> str | None:
    st.markdown(
        '<div class="edu-welcome"><div class="edu-welcome-logo">🎓</div>'
        '<h1>Chào bạn, sinh viên!<br>Bạn cần tra cứu gì?</h1>'
        '<p>Tra cứu quy chế, thông tư, quyết định và công văn của Bộ Giáo dục và Đào tạo. '
        'Nhận câu trả lời kèm vị trí bằng chứng từ văn bản đã lập chỉ mục.</p></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="edu-suggest-title">GỢI Ý CÂU HỎI</div>', unsafe_allow_html=True)
    suggestion = None
    with st.container(key="edu_suggestions"):
        cols = st.columns(3, gap="medium")
        for i, (column, (short, actual, description)) in enumerate(zip(cols, SUGGESTED_QUESTIONS)):
            with column:
                if st.button(short, use_container_width=True, key=f"edu_suggest_{i}"):
                    suggestion = actual
                st.caption(description)
    st.markdown('<div class="edu-welcome-note">Chỉ tra cứu trong kho văn bản Bộ GD&ĐT đã nạp. Quy định riêng của từng trường có thể không có trong kho.</div>', unsafe_allow_html=True)
    return suggestion


def _pdf_preview(st, cfg: dict, card: SourceCard, key: str) -> None:
    path = safe_source_path(cfg["input_dir"], card.source_file)
    if path is None or path.suffix.lower() != ".pdf" or card.first_pdf_page is None:
        return
    if not st.toggle("Hiển thị trang PDF gốc", value=False, key=key):
        return
    try:
        import fitz
        with fitz.open(path) as pdf:
            p = card.first_pdf_page - 1
            if not 0 <= p < len(pdf):
                st.info("Vị trí trang của corpus chưa khớp với tài liệu hiện tại.")
                return
            pix = pdf[p].get_pixmap(dpi=130, alpha=False)
            st.image(pix.tobytes("png"), caption=f"Trang {card.first_pdf_page} · {path.name}", use_container_width=True)
    except Exception as exc:
        st.warning(f"Không thể xem trang PDF: {exc}")


def _source_card(st, card: SourceCard, cited: tuple[int, ...], cfg: dict, msg_id: int) -> None:
    # Source titles, numbers and paths are escaped before being placed into our static card HTML.
    referenced = card.label in cited
    badge = f"NGUỒN {card.label:02d}" + (" · ĐƯỢC DẪN" if referenced else " · TRUY XUẤT")
    document_info = (f"Số hiệu: {escape(card.document_number)}" if card.document_number else "")
    issuer_info = (f"Cơ quan: {escape(card.issuer)}" if card.issuer else "")
    meta = " · ".join(x for x in (document_info, issuer_info) if x)
    with st.container(border=True):
        st.markdown(
            f'<div class="edu-source-badge">{escape(badge)}</div>'
            f'<div class="edu-source-title">{escape(card.title)}</div>'
            + (f'<div class="edu-source-meta">{meta}</div>' if meta else "")
            + f'<div class="edu-source-location">{escape(card.location)}</div>'
            + '<div class="edu-source-file">Xem đoạn trích và đối chiếu văn bản gốc</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Xem đoạn trích từ tài liệu", expanded=False):
            st.text_area("Nội dung bằng chứng", value=card.snippet, height=165, disabled=True, key=f"edu_excerpt_{msg_id}_{card.label}")
            st.caption(f"Tệp nguồn: {Path(card.source_file.replace(chr(92), '/')).name}")
            _pdf_preview(st, cfg, card, key=f"edu_pdf_{msg_id}_{card.label}")
        if card.source_url:
            st.link_button("Mở văn bản gốc", card.source_url)


def _evidence(st, thread: dict, cfg: dict) -> None:
    with st.container(key="edu_evidence"):
        st.markdown('<div class="edu-panel-heading">BẰNG CHỨNG TRUY XUẤT</div>', unsafe_allow_html=True)
        assistant_messages = [m for m in thread["messages"] if m.get("role") == "assistant"]
        if not assistant_messages:
            st.info("Bằng chứng và vị trí tài liệu sẽ xuất hiện sau khi chatbot trả lời.")
            return
        latest = assistant_messages[-1]
        cards: list[SourceCard] = latest.get("sources", [])
        cited = latest.get("cited", ())
        if not cards:
            st.caption("Chưa có đoạn trích nguồn để hiển thị.")
            return
        if not cited:
            st.caption("Các đoạn dưới đây là kết quả truy xuất, chưa xác nhận trực tiếp cho từng nhận định.")
        for card in sorted(cards, key=lambda x: (x.label not in cited, x.label)):
            _source_card(st, card, cited, cfg, id(latest))
        st.markdown(
            '<div class="edu-source-foot">ⓘ Trang và dòng PDF được lấy từ kết quả trích xuất/OCR; '
            'DOCX và Excel hiển thị vị trí đoạn/bảng hoặc sheet/hàng. '
            'Các trích dẫn không thay thế việc kiểm tra văn bản gốc.</div>',
            unsafe_allow_html=True,
        )


def _conversation(st, thread: dict, cfg: dict) -> str | None:
    left, right = st.columns([0.65, 0.35], gap="large")
    with left:
        with st.container(height=545, border=False, key="edu_transcript"):
            if not thread["messages"]:
                st.caption("Hãy nhập một câu hỏi để bắt đầu tra cứu văn bản Bộ GD&ĐT.")
            for i, message in enumerate(thread["messages"]):
                role = message["role"]
                avatar = APP_ICON if role == "assistant" else "👤"
                with st.chat_message(role, avatar=avatar):
                    st.markdown(message["content"])
                    if role == "assistant":
                        if message.get("cited"):
                            refs = " · ".join(f"Nguồn {n:02d}" for n in message["cited"])
                            st.markdown(f'<div class="edu-citation-note">▤  {escape(refs)}</div>', unsafe_allow_html=True)
                        if message.get("unresolved"):
                            st.warning("Có trích dẫn không khớp với kết quả truy xuất. Nguồn đó chưa được xác nhận.")
                        if message.get("latency") is not None:
                            st.markdown(
                                f'<div class="edu-answer-caption">E0 · {message["latency"]:.1f}s · '
                                f'{int(message.get("tokens", 0))} tokens</div>',
                                unsafe_allow_html=True,
                            )
        question = st.chat_input("Hỏi thêm về quy định này…", key="edu_chat_input")
    with right:
        _evidence(st, thread, cfg)
    return question


def _ask(st, question: str, thread: dict, cfg: dict, passage_file: Path, index_file: Path, runtime) -> None:
    """One E0 inference call; source provenance taken from the actual retriever."""
    clean = question.strip()
    if not clean:
        return
    _set_thread_title(thread, clean)
    thread["messages"].append({"role": "user", "content": clean})
    try:
        with st.spinner("Đang truy xuất văn bản và tạo câu trả lời với Qwen3.5-4B…"):
            start = time.perf_counter()
            engine, retriever, _llm, documents = runtime(
                str(CONFIG_PATH), _stamp(CONFIG_PATH), _stamp(passage_file), _stamp(index_file)
            )
            result = engine.ask(clean)
            passages = [retriever.by_id[pid] for pid in result.get("evidence_ids", []) if pid in retriever.by_id]
            cards = build_source_cards(passages, documents)
            answer, cited, unresolved = display_answer(result.get("answer", ""), cards)
            elapsed = time.perf_counter() - start
        thread["messages"].append({
            "role": "assistant", "content": answer,
            "sources": cards, "cited": cited, "unresolved": unresolved,
            "latency": elapsed, "tokens": result.get("tokens", 0),
        })
    except Exception as exc:
        thread["messages"].append({
            "role": "assistant",
            "content": (
                "Chưa thể trả lời câu hỏi. Hãy kiểm tra dữ liệu đã được xử lý, "
                "đã tạo index và Ollama đang chạy.\n\n"
                "Thực hiện lần lượt: `python -m tmu_e0 ingest`, "
                "`python -m tmu_e0 index`, `python -m tmu_e0 doctor`.\n\n"
                f"Chi tiết: `{type(exc).__name__}: {str(exc).replace('`', '')}`"
            ),
            "sources": [], "cited": (), "unresolved": 0,
        })


def run_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title=f"{APP_NAME} · Trợ lý sinh viên",
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state="auto",
    )
    if CSS_PATH.is_file():
        st.markdown("<style>" + CSS_PATH.read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)
    _init_state(st.session_state)
    if not CONFIG_PATH.is_file():
        st.error(f"Không tìm thấy config.yaml: {CONFIG_PATH}")
        st.stop()
    cfg = load_config(str(CONFIG_PATH))
    passage_file = Path(cfg["output_dir"]) / "passages.jsonl"
    index_file = Path(cfg["retrieval"]["qdrant_path"]).parent / "index_manifest.json"

    @st.cache_resource(show_spinner=False)
    def runtime(config_path: str, cfg_stamp, corpus_stamp, manifest_stamp):
        return _prepare_runtime(Path(config_path), cfg_stamp, corpus_stamp, manifest_stamp)

    _sidebar(st, cfg, passage_file, index_file)
    thread = _active_thread(st.session_state)
    empty = not thread["messages"]
    _top_bar(
        st,
        "Trợ lý tra cứu văn bản giáo dục" if empty else thread["title"],
        "Văn bản Bộ Giáo dục và Đào tạo",
        _human_meta(cfg),
    )

    if empty:
        suggestion = _welcome(st)
        if not passage_file.is_file() or not passage_file.stat().st_size:
            st.info("Kho văn bản chưa có dữ liệu. Hãy thêm văn bản Bộ GD&ĐT vào data/raw, sau đó chạy ingest và index.")
        elif not index_file.is_file():
            st.info("Kho văn bản đã được xử lý nhưng chưa có index. Hãy chạy python -m tmu_e0 index.")
        question = st.chat_input("Hỏi về quy chế, thông tư hoặc văn bản của Bộ GD&ĐT…", key="edu_chat_input")
        question = question or suggestion
    else:
        question = _conversation(st, thread, cfg)

    if question:
        _ask(st, question, thread, cfg, passage_file, index_file, runtime)
        st.rerun()
    st.markdown(
        '<div class="edu-disclaimer">ⓘ Câu trả lời AI có thể thiếu hoặc sai thông tin. '
        'Hãy đối chiếu văn bản gốc, hiệu lực và quy định của cơ sở đào tạo trước khi áp dụng.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    run_app()
