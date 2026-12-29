"""Human-readable, grounded source citations for E0 chat (UI-only layer).

The corpus schema and E0 pipeline are not modified. The document title is joined
from documents.jsonl by document_id; source positions come from source_locator.
No page/line numbers are invented for Word/Excel or missing provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re
from urllib.parse import urlsplit
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class SourceCard:
    label: int
    passage_id: str  # Internal only; never render this in the user-facing UI.
    title: str
    location: str
    document_number: str | None
    issuer: str | None
    source_file: str
    snippet: str
    first_pdf_page: int | None
    extraction_methods: tuple[str, ...]
    source_url: str | None = None


def load_documents(path: str | Path) -> dict[str, dict]:
    """Index documents.jsonl; tolerate a missing document file."""
    file = Path(path)
    if not file.is_file():
        return {}
    result: dict[str, dict] = {}
    with file.open(encoding="utf-8-sig") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                if isinstance(obj, dict) and obj.get("document_id"):
                    result[str(obj["document_id"])] = obj
    return result


def _intervals(numbers: Sequence[int]) -> str:
    values = sorted(set(numbers))
    if not values:
        return ""
    ranges = []
    start = prev = values[0]
    for n in values[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(str(start) if start == prev else f"{start}–{prev}")
            start = prev = n
    ranges.append(str(start) if start == prev else f"{start}–{prev}")
    return ", ".join(ranges)


def _number(value: Any) -> int | None:
    try:
        n = int(value)
        return n if n > 0 else None
    except (TypeError, ValueError):
        return None


def _locators(passage: Mapping[str, Any]) -> list[dict]:
    loc = passage.get("source_locator") or []
    if isinstance(loc, dict):
        return [loc]
    return [i for i in loc if isinstance(i, dict)] if isinstance(loc, (tuple, list)) else []


def format_location(passage: Mapping[str, Any]) -> tuple[str, int | None]:
    """Return documented positions, preserving distinct PDFs, DOCX and spreadsheets."""
    locators = _locators(passage)
    pdf: dict[int, list[int]] = {}
    paras: dict[int, list[int]] = {}
    tables: dict[int, list[int]] = {}
    sheets: dict[str, list[int]] = {}
    for loc in locators:
        page = _number(loc.get("page"))
        if page is not None:
            pdf.setdefault(page, [])
            line = _number(loc.get("line"))
            if line is not None:
                pdf[page].append(line)
            continue
        paragraph = _number(loc.get("paragraph"))
        if paragraph is not None:
            paras.setdefault(paragraph, [])
            line = _number(loc.get("line"))
            if line is not None:
                paras[paragraph].append(line)
            continue
        table = _number(loc.get("table"))
        if table is not None:
            tables.setdefault(table, [])
            row = _number(loc.get("row"))
            if row is not None:
                tables[table].append(row)
            continue
        if loc.get("sheet") is not None:
            name = str(loc["sheet"])
            sheets.setdefault(name, [])
            row = _number(loc.get("row"))
            if row is not None:
                sheets[name].append(row)
    parts: list[str] = []
    for page in sorted(pdf):
        lines = _intervals(pdf[page])
        parts.append(f"Trang {page}" + (f", dòng {lines}" if lines else ""))
    for paragraph in sorted(paras):
        lines = _intervals(paras[paragraph])
        parts.append(f"Đoạn {paragraph}" + (f", dòng {lines}" if lines else ""))
    for table in sorted(tables):
        rows = _intervals(tables[table])
        parts.append(f"Bảng {table}" + (f", hàng {rows}" if rows else ""))
    for name in sorted(sheets):
        rows = _intervals(sheets[name])
        parts.append(f"Sheet “{name}”" + (f", hàng {rows}" if rows else ""))
    return ("; ".join(parts) if parts else "Chưa có thông tin vị trí", min(pdf) if pdf else None)


def _document_meta(doc: Mapping[str, Any] | None) -> Mapping[str, Any]:
    value = (doc or {}).get("metadata") or {}
    return value if isinstance(value, dict) else {}


def official_source_url(value: Any) -> str | None:
    """Only show HTTP(S) URLs from known Vietnamese government domains."""
    url = str(value or "").strip()
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
        if parts.scheme in {"http", "https"} and not parts.username and not parts.password and any(
            host == domain or host.endswith("." + domain)
            for domain in ("moet.gov.vn", "chinhphu.vn", "vbpl.vn")
        ):
            return url
    except ValueError:
        pass
    return None


def build_source_cards(passages: Sequence[Mapping[str, Any]], documents: Mapping[str, dict]) -> list[SourceCard]:
    cards: list[SourceCard] = []
    for i, passage in enumerate(passages, start=1):
        doc = documents.get(str(passage.get("document_id") or ""), {})
        meta = _document_meta(doc)
        passage_meta = passage.get("metadata") or {}
        if not isinstance(passage_meta, dict):
            passage_meta = {}
        source = str(passage.get("source_file") or doc.get("source_file") or "")
        # Title is not in passage metadata of the current corpus, hence the join.
        title = str(meta.get("title") or passage_meta.get("title") or "").strip()
        if not title:
            title = Path(source.replace("\\", "/")).name or "Tài liệu chưa có tiêu đề"
        location, first_page = format_location(passage)
        cards.append(SourceCard(
            label=i,
            passage_id=str(passage.get("passage_id") or ""),
            title=title,
            location=location,
            document_number=str(meta.get("document_number") or passage_meta.get("document_number") or "").strip() or None,
            issuer=str(meta.get("issuer") or passage_meta.get("issuer") or "").strip() or None,
            source_file=source,
            snippet=str(passage.get("raw_text") or passage.get("text") or "").strip(),
            first_pdf_page=first_page,
            extraction_methods=tuple(str(x) for x in (passage.get("extraction_methods") or [])),
            source_url=official_source_url(meta.get("source_url") or passage_meta.get("source_url")),
        ))
    return cards


_CITATION = re.compile(r"\[([^\[\]\n]{1,250})\]")
# Matches only internal IDs shaped like this project's ingestion IDs or short test IDs.
_INTERNAL_ID = re.compile(r"(?:DOC_[0-9a-fA-F]+_P\d+|PASSAGE[_\s]+[A-Za-z0-9_\-]+)")


def display_answer(answer: str, cards: Sequence[SourceCard]) -> tuple[str, tuple[int, ...], int]:
    """Replace verified internal IDs with user-facing labels, never invent citations.

    Returns (answer_markdown, referenced_card_numbers, unresolved_reference_count).
    """
    ids = {card.passage_id: card.label for card in cards if card.passage_id}
    cited: set[int] = set()
    unresolved = 0

    def replace(match: re.Match) -> str:
        nonlocal unresolved
        text = match.group(1).strip()
        candidate = re.sub(r"^(?:PASSAGE(?:_ID)?\s*[:#]?\s*)", "", text, flags=re.I).strip()
        if candidate in ids:
            number = ids[candidate]
            cited.add(number)
            return f"**[Nguồn {number}]**"
        if text in ids:
            number = ids[text]
            cited.add(number)
            return f"**[Nguồn {number}]**"
        if _INTERNAL_ID.search(text) or re.match(r"^DOC_.*_P\d+$", text):
            unresolved += 1
            return "**[Nguồn chưa xác định]**"
        return match.group(0)  # Preserve ordinary brackets and markdown links.

    out = _CITATION.sub(replace, str(answer or ""))
    # If an ID was emitted outside brackets, remove the opaque identifier, not the claim.
    for ident in sorted(ids, key=len, reverse=True):
        out = re.sub(r"(?<![\w])" + re.escape(ident) + r"(?![\w])", f"Nguồn {ids[ident]}", out)
    # A hallucinated opaque ID outside brackets should never be shown as a real source.
    def unknown_bare(match: re.Match) -> str:
        nonlocal unresolved
        unresolved += 1
        return "Nguồn chưa xác định"
    out = re.sub(r"(?<![\w])DOC_[A-Za-z0-9]+_P\d+(?![\w])", unknown_bare, out)
    return out, tuple(sorted(cited)), unresolved


def safe_source_path(raw_root: str | Path, relative: str) -> Path | None:
    """Resolve only files under the trusted local corpus root (no path traversal)."""
    if not relative:
        return None
    root = Path(raw_root).resolve()
    path = (root / relative.replace("\\", "/")).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    return path
