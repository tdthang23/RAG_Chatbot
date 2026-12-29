"""Article-level structure parsing with semantic, list-preserving chunking.

Only Chapter/Article are structural labels. Numbered lines (1., 2., a), ...)
are *textual list boundaries*, NOT parsed legal clauses/points.

- Short articles are kept whole, including introductions and all requirements.
- Long articles are split at paragraph/list boundaries where possible.
- Oversized lists split at item boundaries, retain their introduction, and
  carry a semantic_group_id for optional evidence expansion during retrieval.
- Every chunk's locators describe only source lines present in raw_text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .types import Unit

CHAPTER = re.compile(r"^\s*Chương\s+([IVXLCDM]+|\d+)\b\s*[.\-:]?\s*(.*)$", re.I)
ARTICLE = re.compile(r"^\s*Điều\s+(\d+[a-z]?)\b\s*[.\-:]?\s*(.*)$", re.I)
# Recognize formatting; do not turn list numbers into clause/point metadata.
LIST_ITEM = re.compile(r"^\s*(?:(\d{1,3})[.)]|([a-zđ])[)]|[-–•])\s+", re.I)
ENDING = re.compile(r"[.!?;:]\s*$")


def split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """Word-aware fallback for unusually long individual source lines."""
    if len(text) <= max_chars:
        return [text.strip()] if text.strip() else []
    chunks: list[str] = []
    pos = 0
    while pos < len(text):
        end = min(pos + max_chars, len(text))
        if end < len(text):
            boundary = max(text.rfind("\n", pos + max_chars // 2, end),
                           text.rfind(" ", pos + max_chars // 2, end))
            if boundary > pos:
                end = boundary
        segment = text[pos:end].strip()
        if segment:
            chunks.append(segment)
        if end == len(text):
            break
        pos = max(pos + 1, end - overlap)
    return chunks


@dataclass
class _Block:
    kind: str                            # prose / list
    lines: list[Unit]
    intro: list[Unit] | None = None
    items: list[list[Unit]] | None = None


def _length(lines: Sequence[Unit]) -> int:
    return sum(len(u.text.strip()) for u in lines) + max(0, len(lines) - 1)


def _is_intro(lines: Sequence[Unit]) -> bool:
    if not lines:
        return False
    text = " ".join(u.text.strip() for u in lines)
    return text.endswith(":") or bool(re.search(
        r"(?:các?\s+điều\s+kiện\s+sau|thỏa\s+mãn\s+đồng\s+thời|" 
        r"bao\s+gồm\s+(?:các|những)|quy\s+định\s+như\s+sau)", text, re.I
    ))


def _blocks(units: Sequence[Unit]) -> list[_Block]:
    """Keep contiguous enumerations together with the preceding lead-in."""
    out: list[_Block] = []
    paragraph: list[Unit] = []
    i = 0
    while i < len(units):
        line = units[i].text.strip()
        if LIST_ITEM.match(line):
            if paragraph:
                out.append(_Block('prose', paragraph))
                paragraph = []
            intro: list[Unit] = []
            if out and out[-1].kind == 'prose' and _is_intro(out[-1].lines):
                intro = out.pop().lines
            items: list[list[Unit]] = []
            while i < len(units):
                current = units[i]
                text = current.text.strip()
                if LIST_ITEM.match(text):
                    # Another item numbered '1.' starts a new list, not a continuation.
                    marker = LIST_ITEM.match(text)
                    if items and marker and marker.group(1) == '1' and any(
                        LIST_ITEM.match(u.text).group(1) not in (None, '1')
                        for part in items for u in part[:1] if LIST_ITEM.match(u.text)
                    ):
                        break
                    items.append([current])
                    i += 1
                    continue
                if not items:
                    break
                previous = items[-1][-1].text.strip()
                # Text wrapping of an item continues until the next item or a new
                # independent sentence/paragraph after a terminated item.
                if previous.endswith(('.', ';', '?', '!')) and text[:1].isupper():
                    break
                items[-1].append(current)
                i += 1
            all_lines = intro + [u for item in items for u in item]
            out.append(_Block('list', all_lines, intro, items))
            continue
        paragraph.append(units[i])
        i += 1
        if ENDING.search(line):
            out.append(_Block('prose', paragraph))
            paragraph = []
    if paragraph:
        out.append(_Block('prose', paragraph))
    return out


def _split_lines(lines: Sequence[Unit], max_chars: int, overlap: int) -> list[list[Unit]]:
    """Split at line boundaries first; for single long lines, split inside that line.

    Unlike a character slice of the entire article, each resulting piece retains
    only its own actual PDF lines / DOCX paragraphs / Excel rows.
    """
    result: list[list[Unit]] = []
    current: list[Unit] = []

    def flush():
        nonlocal current
        if current:
            result.append(current)
            current = []

    for u in lines:
        text = u.text.strip()
        if not text:
            continue
        if len(text) > max_chars:
            flush()
            for fragment in split_long(text, max_chars, overlap):
                result.append([Unit(fragment, dict(u.locator), u.extraction_method)])
            continue
        if current and _length(current) + 1 + len(text) > max_chars:
            flush()
        current.append(u)
    flush()
    return result


def _split_list(block: _Block, max_chars: int, overlap: int) -> list[list[Unit]]:
    """Prefer complete list items; repeat actual introduction for every split part."""
    assert block.items is not None
    intro = block.intro or []
    # Keep context but don't let an abnormally long intro consume the budget.
    # Such an intro is too large to repeat and is handled as its own chunks.
    result: list[list[Unit]] = []
    if _length(intro) > max_chars // 2:
        result.extend(_split_lines(intro, max_chars, overlap))
        intro = []
    current = list(intro)
    has_item = False
    for item in block.items:
        if _length(current) + (1 if current else 0) + _length(item) <= max_chars:
            current.extend(item)
            has_item = True
            continue
        if has_item:
            result.append(current)
            current = list(intro)
            has_item = False
        # A single item may be too large. Segment by source lines without
        # falsely assigning the full article's location to every piece.
        available = max_chars - _length(intro) - (1 if intro else 0)
        if available < 100:
            available = max_chars
            context = []
        else:
            context = intro
        fragments = _split_lines(item, available, min(overlap, available - 1))
        if len(fragments) == 1:
            current = list(context) + fragments[0]
            has_item = True
        else:
            for fragment in fragments[:-1]:
                result.append(list(context) + fragment)
            current = list(context) + fragments[-1]
            has_item = True
    if has_item:
        result.append(current)
    elif current and current != intro:
        result.append(current)
    return result


def _context(hierarchy: dict, raw_text: str) -> str:
    parts = []
    if hierarchy.get('chapter'):
        parts.append(f"Chương {hierarchy['chapter']}")
    if hierarchy.get('article'):
        label = f"Điều {hierarchy['article']}"
        if hierarchy.get('article_title'):
            label += f". {hierarchy['article_title']}"
        # Do not repeat a title when the raw chunk already begins with it.
        if not ARTICLE.match(raw_text):
            parts.append(label)
    return "\n".join(parts + [raw_text]) if parts else raw_text


def passages_from_units(
    units: list[Unit], max_chars: int = 950, overlap_chars: int = 120,
) -> list[dict]:
    """Return passage drafts with article hierarchy and precise locators.

    For regular PDF/DOCX: one short Article -> one passage. For long Articles,
    split at prose/list boundaries; list fragments share semantic_group_id.
    Excel rows always remain separate (no article structure inferred).
    """
    if max_chars < 100 or not (0 <= overlap_chars < max_chars):
        raise ValueError('chunking: max_chars >= 100 và 0 <= overlap_chars < max_chars')
    if not units:
        return []
    empty_hierarchy = {"chapter": None, "article": None,
                       "article_title": None, "clause": None, "point": None}
    if all(u.extraction_method == 'excel' for u in units):
        result = []
        for row_no, u in enumerate(units, 1):
            for part, fragment in enumerate(split_long(u.text, max_chars, overlap_chars), 1):
                result.append({"text": fragment, "raw_text": fragment,
                    "hierarchy": dict(empty_hierarchy), "locators": [u.locator],
                    "extraction_methods": [u.extraction_method], "part": part,
                    "article_seq": None, "semantic_group_id": None})
        return result

    output: list[dict] = []
    chapter = article = article_title = None
    article_seq = 0
    current: list[Unit] = []
    current_hierarchy = dict(empty_hierarchy)
    article_part_count: dict[int, int] = {}
    run_index = 0

    def flush():
        nonlocal current, run_index
        if not current:
            return
        run_index += 1
        h = dict(current_hierarchy)
        indexed_article = article_seq if h.get('article') else None
        # A short Article is indivisible, regardless of numbered legal items.
        if _length(current) <= max_chars:
            groups = [(current, None)]
        else:
            groups = []
            packed: list[Unit] = []

            def pack_flush():
                nonlocal packed
                if packed:
                    groups.append((packed, None))
                    packed = []

            for block_id, block in enumerate(_blocks(current), 1):
                if _length(block.lines) > max_chars:
                    pack_flush()
                    if block.kind == 'list':
                        fragments = _split_list(block, max_chars, overlap_chars)
                        link_id = f"A{article_seq:04d}_R{run_index:03d}_L{block_id:03d}" if len(fragments) > 1 else None
                        groups.extend((fragment, link_id) for fragment in fragments)
                    else:
                        groups.extend((fragment, None) for fragment in _split_lines(block.lines, max_chars, overlap_chars))
                elif packed and _length(packed) + 1 + _length(block.lines) > max_chars:
                    pack_flush()
                    packed.extend(block.lines)
                else:
                    packed.extend(block.lines)
            pack_flush()

        for chunk_lines, group_id in groups:
            raw = '\n'.join(u.text.strip() for u in chunk_lines if u.text.strip()).strip()
            if not raw:
                continue
            article_key = article_seq if indexed_article is not None else 0
            article_part_count[article_key] = article_part_count.get(article_key, 0) + 1
            locators: list[dict] = []
            methods: set[str] = set()
            for line_unit in chunk_lines:
                if not locators or locators[-1] != line_unit.locator:
                    locators.append(line_unit.locator)
                methods.add(line_unit.extraction_method)
            output.append({
                "text": _context(h, raw), "raw_text": raw,
                "hierarchy": h, "locators": locators,
                "extraction_methods": sorted(methods),
                "part": article_part_count[article_key],
                "article_seq": indexed_article, "semantic_group_id": group_id,
            })
        current = []

    for u in units:
        line = u.text.strip()
        if not line:
            continue
        is_table = u.extraction_method == 'docx_table'
        was_table = bool(current and current[-1].extraction_method == 'docx_table')
        if current and is_table != was_table:
            flush()
        if match := CHAPTER.match(line):
            flush()
            chapter, article, article_title = match.group(1), None, None
        elif match := ARTICLE.match(line):
            flush()
            article, article_title = match.group(1), match.group(2)
            article_seq += 1
        if not current:
            current_hierarchy = {
                "chapter": chapter, "article": article, "article_title": article_title,
                "clause": None, "point": None,
            }
        current.append(u)
    flush()
    return output
