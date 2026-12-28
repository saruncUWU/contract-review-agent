from __future__ import annotations

import re
from dataclasses import replace

from ..models import Block, Clause, ParseResult


_ARTICLE = re.compile(r"^第[零〇一二两三四五六七八九十百千万\d]+条(?![0-9])")
_CN_MAJOR = re.compile(r"^[一二三四五六七八九十]+、")
_NUMBERED = re.compile(r"^\d+[、.．](?!\d)")
_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+")


def _lines_with_offsets(text: str) -> list[tuple[int, str]]:
    records: list[tuple[int, str]] = []
    cursor = 0
    for raw in text.splitlines(keepends=True):
        records.append((cursor, raw.rstrip("\r\n")))
        cursor += len(raw)
    return records


def _trim_range(text: str, start: int, end: int) -> tuple[int, int]:
    segment = text[start:end]
    leading = len(segment) - len(segment.lstrip())
    trailing = len(segment) - len(segment.rstrip())
    return start + leading, end - trailing


def _locate_block(blocks: list[Block], position: int) -> Block | None:
    if not blocks:
        return None
    for block in blocks:
        if block.start <= position < block.end:
            return block
    for block in blocks:
        if block.start <= position <= block.end:
            return block
    return blocks[-1]


def _heading_for(text: str, start: int, end: int) -> str:
    segment = text[start:end]
    first = next((line.strip() for line in segment.splitlines() if line.strip()), "")
    first = _MARKDOWN_HEADING.sub("", first)
    return first[:80] or "未命名条款"


def split_clauses(parsed: ParseResult) -> list[Clause]:
    """切分条款并保留全文坐标。

    优先使用“第X条”标题；没有时依次尝试中文序号、顶层数字编号和 Markdown
    标题。完全无结构化标题的合同退回按解析块切分。
    """

    text = parsed.text
    lines = _lines_with_offsets(text)
    normalized = [(offset, line.strip(), _MARKDOWN_HEADING.sub("", line.strip())) for offset, line in lines]

    tiers = [
        lambda item: bool(_ARTICLE.match(item[2])),
        lambda item: bool(_CN_MAJOR.match(item[2])),
        lambda item: bool(_NUMBERED.match(item[2])),
        lambda item: bool(_MARKDOWN_HEADING.match(item[1])),
    ]
    heading_offsets: list[int] = []
    for matcher in tiers:
        found = [offset for offset, _stripped, _logical in normalized if matcher((offset, _stripped, _logical))]
        if found:
            heading_offsets = found
            break

    ranges: list[tuple[int, int]] = []
    if heading_offsets:
        first = heading_offsets[0]
        if text[:first].strip():
            ranges.append((0, first))
        for index, start in enumerate(heading_offsets):
            end = heading_offsets[index + 1] if index + 1 < len(heading_offsets) else len(text)
            ranges.append((start, end))
    elif parsed.blocks:
        ranges = [(block.start, block.end) for block in parsed.blocks]
    elif text.strip():
        ranges = [(0, len(text))]

    clauses: list[Clause] = []
    for start, end in ranges:
        start, end = _trim_range(text, start, end)
        if start >= end or not text[start:end].strip():
            continue
        block = _locate_block(parsed.blocks, start)
        clauses.append(
            Clause(
                id=f"c{len(clauses) + 1}",
                heading=_heading_for(text, start, end),
                text=text[start:end],
                start=start,
                end=end,
                page=block.page if block else None,
                paragraph_index=block.paragraph_index if block else None,
            )
        )
    return clauses


def replace_clause_positions(clauses: list[Clause], text: str) -> list[Clause]:
    """小型便捷函数，供测试从原始块文本重建坐标时使用。"""
    updated: list[Clause] = []
    for clause in clauses:
        found = text.find(clause.text)
        if found < 0:
            updated.append(clause)
        else:
            updated.append(replace(clause, start=found, end=found + len(clause.text)))
    return updated

