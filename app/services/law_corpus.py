from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


DEFAULT_LAW_SOURCE = (
    Path(__file__).resolve().parents[2]
    / "law"
    / "中华人民共和国民法典合同部分.md"
)

_ARTICLE_HEADING = re.compile(
    r"(?m)(?:^|(?<=[。；！？]))\s*"
    r"(第[零〇一二两三四五六七八九十百千万0-9]+条)(?=\s)"
)
_PAGE_NUMBER_LINE = re.compile(r"^[－—–-]?\s*\d+\s*[－—–-]?$")
_STRUCTURAL_HEADING = re.compile(
    r"^第[零〇一二两三四五六七八九十百千万\d]+(?:编|分编|章|节)(?:\s|$)"
)
_APPENDIX_HEADING = re.compile(r"^附\s*则$")
_MARKDOWN_PREFIX = re.compile(r"^[ \t]{0,3}(?:#{1,6}|[-*+])\s+")
_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}


class LawCorpusError(ValueError):
    """法条源文本无法安全解析。"""


@dataclass(frozen=True)
class LawArticle:
    article_id: int
    article_no: str
    text: str
    content_hash: str


def article_number_to_int(article_no: str) -> int:
    match = re.fullmatch(r"第([零〇一二两三四五六七八九十百千万0-9]+)条", article_no.strip())
    if not match:
        raise LawCorpusError(f"无法识别的条号：{article_no}")
    raw = match.group(1)
    if raw.isdigit():
        value = int(raw)
    else:
        total = 0
        section = 0
        number = 0
        for char in raw:
            if char in _CN_DIGITS:
                number = _CN_DIGITS[char]
            elif char in _CN_UNITS:
                unit = _CN_UNITS[char]
                if unit == 10000:
                    section = (section + number) * 10000
                    total += section
                    section = 0
                    number = 0
                else:
                    section += (number or 1) * unit
                    number = 0
            else:
                raise LawCorpusError(f"条号包含无法识别字符：{article_no}")
        value = total + section + number
    if value <= 0:
        raise LawCorpusError(f"条号转换失败：{article_no}")
    return value


def _clean_layout(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)

    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.replace("\u3000", " ").strip()
        line = _MARKDOWN_PREFIX.sub("", line).strip()
        if not line:
            continue
        if _PAGE_NUMBER_LINE.fullmatch(line):
            continue
        if _STRUCTURAL_HEADING.match(line) or _APPENDIX_HEADING.fullmatch(line):
            continue
        lines.append(line)
    return "\n".join(lines)


def _clean_article_body(raw_body: str) -> str:
    body = re.sub(r"\s+", " ", raw_body).strip()
    # PDF 提取会在中文字符之间插入对齐空白；只清理这类排版空白，
    # 保留 ASCII 词/数字之间的正常间隔，不修改法条用词和标点。
    body = re.sub(r"(?<![A-Za-z0-9]) +| +(?![A-Za-z0-9])", "", body)
    return body.strip()


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_law_markdown(raw_text: str) -> list[LawArticle]:
    cleaned = _clean_layout(raw_text)
    matches = list(_ARTICLE_HEADING.finditer(cleaned))
    if not matches:
        raise LawCorpusError("未识别到任何“第X条”法条标题")

    articles: list[LawArticle] = []
    seen_ids: dict[int, str] = {}
    for index, match in enumerate(matches):
        article_no = match.group(1).strip()
        article_id = article_number_to_int(article_no)
        body_end = matches[index + 1].start(1) if index + 1 < len(matches) else len(cleaned)
        body = _clean_article_body(cleaned[match.end(1) : body_end])
        if not body:
            raise LawCorpusError(f"{article_no} 的正文为空")
        if article_id in seen_ids:
            raise LawCorpusError(
                f"条号重复：{article_no}（已出现 {seen_ids[article_id]}）"
            )
        seen_ids[article_id] = article_no
        articles.append(
            LawArticle(
                article_id=article_id,
                article_no=article_no,
                text=body,
                content_hash=_content_hash(body),
            )
        )
    return articles


def parse_law_file(path: Path | str = DEFAULT_LAW_SOURCE) -> list[LawArticle]:
    source = Path(path)
    try:
        raw_text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise LawCorpusError(f"无法读取法条文件：{source}") from exc
    return parse_law_markdown(raw_text)


def make_excerpt(text: str, max_chars: int = 180) -> str:
    cleaned = (text or "").strip()
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    boundary = max(window.rfind(mark) for mark in "。；！？")
    if boundary >= max(40, max_chars // 2):
        return window[: boundary + 1] + "…"
    return window.rstrip() + "…"

