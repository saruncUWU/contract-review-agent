from __future__ import annotations

import logging
import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from ..config import Settings
from ..models import Block, ParseResult
from .mineru import MineruClient


logger = logging.getLogger(__name__)


class ParseBlockedError(RuntimeError):
    pass


MIN_TEXT_CHARS = 20


def _normalise_blocks(
    raw_blocks: list[tuple[str, int | None]], settings: Settings
) -> tuple[str, list[Block]]:
    blocks: list[Block] = []
    parts: list[str] = []
    cursor = 0
    for raw_text, page in raw_blocks:
        clean = str(raw_text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
        clean = clean.strip()
        if not clean:
            continue
        if parts:
            cursor += 1
        start = cursor
        cursor = start + len(clean)
        parts.append(clean)
        blocks.append(
            Block(
                text=clean,
                page=page,
                paragraph_index=len(blocks) + 1,
                start=start,
                end=cursor,
            )
        )
    text = "\n".join(parts)
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise ParseBlockedError("合同正文为空或内容过短，无法审查。")
    if len(text) > settings.max_text_chars:
        raise ParseBlockedError(
            f"合同正文超过 {settings.max_text_chars} 字符限制，请拆分文档后重试。"
        )
    return text, blocks


def _docx_raw_blocks(path: Path) -> list[tuple[str, int | None]]:
    try:
        document = Document(str(path))
    except Exception as exc:
        raise ParseBlockedError("DOCX 无法打开，可能已加密或损坏。") from exc

    raw: list[tuple[str, int | None]] = []

    def walk(parent) -> None:
        for child in parent.iterchildren():
            if child.tag == qn("w:p"):
                text = Paragraph(child, document).text
                if text.strip():
                    raw.append((text, None))
            elif child.tag == qn("w:tbl"):
                table = Table(child, document)
                for row in table.rows:
                    cells: list[str] = []
                    for cell in row.cells:
                        cell_text = " ".join(
                            paragraph.text.strip()
                            for paragraph in cell.paragraphs
                            if paragraph.text.strip()
                        )
                        cells.append(cell_text)
                    line = " | ".join(cells).strip()
                    if line:
                        raw.append((line, None))
            else:
                walk(child)

    try:
        walk(document.element.body)
    except Exception as exc:
        logger.warning("DOCX 结构解析异常: %s", type(exc).__name__)
        raise ParseBlockedError("DOCX 内容结构无法解析，可能已损坏。") from exc
    return raw


def _decode_text(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ParseBlockedError("TXT 文本编码无法识别，请使用 UTF-8 或 GB18030 编码。")


def _txt_raw_blocks(path: Path) -> list[tuple[str, int | None]]:
    try:
        text = _decode_text(path.read_bytes())
    except ParseBlockedError:
        raise
    except OSError as exc:
        raise ParseBlockedError("TXT 文件读取失败。") from exc
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
    if len(paragraphs) <= 1:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        paragraphs = lines if len(lines) > 1 else ([text.strip()] if text.strip() else [])
    return [(paragraph, None) for paragraph in paragraphs]


def _pdf_with_mineru(
    path: Path, settings: Settings, display_name: str
) -> tuple[list[tuple[str, int | None]], str, str]:
    client = MineruClient(settings)
    result = client.parse(path, display_name)
    return result.blocks, "mineru", result.note


def _pdf_with_pypdf(path: Path) -> list[tuple[str, int | None]]:
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ParseBlockedError("PDF 已加密，无法提取正文。")
        raw: list[tuple[str, int | None]] = []
        for index, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                continue
            if text.strip():
                raw.append((text, index))
        return raw
    except ParseBlockedError:
        raise
    except Exception as exc:
        raise ParseBlockedError("PDF 文件损坏或无法读取。") from exc


def _pdf_raw_blocks(
    path: Path, settings: Settings, display_name: str
) -> tuple[list[tuple[str, int | None]], str, str]:
    mineru_error = ""
    if settings.mineru_token and settings.mineru_base_url:
        try:
            raw, method, note = _pdf_with_mineru(path, settings, display_name)
            if raw:
                return raw, method, note
            mineru_error = "云端解析未返回正文"
        except Exception as exc:
            mineru_error = str(exc)[:240] or type(exc).__name__
            logger.warning("MinerU 解析 PDF 失败，回退本地文本层: %s", mineru_error)
    else:
        mineru_error = "未配置 MinerU"

    try:
        raw = _pdf_with_pypdf(path)
    except ParseBlockedError as exc:
        message = str(exc)
        if mineru_error and mineru_error != "未配置 MinerU":
            message = f"{message}（MinerU 云端解析失败：{mineru_error}）"
        raise ParseBlockedError(message) from exc
    if not raw:
        message = "PDF 未提取到正文，可能为扫描件或加密文件。"
        if mineru_error:
            message = f"{message} MinerU 云端解析失败：{mineru_error}"
        raise ParseBlockedError(message)
    note = "MinerU 未能完成，已使用 pypdf 提取本地文本层。"
    if mineru_error and mineru_error != "未配置 MinerU":
        note += f"（{mineru_error[:160]}）"
    return raw, "pypdf_fallback", note


def parse_file(
    path: Path, suffix: str, settings: Settings, display_name: str | None = None
) -> ParseResult:
    suffix = suffix.lower()
    name = display_name or path.name
    if suffix == ".docx":
        raw = _docx_raw_blocks(path)
        method = "docx"
        note = "按正文顺序提取了 DOCX 段落和表格。"
    elif suffix == ".txt":
        raw = _txt_raw_blocks(path)
        method = "txt"
        note = "按段落提取了纯文本合同。"
    elif suffix == ".pdf":
        raw, method, note = _pdf_raw_blocks(path, settings, name)
    else:
        raise ParseBlockedError("仅支持 DOCX、PDF、TXT 三种合同文件。")

    text, blocks = _normalise_blocks(raw, settings)
    return ParseResult(text=text, blocks=blocks, method=method, note=note)
