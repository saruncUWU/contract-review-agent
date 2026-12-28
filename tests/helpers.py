from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

from app.config import load_settings
from app.models import Clause, ParseResult
from app.services.clauses import split_clauses
from app.services.parsing import parse_file


def make_settings(tmp: Path):
    base = load_settings(data_dir=tmp)
    return replace(
        base,
        llm_enabled=False,
        mineru_token="",
        max_upload_bytes=20 * 1024 * 1024,
    )


def parse_clauses_from_text(text: str, settings) -> tuple[ParseResult, list[Clause]]:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", encoding="utf-8", delete=False
    ) as handle:
        handle.write(text)
        path = Path(handle.name)
    try:
        parsed = parse_file(path, ".txt", settings)
        return parsed, split_clauses(parsed)
    finally:
        path.unlink(missing_ok=True)


def make_pdf_bytes(text: str) -> bytes:
    """生成一页仅含 ASCII 文本的最小 PDF，用于验证本地文本层回退。"""

    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode("ascii") + b" >>\nstream\n"
        + content
        + b"\nendstream",
    ]
    data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(data))
        data.extend(f"{index} 0 obj\n".encode("ascii"))
        data.extend(obj)
        data.extend(b"\nendobj\n")
    xref_offset = len(data)
    data.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    data.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        data.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    data.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(data)

