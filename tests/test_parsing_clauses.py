from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from docx import Document

from app.models import Block, ParseResult
from app.services.clauses import split_clauses
from app.services.mineru import MineruClient, blocks_from_content_list
from app.services.parsing import ParseBlockedError, parse_file

from tests.helpers import make_pdf_bytes, make_settings, parse_clauses_from_text


class ParsingAndClauseTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def test_txt_parse_and_clause_offsets(self):
        text = (
            "测试合同\n\n第一条 标的\n乙方向甲方提供软件许可。\n\n"
            "第二条 支付\n甲方在到货后一次性支付全部价款。"
        )
        parsed, clauses = parse_clauses_from_text(text, self.settings)
        self.assertEqual(len(clauses), 3)
        self.assertEqual(clauses[0].heading, "测试合同")
        self.assertTrue(clauses[1].text.startswith("第一条"))
        for clause in clauses:
            self.assertEqual(parsed.text[clause.start : clause.end], clause.text)
            self.assertEqual(clause.page, None)
        self.assertIn("一次性支付", clauses[2].text)

    def test_unstructured_text_falls_back_to_blocks(self):
        parsed = ParseResult(
            text="第一段内容用于测试。\n第二段内容用于测试。",
            blocks=[
                Block("第一段内容用于测试。", None, 1, 0, 10),
                Block("第二段内容用于测试。", None, 2, 11, 21),
            ],
            method="txt",
            note="",
        )
        clauses = split_clauses(parsed)
        self.assertEqual([clause.text for clause in clauses], ["第一段内容用于测试。", "第二段内容用于测试。"])
        self.assertEqual([clause.paragraph_index for clause in clauses], [1, 2])

    def test_docx_paragraphs_and_tables_keep_order(self):
        document = Document()
        document.add_paragraph("测试采购合同")
        document.add_paragraph("第一条 标的")
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "合同金额"
        table.cell(0, 1).text = "人民币100,000元"
        document.add_paragraph("第二条 付款")
        document.add_paragraph("甲方应在验收合格后支付合同价款，验收标准以附件为准。")
        path = self.tmp / "sample.docx"
        document.save(path)
        parsed = parse_file(path, ".docx", self.settings)
        self.assertIn("合同金额 | 人民币100,000元", parsed.text)
        self.assertLess(parsed.text.index("合同金额"), parsed.text.index("第二条 付款"))
        clauses = split_clauses(parsed)
        self.assertGreaterEqual(len(clauses), 3)
        self.assertTrue(any("附件为准" in clause.text for clause in clauses))

    def test_local_pdf_fallback(self):
        path = self.tmp / "sample.pdf"
        path.write_bytes(
            make_pdf_bytes(
                "Software purchase contract. Payment is due after delivery. "
                "Acceptance procedure is not agreed in this synthetic test document."
            )
        )
        parsed = parse_file(path, ".pdf", self.settings, "sample.pdf")
        self.assertEqual(parsed.method, "pypdf_fallback")
        self.assertIn("Payment is due", parsed.text)
        self.assertEqual(parsed.blocks[0].page, 1)

    def test_pdf_without_text_is_blocked(self):
        path = self.tmp / "empty.pdf"
        path.write_bytes(b"%PDF-1.4\nnot a real pdf")
        with self.assertRaises(ParseBlockedError):
            parse_file(path, ".pdf", self.settings)

    def test_mineru_content_list_pages_and_tables(self):
        rel = "result/content_list.json"
        payload = (
            '[{"type":"title","text":"软件采购合同","page_idx":0},'
            '{"type":"text","text":"第一条 知识产权","page_idx":0},'
            '{"type":"table","table_body":"<table><tr><td>金额</td><td>100</td></tr></table>","page_idx":1},'
            '{"type":"image","img_path":"a.png","page_idx":1}]'
        )
        archive_bytes = io.BytesIO()
        with zipfile.ZipFile(archive_bytes, "w") as archive:
            archive.writestr(rel, payload)
            archive.writestr("result/full.md", "# 不应优先\n")
        blocks, used_file = MineruClient._extract_from_zip(archive_bytes.getvalue())
        self.assertEqual(used_file, rel)
        self.assertEqual([page for _text, page in blocks], [1, 1, 2])
        self.assertIn("金额 | 100", blocks[2][0])

    def test_mineru_markdown_fallback(self):
        archive_bytes = io.BytesIO()
        with zipfile.ZipFile(archive_bytes, "w") as archive:
            archive.writestr("full.md", "# 合同\n\n第一段 **加粗** 文本。\n\n[链接](https://example.invalid)\n")
        blocks, used_file = MineruClient._extract_from_zip(archive_bytes.getvalue())
        self.assertEqual(used_file, "full.md")
        self.assertEqual(blocks[0], ("合同", None))
        self.assertIn("第一段 加粗 文本。", [text for text, _page in blocks])

    def test_blocks_from_content_list_rejects_bad_top_level(self):
        with self.assertRaises(Exception):
            blocks_from_content_list({"not": "a list"})


if __name__ == "__main__":
    unittest.main()
