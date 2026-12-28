from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.config import PROJECT_ROOT
from app.services.metadata import enrich_metadata_with_llm, extract_metadata
from app.services.parsing import parse_file

from tests.helpers import make_settings


class FakeMetadataLLM:
    available = True

    def __init__(self, payload):
        self.payload = payload

    def chat_json(self, system, user):
        return self.payload


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)
        self.sales_path = PROJECT_ROOT / "samples" / "sales_contract.txt"
        self.sales_text = self.sales_path.read_text(encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def test_sales_metadata_from_rules(self):
        metadata = extract_metadata(self.sales_text, "sales_contract.txt")
        roles = [party["role"] for party in metadata["parties"]]
        self.assertIn("甲方（采购方）", roles)
        self.assertIn("乙方（销售方）", roles)
        self.assertEqual(metadata["amount_text"], "人民币1,200,000元")
        self.assertEqual(metadata["currency"], "CNY")
        self.assertIn("2026年4月1日", metadata["term"])
        self.assertIn("签字并加盖公章", metadata["effective_condition"])
        self.assertEqual(metadata["title"], "产品销售合同")

    def test_software_metadata_from_docx(self):
        sample = PROJECT_ROOT / "samples" / "software_procurement.docx"
        parsed = parse_file(sample, ".docx", self.settings)
        metadata = extract_metadata(parsed.text, "software_procurement.docx")
        self.assertEqual(metadata["amount_text"], "人民币480,000元")
        self.assertEqual(len(metadata["parties"]), 2)
        self.assertIn("2027年2月28日", metadata["term"])
        self.assertIn("签字盖章", metadata["effective_condition"])

    def test_llm_can_only_fill_verified_missing_fields(self):
        metadata = extract_metadata(
            "合同\n\n甲方：测试公司\n合同总价为人民币100,000元。", "contract.txt"
        )
        self.assertIsNone(metadata["term"])
        fake = FakeMetadataLLM(
            {
                "parties": [
                    {"role": "乙方", "name": "不存在公司"},
                    {"role": "乙方", "name": "真实供应商"},
                ],
                "amount_text": "人民币100,000元",
                "currency": "USD",
                "term": "自2026年1月1日起一年",
                "effective_condition": "自签字盖章之日起生效",
            }
        )
        text = "合同\n\n甲方：测试公司\n乙方：真实供应商\n合同总价为人民币100,000元。"
        enriched, ok = enrich_metadata_with_llm(metadata, text, fake, self.settings)
        self.assertTrue(ok)
        names = {party["name"] for party in enriched["parties"]}
        self.assertIn("真实供应商", names)
        self.assertNotIn("不存在公司", names)
        self.assertEqual(enriched["amount_text"], "人民币100,000元")
        self.assertEqual(enriched["currency"], "CNY")
        self.assertIsNone(enriched["term"])
        self.assertIsNone(enriched["effective_condition"])
        self.assertEqual(enriched["source"], "rules+llm")


if __name__ == "__main__":
    unittest.main()

