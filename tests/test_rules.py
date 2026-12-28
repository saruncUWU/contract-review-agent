from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.services.rules import RuleThresholds, scan_rules

from tests.helpers import make_settings, parse_clauses_from_text


def categories(risks):
    return {risk.category for risk in risks}


class RuleEngineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def scan(self, text: str, thresholds: RuleThresholds | None = None):
        parsed, clauses = parse_clauses_from_text(text, self.settings)
        return scan_rules(clauses, parsed.text, thresholds or RuleThresholds())

    def test_ip_supplier_high(self):
        risks = self.scan(
            "合同\n\n第四条 知识产权\n本合同项下软件产品及其全部源代码、文档、算法等知识产权均归乙方（供应商）单独所有。"
        )
        ips = [risk for risk in risks if risk.category == "ip_supplier"]
        self.assertEqual(len(ips), 1)
        self.assertEqual(ips[0].severity, "high")
        self.assertIn("知识产权均归乙方", ips[0].quote)

    def test_payment_without_acceptance_high(self):
        risks = self.scan(
            "合同\n\n第二条 支付\n甲方在到货后一次性支付全部合同价款。"
        )
        self.assertIn("payment_no_acceptance", categories(risks))

    def test_payment_with_acceptance_not_flagged(self):
        risks = self.scan(
            "合同\n\n第二条 支付\n甲方在到货后一次性支付全部合同价款。\n\n"
            "第三条 验收\n甲方应在到货后10日内完成验收。"
        )
        self.assertNotIn("payment_no_acceptance", categories(risks))

    def test_liability_imbalance_high(self):
        risks = self.scan(
            "合同\n\n第八条 违约责任\n乙方应赔偿甲方因此遭受的全部损失，且不设赔偿上限。"
            "甲方逾期支付货款的，仅按应付未付款项的万分之一向乙方支付违约金，且不承担其他违约责任。"
        )
        liability = [risk for risk in risks if risk.category == "liability_imbalance"]
        self.assertEqual(len(liability), 1)
        self.assertEqual(liability[0].severity, "high")
        self.assertIn("不设赔偿上限", liability[0].quote)

    def test_confidentiality_missing_and_without_term(self):
        missing = self.scan("合同\n\n第一条 标的\n甲方向乙方采购一批设备，双方按约履行。")
        self.assertIn("confidentiality_term", categories(missing))
        self.assertIsNone([r for r in missing if r.category == "confidentiality_term"][0].clause_id)

        no_term = self.scan(
            "合同\n\n第一条 标的\n甲方向乙方采购设备。\n\n"
            "第二条 保密\n双方对履行合同过程中知悉的商业秘密负有保密义务。"
        )
        conf = [r for r in no_term if r.category == "confidentiality_term"]
        self.assertEqual(len(conf), 1)
        self.assertIsNotNone(conf[0].clause_id)

        with_term = self.scan(
            "合同\n\n第一条 标的\n甲方向乙方采购设备。\n\n"
            "第二条 保密\n双方负有保密义务，保密期限为合同终止后三年。"
        )
        self.assertNotIn("confidentiality_term", categories(with_term))

    def test_jurisdiction_conflicting_methods(self):
        risks = self.scan(
            "合同\n\n第九条 争议解决\n协商不成的，可以提交北京仲裁委员会仲裁，也可以向甲方所在地人民法院起诉。"
        )
        jurisdiction = [risk for risk in risks if risk.category == "jurisdiction"]
        self.assertEqual(len(jurisdiction), 1)
        self.assertEqual(jurisdiction[0].severity, "high")

    def test_jurisdiction_ordinary_court_not_flagged(self):
        risks = self.scan(
            "合同\n\n第九条 争议解决\n协商不成的，任何一方可向甲方所在地有管辖权的人民法院提起诉讼。"
        )
        self.assertNotIn("jurisdiction", categories(risks))

    def test_jurisdiction_missing_arbitration_commission(self):
        risks = self.scan(
            "合同\n\n第九条 争议解决\n协商不成的，任何一方可提交仲裁解决。"
        )
        self.assertIn("jurisdiction", categories(risks))

    def test_penalty_thresholds(self):
        high_daily = self.scan(
            "合同\n\n第五条 违约责任\n乙方逾期交付的，每逾期一日按合同总价的千分之十支付违约金。"
        )
        self.assertIn("excessive_penalty", categories(high_daily))
        normal_daily = self.scan(
            "合同\n\n第五条 违约责任\n乙方逾期交付的，每逾期一日按合同总价的万分之三支付违约金。"
        )
        self.assertNotIn("excessive_penalty", categories(normal_daily))
        high_total = self.scan(
            "合同\n\n第五条 违约责任\n任一方违约的，应支付合同总价40%的违约金。"
        )
        self.assertIn("excessive_penalty", categories(high_total))

    def test_custom_threshold_is_used(self):
        parsed, clauses = parse_clauses_from_text(
            "合同\n\n第五条 违约责任\n乙方逾期交付的，每逾期一日按合同总价的万分之八支付违约金。",
            self.settings,
        )
        normal = scan_rules(clauses, parsed.text, RuleThresholds(max_daily_penalty_rate=0.001))
        self.assertNotIn("excessive_penalty", {risk.category for risk in normal})
        strict = scan_rules(clauses, parsed.text, RuleThresholds(max_daily_penalty_rate=0.0005))
        self.assertIn("excessive_penalty", {risk.category for risk in strict})


if __name__ == "__main__":
    unittest.main()

