from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from app.llm import LLMError
from app.models import Clause
from app.services.law_rag import (
    LawCitationService,
    LawRAGUnavailable,
    RetrievalHit,
)
from app.services.pipeline import ContractPipeline
from app.services.review import (
    ReviewStats,
    merge_risks,
    overall_risk,
    review_with_llm,
    review_with_rules,
    summarize_analysis,
)
from app.services.rules import scan_rules
from app.store import TaskStore
from app.config import PROJECT_ROOT

from tests.helpers import make_settings, parse_clauses_from_text


class StaticLLM:
    available = True

    def __init__(self, payload=None, fail=False):
        self.payload = payload or {"findings": []}
        self.fail = fail
        self.calls = 0

    def chat_json(self, system, user):
        self.calls += 1
        if self.fail:
            raise LLMError("模拟调用失败")
        return self.payload


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def clauses(self):
        return parse_clauses_from_text(
            "合同\n\n第一条 保密\n双方对履行合同过程中知悉的商业秘密负有保密义务。\n\n"
            "第二条 知识产权\n本合同项下软件的全部知识产权均归乙方（供应商）所有。",
            self.settings,
        )

    def test_llm_finding_is_validated_and_cannot_lower_floor(self):
        _parsed, clauses = self.clauses()
        ip_clause = next(clause for clause in clauses if "知识产权" in clause.text)
        payload = {
            "findings": [
                {
                    "clause_id": ip_clause.id,
                    "category": "ip_supplier",
                    "severity": "medium",
                    "quote": "全部知识产权均归乙方",
                    "reason": "供应商保留了全部知识产权。",
                    "suggestion": "建议改为甲方享有所有权。",
                },
                {
                    "clause_id": ip_clause.id,
                    "category": "made_up_category",
                    "severity": "high",
                    "quote": "全部知识产权",
                    "reason": "无效类别。",
                    "suggestion": "应被忽略。",
                },
            ]
        }
        llm = StaticLLM(payload)
        risks, stats = review_with_llm(clauses, "测试合同", llm, self.settings)
        self.assertEqual(stats.batches_completed, 1)
        self.assertEqual(len(risks), 1)
        self.assertEqual(risks[0].category, "ip_supplier")
        self.assertEqual(risks[0].severity, "high")
        self.assertGreaterEqual(risks[0].start, ip_clause.start)
        self.assertLessEqual(risks[0].end, ip_clause.end)

    def test_hallucinated_quote_falls_back_to_whole_clause(self):
        _parsed, clauses = self.clauses()
        target = next(clause for clause in clauses if "保密义务" in clause.text)
        payload = {
            "findings": [
                {
                    "clause_id": target.id,
                    "category": "confidentiality_term",
                    "severity": "medium",
                    "quote": "这段原文不存在",
                    "reason": "缺少保密期限。",
                    "suggestion": "建议补充保密期限。",
                }
            ]
        }
        risks, _stats = review_with_llm(clauses, "测试合同", StaticLLM(payload), self.settings)
        self.assertEqual(len(risks), 1)
        self.assertEqual(risks[0].quote, target.text)
        self.assertEqual(risks[0].start, target.start)

    def test_llm_failure_returns_empty_and_marks_failed(self):
        _parsed, clauses = self.clauses()
        risks, stats = review_with_llm(
            clauses, "测试合同", StaticLLM(fail=True), self.settings
        )
        self.assertEqual(risks, [])
        self.assertEqual(stats.batches_completed, 0)
        self.assertGreaterEqual(stats.failed_batches, 1)
        self.assertGreater(stats.requests, 0)

    def test_merge_keeps_rule_evidence_and_model_suggestion(self):
        parsed, clauses = self.clauses()
        rules = scan_rules(clauses, parsed.text)
        rule_ip = next(risk for risk in rules if risk.category == "ip_supplier")
        ip_clause = next(clause for clause in clauses if "知识产权" in clause.text)
        from app.models import Risk

        llm_risk = Risk(
            id="",
            category="ip_supplier",
            severity="medium",
            title="知识产权归属供应商",
            clause_id=ip_clause.id,
            quote=ip_clause.text,
            start=ip_clause.start,
            end=ip_clause.end,
            reason="模型原因",
            suggestion="模型建议",
            basis="",
            source="llm",
        )
        merged = merge_risks(rules, [llm_risk])
        ip = next(risk for risk in merged if risk.category == "ip_supplier")
        self.assertEqual(ip.severity, "high")
        self.assertEqual(ip.quote, rule_ip.quote)
        self.assertEqual(ip.suggestion, "模型建议")
        self.assertEqual(ip.source, "rule+llm")
        self.assertEqual(overall_risk(merged), "high")
        self.assertEqual(merged[0].id, "r1")

    def test_summary_modes(self):
        stats = ReviewStats(batches_total=2, batches_completed=2, requests=2)
        self.assertEqual(summarize_analysis(True, stats, False, "qwen-flash")["mode"], "llm")
        self.assertEqual(summarize_analysis(False, stats, False, "qwen-flash")["mode"], "rules")
        self.assertEqual(summarize_analysis(True, stats, True, "qwen-flash")["mode"], "partial")
        failed = ReviewStats(batches_total=2, batches_completed=0, failed_batches=2, requests=4)
        self.assertEqual(summarize_analysis(True, failed, False, "qwen-flash")["mode"], "rules")

    def test_llm_only_additions_are_limited_to_supported_categories(self):
        _parsed, clauses = self.clauses()
        ip_clause = next(clause for clause in clauses if "知识产权" in clause.text)
        from app.models import Risk

        unsafe_additions = [
            Risk(
                id="",
                category="jurisdiction",
                severity="high",
                title="",
                clause_id=ip_clause.id,
                quote="由乙方所在地有管辖权的人民法院管辖",
                start=ip_clause.start,
                end=ip_clause.end,
                reason="对采购方不方便。",
                suggestion="改为中立法院。",
                basis="",
                source="llm",
            ),
            Risk(
                id="",
                category="excessive_penalty",
                severity="high",
                title="",
                clause_id=ip_clause.id,
                quote=ip_clause.text,
                start=ip_clause.start,
                end=ip_clause.end,
                reason="违约金高。",
                suggestion="降低。",
                basis="",
                source="llm",
            ),
        ]
        merged = merge_risks([], unsafe_additions)
        self.assertEqual(merged, [])

        dropped_liability = Risk(
            id="",
            category="liability_imbalance",
            severity="high",
            title="违约责任明显不对等",
            clause_id=ip_clause.id,
            quote="全部损失且不设赔偿上限",
            start=ip_clause.start,
            end=ip_clause.end,
            reason="单方无限责任。",
            suggestion="设置对等上限。",
            basis="",
            source="llm",
        )
        merged = merge_risks([], [dropped_liability])
        self.assertEqual(merged, [])

        allowed = Risk(
            id="",
            category="ip_supplier",
            severity="high",
            title="知识产权归属供应商",
            clause_id=ip_clause.id,
            quote="全部知识产权归乙方",
            start=ip_clause.start,
            end=ip_clause.end,
            reason="供应商保留了全部知识产权。",
            suggestion="约定归甲方所有或给予充分许可。",
            basis="",
            source="llm",
        )
        merged = merge_risks([], [allowed])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].category, "ip_supplier")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)
        self.store = TaskStore(self.settings)

    def tearDown(self):
        self._tmp.cleanup()

    def run_sales(self, llm, law_citations=None):
        text = (PROJECT_ROOT / "samples" / "sales_contract.txt").read_bytes()
        task = self.store.create("sales_contract.txt", ".txt", text)
        pipeline = ContractPipeline(self.settings, self.store, llm, law_citations)
        pipeline.process(task["id"])
        return self.store.require(task["id"])

    def test_pipeline_completes_with_rules_when_llm_fails(self):
        task = self.run_sales(StaticLLM(fail=True))
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["analysis"]["mode"], "rules")
        self.assertEqual(task["overall_risk"], "high")
        liabilities = [r for r in task["risks"] if r["category"] == "liability_imbalance"]
        self.assertEqual(len(liabilities), 1)
        self.assertEqual(liabilities[0]["severity"], "high")
        self.assertTrue(liabilities[0]["quote"])
        self.assertTrue(all("start" in r and "end" in r for r in task["risks"]))
        self.assertTrue(self.store.report_exists(task))
        report = self.store.read_report(task["id"])
        self.assertIn("综合风险等级：高风险", report)
        self.assertIn("不设赔偿上限", report)
        self.assertIn("不构成法律意见", report)
        self.assertIn("规则引擎", report)

    def test_pipeline_uses_llm_and_keeps_rule_results(self):
        llm = StaticLLM({"findings": []})
        task = self.run_sales(llm)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["analysis"]["mode"], "llm")
        self.assertGreater(llm.calls, 0)
        self.assertTrue(any(r["category"] == "liability_imbalance" for r in task["risks"]))

    def test_software_sample_has_expected_high_risks(self):
        text = (PROJECT_ROOT / "samples" / "software_procurement.docx").read_bytes()
        task = self.store.create("软件采购合同（示例）.docx", ".docx", text)
        pipeline = ContractPipeline(self.settings, self.store, StaticLLM(fail=True))
        pipeline.process(task["id"])
        done = self.store.require(task["id"])
        self.assertEqual(done["status"], "completed")
        categories = {r["category"] for r in done["risks"]}
        self.assertIn("ip_supplier", categories)
        self.assertIn("payment_no_acceptance", categories)
        self.assertIn("confidentiality_term", categories)
        self.assertEqual(done["parse"]["method"], "docx")
        self.assertEqual(done["metadata"]["amount_text"], "人民币480,000元")
        self.assertEqual(done["overall_risk"], "high")
        self.assertTrue(done["risks"][0]["quote"])

    def test_pipeline_attaches_law_refs_and_report(self):
        class AlwaysHitRetriever:
            def search(self, queries, top_k):
                return [
                    [
                        RetrievalHit(
                            article_no="第五百八十五条",
                            text="当事人可以约定一方违约时应当根据违约情况向对方支付一定数额的违约金。",
                            score=0.9,
                        )
                    ]
                    for _query in queries
                ]

        settings = replace(
            self.settings,
            law_rag_enabled=True,
            law_top_k=3,
            law_min_score=0.5,
            law_excerpt_chars=180,
        )
        service = LawCitationService(settings, retriever=AlwaysHitRetriever())
        task = self.run_sales(StaticLLM(fail=True), law_citations=service)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["law_rag"]["status"], "available")
        self.assertGreater(task["law_rag"]["cited_risk_count"], 0)
        for risk in task["risks"]:
            self.assertEqual(risk["law_ref_status"], "found")
            self.assertEqual(risk["law_refs"][0]["article_no"], "第五百八十五条")
            self.assertTrue(risk["law_refs"][0]["excerpt"])
        report = self.store.read_report(task["id"])
        self.assertIn("- 相关法条：", report)
        self.assertIn("第五百八十五条", report)
        self.assertIn("未经模型改写", report)

    def test_pipeline_marks_no_direct_law_when_below_threshold(self):
        class NoHitRetriever:
            def search(self, queries, top_k):
                return [
                    [RetrievalHit(article_no="第五百八十五条", text="不相关的候选。", score=0.1)]
                    for _query in queries
                ]

        settings = replace(
            self.settings,
            law_rag_enabled=True,
            law_min_score=0.5,
            law_top_k=3,
        )
        service = LawCitationService(settings, retriever=NoHitRetriever())
        task = self.run_sales(StaticLLM(fail=True), law_citations=service)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["law_rag"]["status"], "available")
        self.assertEqual(task["law_rag"]["cited_risk_count"], 0)
        self.assertTrue(all(r["law_ref_status"] == "none" for r in task["risks"]))
        report = self.store.read_report(task["id"])
        self.assertIn("无直接相关法条", report)

    def test_pipeline_degrades_when_law_retrieval_is_unavailable(self):
        class FailedRetriever:
            def search(self, queries, top_k):
                raise LawRAGUnavailable("集合不可用")

        settings = replace(
            self.settings,
            law_rag_enabled=True,
            law_top_k=3,
            law_min_score=0.5,
        )
        service = LawCitationService(settings, retriever=FailedRetriever())
        task = self.run_sales(StaticLLM(fail=True), law_citations=service)
        self.assertEqual(task["status"], "completed")
        self.assertEqual(task["analysis"]["mode"], "rules")
        self.assertEqual(task["law_rag"]["status"], "unavailable")
        self.assertTrue(all(r["law_ref_status"] == "unavailable" for r in task["risks"]))
        self.assertTrue(all(r["law_refs"] == [] for r in task["risks"]))
        report = self.store.read_report(task["id"])
        self.assertIn("无引用模式", report)


if __name__ == "__main__":
    unittest.main()
