from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from app.models import Clause
from app.services.law_corpus import make_excerpt, parse_law_markdown
from app.services.law_rag import (
    BGEEmbedder,
    LawCitationService,
    LawRAGUnavailable,
    RetrievalHit,
    ingest_law_articles,
    unavailable_law_info,
)
from app.config import PROJECT_ROOT

from tests.helpers import make_settings


def make_clause(clause_id: str, text: str) -> Clause:
    return Clause(
        id=clause_id,
        heading="第X条",
        text=text,
        start=0,
        end=len(text),
        page=None,
        paragraph_index=1,
    )


def make_risk(**overrides):
    risk = {
        "id": "r1",
        "title": "违约金标准可能过高",
        "clause_id": "c1",
        "quote": "每逾期一日按合同总价的千分之十支付违约金。",
        "reason": "模型给出的理由不应进入检索查询。",
        "suggestion": "模型给出的建议不应进入检索查询。",
    }
    risk.update(overrides)
    return risk


class FakeRetriever:
    def __init__(self, results=None, error=None):
        self.results = results
        self.error = error
        self.queries = None
        self.top_k = None
        self.calls = 0

    def search(self, queries, top_k):
        self.calls += 1
        self.queries = list(queries)
        self.top_k = top_k
        if self.error is not None:
            raise self.error
        return self.results


def hit(article_no: str, text: str, score: float) -> RetrievalHit:
    return RetrievalHit(article_no=article_no, text=text, score=score)


class LawCitationServiceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.settings = replace(
            make_settings(self.tmp),
            law_rag_enabled=True,
            law_top_k=3,
            law_min_score=0.5,
            law_collection="contract_law",
            law_excerpt_chars=40,
        )
        self.clause = make_clause(
            "c1",
            "乙方逾期交付的，每逾期一日按合同总价的千分之十支付违约金。",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_query_uses_risk_type_and_clause_only(self):
        retriever = FakeRetriever(
            [[hit("第五百八十五条", "当事人可以约定一方违约时支付违约金。", 0.9)]]
        )
        service = LawCitationService(self.settings, retriever=retriever)
        risk = make_risk()
        info = service.enrich([risk], [self.clause])
        self.assertEqual(info["status"], "available")
        self.assertEqual(len(retriever.queries), 1)
        query = retriever.queries[0]
        self.assertIn("风险类型：违约金标准可能过高", query)
        self.assertIn(self.clause.text, query)
        self.assertNotIn("模型给出的理由", query)
        self.assertNotIn("模型给出的建议", query)
        self.assertEqual(retriever.top_k, 3)

    def test_threshold_dedupe_and_top3(self):
        retriever = FakeRetriever(
            [
                [
                    hit("第五百七十七条", "违约方应当承担继续履行、采取补救措施或者赔偿损失等违约责任。", 0.91),
                    hit("第五百七十七条", "重复条号不应再次展示。", 0.80),
                    hit("第五百八十五条", "当事人可以约定一方违约时应当根据违约情况向对方支付一定数额的违约金。", 0.88),
                    hit("第五百八十四条", "损失赔偿额应当相当于因违约所造成的损失。", 0.72),
                    hit("第四百六十五条", "与本次风险关系不足的条文。", 0.49),
                ]
            ]
        )
        service = LawCitationService(self.settings, retriever=retriever)
        risk = make_risk()
        info = service.enrich([risk], [self.clause])
        self.assertEqual(risk["law_ref_status"], "found")
        self.assertEqual(
            [ref["article_no"] for ref in risk["law_refs"]],
            ["第五百七十七条", "第五百八十五条", "第五百八十四条"],
        )
        self.assertEqual(info["cited_risk_count"], 1)
        self.assertTrue(risk["law_refs"][0]["excerpt"].startswith("违约方应当承担继续履行"))

    def test_no_hit_above_threshold_marks_none(self):
        retriever = FakeRetriever(
            [[hit("第五百八十五条", "当事人可以约定违约金。", 0.49)]]
        )
        service = LawCitationService(self.settings, retriever=retriever)
        risk = make_risk()
        info = service.enrich([risk], [self.clause])
        self.assertEqual(info["status"], "available")
        self.assertEqual(info["cited_risk_count"], 0)
        self.assertEqual(risk["law_ref_status"], "none")
        self.assertEqual(risk["law_refs"], [])

    def test_retriever_failure_degrades_without_raising(self):
        retriever = FakeRetriever(error=RuntimeError("milvus tls failure"))
        service = LawCitationService(self.settings, retriever=retriever)
        risks = [make_risk(), make_risk(id="r2", clause_id="missing")]
        info = service.enrich(risks, [self.clause])
        self.assertEqual(info["status"], "unavailable")
        self.assertIn("无引用模式", info["note"])
        for risk in risks:
            self.assertEqual(risk["law_ref_status"], "unavailable")
            self.assertEqual(risk["law_refs"], [])

    def test_disabled_does_not_call_retriever(self):
        retriever = FakeRetriever(error=AssertionError("should not be called"))
        service = LawCitationService(
            replace(self.settings, law_rag_enabled=False),
            retriever=retriever,
        )
        risk = make_risk()
        info = service.enrich([risk], [self.clause])
        self.assertEqual(retriever.calls, 0)
        self.assertEqual(info["status"], "unavailable")
        self.assertEqual(risk["law_ref_status"], "unavailable")

    def test_no_risks_marks_not_applicable(self):
        retriever = FakeRetriever(error=AssertionError("should not be called"))
        service = LawCitationService(self.settings, retriever=retriever)
        info = service.enrich([], [self.clause])
        self.assertEqual(retriever.calls, 0)
        self.assertEqual(info["status"], "not_applicable")

    def test_missing_clause_uses_type_only_and_duplicate_queries_are_merged(self):
        retriever = FakeRetriever(
            [[hit("第五百八十五条", "当事人可以约定违约金。", 0.9)]]
        )
        service = LawCitationService(self.settings, retriever=retriever)
        risks = [
            make_risk(id="r1", clause_id=None),
            make_risk(id="r2", clause_id=None, reason="另一个模型理由"),
        ]
        info = service.enrich(risks, [self.clause])
        self.assertEqual(len(retriever.queries), 1)
        self.assertEqual(retriever.queries[0], "风险类型：违约金标准可能过高")
        self.assertEqual(info["cited_risk_count"], 2)
        self.assertTrue(all(risk["law_refs"] for risk in risks))

    def test_excerpt_comes_from_returned_law_text(self):
        law_text = "当事人可以约定一方违约时应当根据违约情况向对方支付一定数额的违约金。" * 3
        retriever = FakeRetriever([[hit("第五百八十五条", law_text, 0.9)]])
        service = LawCitationService(self.settings, retriever=retriever)
        risk = make_risk()
        service.enrich([risk], [self.clause])
        excerpt = risk["law_refs"][0]["excerpt"]
        self.assertEqual(excerpt, make_excerpt(law_text, self.settings.law_excerpt_chars))
        self.assertTrue(law_text.startswith(excerpt[:-1]) if excerpt.endswith("…") else excerpt in law_text)

    def test_unavailable_helper_shape(self):
        info = unavailable_law_info(self.settings)
        self.assertEqual(info["status"], "unavailable")
        self.assertEqual(info["collection"], "contract_law")
        self.assertEqual(info["top_k"], 3)


class LawFrontendContractTests(unittest.TestCase):
    def test_required_labels_exist_in_single_page(self):
        html = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
        for label in ("相关法条", "无直接相关法条", "法条引用暂不可用", "law_ref_status"):
            self.assertIn(label, html)


class BGEUnavailableTests(unittest.TestCase):
    def test_missing_local_model_does_not_download(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = replace(
                make_settings(Path(directory)),
                bge_m3_path=str(Path(directory) / "missing-bge"),
            )
            with self.assertRaises(LawRAGUnavailable):
                BGEEmbedder(settings).encode_queries(["风险类型：违约责任"])


class FakeIndexStore:
    def __init__(self):
        self.rows = {}
        self.recreated = 0
        self.ensure_calls = 0

    def ensure_collection(self):
        self.ensure_calls += 1

    def recreate_collection(self):
        self.recreated += 1
        self.rows = {}

    def existing_hashes(self):
        return {article_id: row["content_hash"] for article_id, row in self.rows.items()}

    def upsert_rows(self, rows):
        for row in rows:
            self.rows[row["article_id"]] = row

    def row_count(self):
        return len(self.rows)


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def encode_documents(self, texts):
        self.calls.append(list(texts))
        return [[0.5] * 1024 for _ in texts]


class LawIngestionTests(unittest.TestCase):
    def test_repeated_ingest_skips_unchanged_and_updates_changed(self):
        articles = parse_law_markdown(
            "第一条 甲方应当按期交付货物。 第二条 乙方应当在验收合格后付款。"
        )
        store = FakeIndexStore()
        embedder = FakeEmbedder()
        first = ingest_law_articles(articles, store, embedder, batch_size=2)
        self.assertEqual(first["upserted"], 2)
        self.assertEqual(first["skipped"], 0)
        self.assertEqual(first["collection_count"], 2)
        second = ingest_law_articles(articles, store, embedder, batch_size=2)
        self.assertEqual(second["upserted"], 0)
        self.assertEqual(second["skipped"], 2)
        self.assertEqual(second["collection_count"], 2)
        self.assertEqual(len(embedder.calls), 1)

        changed = parse_law_markdown(
            "第一条 甲方应当按期交付货物。 第二条 乙方应当在验收合格后七日内付款。"
        )
        third = ingest_law_articles(changed, store, embedder, batch_size=2)
        self.assertEqual(third["upserted"], 1)
        self.assertEqual(third["skipped"], 1)
        self.assertEqual(len(embedder.calls), 2)
        self.assertIn("七日内", store.rows[2]["text"])
        self.assertEqual(len({row["article_id"] for row in store.rows.values()}), 2)

        recreated = ingest_law_articles(
            changed, store, embedder, batch_size=2, recreate=True
        )
        self.assertEqual(recreated["upserted"], 2)
        self.assertEqual(recreated["skipped"], 0)
        self.assertEqual(recreated["collection_count"], 2)
        self.assertEqual(store.recreated, 1)


if __name__ == "__main__":
    unittest.main()
