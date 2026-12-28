from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..config import Settings
from ..models import Clause
from .law_corpus import LawArticle, make_excerpt


logger = logging.getLogger(__name__)

EMBEDDING_DIM = 1024
MAX_QUERY_CHARS = 1000
DEFAULT_UNAVAILABLE_NOTE = (
    "法条引用暂不可用：法条知识库或向量模型未就绪，已按无引用模式完成审查。"
)
DISABLED_NOTE = "法条引用功能已关闭，当前按无引用模式完成审查。"


class LawRAGUnavailable(RuntimeError):
    """本地法条知识库或向量模型当前不可用。"""


@dataclass
class RetrievalHit:
    article_no: str
    text: str
    score: float


def _normalise_top_k(value: int) -> int:
    return max(1, min(10, value))


def unavailable_law_info(
    settings: Settings, note: str = DEFAULT_UNAVAILABLE_NOTE
) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "note": note,
        "collection": settings.law_collection,
        "top_k": _normalise_top_k(settings.law_top_k),
        "cited_risk_count": 0,
    }


def _dense_vectors(result: Any) -> list[list[float]]:
    if isinstance(result, dict):
        dense = result.get("dense")
    else:
        dense = getattr(result, "dense", result)
    if dense is None:
        raise LawRAGUnavailable("法条向量模型未返回稠密向量")
    if hasattr(dense, "tolist"):
        dense = dense.tolist()
    vectors: list[list[float]] = []
    for vector in dense:
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        values = [float(value) for value in vector]
        if len(values) != EMBEDDING_DIM:
            raise LawRAGUnavailable("法条向量维度与知识库不一致")
        vectors.append(values)
    return vectors


class BGEEmbedder:
    """只从现有虚拟环境和本地缓存加载 BGE-M3，不下载模型。"""

    def __init__(self, settings: Settings) -> None:
        self.model_path_text = settings.bge_m3_path
        self.device = settings.bge_device or "cpu"
        self.use_fp16 = bool(settings.bge_fp16)
        self._model: Any = None
        self._lock = threading.RLock()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        model_path = Path(self.model_path_text).expanduser() if self.model_path_text else None
        if (
            model_path is None
            or not model_path.is_dir()
            or not (model_path / "config.json").is_file()
        ):
            raise LawRAGUnavailable("未找到本地 BGE-M3 模型目录")
        try:
            from pymilvus.model.hybrid import BGEM3EmbeddingFunction
        except Exception as exc:
            raise LawRAGUnavailable("BGE-M3 推理组件不可用") from exc
        try:
            self._model = BGEM3EmbeddingFunction(
                model_name=str(model_path),
                batch_size=16,
                device=self.device,
                normalize_embeddings=True,
                use_fp16=self.use_fp16,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
        except Exception as exc:
            raise LawRAGUnavailable("BGE-M3 模型加载失败") from exc
        logger.info("法条向量模型 BGE-M3 已加载")
        return self._model

    def _encode(self, texts: Sequence[str], queries: bool) -> list[list[float]]:
        cleaned = [str(text) for text in texts if str(text).strip()]
        if not cleaned:
            return []
        with self._lock:
            model = self._ensure_model()
            try:
                if queries:
                    raw = model.encode_queries(cleaned)
                else:
                    raw = model.encode_documents(cleaned)
            except Exception as exc:
                raise LawRAGUnavailable("法条向量编码失败") from exc
        vectors = _dense_vectors(raw)
        if len(vectors) != len(cleaned):
            raise LawRAGUnavailable("法条向量数量与输入不一致")
        return vectors

    def encode_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts, queries=False)

    def encode_queries(self, queries: Sequence[str]) -> list[list[float]]:
        return self._encode(queries, queries=True)


@dataclass(frozen=True)
class LawSchema:
    article_id: str = "article_id"
    article_no: str = "article_no"
    text: str = "text"
    content_hash: str = "content_hash"
    embedding: str = "embedding"
    index: str = "embedding_index"


LAW_SCHEMA = LawSchema()


class MilvusLawStore:
    """`contract_law` 集合的最小读写封装，不创建或查询其他集合。"""

    def __init__(self, settings: Settings) -> None:
        self.uri = settings.milvus_url
        self.collection = settings.law_collection
        self.timeout = settings.law_milvus_timeout
        self._client: Any = None
        self._lock = threading.RLock()

    def _connect(self) -> Any:
        if self._client is None:
            if not self.uri:
                raise LawRAGUnavailable("未配置 Milvus 地址")
            try:
                from pymilvus import MilvusClient
            except Exception as exc:
                raise LawRAGUnavailable("Milvus 客户端不可用") from exc
            try:
                self._client = MilvusClient(uri=self.uri, timeout=self.timeout)
            except Exception as exc:
                raise LawRAGUnavailable("无法连接 Milvus") from exc
        return self._client

    def has_collection(self) -> bool:
        with self._lock:
            client = self._connect()
            try:
                return bool(client.has_collection(collection_name=self.collection))
            except Exception as exc:
                raise LawRAGUnavailable("无法检查法条集合") from exc

    def _validate_fields(self) -> None:
        client = self._connect()
        try:
            described = client.describe_collection(collection_name=self.collection)
        except Exception as exc:
            raise LawRAGUnavailable("无法读取法条集合结构") from exc
        fields = {
            str(field.get("name")): field for field in (described.get("fields") or [])
        }
        required = {
            LAW_SCHEMA.article_id,
            LAW_SCHEMA.article_no,
            LAW_SCHEMA.text,
            LAW_SCHEMA.content_hash,
            LAW_SCHEMA.embedding,
        }
        if not required.issubset(fields):
            missing = ", ".join(sorted(required - set(fields)))
            raise LawRAGUnavailable(f"法条集合字段不完整：{missing}")
        dim = (fields[LAW_SCHEMA.embedding].get("params") or {}).get("dim")
        if int(dim or 0) != EMBEDDING_DIM:
            raise LawRAGUnavailable("法条集合向量维度不匹配")

    def _load(self) -> None:
        client = self._connect()
        try:
            client.load_collection(collection_name=self.collection)
        except Exception as exc:
            raise LawRAGUnavailable("法条集合加载失败") from exc

    def ensure_collection(self) -> bool:
        """集合不存在则创建；存在则校验，不改动已有 schema。"""

        with self._lock:
            client = self._connect()
            exists = self.has_collection()
            if exists:
                self._validate_fields()
                self._load()
                return False
            try:
                from pymilvus import DataType

                schema = client.create_schema(
                    auto_id=False, enable_dynamic_field=False
                )
                schema.add_field(
                    field_name=LAW_SCHEMA.article_id,
                    datatype=DataType.INT64,
                    is_primary=True,
                )
                schema.add_field(
                    field_name=LAW_SCHEMA.article_no,
                    datatype=DataType.VARCHAR,
                    max_length=64,
                )
                schema.add_field(
                    field_name=LAW_SCHEMA.text,
                    datatype=DataType.VARCHAR,
                    max_length=4096,
                )
                schema.add_field(
                    field_name=LAW_SCHEMA.content_hash,
                    datatype=DataType.VARCHAR,
                    max_length=64,
                )
                schema.add_field(
                    field_name=LAW_SCHEMA.embedding,
                    datatype=DataType.FLOAT_VECTOR,
                    dim=EMBEDDING_DIM,
                )
                index_params = client.prepare_index_params()
                index_params.add_index(
                    field_name=LAW_SCHEMA.embedding,
                    index_name=LAW_SCHEMA.index,
                    index_type="HNSW",
                    metric_type="COSINE",
                    params={"M": 64, "efConstruction": 100},
                )
                client.create_collection(
                    collection_name=self.collection,
                    schema=schema,
                    index_params=index_params,
                )
                client.load_collection(collection_name=self.collection)
            except LawRAGUnavailable:
                raise
            except Exception as exc:
                raise LawRAGUnavailable("无法创建法条集合") from exc
            return True

    def recreate_collection(self) -> None:
        with self._lock:
            client = self._connect()
            try:
                if client.has_collection(collection_name=self.collection):
                    client.drop_collection(collection_name=self.collection)
                self._client = client
                self.ensure_collection()
            except LawRAGUnavailable:
                raise
            except Exception as exc:
                raise LawRAGUnavailable("无法重建法条集合") from exc

    def ensure_runtime_ready(self) -> None:
        with self._lock:
            self._connect()
            if not self.has_collection():
                raise LawRAGUnavailable("法条集合尚未初始化")
            self._validate_fields()
            self._load()
            if self.row_count() <= 0:
                raise LawRAGUnavailable("法条集合为空")

    def existing_hashes(self) -> dict[int, str]:
        with self._lock:
            client = self._connect()
            try:
                rows = client.query(
                    collection_name=self.collection,
                    filter=f"{LAW_SCHEMA.article_id} > 0",
                    output_fields=[LAW_SCHEMA.article_id, LAW_SCHEMA.content_hash],
                    limit=16384,
                )
            except Exception as exc:
                raise LawRAGUnavailable("无法读取法条集合现有记录") from exc
        result: dict[int, str] = {}
        for row in rows or []:
            try:
                result[int(row[LAW_SCHEMA.article_id])] = str(
                    row.get(LAW_SCHEMA.content_hash) or ""
                )
            except (KeyError, TypeError, ValueError):
                continue
        return result

    def upsert_rows(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with self._lock:
            client = self._connect()
            try:
                client.upsert(collection_name=self.collection, data=rows)
            except Exception as exc:
                raise LawRAGUnavailable("法条向量写入失败") from exc

    def row_count(self) -> int:
        with self._lock:
            client = self._connect()
            try:
                rows = client.query(
                    collection_name=self.collection,
                    filter=f"{LAW_SCHEMA.article_id} > 0",
                    output_fields=["count(*)"],
                )
            except Exception as exc:
                raise LawRAGUnavailable("无法统计法条集合记录") from exc
        for row in rows or []:
            try:
                return int(row.get("count(*)") or 0)
            except (AttributeError, TypeError, ValueError):
                continue
        return 0

    def search(self, vectors: list[list[float]], limit: int) -> list[list[RetrievalHit]]:
        if not vectors:
            return []
        with self._lock:
            client = self._connect()
            try:
                raw = client.search(
                    collection_name=self.collection,
                    data=vectors,
                    anns_field=LAW_SCHEMA.embedding,
                    limit=limit,
                    output_fields=[LAW_SCHEMA.article_no, LAW_SCHEMA.text],
                    search_params={
                        "metric_type": "COSINE",
                        "params": {"ef": 64},
                    },
                )
            except Exception as exc:
                raise LawRAGUnavailable("法条向量检索失败") from exc

        results: list[list[RetrievalHit]] = []
        for entries in raw or []:
            hits: list[RetrievalHit] = []
            for item in entries or []:
                entity = item.get("entity") if isinstance(item, dict) else getattr(item, "entity", None)
                if entity is None:
                    entity = item
                if isinstance(entity, dict):
                    article_no = entity.get(LAW_SCHEMA.article_no, "")
                    text = entity.get(LAW_SCHEMA.text, "")
                else:
                    article_no = getattr(entity, LAW_SCHEMA.article_no, "")
                    text = getattr(entity, LAW_SCHEMA.text, "")
                if isinstance(item, dict):
                    score = item.get("distance", item.get("score", 0.0))
                else:
                    score = getattr(item, "distance", getattr(item, "score", 0.0))
                article_no = str(article_no or "").strip()
                text = str(text or "").strip()
                if not article_no or not text:
                    continue
                try:
                    hits.append(RetrievalHit(article_no=article_no, text=text, score=float(score)))
                except (TypeError, ValueError):
                    continue
            results.append(hits)
        return results


class LawRAGRetriever:
    """懒加载 BGE-M3 和 Milvus，首次检索时验证本地知识库。"""

    def __init__(
        self,
        settings: Settings,
        store: MilvusLawStore | Any | None = None,
        embedder: BGEEmbedder | Any | None = None,
    ) -> None:
        self.settings = settings
        self._store = store if store is not None else MilvusLawStore(settings)
        self._embedder = embedder if embedder is not None else BGEEmbedder(settings)
        self._ready = False
        self._lock = threading.RLock()

    def search(self, queries: Sequence[str], top_k: int) -> list[list[RetrievalHit]]:
        if not self.settings.law_rag_enabled:
            raise LawRAGUnavailable("法条引用功能已关闭")
        cleaned = [str(query) for query in queries if str(query).strip()]
        if not cleaned:
            return []
        with self._lock:
            try:
                if not self._ready:
                    self._store.ensure_runtime_ready()
                    self._ready = True
                vectors = self._embedder.encode_queries(cleaned)
                if len(vectors) != len(cleaned):
                    raise LawRAGUnavailable("法条查询向量数量不匹配")
                results = self._store.search(vectors, _normalise_top_k(top_k))
                if len(results) != len(cleaned):
                    raise LawRAGUnavailable("法条检索结果数量不匹配")
                return results
            except LawRAGUnavailable:
                self._ready = False
                raise
            except Exception as exc:
                self._ready = False
                logger.warning("法条检索不可用：%s", type(exc).__name__)
                raise LawRAGUnavailable("法条检索不可用") from exc


def _risk_query(risk: dict[str, Any], clauses_by_id: dict[str, Clause]) -> str:
    title = str(risk.get("title") or "合同风险").strip()
    clause = clauses_by_id.get(str(risk.get("clause_id") or ""))
    clause_text = clause.text.strip() if clause is not None else ""
    if clause_text:
        return f"风险类型：{title}\n合同条款：{clause_text[:MAX_QUERY_CHARS]}"
    return f"风险类型：{title}"


class LawCitationService:
    """把风险转换成检索查询，并把命中法条原文摘录回填到风险字典。"""

    def __init__(
        self,
        settings: Settings,
        retriever: LawRAGRetriever | Any | None = None,
    ) -> None:
        self.settings = settings
        self._retriever = retriever if retriever is not None else LawRAGRetriever(settings)

    @staticmethod
    def _mark_unavailable(risks: Iterable[dict[str, Any]]) -> None:
        for risk in risks:
            risk["law_refs"] = []
            risk["law_ref_status"] = "unavailable"

    def enrich(self, risks: list[dict[str, Any]], clauses: Sequence[Clause]) -> dict[str, Any]:
        top_k = _normalise_top_k(self.settings.law_top_k)
        info = {
            "status": "available",
            "note": "",
            "collection": self.settings.law_collection,
            "top_k": top_k,
            "cited_risk_count": 0,
        }
        if not risks:
            info["status"] = "not_applicable"
            info["note"] = "未发现需要检索法条的风险。"
            return info

        if not self.settings.law_rag_enabled:
            self._mark_unavailable(risks)
            info["status"] = "unavailable"
            info["note"] = DISABLED_NOTE
            return info

        clauses_by_id = {clause.id: clause for clause in clauses}
        risk_queries: list[tuple[dict[str, Any], int]] = []
        unique_queries: list[str] = []
        query_index: dict[str, int] = {}
        for risk in risks:
            risk["law_refs"] = []
            risk["law_ref_status"] = "none"
            query = _risk_query(risk, clauses_by_id)
            index = query_index.get(query)
            if index is None:
                index = len(unique_queries)
                query_index[query] = index
                unique_queries.append(query)
            risk_queries.append((risk, index))

        try:
            results = self._retriever.search(unique_queries, top_k)
            if not isinstance(results, list) or len(results) != len(unique_queries):
                raise LawRAGUnavailable("法条检索结果数量不匹配")
        except Exception as exc:
            if isinstance(exc, LawRAGUnavailable):
                logger.warning("法条引用增强失败：%s", exc)
            else:
                logger.exception("法条引用增强异常，按无引用模式继续")
            self._mark_unavailable(risks)
            info["status"] = "unavailable"
            info["note"] = DEFAULT_UNAVAILABLE_NOTE
            return info

        cited_risks = 0
        for risk, query_index_value in risk_queries:
            hits = results[query_index_value] or []
            selected: list[dict[str, str]] = []
            seen_articles: set[str] = set()
            sorted_hits = sorted(
                hits,
                key=lambda hit: float(getattr(hit, "score", 0.0)),
                reverse=True,
            )
            for hit in sorted_hits:
                if float(getattr(hit, "score", 0.0)) < self.settings.law_min_score:
                    continue
                article_no = str(getattr(hit, "article_no", "") or "").strip()
                text = str(getattr(hit, "text", "") or "").strip()
                if not article_no or not text or article_no in seen_articles:
                    continue
                seen_articles.add(article_no)
                selected.append(
                    {
                        "article_no": article_no,
                        "excerpt": make_excerpt(text, self.settings.law_excerpt_chars),
                    }
                )
                if len(selected) >= top_k:
                    break
            risk["law_refs"] = selected
            risk["law_ref_status"] = "found" if selected else "none"
            if selected:
                cited_risks += 1

        info["cited_risk_count"] = cited_risks
        if cited_risks:
            info["note"] = (
                f"法条引用已启用：{len(risks)} 项风险中有 {cited_risks} 项检索到相关法条。"
            )
        else:
            info["note"] = "法条引用已启用，但本次风险均未检索到达到阈值的直接相关法条。"
        return info


def ingest_law_articles(
    articles: Sequence[LawArticle],
    store: MilvusLawStore | Any,
    embedder: BGEEmbedder | Any,
    *,
    batch_size: int = 16,
    recreate: bool = False,
    progress: Any = None,
) -> dict[str, Any]:
    """按稳定主键增量 upsert；未变化条文不会重复嵌入或写入。"""

    if recreate:
        store.recreate_collection()
    else:
        store.ensure_collection()
    existing = {} if recreate else store.existing_hashes()
    pending = [
        article
        for article in articles
        if existing.get(article.article_id) != article.content_hash
    ]
    batch_size = max(1, batch_size)
    upserted = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        vectors = embedder.encode_documents([article.text for article in batch])
        if len(vectors) != len(batch):
            raise LawRAGUnavailable("法条向量数量与条文数量不一致")
        rows = [
            {
                LAW_SCHEMA.article_id: article.article_id,
                LAW_SCHEMA.article_no: article.article_no,
                LAW_SCHEMA.text: article.text,
                LAW_SCHEMA.content_hash: article.content_hash,
                LAW_SCHEMA.embedding: vector,
            }
            for article, vector in zip(batch, vectors)
        ]
        store.upsert_rows(rows)
        upserted += len(rows)
        if progress is not None:
            progress(upserted, len(pending))
    return {
        "total": len(articles),
        "upserted": upserted,
        "skipped": len(articles) - len(pending),
        "collection_count": store.row_count(),
        "recreated": bool(recreate),
    }
