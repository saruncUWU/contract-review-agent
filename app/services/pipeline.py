from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..config import Settings
from ..llm import LLMClient
from ..store import StoreError, TaskStore
from .clauses import split_clauses
from .law_rag import LawCitationService, unavailable_law_info
from .metadata import enrich_metadata_with_llm, extract_metadata
from .parsing import ParseBlockedError, parse_file
from .report import build_report
from .review import (
    ReviewStats,
    merge_risks,
    overall_risk,
    review_with_llm,
    review_with_rules,
    summarize_analysis,
)


logger = logging.getLogger(__name__)


class ContractPipeline:
    def __init__(
        self,
        settings: Settings,
        store: TaskStore,
        llm: LLMClient | Any,
        law_citations: LawCitationService | Any | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.llm = llm
        self.law_citations = law_citations

    def process(self, task_id: str) -> None:
        try:
            task = self.store.require(task_id)
            logger.info("开始审查任务 %s", task_id)
            self.store.update(
                task_id,
                lambda current: current.update({"status": "parsing", "error": None}),
            )

            source_path = self.store.source_path(task)
            suffix = Path(task["stored_file"]).suffix
            parsed = parse_file(
                source_path,
                suffix,
                self.settings,
                display_name=task.get("original_filename"),
            )
            clauses = split_clauses(parsed)
            if not clauses:
                raise ParseBlockedError("合同正文无法切分出可审查的条款。")
            metadata = extract_metadata(parsed.text, task["original_filename"])

            reviewing_task = self.store.update(
                task_id,
                lambda current: current.update(
                    {
                        "status": "reviewing",
                        "parse": parsed.info(),
                        "source_text": parsed.text,
                        "clauses": [clause.to_dict() for clause in clauses],
                        "metadata": metadata,
                        "risks": [],
                        "overall_risk": None,
                        "analysis": None,
                    }
                ),
            )
            logger.info("任务 %s 文档解析完成，条款数 %s", task_id, len(clauses))

            rule_risks = review_with_rules(clauses, parsed.text, self.settings)
            llm_available = bool(getattr(self.llm, "available", False))
            metadata_llm_failed = False
            stats = ReviewStats()
            llm_risks = []
            if llm_available:
                metadata, metadata_ok = enrich_metadata_with_llm(
                    metadata, parsed.text, self.llm, self.settings
                )
                metadata_llm_failed = not metadata_ok
                llm_risks, stats = review_with_llm(
                    clauses, metadata.get("title") or task["original_filename"], self.llm, self.settings
                )

            merged = merge_risks(rule_risks, llm_risks)
            risks_payload = [risk.to_dict() for risk in merged]
            law_rag: dict[str, Any] | None = None
            if self.law_citations is not None:
                try:
                    law_rag = self.law_citations.enrich(risks_payload, clauses)
                except Exception:
                    logger.exception("任务 %s 法条引用增强异常，按无引用模式继续", task_id)
                    for risk in risks_payload:
                        risk["law_refs"] = []
                        risk["law_ref_status"] = "unavailable"
                    law_rag = unavailable_law_info(self.settings)
            analysis = summarize_analysis(
                llm_available,
                stats,
                metadata_llm_failed,
                self.settings.llm_model,
            )

            def finish_fields(current: dict[str, Any]) -> None:
                current.update(
                    {
                        "metadata": metadata,
                        "risks": risks_payload,
                        "overall_risk": overall_risk(merged),
                        "analysis": analysis,
                        "law_rag": law_rag,
                        "error": None,
                    }
                )

            reviewed_task = self.store.update(task_id, finish_fields)
            report = build_report(reviewed_task)
            self.store.write_report(task_id, report)
            self.store.update(task_id, lambda current: current.update({"status": "completed"}))
            logger.info("任务 %s 审查完成，风险数 %s", task_id, len(merged))
        except ParseBlockedError as exc:
            self._mark_blocked(task_id, "parse_failed", str(exc) or "合同文档解析失败，请修正文件后重试。")
        except StoreError as exc:
            self._mark_blocked(task_id, "processing_failed", str(exc) or "合同处理失败，请重试。")
        except Exception as exc:
            logger.exception("任务 %s 处理异常", task_id)
            self._mark_blocked(
                task_id,
                "processing_failed",
                f"合同处理过程中出现异常（{type(exc).__name__}），请重试。",
            )

    def _mark_blocked(self, task_id: str, code: str, message: str) -> None:
        try:
            def mark(current: dict[str, Any]) -> None:
                current.update(
                    {
                        "status": "blocked",
                        "error": {
                            "code": code,
                            "message": message,
                            "retryable": True,
                        },
                    }
                )

            self.store.update(task_id, mark)
        except KeyError:
            logger.warning("任务 %s 不存在，无法记录失败状态", task_id)
        except Exception:
            logger.exception("任务 %s 记录失败状态失败", task_id)


class TaskRunner:
    def __init__(self, store: TaskStore, pipeline: ContractPipeline, max_workers: int = 2) -> None:
        self.store = store
        self.pipeline = pipeline
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="contract-review")
        self._futures: dict[str, Future[None]] = {}
        self._lock = threading.Lock()

    def submit(self, task_id: str) -> bool:
        with self._lock:
            current = self._futures.get(task_id)
            if current is not None and not current.done():
                return False
            try:
                future = self._executor.submit(self.pipeline.process, task_id)
            except RuntimeError:
                future = None
            if future is None:
                try:
                    self.store.update(
                        task_id,
                        lambda task: task.update(
                            {
                                "status": "blocked",
                                "error": {
                                    "code": "processing_failed",
                                    "message": "后台任务队列不可用，请重试。",
                                    "retryable": True,
                                },
                            }
                        ),
                    )
                except Exception:
                    logger.exception("任务 %s 提交后台队列失败", task_id)
                return False
            self._futures[task_id] = future

        def done(completed: Future[None], submitted_id: str = task_id) -> None:
            error = completed.exception()
            if error is not None:
                logger.error(
                    "任务 %s 后台线程异常退出",
                    submitted_id,
                    exc_info=(type(error), error, error.__traceback__),
                )
            with self._lock:
                self._futures.pop(submitted_id, None)

        future.add_done_callback(done)
        return True

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)
