from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import Settings


logger = logging.getLogger(__name__)

ALLOWED_SUFFIXES = {".docx", ".pdf", ".txt"}
ACTIVE_STATUSES = {"pending", "parsing", "reviewing"}
_TASK_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StoreError(RuntimeError):
    pass


class TaskStore:
    """基于本地 JSON 文件的单机任务存储。

    这是演示用的轻量持久化层，不承担多进程一致性。服务固定以单进程运行。
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.contracts_dir = settings.data_dir / "contracts"
        self.contracts_dir.mkdir(parents=True, exist_ok=True)
        self._locks: dict[str, threading.RLock] = {}
        self._locks_guard = threading.Lock()

    def _lock_for(self, task_id: str) -> threading.RLock:
        with self._locks_guard:
            lock = self._locks.get(task_id)
            if lock is None:
                lock = threading.RLock()
                self._locks[task_id] = lock
            return lock

    def _validate_id(self, task_id: str) -> None:
        if not isinstance(task_id, str) or not _TASK_ID_RE.fullmatch(task_id):
            raise KeyError(task_id)

    def task_dir(self, task_id: str) -> Path:
        self._validate_id(task_id)
        return self.contracts_dir / task_id

    def _task_path(self, task_id: str) -> Path:
        return self.task_dir(task_id) / "task.json"

    def _read_unlocked(self, task_id: str) -> dict[str, Any] | None:
        try:
            path = self._task_path(task_id)
        except KeyError:
            return None
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.exception("读取任务文件失败: %s", task_id)
            return None

    def _save_unlocked(self, task: dict[str, Any]) -> None:
        task["updated_at"] = now_iso()
        path = self._task_path(task["id"])
        payload = json.dumps(task, ensure_ascii=False, indent=2)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def _clean_filename(name: str) -> str:
        cleaned = Path((name or "").replace("\\", "/")).name.strip()
        return cleaned[:200] or "未命名合同"

    def create(self, original_filename: str, suffix: str, content: bytes) -> dict[str, Any]:
        suffix = suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise StoreError("不支持的合同格式")
        task_id = os.urandom(16).hex()
        directory = self.task_dir(task_id)
        source_dir = directory / "source"
        source_dir.mkdir(parents=True)
        stored_name = f"source{suffix}"
        (source_dir / stored_name).write_bytes(content)

        created_at = now_iso()
        task: dict[str, Any] = {
            "schema_version": 1,
            "id": task_id,
            "original_filename": self._clean_filename(original_filename),
            "stored_file": f"source/{stored_name}",
            "file_size": len(content),
            "created_at": created_at,
            "updated_at": created_at,
            "status": "pending",
            "parse": None,
            "source_text": "",
            "clauses": [],
            "metadata": None,
            "risks": [],
            "overall_risk": None,
            "analysis": None,
            "law_rag": None,
            "error": None,
            "report_generated_at": None,
        }
        with self._lock_for(task_id):
            self._save_unlocked(task)
        return task

    def get(self, task_id: str) -> dict[str, Any] | None:
        try:
            lock = self._lock_for(task_id)
        except KeyError:
            return None
        with lock:
            return self._read_unlocked(task_id)

    def require(self, task_id: str) -> dict[str, Any]:
        task = self.get(task_id)
        if task is None:
            raise KeyError(task_id)
        return task

    def update(
        self, task_id: str, mutator: Callable[[dict[str, Any]], None]
    ) -> dict[str, Any]:
        with self._lock_for(task_id):
            task = self._read_unlocked(task_id)
            if task is None:
                raise KeyError(task_id)
            mutator(task)
            self._save_unlocked(task)
            return task

    def source_path(self, task: dict[str, Any]) -> Path:
        base = self.task_dir(task["id"]).resolve()
        candidate = (base / task["stored_file"]).resolve()
        if base not in candidate.parents:
            raise StoreError("非法存储路径")
        return candidate

    def list_summaries(self) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        if not self.contracts_dir.is_dir():
            return summaries
        for child in self.contracts_dir.iterdir():
            if not child.is_dir() or not _TASK_ID_RE.fullmatch(child.name):
                continue
            task = self.get(child.name)
            if task is not None:
                summaries.append(self.summary(task))
        summaries.sort(key=lambda item: item["created_at"], reverse=True)
        return summaries

    def summary(self, task: dict[str, Any]) -> dict[str, Any]:
        risks = task.get("risks") or []
        high = sum(1 for r in risks if r.get("severity") == "high")
        medium = sum(1 for r in risks if r.get("severity") == "medium")
        return {
            "id": task["id"],
            "original_filename": task["original_filename"],
            "created_at": task["created_at"],
            "updated_at": task["updated_at"],
            "status": task["status"],
            "overall_risk": task.get("overall_risk"),
            "high_count": high,
            "medium_count": medium,
            "analysis_mode": (task.get("analysis") or {}).get("mode"),
            "parser_mode": (task.get("parse") or {}).get("method"),
            "report_available": self.report_exists(task),
        }

    def prepare_retry(self, task_id: str) -> dict[str, Any]:
        with self._lock_for(task_id):
            task = self._read_unlocked(task_id)
            if task is None:
                raise KeyError(task_id)
            if task.get("status") != "blocked":
                raise StoreError("只有 blocked 状态的任务可以重试")
            source = self.source_path(task)
            if not source.is_file():
                raise StoreError("原始合同文件不存在，请重新上传")
            self._delete_report_unlocked(task_id)
            task.update(
                {
                    "status": "pending",
                    "parse": None,
                    "source_text": "",
                    "clauses": [],
                    "metadata": None,
                    "risks": [],
                    "overall_risk": None,
                    "analysis": None,
                    "law_rag": None,
                    "error": None,
                    "report_generated_at": None,
                }
            )
            self._save_unlocked(task)
            return task

    def recover_interrupted(self) -> int:
        recovered = 0
        for child in self.contracts_dir.iterdir() if self.contracts_dir.is_dir() else []:
            if not child.is_dir() or not _TASK_ID_RE.fullmatch(child.name):
                continue
            task = self.get(child.name)
            if task is None or task.get("status") not in ACTIVE_STATUSES:
                continue

            def mark_blocked(current: dict[str, Any]) -> None:
                current["status"] = "blocked"
                current["error"] = {
                    "code": "service_restarted",
                    "message": "服务重启导致审查中断，请点击重试。",
                    "retryable": True,
                }

            self.update(child.name, mark_blocked)
            recovered += 1
        return recovered

    def report_path(self, task_id: str) -> Path:
        return self.task_dir(task_id) / "report.md"

    def report_exists(self, task: dict[str, Any]) -> bool:
        try:
            return self.report_path(task["id"]).is_file()
        except KeyError:
            return False

    def write_report(self, task_id: str, content: str) -> Path:
        path = self.report_path(task_id)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)

        def mark_written(task: dict[str, Any]) -> None:
            task["report_generated_at"] = now_iso()

        self.update(task_id, mark_written)
        return path

    def read_report(self, task_id: str) -> str:
        path = self.report_path(task_id)
        return path.read_text(encoding="utf-8")

    def _delete_report_unlocked(self, task_id: str) -> None:
        path = self.report_path(task_id)
        if path.exists():
            path.unlink()

    def delete_contract(self, task_id: str) -> None:  # 调试/测试辅助
        """仅用于测试清理，不暴露为 HTTP 接口。"""
        with self._lock_for(task_id):
            directory = self.task_dir(task_id)
            if directory.is_dir():
                shutil.rmtree(directory)
