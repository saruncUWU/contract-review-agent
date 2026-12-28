from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.store import StoreError, TaskStore

from tests.helpers import make_settings


class StoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)
        self.store = TaskStore(self.settings)

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_summary_and_invalid_id(self):
        task = self.store.create("合同.txt", ".txt", "合同正文内容用于测试。".encode())
        self.assertEqual(task["status"], "pending")
        summary = self.store.summary(task)
        self.assertEqual(summary["id"], task["id"])
        self.assertEqual(summary["status"], "pending")
        self.assertEqual(len(self.store.list_summaries()), 1)
        self.assertIsNone(self.store.get("../../etc/passwd"))
        self.assertIsNone(self.store.get("../bad"))
        with self.assertRaises(StoreError):
            self.store.create("bad.exe", ".exe", b"x")

    def test_recover_interrupted_and_retry(self):
        task = self.store.create("合同.txt", ".txt", "合同正文内容用于测试。".encode())
        self.store.update(task["id"], lambda item: item.update({"status": "reviewing"}))
        self.store.write_report(task["id"], "old report")
        self.assertEqual(self.store.recover_interrupted(), 1)
        blocked = self.store.require(task["id"])
        self.assertEqual(blocked["status"], "blocked")
        self.assertEqual(blocked["error"]["code"], "service_restarted")
        retry = self.store.prepare_retry(task["id"])
        self.assertEqual(retry["status"], "pending")
        self.assertIsNone(retry["error"])
        self.assertFalse(self.store.report_exists(retry))
        with self.assertRaises(StoreError):
            self.store.prepare_retry(task["id"])

    def test_active_task_is_not_retryable(self):
        task = self.store.create("合同.txt", ".txt", "合同正文内容用于测试。".encode())
        with self.assertRaises(StoreError):
            self.store.prepare_retry(task["id"])
        with self.assertRaises(KeyError):
            self.store.prepare_retry("0" * 32)


if __name__ == "__main__":
    unittest.main()

