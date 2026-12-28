from __future__ import annotations

import html
import io
import json
import re
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests

from ..config import Settings


class MineruError(RuntimeError):
    pass


@dataclass
class MineruResult:
    blocks: list[tuple[str, int | None]]
    note: str


def _short_error(exc: BaseException) -> str:
    message = " ".join(str(exc).split())
    return message[:180] or type(exc).__name__


def _clean_table_html(value: str) -> str:
    text = re.sub(r"(?i)<br\s*/?>", "\n", value)
    text = re.sub(r"(?i)</t[dh]\s*>", " | ", text)
    text = re.sub(r"(?i)</tr\s*>", "\n", text)
    text = re.sub(r"(?i)</(?:p|div|li)\s*>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).replace("\xa0", " ")
    rows = []
    for raw_row in text.splitlines():
        row = re.sub(r"\s+", " ", raw_row).strip().strip("|").strip()
        if row:
            rows.append(row)
    return "\n".join(rows)


def _markdown_to_lines(markdown: str) -> list[tuple[str, int | None]]:
    blocks: list[tuple[str, int | None]] = []
    in_code = False
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            blocks.append((line, None))
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"</?[^>]+>", "", line)
        line = line.replace("**", "").replace("__", "").strip()
        if line:
            blocks.append((line, None))
    return blocks


def blocks_from_content_list(items: object) -> list[tuple[str, int | None]]:
    if not isinstance(items, list):
        raise MineruError("content_list.json 顶层不是数组")
    blocks: list[tuple[str, int | None]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        page_index = item.get("page_idx")
        page = page_index + 1 if isinstance(page_index, int) and page_index >= 0 else None
        item_type = str(item.get("type") or "").lower()
        if item_type == "image":
            continue
        if item_type == "table":
            body = item.get("table_body") or item.get("table") or ""
            text = _clean_table_html(str(body))
        else:
            text = ""
            for key in ("text", "content", "title"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    text = value
                    break
                if isinstance(value, list):
                    joined = " ".join(str(part) for part in value if part is not None)
                    if joined.strip():
                        text = joined
                        break
            if not text and isinstance(item.get("list_items"), list):
                text = "\n".join(
                    str(part).strip() for part in item["list_items"] if str(part).strip()
                )
        text = text.strip()
        if text:
            blocks.append((text, page))
    return blocks


class MineruClient:
    def __init__(self, settings: Settings) -> None:
        self.base_url = settings.mineru_base_url.rstrip("/")
        self.token = settings.mineru_token
        self.version = settings.mineru_model_version or "vlm"
        self.timeout = settings.mineru_timeout

    def parse(self, path: Path, display_name: str) -> MineruResult:
        if not self.token or not self.base_url:
            raise MineruError("未配置 MinerU")

        versions: list[str] = []
        for version in (self.version, "pipeline"):
            if version and version not in versions:
                versions.append(version)

        errors: list[str] = []
        for version in versions:
            try:
                return self._parse_once(path, display_name, version)
            except Exception as exc:
                errors.append(f"{version}: {_short_error(exc)}")
        raise MineruError("；".join(errors) or "MinerU 解析失败")

    def _parse_once(self, path: Path, display_name: str, version: str) -> MineruResult:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.token}",
        }
        session = requests.Session()
        session.trust_env = False
        deadline = time.monotonic() + self.timeout
        try:
            response = session.post(
                f"{self.base_url}/file-urls/batch",
                headers=headers,
                json={
                    "files": [{"name": display_name}],
                    "model_version": version,
                },
                timeout=(10, 60),
            )
            if response.status_code != 200:
                raise MineruError(f"申请上传地址失败（HTTP {response.status_code}）")
            payload = response.json()
            if payload.get("code") != 0:
                raise MineruError(f"申请上传地址失败（{payload.get('msg', '业务错误')}）")
            data = payload.get("data") or {}
            batch_id = data.get("batch_id")
            file_urls = data.get("file_urls") or []
            if not batch_id or not file_urls:
                raise MineruError("MinerU 未返回上传地址或批次号")

            upload = session.put(file_urls[0], data=path.read_bytes(), timeout=(15, 120))
            if upload.status_code != 200:
                raise MineruError(f"上传文件失败（HTTP {upload.status_code}）")

            deadline = time.monotonic() + self.timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise MineruError("等待解析结果超时")
                poll = session.get(
                    f"{self.base_url}/extract-results/batch/{batch_id}",
                    headers=headers,
                    timeout=(10, min(60, max(5, remaining))),
                )
                if 500 <= poll.status_code < 600:
                    time.sleep(min(3, max(0, deadline - time.monotonic())))
                    continue
                if poll.status_code != 200:
                    raise MineruError(f"查询解析结果失败（HTTP {poll.status_code}）")
                result_payload = poll.json()
                if result_payload.get("code") != 0:
                    raise MineruError(
                        f"查询解析结果失败（{result_payload.get('msg', '业务错误')}）"
                    )
                results = (result_payload.get("data") or {}).get("extract_result") or []
                if not results:
                    raise MineruError("解析结果为空")
                item = results[0]
                state = str(item.get("state") or "").lower()
                if state == "done":
                    zip_url = item.get("full_zip_url")
                    if not zip_url:
                        raise MineruError("解析完成但未返回结果包地址")
                    return self._fetch_result(session, str(zip_url), version, headers)
                if state == "failed":
                    message = item.get("err_msg") or "云端解析失败"
                    raise MineruError(str(message)[:180])
                time.sleep(min(3, max(0, deadline - time.monotonic())))
        finally:
            session.close()

    def _fetch_result(
        self, session: requests.Session, zip_url: str, version: str, headers: dict[str, str]
    ) -> MineruResult:
        response = None
        last_error = ""
        for attempt in range(3):
            try:
                candidate = session.get(zip_url, timeout=(15, 120))
                if candidate.status_code == 200:
                    response = candidate
                    break
                last_error = f"HTTP {candidate.status_code}"
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
            except requests.RequestException as exc:
                last_error = type(exc).__name__
                if attempt == 2:
                    raise MineruError(f"下载解析结果包失败（{last_error}）")
                time.sleep(2 * (attempt + 1))
        if response is None:
            raise MineruError(f"下载解析结果包失败（{last_error or '未知错误'}）")
        if len(response.content) > 200 * 1024 * 1024:
            raise MineruError("解析结果包过大")
        blocks, used_file = self._extract_from_zip(response.content)
        if not blocks:
            raise MineruError("解析结果中未找到正文")
        return MineruResult(blocks=blocks, note=f"MinerU 云端解析（{version}，{used_file}）")

    @staticmethod
    def _extract_from_zip(content: bytes) -> tuple[list[tuple[str, int | None]], str]:
        try:
            archive = zipfile.ZipFile(io.BytesIO(content))
        except zipfile.BadZipFile as exc:
            raise MineruError("解析结果包不是有效 ZIP") from exc
        with archive:
            names = [
                name
                for name in archive.namelist()
                if not name.startswith("__MACOSX/") and not name.endswith("/")
            ]
            content_lists = [name for name in names if name.lower().endswith("content_list.json")]
            if content_lists:
                selected = min(content_lists, key=lambda name: (name.count("/"), len(name)))
                try:
                    parsed = json.loads(archive.read(selected).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise MineruError("content_list.json 无法读取") from exc
                blocks = blocks_from_content_list(parsed)
                if blocks:
                    return blocks, selected

            markdown_files = [name for name in names if name.lower().endswith(".md")]
            if markdown_files:
                selected = next(
                    (name for name in markdown_files if name.rsplit("/", 1)[-1].lower() == "full.md"),
                    min(markdown_files, key=lambda name: (name.count("/"), len(name))),
                )
                markdown = archive.read(selected).decode("utf-8", errors="replace")
                return _markdown_to_lines(markdown), selected
        return [], ""
