from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response

from .config import load_settings
from .llm import LLMClient
from .services.law_rag import LawCitationService
from .services.pipeline import ContractPipeline, TaskRunner
from .services.report import build_report
from .store import ALLOWED_SUFFIXES, StoreError, TaskStore


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

settings = load_settings()
store = TaskStore(settings)
pipeline = ContractPipeline(settings, store, LLMClient(settings), LawCitationService(settings))
runner = TaskRunner(store, pipeline)

DEMOS = {
    "software-procurement": ("软件采购合同（示例）.docx", "software_procurement.docx"),
    "sales-contract": ("产品销售合同（示例）.txt", "sales_contract.txt"),
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    recovered = store.recover_interrupted()
    if recovered:
        logger.warning("服务启动时发现 %s 个中断任务，已转为 blocked", recovered)
    yield
    runner.shutdown(wait=False)


app = FastAPI(title="合同审批审查系统", version="1.0.0", lifespan=lifespan)


def _summary(task_id: str) -> dict:
    return store.summary(store.require(task_id))


def _detail(task_id: str) -> dict:
    try:
        task = store.require(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="任务不存在") from exc
    task["report_available"] = store.report_exists(task)
    return task


def _submit_new(task: dict) -> None:
    runner.submit(task["id"])


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    html_path = settings.static_dir / "index.html"
    if not html_path.is_file():
        raise HTTPException(status_code=500, detail="前端文件不存在")
    return FileResponse(html_path, media_type="text/html; charset=utf-8", headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_configured": settings.llm_configured,
        "mineru_configured": bool(settings.mineru_token and settings.mineru_base_url),
        "max_upload_mb": settings.max_upload_bytes // (1024 * 1024),
    }


@app.post("/api/contracts", status_code=202)
async def upload_contract(file: UploadFile = File(...)) -> dict:
    original_name = (file.filename or "未命名合同").replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 .docx、.pdf、.txt 合同文件")
    try:
        content = await file.read(settings.max_upload_bytes + 1)
    finally:
        await file.close()
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空")
    if len(content) > settings.max_upload_bytes:
        limit_mb = settings.max_upload_bytes // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"文件超过 {limit_mb} MB 限制")
    try:
        task = store.create(original_name, suffix, content)
    except StoreError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _submit_new(task)
    return _summary(task["id"])


@app.post("/api/demo/{demo_id}", status_code=202)
def start_demo(demo_id: str) -> dict:
    demo = DEMOS.get(demo_id)
    if demo is None:
        raise HTTPException(status_code=404, detail="示例合同不存在")
    display_name, filename = demo
    sample_path = settings.samples_dir / filename
    if not sample_path.is_file():
        raise HTTPException(status_code=500, detail="内置示例合同文件缺失")
    content = sample_path.read_bytes()
    task = store.create(display_name, sample_path.suffix, content)
    _submit_new(task)
    return _summary(task["id"])


@app.get("/api/contracts")
def list_contracts() -> list[dict]:
    return store.list_summaries()


@app.get("/api/contracts/{task_id}")
def get_contract(task_id: str) -> dict:
    return _detail(task_id)


@app.post("/api/contracts/{task_id}/retry", status_code=202)
def retry_contract(task_id: str) -> dict:
    try:
        task = store.prepare_retry(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="任务不存在") from exc
    except StoreError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    _submit_new(task)
    return _summary(task_id)


@app.get("/api/contracts/{task_id}/report.md")
def download_report(task_id: str) -> Response:
    try:
        task = store.require(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="任务不存在") from exc
    if task.get("status") != "completed":
        raise HTTPException(status_code=409, detail="审查尚未完成，暂时不能导出报告")
    if not store.report_exists(task):
        store.write_report(task_id, build_report(task))
    content = store.read_report(task_id)
    title = ((task.get("metadata") or {}).get("title") or "合同").strip()
    clean_title = "".join(char for char in title if char not in '\\/:*?"<>|\r\n\t').strip() or "合同"
    filename = f"{clean_title}-审查报告.md"
    return Response(
        content=content.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": (
                "attachment; filename=\"contract-review-report.md\"; "
                f"filename*=UTF-8''{quote(filename)}"
            )
        },
    )
