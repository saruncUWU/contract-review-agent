#!/usr/bin/env python3
"""把项目内的民法典筛选文本解析并按条写入 Milvus contract_law 集合。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings  # noqa: E402
from app.services.law_corpus import (  # noqa: E402
    DEFAULT_LAW_SOURCE,
    LawCorpusError,
    parse_law_file,
)
from app.services.law_rag import (  # noqa: E402
    BGEEmbedder,
    LawRAGUnavailable,
    MilvusLawStore,
    ingest_law_articles,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="解析民法典筛选文本并增量写入 Milvus contract_law 集合"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_LAW_SOURCE,
        help="法条 Markdown 文件路径，默认使用项目内置合同编筛选文本",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="向量编码与 upsert 的批大小，默认 16",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="删除并重建 LAW_COLLECTION 集合后再入库（仅用于明确要求全量重建时）",
    )
    args = parser.parse_args()

    settings = load_settings()
    try:
        articles = parse_law_file(args.source)
    except LawCorpusError as exc:
        print(f"法条解析失败：{exc}", file=sys.stderr)
        return 1

    print(f"法条源文件：{args.source}")
    print(f"解析结果：{len(articles)} 条唯一法条")
    print(f"目标集合：{settings.law_collection}")

    store = MilvusLawStore(settings)
    embedder = BGEEmbedder(settings)

    def progress(done: int, total: int) -> None:
        if done == total or done % 64 == 0:
            print(f"已写入 {done}/{total}")

    try:
        stats = ingest_law_articles(
            articles,
            store,
            embedder,
            batch_size=max(1, args.batch_size),
            recreate=args.recreate,
            progress=progress,
        )
    except (LawRAGUnavailable, LawCorpusError) as exc:
        print(f"法条入库失败：{exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"法条入库异常：{type(exc).__name__}", file=sys.stderr)
        return 1

    print(
        "入库完成："
        f"共 {stats['total']} 条，本次写入 {stats['upserted']} 条，"
        f"跳过未变化 {stats['skipped']} 条，集合当前 {stats['collection_count']} 条"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

