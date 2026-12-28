from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


LEVEL_LABEL = {"high": "高风险", "medium": "中风险", "low": "低风险"}
SOURCE_LABEL = {"rule": "规则引擎", "llm": "qwen-flash", "rule+llm": "规则引擎 + qwen-flash"}
METHOD_LABEL = {
    "docx": "DOCX 段落与表格",
    "txt": "TXT 纯文本",
    "mineru": "MinerU 云端解析",
    "pypdf_fallback": "pypdf 本地文本层回退",
}


def _value(value: Any, fallback: str = "未识别") -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return fallback
    return str(value).strip()


def _blockquote(text: str) -> str:
    lines = (text or "").splitlines() or [""]
    return "\n".join(f"> {line}".rstrip() for line in lines)


def _location(risk: dict[str, Any]) -> str:
    if not risk.get("clause_id"):
        return "全文（未找到对应条款）"
    parts: list[str] = []
    if risk.get("page"):
        parts.append(f"第 {risk['page']} 页")
    if risk.get("paragraph_index"):
        parts.append(f"第 {risk['paragraph_index']} 段")
    if risk.get("clause_heading"):
        parts.append(f"“{risk['clause_heading']}”")
    return "，".join(parts) or "对应条款"


def build_report(task: dict[str, Any]) -> str:
    metadata = task.get("metadata") or {}
    risks = task.get("risks") or []
    analysis = task.get("analysis") or {}
    law_rag = task.get("law_rag") or {}
    parse_info = task.get("parse") or {}
    overall = task.get("overall_risk") or "low"
    high_count = sum(1 for risk in risks if risk.get("severity") == "high")
    medium_count = sum(1 for risk in risks if risk.get("severity") == "medium")

    title = _value(metadata.get("title"), "合同审查报告")
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    lines: list[str] = [
        f"# {title} — 合同审查报告",
        "",
        "> 本报告由系统根据合同文本自动生成，仅用于演示和辅助审查，不构成法律意见。"
        "风险判断和修改建议应由法务人员结合交易背景复核确认。",
        "",
        "## 一、合同基本信息",
        "",
        f"- 合同名称：{title}",
        f"- 送审文件：{_value(task.get('original_filename'))}",
    ]

    parties = metadata.get("parties") or []
    if parties:
        lines.append("- 当事人：")
        for party in parties:
            lines.append(f"  - {_value(party.get('role'), '当事人')}：{_value(party.get('name'))}")
    else:
        lines.append("- 当事人：未识别")

    amount = _value(metadata.get("amount_text"), "未识别")
    currency = metadata.get("currency")
    if amount != "未识别" and currency:
        amount = f"{amount}（{currency}）"
    lines.extend(
        [
            f"- 合同金额：{amount}",
            f"- 履行期限：{_value(metadata.get('term'))}",
            f"- 生效条件：{_value(metadata.get('effective_condition'))}",
            f"- 解析方式：{METHOD_LABEL.get(parse_info.get('method'), _value(parse_info.get('method'), '未知'))}",
            f"- 解析说明：{_value(parse_info.get('note'), '无')}",
            f"- 审查方式：{_value(analysis.get('note'), '规则引擎')}",
            f"- 报告生成时间（UTC）：{generated_at}",
            "",
            "## 二、综合审查结论",
            "",
            f"**综合风险等级：{LEVEL_LABEL.get(overall, overall)}**",
            "",
            f"共识别 {len(risks)} 项风险，其中高风险 {high_count} 项、中风险 {medium_count} 项。",
            "",
        ]
    )
    if overall == "high":
        lines.append("结论提示：建议重点复核高风险条款并完成修改后，再进入审批流程。")
    elif overall == "medium":
        lines.append("结论提示：建议完成中风险条款的修改或确认后，再进入审批流程。")
    else:
        lines.append("结论提示：未发现高/中风险条款，仍建议对合同全文进行人工复核。")
    lines.extend(["", "## 三、风险清单", ""])

    if not risks:
        lines.extend(["未识别出需要展示的高/中风险。", ""])
    for risk in risks:
        level = LEVEL_LABEL.get(risk.get("severity"), risk.get("severity", "未知"))
        lines.extend(
            [
                f"### {risk.get('id', '')} [{level}] {risk.get('title', '风险项')}",
                "",
                f"- 位置：{_location(risk)}",
                "- 原文：",
                "",
            ]
        )
        if risk.get("quote"):
            lines.extend([_blockquote(str(risk["quote"])), ""])
        else:
            lines.extend(["> 未在合同正文中找到对应条款，属于全文缺失项。", ""])
        lines.extend(
            [
                f"- 风险原因：{_value(risk.get('reason'))}",
                f"- 修改建议：{_value(risk.get('suggestion'))}",
            ]
        )
        if risk.get("law_ref_status") is not None:
            refs = risk.get("law_refs") or []
            if refs:
                lines.append("- 相关法条：")
                for ref in refs:
                    article_no = _value(ref.get("article_no"), "条号未识别")
                    excerpt = _value(ref.get("excerpt"), "摘录缺失")
                    lines.append(f"  - {article_no}：{excerpt}")
            elif risk.get("law_ref_status") == "unavailable":
                lines.append("- 相关法条：法条引用暂不可用（无引用模式）。")
            else:
                lines.append("- 相关法条：无直接相关法条。")
        lines.extend(
            [
                f"- 审查口径：{_value(risk.get('basis'))}",
                f"- 判断来源：{SOURCE_LABEL.get(risk.get('source'), _value(risk.get('source')))}",
                "",
            ]
        )

    lines.extend(["## 四、审查说明", "", f"- {_value(analysis.get('note'), '规则引擎')}"])
    if law_rag:
        if law_rag.get("status") == "available":
            cited_count = int(law_rag.get("cited_risk_count") or 0)
            lines.append(
                f"- 法条引用：已从本地知识库检索，{cited_count} 项风险附有相关法条。"
            )
        elif law_rag.get("status") == "unavailable":
            lines.append(f"- 法条引用：{_value(law_rag.get('note'), '当前为无引用模式。')}")
        else:
            lines.append("- 法条引用：本次没有需要检索法条的风险。")
        lines.append(
            "- 相关法条由系统从本地知识库检索并逐字摘录，未经模型改写；"
            "未达到相关性阈值的风险显示“无直接相关法条”。"
        )
    lines.extend(
        [
            "- 规则引擎在模型未配置、调用失败或返回无效结果时提供兜底判断；"
            "模型补充的判断须经过字段校验和原文定位，最终风险等级不会低于对应类别的规则等级。",
            "- 金额、期限、保密义务期限和违约金比例等判断属于本系统配置的审查阈值，不是法定结论。",
            "- 本报告仅展示高/中风险；没有展示不代表不存在其他法律或商业风险。",
            "",
        ]
    )
    return "\n".join(lines)
