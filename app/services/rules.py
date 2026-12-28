from __future__ import annotations

import re
from dataclasses import dataclass

from ..models import Clause, Risk


SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2}

CATEGORY_META: dict[str, dict[str, str]] = {
    "ip_supplier": {
        "title": "知识产权归属供应商",
        "floor": "high",
        "basis": "审查口径：定制开发或交付成果的核心知识产权应保障采购方持续使用、迁移和二次开发的需要。",
        "suggestion": "建议明确约定甲方对定制开发成果享有所有权，或至少取得不可撤销、可转授的永久使用许可；供应商可保留其原有通用组件的所有权，但应列明范围并保证不影响甲方正常使用。",
    },
    "payment_no_acceptance": {
        "title": "到货即付全款且缺少验收",
        "floor": "high",
        "basis": "审查口径：付款节点应与到货、验收合格、质保等可验证的履约里程碑挂钩。",
        "suggestion": "建议增加验收标准、验收程序和验收期限，将付款节点与验收合格等里程碑绑定，并保留合理的质保尾款，避免到货即付全款。",
    },
    "liability_imbalance": {
        "title": "违约责任明显不对等",
        "floor": "high",
        "basis": "审查口径：双方违约责任、赔偿范围和责任上限应基本对等，单方无限责任应重点复核。",
        "suggestion": "建议将双方的违约责任作对称约定，明确赔偿范围、责任上限和除外情形；如确需承担较重责任，应设置合理上限（例如以合同总额为限，故意或重大过失除外）。",
    },
    "jurisdiction": {
        "title": "争议管辖约定可能无效",
        "floor": "high",
        "basis": "审查口径：争议解决方式应明确、唯一，并选择有实际联系且可执行的法院管辖或具体的仲裁机构。",
        "suggestion": "建议只保留一种争议解决方式：选择法院的，写明与合同有实际联系的管辖法院；选择仲裁的，写明具体的仲裁委员会或仲裁机构，并删除可选诉讼的冲突表述。",
    },
    "confidentiality_term": {
        "title": "保密义务缺少期限",
        "floor": "medium",
        "basis": "审查口径：保密信息范围、保密期限和例外情形应当清晰可执行。",
        "suggestion": "建议补充保密信息范围、保密期限（例如合同终止后三年，可根据信息性质由法务调整）、例外情形及违反保密义务的后果。",
    },
    "excessive_penalty": {
        "title": "违约金标准可能过高",
        "floor": "medium",
        "basis": "审查口径：违约金应与可预见的损失相匹配，标准过高时可能面临被调整的风险；具体需结合案情由法务判断。",
        "suggestion": "建议下调违约金比例并设置累计上限，例如将累计违约金控制在合同总额的20%以内（仅为示例，应由法务结合损失测算确认）。",
    },
}

_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_NUMBER_TOKEN = r"[0-9.]+|[零〇一二两三四五六七八九十百千万]+"


@dataclass(frozen=True)
class RuleThresholds:
    max_daily_penalty_rate: float = 0.005
    max_penalty_ratio: float = 0.30


def _to_number(raw: str) -> float | None:
    value = raw.strip()
    if not value:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value)
    total = 0
    section = 0
    number = 0
    for char in value:
        if char in _CN_DIGITS:
            number = _CN_DIGITS[char]
        elif char in _CN_UNITS:
            unit = _CN_UNITS[char]
            if unit == 10000:
                section = (section + number) * 10000
                total += section
                section = 0
                number = 0
            else:
                section += (number or 1) * unit
                number = 0
        else:
            return None
    return float(total + section + number)


def _sentence_around(text: str, start: int, end: int) -> tuple[str, int, int]:
    left = 0
    for index in range(max(0, start) - 1, -1, -1):
        if text[index] in "。；;！？\n":
            left = index + 1
            break
    right = len(text)
    for index in range(min(len(text), max(end, start)), len(text)):
        if text[index] in "。；;！？\n":
            right = index + 1 if text[index] != "\n" else index
            break
    snippet = text[left:right]
    leading = len(snippet) - len(snippet.lstrip())
    trailing = len(snippet) - len(snippet.rstrip())
    return snippet.strip(), left + leading, right - trailing


def _risk_from_span(
    clause: Clause,
    category: str,
    start: int,
    end: int,
    reason: str,
    suggestion: str | None = None,
) -> Risk:
    meta = CATEGORY_META[category]
    quote, rel_start, rel_end = _sentence_around(clause.text, start, end)
    if not quote:
        quote = clause.text[:500]
        rel_start = 0
        rel_end = len(quote)
    return Risk(
        id="",
        category=category,
        severity=meta["floor"],
        title=meta["title"],
        clause_id=clause.id,
        quote=quote,
        start=clause.start + rel_start,
        end=clause.start + rel_end,
        reason=reason,
        suggestion=suggestion or meta["suggestion"],
        basis=meta["basis"],
        source="rule",
        clause_heading=clause.heading,
        page=clause.page,
        paragraph_index=clause.paragraph_index,
    )


def _global_risk(category: str, reason: str, suggestion: str | None = None) -> Risk:
    meta = CATEGORY_META[category]
    return Risk(
        id="",
        category=category,
        severity=meta["floor"],
        title=meta["title"],
        clause_id=None,
        quote=None,
        start=None,
        end=None,
        reason=reason,
        suggestion=suggestion or meta["suggestion"],
        basis=meta["basis"],
        source="rule",
    )


def _dedupe(risks: list[Risk]) -> list[Risk]:
    seen: set[tuple[str, str | None]] = set()
    result: list[Risk] = []
    for risk in risks:
        key = (risk.category, risk.clause_id)
        if key in seen:
            continue
        seen.add(key)
        result.append(risk)
    return result


_IP_PATTERNS = [
    re.compile(
        r"(?:知识产权|软件著作权|著作权|专利权)[^。；\n]{0,25}?(?:均|全部|一并)?(?:归|属于)\s*"
        r"(?:乙方|供应商|卖方|受托方|服务方)"
    ),
    re.compile(
        r"(?:乙方|供应商|卖方|受托方|服务方)[^。；\n]{0,30}?(?:单独|独立|完全)?(?:拥有|享有|保留)"
        r"[^。；\n]{0,30}?(?:全部|一切|所有)(?:的)?(?:知识产权|软件著作权|著作权|专利权)"
    ),
]

_PAYMENT_PATTERNS = [
    re.compile(
        r"(?:到货|交货|交付|签收|收货)[^。；\n]{0,60}?"
        r"(?:一次性|全额|全款|100\s*%|全部)[^。；\n]{0,25}?(?:支付|付款|付清|结清|付全款)"
    ),
    re.compile(
        r"(?:到货|交货|交付|签收|收货)[^。；\n]{0,12}?(?:即|立即|马上)?"
        r"(?:付清|付全款|支付全款|全额支付)"
    ),
]

_UNBOUNDED_LIABILITY = re.compile(
    r"不设(?:赔偿|责任)?上限|无限(?:连带)?(?:赔偿)?责任|"
    r"承担[^。；\n]{0,15}?(?:全部|一切|所有)(?:损失|赔偿责任)"
)
_ASYMMETRIC_LIABILITY = re.compile(
    r"不承担(?:任何|其他|其他任何)?(?:违约|赔偿)?责任|"
    r"仅(?:按|承担|需承担|支付)[^。；\n]{0,40}?(?:违约责任|违约金|责任)"
)

_JURISDICTION_BOTH = [
    re.compile(r"仲裁[^。；\n]{0,60}?(?:或|或者|亦|也可|也可以)[^。；\n]{0,60}?(?:诉讼|法院)"),
    re.compile(r"(?:诉讼|法院)[^。；\n]{0,60}?(?:或|或者|亦|也可|也可以)[^。；\n]{0,60}?仲裁"),
    re.compile(r"不服[^。；\n]{0,20}?仲裁[^。；\n]{0,20}?(?:向[^。；\n]{0,12}?法院)?(?:起诉|诉讼)"),
]
_ARBITRATION_SUBMIT = re.compile(
    r"(?:提交|提请|申请|交由)[^。；\n]{0,25}?仲裁(?!委员会|机构|院)"
)

_CONF_DURATION_RES = [
    re.compile(r"保密期限|保密期间"),
    re.compile(r"保密义务[^。；\n]{0,50}?(?:[0-9一二两三四五六七八九十]+)\s*(?:年|个月|日)"),
    re.compile(r"保密[^。；\n]{0,20}?(?:长期|永久|无限期)"),
    re.compile(r"(?:长期|永久|无限期)[^。；\n]{0,20}?保密"),
    re.compile(
        r"保密义务[^。；\n]{0,30}?(?:持续|至|到)[^。；\n]{0,30}?"
        r"(?:合同|协议)?(?:终止|解除|届满|长期|永久|[0-9一二两三四五六七八九十]+\s*年)"
    ),
    re.compile(
        r"(?:合同|协议)(?:终止|解除|届满)[^。；\n]{0,20}?后[^。；\n]{0,20}?"
        r"[0-9一二两三四五六七八九十]+\s*年[^。；\n]{0,15}?(?:继续|仍|应当|应)?[^。；\n]{0,10}?保密"
    ),
]

_DAILY_PENALTY = re.compile(
    r"(?:每(?:逾期)?(?:一)?日|逾期(?:一)?日|按日)[^。；\n]{0,40}?"
    r"(?:(?P<unit>万分之|千分之|百分之)\s*(?P<number1>" + _NUMBER_TOKEN + r")"
    r"|(?P<number2>\d+(?:\.\d+)?)\s*%)"
)
_TOTAL_PENALTY = re.compile(
    r"(?:合同总价(?:款)?|合同总金额|合同总额|合同价款)(?:的)?\s*"
    r"(?:百分之\s*(?P<number1>[0-9.]+|[零〇一二两三四五六七八九十百千万]+)"
    r"|(?P<number2>\d+(?:\.\d+)?)\s*%)"
)
_SENTENCE = re.compile(r"[^。；;！？\n]+[。；;！？]?")


def _has_acceptance(full_text: str) -> bool:
    return bool(re.search(r"验收", full_text))


def _scan_ip(clauses: list[Clause]) -> list[Risk]:
    results: list[Risk] = []
    for clause in clauses:
        for pattern in _IP_PATTERNS:
            match = pattern.search(clause.text)
            if not match:
                continue
            results.append(
                _risk_from_span(
                    clause,
                    "ip_supplier",
                    match.start(),
                    match.end(),
                    "条款将本合同项下成果或全部知识产权约定归供应商/乙方所有，采购方可能仅获得有限使用许可，后续修改、迁移和二次开发将受制于供应商。",
                )
            )
            break
    return results


def _scan_payment(clauses: list[Clause], full_text: str) -> list[Risk]:
    if _has_acceptance(full_text):
        return []
    results: list[Risk] = []
    for clause in clauses:
        for pattern in _PAYMENT_PATTERNS:
            match = pattern.search(clause.text)
            if not match:
                continue
            results.append(
                _risk_from_span(
                    clause,
                    "payment_no_acceptance",
                    match.start(),
                    match.end(),
                    "条款约定到货/交付后支付全款，但全文未设置验收标准或验收程序，采购方失去以验收结果约束付款的抓手。",
                )
            )
            break
    return results


def _scan_liability(clauses: list[Clause]) -> list[Risk]:
    results: list[Risk] = []
    for clause in clauses:
        unbounded = _UNBOUNDED_LIABILITY.search(clause.text)
        asymmetric = _ASYMMETRIC_LIABILITY.search(clause.text)
        if not unbounded or not asymmetric:
            continue
        results.append(
            _risk_from_span(
                clause,
                "liability_imbalance",
                min(unbounded.start(), asymmetric.start()),
                max(unbounded.end(), asymmetric.end()),
                "同一违约责任条款同时出现对一方无限或全部损失赔偿、对另一方责任免除或仅承担极低违约金的情形，双方责任明显不对等。",
            )
        )
    return results


def _scan_jurisdiction(clauses: list[Clause]) -> list[Risk]:
    results: list[Risk] = []
    for clause in clauses:
        text = clause.text
        both = next((pattern.search(text) for pattern in _JURISDICTION_BOTH if pattern.search(text)), None)
        if both:
            results.append(
                _risk_from_span(
                    clause,
                    "jurisdiction",
                    both.start(),
                    both.end(),
                    "争议解决条款同时把仲裁和诉讼列为可选方式，或约定对仲裁裁决不服再起诉，可能导致争议解决约定无法执行，增加维权成本。",
                )
            )
            continue
        if "劳动仲裁" in text or "劳动争议仲裁" in text or "仲裁委员会" in text or "仲裁机构" in text or "仲裁院" in text:
            continue
        submit = _ARBITRATION_SUBMIT.search(text)
        if submit and "仲裁" in text:
            results.append(
                _risk_from_span(
                    clause,
                    "jurisdiction",
                    submit.start(),
                    submit.end(),
                    "条款表示可以提交仲裁，但未写明具体的仲裁委员会或仲裁机构；仲裁机构约定不明可能导致仲裁条款无法执行。",
                )
            )
    return results


def _has_confidentiality_term(full_text: str) -> bool:
    return any(pattern.search(full_text) for pattern in _CONF_DURATION_RES)


def _scan_confidentiality(clauses: list[Clause], full_text: str) -> list[Risk]:
    confidentiality_clauses = [clause for clause in clauses if "保密" in clause.text]
    if not confidentiality_clauses:
        return [
            _global_risk(
                "confidentiality_term",
                "合同正文中未发现保密条款，未约定保密信息范围、保密义务和保密期限。",
            )
        ]
    if _has_confidentiality_term(full_text):
        return []
    clause = confidentiality_clauses[0]
    heading_end = clause.text.find("\n")
    body_start = heading_end + 1 if heading_end >= 0 else 0
    match = re.search(r"保密", clause.text[body_start:])
    if match:
        start = body_start + match.start()
        end = body_start + match.end()
    else:
        start = 0
        end = min(len(clause.text), 2)
    return [
        _risk_from_span(
            clause,
            "confidentiality_term",
            start,
            end,
            "合同存在保密义务约定，但未明确保密期限，保密义务何时终止存在争议空间。",
        )
    ]


def _scan_penalties(clauses: list[Clause], thresholds: RuleThresholds) -> list[Risk]:
    results: list[Risk] = []
    unit_map = {"万分之": 0.0001, "千分之": 0.001, "百分之": 0.01}
    for clause in clauses:
        for match in _DAILY_PENALTY.finditer(clause.text):
            if match.group("unit"):
                number = _to_number(match.group("number1") or "")
                rate = number * unit_map[match.group("unit")] if number is not None else None
            else:
                number = _to_number(match.group("number2") or "")
                rate = number * 0.01 if number is not None else None
            if rate is None or rate <= thresholds.max_daily_penalty_rate:
                continue
            results.append(
                _risk_from_span(
                    clause,
                    "excessive_penalty",
                    match.start(),
                    match.end(),
                    f"条款约定的日违约金折合 {rate * 100:.2f}%，高于本系统配置的日费率审查阈值 "
                    f"{thresholds.max_daily_penalty_rate * 100:.2f}%，存在被认定过高并请求调整的风险，应结合可预见损失判断。",
                )
            )

        for sentence_match in _SENTENCE.finditer(clause.text):
            sentence = sentence_match.group(0)
            if "违约金" not in sentence and "赔偿金" not in sentence:
                continue
            for match in _TOTAL_PENALTY.finditer(sentence):
                number = _to_number(match.group("number1") or match.group("number2") or "")
                ratio = number / 100 if number is not None else None
                if ratio is None or ratio < thresholds.max_penalty_ratio:
                    continue
                start = sentence_match.start() + match.start()
                end = sentence_match.start() + match.end()
                results.append(
                    _risk_from_span(
                        clause,
                        "excessive_penalty",
                        start,
                        end,
                        f"条款约定的违约金达到合同总价的 {ratio * 100:.1f}%，高于本系统配置的比例审查阈值 "
                        f"{thresholds.max_penalty_ratio * 100:.0f}%，存在被认定过高并请求调整的风险，应结合可预见损失判断。",
                    )
                )
                break
    return results


def scan_rules(
    clauses: list[Clause],
    full_text: str,
    thresholds: RuleThresholds | None = None,
) -> list[Risk]:
    thresholds = thresholds or RuleThresholds()
    risks: list[Risk] = []
    risks.extend(_scan_ip(clauses))
    risks.extend(_scan_payment(clauses, full_text))
    risks.extend(_scan_liability(clauses))
    risks.extend(_scan_jurisdiction(clauses))
    risks.extend(_scan_confidentiality(clauses, full_text))
    risks.extend(_scan_penalties(clauses, thresholds))
    return _dedupe(risks)
