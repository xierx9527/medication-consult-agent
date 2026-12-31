"""Validation for model-proposed tool arguments.

The model may propose arguments, but only these local checks decide whether a
tool call is allowed. Every value must be grounded in the current user message
or in locally recognised drug IDs; the model cannot invent a dose time, a
measurement, a drug ID, or a tool name.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

from .guardrails import extract_reminder_times
from .label_extract import SECTION_LABELS
from .reminders import TIME_RE
from .units import (
    CONVERSION_DISCLAIMER,
    UnitError,
    canonical_unit,
    conversion_target_units,
    convert_units,
    numeric_unit_pairs,
)


class ToolPlanError(ValueError):
    pass


_MAX_VALUE = Decimal("1000000000000")
_DOSAGE_CONTEXT_RE = re.compile(
    r"一天|每日|每次|一次|吃|服|剂量|用药|疗程|片|粒|袋|治疗|规格"
)


def looks_like_conversion_request(message: str) -> bool:
    """Conservative gate for the optional model-assisted conversion fallback."""

    text = message or ""
    if _DOSAGE_CONTEXT_RE.search(text):
        return False
    return bool(numeric_unit_pairs(text) and conversion_target_units(text))


def _reject_unknown_keys(arguments: dict, allowed: set[str]) -> None:
    unknown = set(arguments) - allowed
    if unknown:
        raise ToolPlanError("模型工具参数包含未授权字段")


def _require_str(value: Any, field: str, max_chars: int) -> str:
    if not isinstance(value, str):
        raise ToolPlanError(f"模型工具参数 {field} 必须是字符串")
    text = value.strip()
    if not text or len(text) > max_chars:
        raise ToolPlanError(f"模型工具参数 {field} 长度不合法")
    return text


def _dose_unit_convert(arguments: dict, message: str) -> dict:
    _reject_unknown_keys(arguments, {"value", "from_unit", "to_unit"})
    if not {"value", "from_unit", "to_unit"}.issubset(arguments):
        raise ToolPlanError("模型单位换算参数不完整")
    raw_value = arguments["value"]
    if isinstance(raw_value, bool):
        raise ToolPlanError("模型单位换算数值不合法")
    try:
        amount = Decimal(str(raw_value))
    except (InvalidOperation, ValueError) as exc:
        raise ToolPlanError("模型单位换算数值不合法") from exc
    if not amount.is_finite() or amount < 0 or amount > _MAX_VALUE:
        raise ToolPlanError("模型单位换算数值超出范围")
    try:
        from_unit = canonical_unit(str(arguments["from_unit"]))
        to_unit = canonical_unit(str(arguments["to_unit"]))
    except UnitError as exc:
        raise ToolPlanError("模型单位换算使用了不支持的单位") from exc
    pairs = numeric_unit_pairs(message)
    matching = [
        pair
        for pair in pairs
        if pair["value"] == amount and pair["unit"] == from_unit
    ]
    if not matching:
        raise ToolPlanError("模型提出的数值或来源单位未在用户原话中明确出现")
    if to_unit not in conversion_target_units(message):
        raise ToolPlanError("模型提出的目标单位未在用户原话的换算表述中出现")
    return {
        "tool": "dose_unit_convert",
        "arguments": {
            "value": matching[0]["value_text"],
            "from_unit": from_unit,
            "to_unit": to_unit,
        },
    }


def _knowledge_base_search(arguments: dict, message: str, max_chars: int) -> dict:
    _reject_unknown_keys(arguments, {"query", "sections", "top_k"})
    if not arguments:
        raise ToolPlanError("模型知识库检索参数为空")
    query = _require_str(arguments.get("query", message), "query", max_chars)
    sections_raw = arguments.get("sections", [])
    if not isinstance(sections_raw, list) or len(sections_raw) > len(SECTION_LABELS):
        raise ToolPlanError("模型检索章节参数不合法")
    sections: list[str] = []
    for raw in sections_raw:
        if not isinstance(raw, str) or raw not in SECTION_LABELS:
            raise ToolPlanError("模型选择了未授权的检索章节")
        if raw not in sections:
            sections.append(raw)
    top_k = arguments.get("top_k", 3)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 5:
        raise ToolPlanError("模型检索 top_k 必须是 1 到 5 的整数")
    return {
        "tool": "knowledge_base_search",
        "arguments": {"query": query, "sections": sections, "top_k": top_k},
    }


def _drug_search(arguments: dict, max_chars: int) -> dict:
    _reject_unknown_keys(arguments, {"query"})
    if "query" not in arguments:
        raise ToolPlanError("模型药品检索参数缺少 query")
    query = _require_str(arguments["query"], "query", max_chars)
    if len(query) < 2:
        raise ToolPlanError("模型药品检索词过短")
    return {"tool": "drug_search", "arguments": {"query": query}}


def _interaction_check(arguments: dict, recognized_drug_ids: set[str]) -> dict:
    _reject_unknown_keys(arguments, {"drug_ids"})
    raw_ids = arguments.get("drug_ids")
    if not isinstance(raw_ids, list) or not 2 <= len(raw_ids) <= 4:
        raise ToolPlanError("模型相互作用参数需要 2 到 4 个已识别药品")
    drug_ids: list[str] = []
    for raw in raw_ids:
        if not isinstance(raw, str) or raw not in recognized_drug_ids:
            raise ToolPlanError("模型提出了未在当前问题中识别的药品")
        if raw not in drug_ids:
            drug_ids.append(raw)
    if len(drug_ids) < 2:
        raise ToolPlanError("模型相互作用参数不足两个不同药品")
    return {"tool": "interaction_check", "arguments": {"drug_ids": drug_ids}}


def _medication_reminder(
    arguments: dict, message: str, recognized_drug_ids: set[str]
) -> dict:
    _reject_unknown_keys(arguments, {"action", "drug_id", "times", "note"})
    action = arguments.get("action", "create")
    if action not in {"create", "list"}:
        raise ToolPlanError("模型无权执行该提醒操作")
    if action == "list":
        if set(arguments) != {"action"}:
            raise ToolPlanError("模型提醒列表参数包含多余字段")
        return {"tool": "medication_reminder", "arguments": {"action": "list"}}
    drug_id = arguments.get("drug_id")
    if not isinstance(drug_id, str) or drug_id not in recognized_drug_ids:
        raise ToolPlanError("模型提醒药品不是当前问题识别的药品")
    explicit_times = set(extract_reminder_times(message))
    raw_times = arguments.get("times")
    if not isinstance(raw_times, list) or not 1 <= len(raw_times) <= 4:
        raise ToolPlanError("模型提醒时间参数不合法")
    times: list[str] = []
    for raw in raw_times:
        if not isinstance(raw, str) or not TIME_RE.match(raw):
            raise ToolPlanError("模型提醒时间必须为 HH:MM")
        normalized = raw if len(raw) == 5 else "0" + raw
        if normalized not in explicit_times:
            raise ToolPlanError("模型提醒时间未在用户原话中明确出现")
        if normalized not in times:
            times.append(normalized)
    note = arguments.get("note", "")
    if not isinstance(note, str) or len(note) > 200:
        raise ToolPlanError("模型提醒备注不合法")
    return {
        "tool": "medication_reminder",
        "arguments": {
            "action": "create",
            "drug_id": drug_id,
            "times": sorted(times),
            "note": note.strip(),
        },
    }


def validate_tool_plan(
    raw: Any,
    *,
    allowed_tools: Sequence[str],
    recognized_drug_ids: Sequence[str],
    message: str,
    max_query_chars: int,
) -> dict | None:
    """Validate a model-proposed tool call; return normalised args or ``None``."""

    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ToolPlanError("模型工具调用必须是 JSON 对象")
    tool = raw.get("tool")
    if tool is None:
        return None
    if not isinstance(tool, str) or tool not in allowed_tools:
        raise ToolPlanError("模型选择了未授权的工具")
    arguments = raw.get("arguments", {})
    if not isinstance(arguments, dict):
        raise ToolPlanError("模型工具参数必须是 JSON 对象")
    recognized = set(recognized_drug_ids)
    if tool == "dose_unit_convert":
        return _dose_unit_convert(arguments, message)
    if tool == "knowledge_base_search":
        return _knowledge_base_search(arguments, message, max_query_chars)
    if tool == "drug_search":
        return _drug_search(arguments, max_query_chars)
    if tool == "interaction_check":
        return _interaction_check(arguments, recognized)
    if tool == "medication_reminder":
        return _medication_reminder(arguments, message, recognized)
    raise ToolPlanError("模型选择了未授权的工具")


def execute_dose_conversion(plan: dict) -> dict:
    """Execute an already validated model-proposed conversion locally."""

    args = plan["arguments"]
    try:
        return convert_units(args["value"], args["from_unit"], args["to_unit"])
    except UnitError as exc:
        return {
            "error": str(exc),
            "from_unit": args["from_unit"],
            "to_unit": args["to_unit"],
            "value": float(Decimal(str(args["value"]))),
            "disclaimer": CONVERSION_DISCLAIMER,
        }
