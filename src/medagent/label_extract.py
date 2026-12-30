"""Extract a canonical, traceable label record from a public source snapshot."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

from .textutil import (
    clean_product_name,
    html_to_text,
    normalize_key,
    normalize_whitespace,
    parse_label_dates,
)

SCHEMA_VERSION = "1.0"

SECTION_LABELS = {
    "composition": "成份",
    "indication": "适应症",
    "dosage": "用法用量",
    "contraindications": "禁忌",
    "precautions": "注意事项",
    "interactions": "药物相互作用",
    "storage": "贮藏",
    "adverse_reactions": "不良反应",
    "overdose": "药物过量",
    "pregnancy_lactation": "孕妇及哺乳期妇女用药",
    "pediatric": "儿童用药",
    "geriatric": "老年用药",
    "other_population": "特殊人群用药",
}

STANDARD_FIELD_MAP = {
    "indication": ("适应症", "功能主治"),
    "dosage": ("用法用量",),
    "contraindications": ("禁忌",),
    "precautions": ("注意事项",),
    "interactions": ("药物相互作用",),
    "storage": ("贮藏",),
    "adverse_reactions": ("不良反应",),
    "overdose": ("药物过量",),
}

_POPULATION_RULES = [
    ("pregnancy_lactation", ("孕妇", "妊娠", "哺乳")),
    ("pediatric", ("儿童用药", "儿童")),
    ("geriatric", ("老年用药", "老年")),
]

_NAME_STOP = (
    r"(?=注册地址|生产地址|邮政编码|邮编|电话|传真|网址|服务热线|邮箱|"
    r"\[\s*热线\s*\]|如有问题|$)"
)


def _extract_names(raw: str) -> list[str]:
    if not raw:
        return []
    names: list[str] = []
    for match in re.finditer(
        r"(?:药品上市许可持有人|上市许可持有人|持有人|生产企业|企业名称|生产单位|受托方|名称)"
        r"\s*[：:]\s*([^\n]+)",
        raw,
    ):
        candidate = re.split(
            r"注册地址|生产地址|邮政编码|邮编|电话|传真|网址|服务热线|邮箱|\[\s*热线\s*\]|如有问题",
            match.group(1),
        )[0]
        candidate = normalize_whitespace(candidate).strip(" ，,。;；:：")
        if len(candidate) >= 2 and candidate not in names:
            names.append(candidate)
    if not names:
        candidate = re.split(
            r"注册地址|生产地址|邮政编码|邮编|电话|传真|网址|服务热线|邮箱", raw
        )[0]
        candidate = re.sub(
            r"^(?:药品上市许可持有人|上市许可持有人|生产企业|企业名称|名称)\s*[：:]?\s*",
            "",
            normalize_whitespace(candidate),
        ).strip(" ，,。;；:：")
        if len(candidate) >= 2:
            names.append(candidate)
    return names


def _extract_generic_name(name_field: str, fallback: str) -> str:
    compact = normalize_whitespace(name_field)
    match = re.search(
        r"通用名称\s*[：:]\s*([^\s]+?)(?=\s*(?:商品名称|英文名称|汉语拼音|$))",
        compact,
    )
    if match:
        return clean_product_name(match.group(1))
    match = re.search(r"通用名称\s*[：:]\s*([^\n]+)", name_field or "")
    if match:
        return clean_product_name(match.group(1).split("商品名称")[0])
    return clean_product_name(fallback or name_field or "")


def _extract_trade_name(name_field: str) -> str:
    compact = normalize_whitespace(name_field)
    match = re.search(
        r"商品名称\s*[：:]\s*([^\s]+?)(?=\s*(?:英文名称|汉语拼音|$))",
        compact,
    )
    return clean_product_name(match.group(1)) if match else ""


def _extract_approval(cleaned_fields: dict[str, str]) -> str:
    values: list[str] = []
    keys = ["批准文号", "进口药品注册证号", "分包装批准文号", "医药产品注册证号"]
    for key in keys:
        value = cleaned_fields.get(key, "")
        if value and value not in values:
            values.append(value)
    if not values:
        for key, value in cleaned_fields.items():
            if ("批准文号" in key or "注册证号" in key) and value and value not in values:
                values.append(value)
    return "；".join(values)


def _extract_populations(cleaned_fields: dict[str, str], used_keys: set[str]) -> list[dict]:
    rows: list[dict] = []
    for key, text in cleaned_fields.items():
        if not text or key in used_keys:
            continue
        if any(token in key for token in ("药物相互作用", "不良反应", "药理", "药代", "临床试验")):
            continue
        category = ""
        if any(token in key for token in ("孕妇", "妊娠", "哺乳")):
            category = "pregnancy_lactation"
        elif "儿童" in key:
            category = "pediatric"
        elif "老年" in key:
            category = "geriatric"
        elif any(token in key for token in ("肝功能", "肾功能", "肝功能损害", "肾功能损害")):
            category = "other_population"
        if category:
            rows.append({"heading": key, "category": category, "text": text})
    return rows


def extract_swin_label(
    snapshot: dict[str, Any],
    source_entry: dict[str, Any],
    source_config: dict[str, Any],
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Turn one saved SWIN API snapshot into the canonical label schema."""

    payload = snapshot.get("payload") or {}
    data = payload.get("data") or {}
    cleaned = {
        normalize_key(key): html_to_text(value)
        for key, value in data.items()
        if normalize_key(key)
    }
    cleaned = {key: value for key, value in cleaned.items() if value}

    generic_name = _extract_generic_name(cleaned.get("药品名称", ""), source_entry.get("expected_generic", ""))
    trade_name = _extract_trade_name(cleaned.get("药品名称", ""))

    sections: dict[str, str] = {}
    used_keys: set[str] = set()
    for canonical, candidates in STANDARD_FIELD_MAP.items():
        for candidate in candidates:
            if cleaned.get(candidate):
                sections[canonical] = cleaned[candidate]
                used_keys.add(candidate)
                break

    special_populations = _extract_populations(cleaned, used_keys)
    used_keys.update(row["heading"] for row in special_populations)

    holder_raw = (
        cleaned.get("药品上市许可持有人")
        or cleaned.get("上市许可持有人")
        or cleaned.get("上市许可持有人及生产企业")
        or cleaned.get("药品上市许可持有人/生产企业")
        or ""
    )
    manufacturer_raw = (
        cleaned.get("生产企业")
        or cleaned.get("药品上市许可持有人/生产企业")
        or cleaned.get("上市许可持有人及生产企业")
        or ""
    )
    holder_names = _extract_names(holder_raw)
    manufacturer_names = _extract_names(manufacturer_raw)
    if not holder_names and manufacturer_names:
        holder_names = manufacturer_names[:1]
    if not manufacturer_names and holder_names:
        manufacturer_names = holder_names[:1]

    dates = parse_label_dates(
        cleaned.get("说明书修订日期")
        or cleaned.get("修订日期")
        or cleaned.get("核准日期")
        or ""
    )
    approval_number = _extract_approval(cleaned)
    ingredient_text = cleaned.get("成份", "")
    spec = cleaned.get("规格", "")
    validity = cleaned.get("有效期", "")

    label: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "drug_id": source_entry["slug"],
        "generic_name": generic_name or source_entry.get("expected_generic", ""),
        "trade_name": trade_name,
        "specification": spec,
        "validity": validity,
        "marketing_authorization_holder": "、".join(holder_names),
        "manufacturer": "、".join(manufacturer_names),
        "approval_number": approval_number,
        "version": dates,
        "source": {
            "name": snapshot.get("source_name") or source_config.get("source_name", ""),
            "type": snapshot.get("source_type") or source_config.get("source_type", ""),
            "web_his_id": snapshot.get("web_his_id"),
            "page_url": snapshot.get("page_url", ""),
            "api_url": snapshot.get("api_url", ""),
            "retrieved_at": snapshot.get("retrieved_at", ""),
            "raw_snapshot": f"data/raw/swin/{source_entry['web_his_id']}.json",
        },
        "verification": {
            "status": "auto_extracted_from_public_source",
            "extracted_at": generated_at or dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "notes": [
                "字段文本由公开说明书查询接口自动抽取，未与纸质说明书或药监原始批件人工逐字核对。",
                "正式使用前请核对实物说明书；同名不同厂家、不同剂型、不同规格的说明书不可混用。",
            ],
        },
        "sections": sections,
        "special_populations": special_populations,
    }
    if ingredient_text:
        label["composition_text"] = ingredient_text
    return label


def extract_official_label(raw: dict[str, Any], generated_at: str | None = None) -> dict[str, Any]:
    """Normalise a hand-transcribed official-source label."""

    label = dict(raw)
    label["schema_version"] = SCHEMA_VERSION
    label.setdefault("verification", {})
    label["verification"].setdefault("status", "hand_transcribed_from_official_source")
    label["verification"].setdefault(
        "extracted_at", generated_at or dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    )
    label["verification"].setdefault(
        "notes", ["由企业官网公开说明书逐字录入；正式上线前仍需与最新实物说明书人工复核。"]
    )
    return label


def validate_label(label: dict[str, Any]) -> list[str]:
    """Return human-readable data-quality warnings for one label."""

    warnings: list[str] = []
    required_sections = ["indication", "dosage", "contraindications", "precautions", "interactions", "storage"]
    for section in required_sections:
        if not label.get("sections", {}).get(section):
            warnings.append(f"missing section: {section}")
    if not label.get("generic_name"):
        warnings.append("missing generic_name")
    if not label.get("manufacturer") and not label.get("marketing_authorization_holder"):
        warnings.append("missing manufacturer")
    if not label.get("approval_number"):
        warnings.append("missing approval_number")
    if not (label.get("version") or {}).get("effective_version_date"):
        warnings.append("missing version date")
    if not label.get("special_populations"):
        warnings.append("no separately listed special-population section")
    if not label.get("source", {}).get("page_url") and not label.get("source", {}).get("url"):
        warnings.append("missing source url")
    return warnings


def label_display_name(label: dict[str, Any]) -> str:
    return label.get("generic_name") or label.get("drug_id", "")


def label_holder(label: dict[str, Any]) -> str:
    return (
        label.get("marketing_authorization_holder")
        or label.get("manufacturer")
        or "未标注生产企业"
    )
