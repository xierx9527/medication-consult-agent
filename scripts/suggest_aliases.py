#!/usr/bin/env python3
"""Draft alias suggestions for offline human review.

This script never edits ``drug_catalog.json``. It asks the optional chat model
for candidate aliases using only the selected label's name fields, filters
obvious duplicates/conflicts, and writes an explicitly unreviewed draft to
``var/alias-suggestions.json`` by default.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from medagent.config import Settings  # noqa: E402
from medagent.model_clients import build_chat_model  # noqa: E402
from medagent.textutil import normalize_for_match  # noqa: E402


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _alias_texts(aliases) -> list[str]:
    values: list[str] = []
    for alias in aliases or []:
        text = alias.get("text", "") if isinstance(alias, dict) else str(alias)
        if text and text not in values:
            values.append(text)
    return values


def _terms_for_drug(label: dict) -> set[str]:
    terms = {
        label.get("generic_name", ""),
        label.get("trade_name", ""),
        label.get("ingredient", ""),
    }
    terms.update(_alias_texts(label.get("aliases", [])))
    catalog_aliases = label.get("_catalog_aliases", [])
    terms.update(_alias_texts(catalog_aliases))
    return {normalize_for_match(term) for term in terms if term}


def build_context(drug_id: str, label: dict, catalog_aliases: list[dict]) -> dict:
    existing = _alias_texts(label.get("aliases", [])) + _alias_texts(catalog_aliases)
    existing = list(dict.fromkeys(existing))
    return {
        "drug_id": drug_id,
        "generic_name": label.get("generic_name", ""),
        "trade_name": label.get("trade_name", ""),
        "ingredient": label.get("ingredient", ""),
        "official_english_name": [
            item["text"]
            for item in catalog_aliases
            if isinstance(item, dict) and item.get("type") == "english"
        ],
        "existing_aliases": existing,
        "instruction": "只提出可供人工审核的别名候选；不修改本地词典，不提供医学结论。",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="生成待人工审核的药名别名候选（不写入 drug_catalog.json）"
    )
    parser.add_argument(
        "--drug-id",
        action="append",
        dest="drug_ids",
        help="只处理指定 drug_id；可重复。默认处理全部已收录药品。",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "var" / "alias-suggestions.json"),
        help="候选草稿输出路径（默认 var/alias-suggestions.json）。",
    )
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    model = build_chat_model(settings)
    if model is None:
        print("对话模型未配置或未启用，无法生成候选；未修改任何数据表。")
        return 1

    labels = {}
    for path in sorted(settings.labels_dir.glob("*.json")):
        if path.name.startswith("_"):
            continue
        payload = _read_json(path, None)
        if isinstance(payload, dict) and payload.get("drug_id"):
            labels[payload["drug_id"]] = payload
    catalog = _read_json(settings.curated_dir / "drug_catalog.json", {"drugs": []})
    catalog_by_id = {
        item.get("drug_id"): item
        for item in catalog.get("drugs", []) or []
        if isinstance(item, dict) and item.get("drug_id")
    }
    all_terms: dict[str, set[str]] = {}
    for drug_id, label in labels.items():
        aliases = list(catalog_by_id.get(drug_id, {}).get("aliases", []) or [])
        label["_catalog_aliases"] = aliases
        all_terms[drug_id] = _terms_for_drug(label)
    unsupported = {
        normalize_for_match(item.get("text", "") if isinstance(item, dict) else item)
        for item in catalog.get("unsupported_terms", []) or []
    }
    wanted = args.drug_ids or sorted(labels)
    unknown = [drug_id for drug_id in wanted if drug_id not in labels]
    if unknown:
        print(f"未找到 drug_id：{', '.join(unknown)}")
        return 1

    suggestions: dict[str, list[dict]] = {}
    errors: list[dict] = []
    for drug_id in wanted:
        label = labels[drug_id]
        aliases = label.get("_catalog_aliases", [])
        context = build_context(drug_id, label, aliases)
        try:
            raw_candidates = model.suggest_aliases(context)
        except Exception as exc:  # noqa: BLE001
            errors.append({"drug_id": drug_id, "error": str(exc)})
            continue
        own_terms = all_terms.get(drug_id, set()) | unsupported
        other_terms: set[str] = set()
        for other_id, terms in all_terms.items():
            if other_id != drug_id:
                other_terms.update(terms)
        kept: list[dict] = []
        for candidate in raw_candidates:
            key = normalize_for_match(candidate.get("text", ""))
            if not key or key in own_terms or key in other_terms:
                continue
            kept.append(candidate)
        suggestions[drug_id] = kept

    payload = {
        "schema_version": "1.0",
        "status": "unreviewed_draft",
        "instructions": (
            "这只是离线模型生成的待审核候选，不会在运行时生效。"
            "必须逐条核对说明书名称、厂家、剂型和来源后，才能加入 drug_catalog.json。"
        ),
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "model": getattr(model, "model", ""),
        "suggestions": suggestions,
        "errors": errors,
    }
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    data_dir = (settings.root_dir / "data").resolve()
    if output == data_dir or data_dir in output.parents:
        print("拒绝写入 data/ 目录；候选草稿必须由人工审核后再手动加入词典。")
        return 2
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    total = sum(len(items) for items in suggestions.values())
    print(f"已生成候选草稿：{output}（{len(suggestions)} 个药品，{total} 条候选，未审核）")
    if errors:
        print(f"模型调用错误 {len(errors)} 个，详见草稿 errors 字段。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
