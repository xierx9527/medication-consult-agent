#!/usr/bin/env python3
"""Spot-check retrieval hits, section accuracy, and citation completeness.

Usage:
    python scripts/audit_retrieval.py
    python scripts/audit_retrieval.py --top-k 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medagent.config import Settings  # noqa: E402
from medagent.knowledge import KnowledgeBase  # noqa: E402

CASES = [
    {
        "query": "布洛芬缓释胶囊一天吃几次",
        "drug_ids": ["ibuprofen-sr-capsules"],
        "sections": ["dosage"],
        "expect_drug": "ibuprofen-sr-capsules",
        "expect_section": "dosage",
        "contains": "一日2次",
        "label": "用法用量命中布洛芬缓释胶囊",
    },
    {
        "query": "阿莫西林胶囊 贮藏 保存",
        "drug_ids": ["amoxicillin-capsules"],
        "sections": ["storage"],
        "expect_drug": "amoxicillin-capsules",
        "expect_section": "storage",
        "contains": "25",
        "label": "贮藏条件命中阿莫西林胶囊",
    },
    {
        "query": "对乙酰氨基酚 用法用量 一天最多几次",
        "drug_ids": ["acetaminophen-tablets"],
        "sections": ["dosage"],
        "expect_drug": "acetaminophen-tablets",
        "expect_section": "dosage",
        "contains": "24小时内不得超过4次",
        "label": "用法用量命中对乙酰氨基酚片官方说明书",
    },
    {
        "query": "孕妇 布洛芬 禁忌",
        "drug_ids": ["ibuprofen-sr-capsules"],
        "sections": ["contraindications", "pregnancy_lactation"],
        "expect_drug": "ibuprofen-sr-capsules",
        "contains": "孕妇及哺乳期妇女禁用",
        "label": "禁忌/特殊人群命中布洛芬的孕妇禁用原文",
    },
    {
        "query": "奥美拉唑与氯吡格雷的相互作用",
        "drug_ids": ["omeprazole-ec-capsules", "clopidogrel-tablets"],
        "sections": ["interactions"],
        "expect_drugs": ["omeprazole-ec-capsules", "clopidogrel-tablets"],
        "contains": "氯吡格雷",
        "label": "相互作用校验的两个产品都进入前列",
    },
]

REQUIRED_CITATION_FIELDS = (
    "manufacturer",
    "approval_number",
    "version_date",
    "section_label",
    "quote",
    "source_url",
    "retrieved_at",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    settings = Settings.from_env()
    kb = KnowledgeBase(settings)
    failures: list[str] = []

    for case in CASES:
        hits = kb.search(
            case["query"],
            top_k=args.top_k,
            drug_ids=case.get("drug_ids"),
            sections=case.get("sections"),
        )
        print(f"\n[{case['label']}] query = {case['query']}")
        if not hits:
            failures.append(f"{case['label']}: no hits")
            print("  FAIL: no hits")
            continue
        for rank, hit in enumerate(hits, start=1):
            citation = kb.citation(hit.chunk.chunk_id, f"E{rank}")
            missing = [field for field in REQUIRED_CITATION_FIELDS if not citation.get(field)]
            flag = "OK" if not missing else f"MISSING {missing}"
            print(
                f"  {rank}. {hit.chunk.chunk_id} | score={hit.score:.6f} | "
                f"{citation['generic_name']} | {citation['section_label']} | "
                f"批准文号={citation['approval_number']} | 版本={citation['version_date']} | {flag}"
            )
            print(f"     {hit.chunk.text[:130].replace(chr(10), ' / ')}")
            if missing:
                failures.append(f"{case['label']}: citation missing {missing}")

        if "expect_drugs" in case:
            for drug_id in case["expect_drugs"]:
                if not any(hit.chunk.drug_id == drug_id for hit in hits):
                    failures.append(f"{case['label']}: expected drug {drug_id} not in top {args.top_k}")
        if "expect_drug" in case:
            top = hits[0].chunk
            if top.drug_id != case["expect_drug"]:
                failures.append(f"{case['label']}: top drug {top.drug_id} != {case['expect_drug']}")
        if "expect_section" in case and hits[0].chunk.section != case["expect_section"]:
            failures.append(
                f"{case['label']}: top section {hits[0].chunk.section} != {case['expect_section']}"
            )
        if "contains" in case and not any(case["contains"] in hit.chunk.text for hit in hits):
            failures.append(f"{case['label']}: expected text {case['contains']!r} not in top hits")

    print("\nAudit summary:", "PASS" if not failures else f"FAIL ({len(failures)})")
    for failure in failures:
        print(" -", failure)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
