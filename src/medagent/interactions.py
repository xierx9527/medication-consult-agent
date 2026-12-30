"""Evidence-backed drug interaction checks.

Priority order:
1. Curated pair table (human-reviewed, exact label quotes).
2. Direct mention of the other drug in one label's interaction field.
3. Explicit "not found in the interaction fields we searched" result.

"Not found" is never presented as proof that combining two medicines is safe.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from .knowledge import KnowledgeBase
from .textutil import normalize_for_match, normalize_whitespace, split_sentences


class InteractionChecker:
    def __init__(self, kb: KnowledgeBase, table_path: Path):
        self.kb = kb
        self.table_path = table_path
        payload = {}
        if table_path.exists():
            payload = json.loads(table_path.read_text(encoding="utf-8"))
        self.meta = {
            "title": payload.get("title", "说明书证据支持的相互作用提示表"),
            "scope": payload.get("scope", ""),
            "last_reviewed": payload.get("last_reviewed", ""),
        }
        self.rules: list[dict] = payload.get("rules", [])
        self._pair_rules: dict[frozenset, list[dict]] = {}
        self.load_warnings: list[str] = []
        for rule in self.rules:
            ids = rule.get("drug_ids") or []
            if len(ids) != 2 or ids[0] == ids[1]:
                self.load_warnings.append(f"rule {rule.get('id')} does not contain exactly two distinct drugs")
                continue
            for drug_id in ids:
                if drug_id not in self.kb.labels:
                    self.load_warnings.append(f"rule {rule.get('id')} references unknown drug_id {drug_id}")
            key = frozenset(ids)
            self._pair_rules.setdefault(key, []).append(rule)
            for evidence in rule.get("evidence", []):
                drug_id = evidence.get("drug_id")
                section = evidence.get("section")
                quote = evidence.get("quote", "")
                label = self.kb.labels.get(drug_id)
                if not label:
                    continue
                section_text = ""
                if section in (label.get("sections") or {}):
                    section_text = label["sections"][section]
                else:
                    for row in label.get("special_populations") or []:
                        if row.get("category") == section:
                            section_text += "\n" + row.get("text", "")
                if quote and normalize_whitespace(quote) not in normalize_whitespace(section_text):
                    self.load_warnings.append(
                        f"rule {rule.get('id')} evidence quote not found verbatim in "
                        f"{drug_id}/{section}"
                    )

    def _terms_for(self, label: dict) -> list[str]:
        terms: list[str] = []
        for key in ("generic_name", "trade_name"):
            value = label.get(key)
            if value:
                terms.append(value)
        for alias in label.get("aliases", []) or []:
            value = alias.get("text") if isinstance(alias, dict) else alias
            if value:
                terms.append(value)
        normalized_terms: list[str] = []
        for term in terms:
            normalized = normalize_for_match(term)
            if len(normalized) >= 2 and normalized not in normalized_terms:
                normalized_terms.append(normalized)
        return sorted(normalized_terms, key=len, reverse=True)

    def _auto_scan_pair(self, left_id: str, right_id: str) -> dict | None:
        left = self.kb.labels[left_id]
        right = self.kb.labels[right_id]
        evidence: list[dict] = []
        for source_label, target_label in ((left, right), (right, left)):
            target_terms = self._terms_for(target_label)
            interactions_text = (source_label.get("sections") or {}).get("interactions", "")
            if not interactions_text:
                continue
            for sentence in split_sentences(interactions_text):
                normalized_sentence = normalize_for_match(sentence)
                matched = next((term for term in target_terms if term in normalized_sentence), None)
                if matched:
                    evidence.append(
                        {
                            "drug_id": source_label["drug_id"],
                            "section": "interactions",
                            "quote": sentence,
                            "note": f"该句直接提及「{target_label.get('generic_name', right_id)}」。",
                        }
                    )
        if not evidence:
            return None
        return {
            "type": "pair",
            "rule_id": "",
            "drug_ids": [left_id, right_id],
            "drug_names": [left.get("generic_name", left_id), right.get("generic_name", right_id)],
            "severity": "moderate",
            "title": "说明书相互作用段落直接提及对方药物",
            "summary": (
                f"在说明书【药物相互作用】字段中检索到「{left.get('generic_name', left_id)}」"
                f"与「{right.get('generic_name', right_id)}」的直接文字记录；这不等同于已判定为配伍禁忌。"
            ),
            "management": (
                "说明书已提示两者存在相互作用相关信息。是否合用、是否需要调整方案，"
                "应由医生或药师结合具体产品、剂量和患者情况判断；请勿自行合用、停药或改量。"
            ),
            "interval_guidance": "",
            "evidence": evidence,
            "source": "label_text_scan",
        }

    def _not_found_pair(self, left_id: str, right_id: str) -> dict:
        left = self.kb.labels[left_id]
        right = self.kb.labels[right_id]
        left_version = (left.get("version") or {}).get("effective_version_date", "未标注版本")
        right_version = (right.get("version") or {}).get("effective_version_date", "未标注版本")
        return {
            "type": "pair",
            "rule_id": "",
            "drug_ids": [left_id, right_id],
            "drug_names": [left.get("generic_name", left_id), right.get("generic_name", right_id)],
            "severity": "not_found",
            "title": "已收录说明书的相互作用字段中未检索到直接记录",
            "summary": (
                f"在「{left.get('generic_name', left_id)}」（版本 {left_version}）与"
                f"「{right.get('generic_name', right_id)}」（版本 {right_version}）的"
                "【药物相互作用】字段中，未检索到直接提及对方的记录。"
                "未检索到不等于绝对安全，也不代表没有其他资料记载的相互作用。"
            ),
            "management": (
                "如你正在使用其他处方药、非处方药、中成药或保健品，或存在肝肾功能异常、"
                "过敏史、孕期/哺乳期等情况，请在合用前咨询医生或药师。"
            ),
            "interval_guidance": "",
            "evidence": [],
            "source": "label_sections_scanned",
        }

    def check(self, drug_ids: list[str]) -> dict:
        unique_ids = list(dict.fromkeys(drug_ids))
        if len(unique_ids) < 2:
            return {
                "checked_pairs": 0,
                "results": [],
                "warnings": ["至少需要识别出两种药物，才能进行相互作用校验。"],
            }
        results: list[dict] = []
        for left_id, right_id in itertools.combinations(unique_ids, 2):
            key = frozenset((left_id, right_id))
            rules = self._pair_rules.get(key) or []
            if rules:
                for rule in rules:
                    results.append(
                        {
                            "type": "pair",
                            "rule_id": rule.get("id", ""),
                            "drug_ids": list(rule.get("drug_ids", [])),
                            "drug_names": [
                                self.kb.labels[drug_id].get("generic_name", drug_id)
                                for drug_id in rule.get("drug_ids", [])
                            ],
                            "severity": rule.get("severity", "moderate"),
                            "title": rule.get("title", ""),
                            "summary": rule.get("summary", ""),
                            "management": rule.get("management", ""),
                            "interval_guidance": rule.get("interval_guidance", ""),
                            "evidence": rule.get("evidence", []),
                            "source": "curated_table",
                        }
                    )
                continue
            auto = self._auto_scan_pair(left_id, right_id)
            results.append(auto or self._not_found_pair(left_id, right_id))
        return {"checked_pairs": len(results), "results": results, "warnings": []}

    def stats(self) -> dict:
        return {
            "rule_count": len(self.rules),
            "pair_count": len(self._pair_rules),
            "title": self.meta["title"],
            "scope": self.meta["scope"],
            "last_reviewed": self.meta["last_reviewed"],
            "load_warnings": self.load_warnings,
        }

