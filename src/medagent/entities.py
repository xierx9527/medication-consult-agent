"""Drug-name recognition with dosage-form safeguards.

The recognizer deliberately distinguishes a full product name from an
ingredient-only mention. Ingredient-only mentions are resolved only when the
query does not carry a conflicting dosage form, and the result is flagged as an
assumption so the answer can disclose which specific product was used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .textutil import normalize_for_match

FORM_PHRASES = sorted(
    {
        "缓释片",
        "缓释胶囊",
        "控释片",
        "控释胶囊",
        "肠溶片",
        "肠溶胶囊",
        "分散片",
        "咀嚼片",
        "泡腾片",
        "口崩片",
        "口腔崩解片",
        "吸入气雾剂",
        "吸入粉雾剂",
        "吸入溶液",
        "吸入用溶液",
        "口服溶液",
        "口服液",
        "混悬液",
        "混悬滴剂",
        "滴眼液",
        "滴耳液",
        "滴鼻液",
        "喷雾剂",
        "气雾剂",
        "软膏",
        "乳膏",
        "凝胶",
        "贴剂",
        "栓剂",
        "注射液",
        "注射用",
        "颗粒",
        "胶囊",
        "片",
        "散",
        "溶液",
        "糖浆",
        "合剂",
        "丸",
    },
    key=len,
    reverse=True,
)
PRONOUN_RE = re.compile(r"这个药|这药|该药|此药|这种药|这些药|上述药|刚才的药|上一轮的?药|它|该药品|这个药品")


def product_form(generic_name: str) -> str:
    normalized = normalize_for_match(generic_name)
    for form in FORM_PHRASES:
        if form in normalized:
            return form
    return ""


def immediate_form(normalized_query: str, start: int, end: int) -> str:
    suffix = normalized_query[end : end + 9]
    for form in FORM_PHRASES:
        if suffix.startswith(form):
            return form
    return ""


@dataclass
class Mention:
    drug_id: str
    generic_name: str
    matched_alias: str
    match_type: str
    position: int
    assumed_product: bool = False
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "drug_id": self.drug_id,
            "generic_name": self.generic_name,
            "matched_alias": self.matched_alias,
            "match_type": self.match_type,
            "position": self.position,
            "assumed_product": self.assumed_product,
            "note": self.note,
        }


@dataclass
class RecognitionResult:
    mentions: list[Mention] = field(default_factory=list)
    unsupported: list[dict] = field(default_factory=list)
    has_pronoun: bool = False
    resolved_from_context: bool = False
    context_missing: bool = False

    @property
    def drug_ids(self) -> list[str]:
        return [mention.drug_id for mention in self.mentions]

    @property
    def differs_by_ingredient_only(self) -> bool:
        return any(mention.assumed_product for mention in self.mentions)

    def to_dict(self) -> dict:
        return {
            "mentions": [mention.to_dict() for mention in self.mentions],
            "unsupported": self.unsupported,
            "has_pronoun": self.has_pronoun,
            "resolved_from_context": self.resolved_from_context,
            "context_missing": self.context_missing,
        }


class DrugMatcher:
    def __init__(self, labels: dict[str, dict], catalog: dict):
        self.labels = labels
        self.catalog = catalog
        self._alias_groups: dict[str, list[dict]] = {}
        self._unsupported_terms: list[dict] = []
        self._load_aliases()

    def _add_alias(self, text: str, alias_type: str, priority: int, drug_id: str) -> None:
        normalized = normalize_for_match(text)
        if len(normalized) < 2:
            return
        for existing in self._alias_groups.get(normalized, []):
            if (
                existing["drug_id"] == drug_id
                and existing["type"] == alias_type
                and existing["text"] == text.strip()
            ):
                return
        record = {
            "text": text.strip(),
            "type": alias_type,
            "priority": priority,
            "drug_id": drug_id,
        }
        self._alias_groups.setdefault(normalized, []).append(record)

    def _load_aliases(self) -> None:
        for drug_id, label in self.labels.items():
            generic = label.get("generic_name", "")
            if generic:
                self._add_alias(generic, "generic", 3, drug_id)
            trade = label.get("trade_name", "")
            if trade:
                self._add_alias(trade, "trade", 3, drug_id)
            for alias in label.get("aliases", []) or []:
                if isinstance(alias, str):
                    alias_type, text = "ingredient", alias
                else:
                    alias_type = alias.get("type", "ingredient")
                    text = alias.get("text", "")
                priority = 3 if alias_type in ("generic", "trade", "brand", "english") else 2
                self._add_alias(text, alias_type, priority, drug_id)

        # The curated catalog is the reviewed alias registry. It can add
        # official English names and trade aliases without regenerating labels.
        for raw in self.catalog.get("drugs", []) or []:
            if not isinstance(raw, dict):
                continue
            drug_id = raw.get("drug_id", "")
            if drug_id not in self.labels:
                continue
            for alias in raw.get("aliases", []) or []:
                if isinstance(alias, str):
                    alias_type, text = "ingredient", alias
                elif isinstance(alias, dict):
                    alias_type = alias.get("type", "ingredient")
                    text = alias.get("text", "")
                else:
                    continue
                priority = 3 if alias_type in ("generic", "trade", "brand", "english") else 2
                self._add_alias(text, alias_type, priority, drug_id)

        for raw in self.catalog.get("unsupported_terms", []) or []:
            if isinstance(raw, str):
                self._unsupported_terms.append({"text": raw, "note": ""})
            elif isinstance(raw, dict) and raw.get("text"):
                self._unsupported_terms.append(
                    {"text": raw["text"], "note": raw.get("note", "")}
                )
        self._unsupported_terms.sort(
            key=lambda item: len(normalize_for_match(item["text"])), reverse=True
        )

    @staticmethod
    def _overlaps(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
        return any(start < used_end and end > used_start for used_start, used_end in occupied)

    def match(
        self,
        query: str,
        context_drug_ids: list[str] | None = None,
        implicit_context: bool = False,
    ) -> RecognitionResult:
        normalized_query = normalize_for_match(query or "")
        result = RecognitionResult(has_pronoun=bool(PRONOUN_RE.search(query or "")))
        occupied: list[tuple[int, int]] = []
        mentions: list[Mention] = []

        # Unsupported names are masked first so a shorter known alias embedded
        # in a combination product (e.g. amoxicillin/clavulanate) cannot match.
        for item in self._unsupported_terms:
            needle = normalize_for_match(item["text"])
            if not needle:
                continue
            start = 0
            while True:
                position = normalized_query.find(needle, start)
                if position < 0:
                    break
                end = position + len(needle)
                if not self._overlaps(position, end, occupied):
                    occupied.append((position, end))
                    result.unsupported.append(
                        {
                            "text": item["text"],
                            "kind": "unsupported_term",
                            "message": (
                                f"知识库未收录「{item['text']}」"
                                + (f"（{item['note']}）" if item.get("note") else "")
                                + "，无法据此校验或给出说明书结论。"
                            ),
                        }
                    )
                start = end

        alias_records: list[dict] = []
        ambiguous_aliases: dict[str, list[dict]] = {}
        for normalized, records in self._alias_groups.items():
            drug_ids = {record["drug_id"] for record in records}
            if len(drug_ids) > 1:
                ambiguous_aliases[normalized] = records
                continue
            best = sorted(records, key=lambda record: (-record["priority"], -len(record["text"])))[0]
            alias_records.append({**best, "normalized": normalized})
        alias_records.sort(key=lambda record: (-len(record["normalized"]), -record["priority"]))

        for alias in alias_records:
            needle = alias["normalized"]
            drug_id = alias["drug_id"]
            label = self.labels[drug_id]
            generic_name = label.get("generic_name", drug_id)
            target_form = product_form(generic_name)
            start = 0
            while True:
                position = normalized_query.find(needle, start)
                if position < 0:
                    break
                end = position + len(needle)
                start = end
                if self._overlaps(position, end, occupied):
                    continue
                alias_type = alias["type"]
                query_form = ""
                if alias_type != "generic":
                    query_form = immediate_form(normalized_query, position, end)
                    if query_form and query_form != target_form:
                        occupied.append((position, end))
                        result.unsupported.append(
                            {
                                "text": f"{alias['text']}{query_form}",
                                "kind": "unsupported_variant",
                                "message": (
                                    f"知识库仅收录「{generic_name}」（剂型：{target_form or '未标注'}），"
                                    f"未收录「{alias['text']}{query_form}」；不同剂型不可直接套用同一份说明书。"
                                ),
                            }
                        )
                        continue
                occupied.append((position, end))
                mentions.append(
                    Mention(
                        drug_id=drug_id,
                        generic_name=generic_name,
                        matched_alias=alias["text"],
                        match_type=alias_type,
                        position=position,
                        assumed_product=alias_type == "ingredient",
                        note=(
                            f"按知识库唯一收录的「{generic_name}」理解；未明确厂家/剂型时需核对实物。"
                            if alias_type in ("ingredient", "brand")
                            else ""
                        ),
                    )
                )

        for normalized, records in ambiguous_aliases.items():
            position = normalized_query.find(normalized)
            if position >= 0 and not self._overlaps(position, position + len(normalized), occupied):
                names = "、".join(
                    sorted({self.labels[record["drug_id"]].get("generic_name", record["drug_id"]) for record in records})
                )
                result.unsupported.append(
                    {
                        "text": records[0]["text"],
                        "kind": "ambiguous_alias",
                        "message": f"「{records[0]['text']}」对应多个产品（{names}），无法唯一识别。",
                    }
                )

        # De-duplicate by drug id while keeping the first/longest mention.
        deduped: dict[str, Mention] = {}
        for mention in sorted(mentions, key=lambda item: item.position):
            existing = deduped.get(mention.drug_id)
            if existing is None or (existing.assumed_product and not mention.assumed_product):
                deduped[mention.drug_id] = mention
        result.mentions = sorted(deduped.values(), key=lambda item: item.position)

        wants_context = result.has_pronoun or implicit_context
        if not result.mentions and wants_context and context_drug_ids and not result.unsupported:
            for drug_id in context_drug_ids:
                label = self.labels.get(drug_id)
                if not label:
                    continue
                result.mentions.append(
                    Mention(
                        drug_id=drug_id,
                        generic_name=label.get("generic_name", drug_id),
                        matched_alias="上一轮对话中最后提到的药品",
                        match_type="context",
                        position=0,
                        assumed_product=False,
                        note="沿用上一轮已识别的具体产品。",
                    )
                )
            result.resolved_from_context = bool(result.mentions)
        elif not result.mentions and wants_context and not context_drug_ids and not result.unsupported:
            result.context_missing = True
        return result
