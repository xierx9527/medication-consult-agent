"""Build and verify extractive, model-selected answer summaries.

The model only chooses candidate sentence IDs. It never rewrites the sentence
text. The final summary is therefore a verbatim subset of already verified
``label_fact`` blocks, not a new medical claim.
"""

from __future__ import annotations

from typing import Any, Sequence

from .textutil import split_sentences


MAX_SUMMARY_SENTENCE_CHARS = 320
MAX_SUMMARY_CANDIDATES = 24
MAX_SUMMARY_SENTENCES = 2
ASPECT_SECTIONS = {
    "indication": {"indication"},
    "dosage": {"dosage"},
    "contraindication": {"contraindications"},
    "precautions": {"precautions"},
    "storage": {"storage"},
}


def _compact(text: str) -> str:
    return "".join((text or "").split())


def build_summary_candidates(answer: dict) -> list[dict]:
    """Collect verbatim sentences from verified label-fact blocks only."""

    candidates: list[dict] = []
    seen: set[str] = set()
    for block in answer.get("blocks", []):
        if block.get("kind") != "label_fact":
            continue
        citation_ids = list(block.get("citation_ids") or [])
        if not citation_ids:
            continue
        block_text = block.get("text", "")
        for sentence in split_sentences(block_text):
            sentence = sentence.strip()
            if not sentence or len(sentence) > MAX_SUMMARY_SENTENCE_CHARS:
                continue
            if _compact(sentence) not in _compact(block_text):
                continue
            key = _compact(sentence)
            if not key or key in seen:
                continue
            seen.add(key)
            candidates.append(
                {
                    "id": len(candidates) + 1,
                    "text": sentence,
                    "citation_ids": citation_ids,
                    "source_title": block.get("title", ""),
                    "section": block.get("meta", {}).get("section", ""),
                }
            )
            if len(candidates) >= MAX_SUMMARY_CANDIDATES:
                return candidates
    return candidates


def validate_summary_ids(ids: Any, candidates: Sequence[dict]) -> list[dict]:
    """Validate model-selected sentence IDs and return the matching candidates."""

    if not isinstance(ids, list):
        raise ValueError("summary selection must be a list")
    if len(ids) > MAX_SUMMARY_SENTENCES:
        raise ValueError("summary selection has too many sentences")
    selected: list[dict] = []
    for value in ids:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("summary selection IDs must be integers")
    if len(set(ids)) != len(ids):
        raise ValueError("summary selection contains duplicate IDs")
    for value in ids:
        if not 1 <= value <= len(candidates):
            raise ValueError("summary selection ID is out of range")
        selected.append(candidates[value - 1])
    return selected


def summary_covers_aspects(selected: Sequence[dict], aspects: Sequence[str]) -> bool:
    """Check that a multi-aspect summary represents every requested aspect."""

    required = [aspect for aspect in aspects if aspect in ASPECT_SECTIONS]
    if len(required) < 2:
        return True
    selected_sections = {item.get("section", "") for item in selected}
    return all(
        bool(selected_sections & ASPECT_SECTIONS[aspect]) for aspect in required
    )


def build_summary_block(selected: Sequence[dict]) -> dict | None:
    """Build a clearly labelled non-label-fact block from verbatim selections."""

    if not selected:
        return None
    citation_ids: list[str] = []
    texts: list[str] = []
    sentence_ids: list[int] = []
    for candidate in selected:
        text = candidate.get("text", "")
        if not text:
            raise ValueError("summary candidate has no text")
        texts.append(text)
        sentence_ids.append(int(candidate.get("id", 0)))
        for citation_id in candidate.get("citation_ids", []):
            if citation_id and citation_id not in citation_ids:
                citation_ids.append(citation_id)
    if not citation_ids:
        raise ValueError("summary candidates must retain their citations")
    return {
        "kind": "ai_summary",
        "title": "AI 辅助摘要（仅选取已校验的说明书原文）",
        "text": "\n".join(texts),
        "citation_ids": citation_ids,
        "severity": "info",
        "meta": {
            "method": "extractive_model_selection",
            "source_block_kind": "label_fact",
            "sentence_ids": sentence_ids,
        },
    }
