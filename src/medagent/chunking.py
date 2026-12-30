"""Label-section-aware chunking with stable, citation-friendly chunk ids."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .label_extract import SECTION_LABELS
from .textutil import split_sentences

DEFAULT_MAX_CHARS = 420
MIN_CHARS = 80

STANDARD_SECTION_ORDER = [
    "composition",
    "indication",
    "dosage",
    "contraindications",
    "precautions",
    "interactions",
    "adverse_reactions",
    "overdose",
    "storage",
]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    drug_id: str
    section: str
    section_label: str
    text: str
    index: int

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "drug_id": self.drug_id,
            "section": self.section,
            "section_label": self.section_label,
            "text": self.text,
            "index": self.index,
        }


def _hard_split(text: str, max_chars: int, overlap: int = 50) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            window = text[start:end]
            # Prefer a clause boundary in the final quarter of the window.
            cut = max(
                window.rfind("，"),
                window.rfind(","),
                window.rfind("；"),
                window.rfind("。"),
                window.rfind("："),
            )
            if cut >= int(max_chars * 0.6):
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return pieces


def split_into_chunks(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split a label section into paragraph/sentence-aware chunks."""

    text = (text or "").strip()
    if not text:
        return []
    units: list[str] = []
    for paragraph in [part.strip() for part in text.splitlines() if part.strip()]:
        if len(paragraph) <= max_chars:
            units.append(paragraph)
            continue
        # A long paragraph is split into sentence-sized units first.
        for sentence in split_sentences(paragraph):
            if len(sentence) <= max_chars:
                units.append(sentence)
            else:
                units.extend(_hard_split(sentence, max_chars))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
            continue
        candidate = f"{current}\n{unit}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)

    # A tiny final chunk is usually the tail of a long field; keep it since
    # every word of the label may matter clinically.
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def chunk_label(label: dict[str, Any], max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    drug_id = label["drug_id"]
    chunks: list[Chunk] = []
    section_counters: dict[str, int] = {}

    def add_section(section: str, section_label: str, text: str) -> None:
        start = section_counters.get(section, 0)
        for index, part in enumerate(split_into_chunks(text, max_chars), start=start + 1):
            chunks.append(
                Chunk(
                    chunk_id=f"{drug_id}:{section}:{index:02d}",
                    drug_id=drug_id,
                    section=section,
                    section_label=section_label,
                    text=part,
                    index=index,
                )
            )
        section_counters[section] = start + sum(1 for _ in split_into_chunks(text, max_chars))

    sections = label.get("sections") or {}
    for section in STANDARD_SECTION_ORDER:
        text = sections.get(section, "")
        if text:
            add_section(section, SECTION_LABELS.get(section, section), text)

    for row in label.get("special_populations") or []:
        category = row.get("category") or "other_population"
        base_label = row.get("heading") or SECTION_LABELS.get(category, category)
        # Category is the queryable section; the original heading is kept for
        # display, and chunk ids stay unique across multiple rows in a category.
        add_section(category, base_label, row.get("text", ""))
    return chunks
