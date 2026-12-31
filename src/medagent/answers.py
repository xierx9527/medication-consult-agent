"""Structured answer blocks + citation registry for the web UI and tests."""

from __future__ import annotations

from typing import Any

from .knowledge import KnowledgeBase

DISCLAIMER_TEXT = (
    "本工具用于检索公开药品说明书和提供用药安全提醒，不能替代医生、药师的面诊与处方，"
    "不提供处方、剂量加减、停药或换药建议。请以你手中最新实物说明书和医嘱为准。"
)


def _compact(text: str) -> str:
    return "".join((text or "").split())


class AnswerBuilder:
    def __init__(self, kb: KnowledgeBase, intent: str):
        self.kb = kb
        self.intent = intent
        self.blocks: list[dict] = []
        self.citations: list[dict] = []
        self._citation_by_chunk: dict[str, str] = {}
        self._block_keys: set[tuple] = set()

    def cite_chunk(self, chunk_id: str) -> str:
        if chunk_id in self._citation_by_chunk:
            return self._citation_by_chunk[chunk_id]
        citation_id = f"E{len(self.citations) + 1}"
        citation = self.kb.citation(chunk_id, citation_id)
        self.citations.append(citation)
        self._citation_by_chunk[chunk_id] = citation_id
        return citation_id

    def add_block(
        self,
        kind: str,
        title: str,
        text: str,
        citation_ids: list[str] | None = None,
        severity: str = "info",
        meta: dict | None = None,
    ) -> dict | None:
        text = (text or "").strip()
        if not text:
            return None
        citation_ids = [cid for cid in dict.fromkeys(citation_ids or []) if cid]
        key = (kind, title, text, tuple(citation_ids))
        if key in self._block_keys:
            return None
        self._block_keys.add(key)
        block = {
            "kind": kind,
            "title": title,
            "text": text,
            "citation_ids": citation_ids,
            "severity": severity,
        }
        if meta:
            block["meta"] = meta
        self.blocks.append(block)
        return block

    def add_label_fact(
        self,
        chunk_id: str,
        text: str | None = None,
        title_suffix: str | None = None,
    ) -> dict | None:
        chunk = self.kb.chunk_by_id.get(chunk_id)
        if chunk is None:
            return None
        label = self.kb.labels[chunk.drug_id]
        if text is None:
            display_text = chunk.text
            suffix = title_suffix or "说明书原文"
        else:
            display_text = text.strip()
            compact_text = _compact(display_text)
            compact_chunk = _compact(chunk.text)
            if compact_text and compact_text in compact_chunk:
                if compact_text == compact_chunk:
                    display_text = chunk.text
                    suffix = title_suffix or "说明书原文"
                else:
                    suffix = title_suffix or "说明书原文·节选"
            else:
                # Fail closed: never present an assembled or edited string as
                # verbatim label text. The complete source chunk is safe.
                display_text = chunk.text
                suffix = "说明书原文"
        citation_id = self.cite_chunk(chunk_id)
        return self.add_block(
            kind="label_fact",
            title=f"{label.get('generic_name', chunk.drug_id)} · {chunk.section_label}（{suffix}）",
            text=display_text,
            citation_ids=[citation_id],
            severity="info",
            meta={
                "chunk_id": chunk.chunk_id,
                "drug_id": chunk.drug_id,
                "section": chunk.section,
                "section_label": chunk.section_label,
            },
        )

    def add_note(self, title: str, text: str, severity: str = "info") -> dict | None:
        return self.add_block("kb_note", title, text, severity=severity)

    def add_general_reminder(self, text: str, severity: str = "caution") -> dict | None:
        return self.add_block("general_reminder", "通用安全提醒", text, severity=severity)

    def add_seek_care(self, text: str, severity: str = "caution") -> dict | None:
        return self.add_block("seek_care", "需咨询医生或药师", text, severity=severity)

    def add_disclaimer(self) -> None:
        self.add_block(
            "disclaimer",
            "重要说明",
            DISCLAIMER_TEXT,
            severity="info",
        )

    def build(
        self,
        headline: str,
        refused: bool = False,
        suggestions: list[str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict:
        answer: dict[str, Any] = {
            "headline": headline,
            "refused": refused,
            "blocks": self.blocks,
            "citations": self.citations,
            "suggestions": suggestions or [],
        }
        if extra:
            answer.update(extra)
        return answer
