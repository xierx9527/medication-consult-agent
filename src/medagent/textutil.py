"""Pure-stdlib text helpers shared by data extraction, retrieval, and tests."""

from __future__ import annotations

import datetime as dt
import html
import re
import unicodedata
from html.parser import HTMLParser

_BLOCK_TAGS = {
    "p",
    "div",
    "li",
    "ul",
    "ol",
    "tr",
    "table",
    "thead",
    "tbody",
    "section",
    "article",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "blockquote",
    "pre",
}
_SKIP_TAGS = {"script", "style", "noscript", "template"}
_CELL_TAGS = {"td", "th"}
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")


class _LabelHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "br":
            self.parts.append("\n")
        elif tag == "tr":
            self.parts.append("\n")
        elif tag in _CELL_TAGS:
            self.parts.append(" | ")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")
        elif tag == "img":
            self.parts.append(" ")

    def handle_startendtag(self, tag: str, attrs) -> None:  # noqa: ANN001
        tag = tag.lower()
        if tag == "br":
            self.parts.append("\n")
        elif tag == "img":
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            if self.skip_depth:
                self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag in _CELL_TAGS:
            self.parts.append(" ")
        elif tag in _BLOCK_TAGS or tag == "tr":
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)


def html_to_text(value: str | None) -> str:
    """Convert a small fragment of label HTML into readable plain text.

    Paragraphs are preserved as newlines, table rows stay recognisable as
    pipe-separated lines, and script/style blocks are discarded.
    """

    if not value:
        return ""
    parser = _LabelHTMLParser()
    parser.feed(str(value))
    parser.close()
    raw = "".join(parser.parts)
    raw = _ZERO_WIDTH_RE.sub("", raw)
    raw = raw.replace("\xa0", " ").replace("\u3000", " ")
    lines: list[str] = []
    for line in raw.splitlines():
        line = re.sub(r"[ \t\r\f\v]+", " ", line).strip()
        line = re.sub(r"\s*\|\s*", " | ", line).strip(" |")
        if not line:
            continue
        lines.append(line)
    return "\n".join(lines)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(text or "")).strip()


def normalize_key(key: str) -> str:
    """Normalise API field names, which may themselves contain HTML spans."""

    text = html_to_text(key)
    return _ZERO_WIDTH_RE.sub("", re.sub(r"\s+", "", text))


def normalize_for_match(text: str) -> str:
    """Lower-case and strip spacing/punctuation for drug-name comparison."""

    text = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"[\s\-_—–·•,，。；;：:（）()【】\[\]/\\、\"'“”‘’®™]+", "", text)


def clean_product_name(name: str) -> str:
    name = html.unescape(name or "")
    name = re.sub(r"[®™]", "", name)
    name = re.sub(r"\(r\)|（r）", "", name, flags=re.I)
    return normalize_whitespace(name).strip(" _-—:：")


def to_halfwidth(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


_DATE_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")


def parse_date_matches(text: str) -> list[str]:
    values: list[str] = []
    for match in _DATE_RE.finditer(text or ""):
        year, month, day = (int(part) for part in match.groups())
        try:
            value = dt.date(year, month, day).isoformat()
        except ValueError:
            continue
        if value not in values:
            values.append(value)
    return values


def parse_label_dates(raw: str) -> dict:
    """Extract approved, revised, and effective dates from a label date field."""

    raw = normalize_whitespace(raw)
    all_dates = parse_date_matches(raw)
    approved = ""
    revision_dates: list[str] = []

    approved_matches = re.findall(
        r"核准日期[：:]?\s*(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)", raw
    )
    if approved_matches:
        approved_values = parse_date_matches(approved_matches[0])
        approved = approved_values[0] if approved_values else ""
    else:
        for match in re.finditer(
            r"(?:修改日期|修订日期|更新日期)[：:]?\s*(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)",
            raw,
        ):
            revision_dates.extend(parse_date_matches(match.group(1)))

    for match in re.finditer(
        r"(?:修改日期|修订日期|更新日期)[：:]?\s*(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)",
        raw,
    ):
        revision_dates.extend(parse_date_matches(match.group(1)))

    revision_dates = sorted(set(revision_dates))
    if not approved and all_dates:
        approved = all_dates[0]
    effective = revision_dates[-1] if revision_dates else (all_dates[-1] if all_dates else "")
    if not revision_dates and effective:
        revision_dates = [effective]
    return {
        "approved_date": approved,
        "revised_date": effective,
        "revision_dates": revision_dates,
        "effective_version_date": effective,
        "raw": raw,
    }


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*|\n+")


def split_sentences(text: str) -> list[str]:
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text or "") if part and part.strip()]
    return sentences


def sentences_with_keywords(text: str, keywords: list[str], max_sentences: int = 3) -> list[str]:
    hits: list[str] = []
    for sentence in split_sentences(text):
        if any(keyword in sentence for keyword in keywords) and sentence not in hits:
            hits.append(sentence)
        if len(hits) >= max_sentences:
            break
    return hits


def keyword_excerpt(
    text: str, keywords: list[str], max_sentences: int = 3
) -> tuple[str, int]:
    """Return a contiguous, verbatim excerpt covering matching sentences.

    Selected sentences are often not adjacent in the label. Joining them would
    create text that is not a substring of the source chunk, so include every
    sentence between the first and last hit instead.
    """

    hits = sentences_with_keywords(text, keywords, max_sentences=max_sentences)
    if not hits:
        return "", 0
    spans: list[tuple[int, int]] = []
    cursor = 0
    for sentence in hits:
        start = text.find(sentence, cursor)
        if start < 0:
            start = text.find(sentence)
        if start < 0:
            continue
        end = start + len(sentence)
        spans.append((start, end))
        cursor = end
    if not spans:
        return "", 0
    start = min(start for start, _ in spans)
    end = max(end for _, end in spans)
    return text[start:end], len(spans)


def first_nonempty(mapping: dict, *keys: str) -> str:
    for key in keys:
        value = mapping.get(key)
        if value:
            return value
    return ""
