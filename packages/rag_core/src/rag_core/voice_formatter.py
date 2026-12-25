"""Voice-first text sanitizer ensuring clean, concise plain-text TTS output."""

from __future__ import annotations

import re

_DOT_PLACEHOLDER = "\x00"
_URL_PLACEHOLDER = "\x01URL\x01"

_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>()]+(?:\([^\s<>()]*\)[^\s<>()]*)*")
_MULTI_URL_RE = re.compile(r"\x01URL\x01(?:\s*(?:or|and|/|,)\s*\x01URL\x01)+")
_PREP_URL_RE = re.compile(r"\s*\b(?:at|via|on|from)\s+\x01URL\x01", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_PIPE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
_BLOCKQUOTE_RE = re.compile(r"^\s{0,3}>\s?")
_HR_RE = re.compile(r"^\s*[-*_]{3,}\s*$")
_BULLET_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_BOLD_ITALIC_RE = re.compile(r"(\*\*|__|\*|_|~~)")
_EMPTY_PARENS_RE = re.compile(r"\(\s*\)")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")

_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_ABBREV_RE = re.compile(
    r"\b(dr|mr|mrs|ms|prof|sr|jr|st|vs|etc|approx|min|max|yr|yrs|mo|no|dept|fig|inc|ltd|pty|est|ref|govt|univ|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.",
    re.IGNORECASE,
)
_DOTTED_PAIR_RE = re.compile(r"\b([a-zA-Z])\.([a-zA-Z])\.")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


def _replace_markdown_link(match: re.Match[str]) -> str:
    label = match.group(1).strip()
    if _URL_RE.fullmatch(label):
        return ""
    return label


def _protect_abbreviations(text: str) -> str:
    protected = _DECIMAL_DOT_RE.sub(_DOT_PLACEHOLDER, text)
    protected = _ABBREV_RE.sub(
        lambda m: f"{m.group(1)}{_DOT_PLACEHOLDER}",
        protected,
    )
    # Handle repeated dotted initials such as e.g., i.e., U.S., A.I.
    previous = None
    while previous != protected:
        previous = protected
        protected = _DOTTED_PAIR_RE.sub(
            lambda m: f"{m.group(1)}{_DOT_PLACEHOLDER}{m.group(2)}{_DOT_PLACEHOLDER}",
            protected,
        )
    return protected


def format_for_voice(text: str, max_sentences: int = 3) -> str:
    """Strip Markdown/URLs/tables and trim text to concise spoken sentences."""
    if max_sentences <= 0 or not text.strip():
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CODE_FENCE_RE.sub(" ", cleaned)
    cleaned = _IMAGE_RE.sub(r"\1", cleaned)
    cleaned = _LINK_RE.sub(_replace_markdown_link, cleaned)
    cleaned = _URL_RE.sub(_URL_PLACEHOLDER, cleaned)
    cleaned = _MULTI_URL_RE.sub(_URL_PLACEHOLDER, cleaned)
    cleaned = _PREP_URL_RE.sub("", cleaned)
    cleaned = cleaned.replace(_URL_PLACEHOLDER, "")

    processed_lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if _TABLE_SEP_RE.match(line) or _PIPE_ROW_RE.match(line) or _HR_RE.match(line):
            continue

        is_bullet_or_heading = bool(_HEADING_RE.match(line) or _BULLET_RE.match(line))
        line = _HEADING_RE.sub("", line)
        line = _BLOCKQUOTE_RE.sub("", line)
        line = _BULLET_RE.sub("", line)
        line = _INLINE_CODE_RE.sub(r"\1", line)
        line = _BOLD_ITALIC_RE.sub("", line)
        line = line.replace("|", " ")
        line = _EMPTY_PARENS_RE.sub("", line)
        line = _MULTI_SPACE_RE.sub(" ", line).strip()
        line = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)

        if not line:
            continue
        if is_bullet_or_heading and line[-1] not in ".!?।":
            line = f"{line}."
        processed_lines.append(line)

    if not processed_lines:
        return ""

    joined = " ".join(processed_lines)
    joined = _MULTI_SPACE_RE.sub(" ", joined).strip()
    joined = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", joined)

    protected = _protect_abbreviations(joined)
    raw_sentences = [
        part.replace(_DOT_PLACEHOLDER, ".").strip()
        for part in _SENTENCE_SPLIT_RE.split(protected)
        if part.strip()
    ]
    if not raw_sentences:
        return ""

    return " ".join(raw_sentences[:max_sentences]).strip()
