"""Voice-first text sanitizer ensuring clean, concise plain-text TTS output."""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator

_DOT_PLACEHOLDER = "\x00"
_URL_PLACEHOLDER = "\x01URL\x01"

_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>()]+(?:\([^\s<>()]*\)[^\s<>()]*)*")
_MULTI_URL_RE = re.compile(r"\x01URL\x01(?:\s*(?:or|and|/|,)\s*\x01URL\x01)+")
_PREP_URL_RE = re.compile(r"\s*\b(?:at|via|on|from)\s+\x01URL\x01", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_CODE_FENCE_LINE_RE = re.compile(r"^\s*(?:```|~~~)")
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
_INLINE_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")

_STREAM_LINE_PREFIX_HOLD_RE = re.compile(
    r"^\s*(?:\|.*|```.*|~~~.*|[-*_]{1,3}|#{1,6}|>|[-*+•]|\d+[.)]?)$"
)
_STREAM_URL_HOLD_RE = re.compile(
    r"(?:^|[\s(>])((?:https?://|www\.)\S*|https?:?/?/?|http|www\.?)$",
    re.IGNORECASE,
)
_STREAM_LINK_HOLD_RE = re.compile(r"!?\[[^\]]*(?:\](?:\([^)]*)?)?$")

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


def _strip_urls(text: str) -> str:
    cleaned = _IMAGE_RE.sub(r"\1", text)
    cleaned = _LINK_RE.sub(_replace_markdown_link, cleaned)
    cleaned = _URL_RE.sub(_URL_PLACEHOLDER, cleaned)
    cleaned = _MULTI_URL_RE.sub(_URL_PLACEHOLDER, cleaned)
    cleaned = _PREP_URL_RE.sub("", cleaned)
    return cleaned.replace(_URL_PLACEHOLDER, "")


def _clean_markdown_line(
    raw_line: str,
    *,
    strip_line_prefixes: bool = True,
    add_terminal_period: bool = True,
) -> str | None:
    line = raw_line.strip()
    if not line:
        return None
    if _TABLE_SEP_RE.match(line) or _PIPE_ROW_RE.match(line) or _HR_RE.match(line):
        return None

    is_bullet_or_heading = False
    if strip_line_prefixes:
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
        return None
    if add_terminal_period and is_bullet_or_heading and line[-1] not in ".!?।":
        line = f"{line}."
    return line


def sanitize_voice_text(text: str) -> str:
    """Strip Markdown syntax, pipe tables, and raw URLs while preserving full prose."""
    if not text.strip():
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CODE_FENCE_RE.sub(" ", cleaned)
    cleaned = _strip_urls(cleaned)
    processed_lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        cleaned_line = _clean_markdown_line(raw_line, add_terminal_period=False)
        if cleaned_line:
            processed_lines.append(cleaned_line)
    return "\n".join(processed_lines)


def _sanitize_inline_fragment(fragment: str, *, at_line_start: bool) -> str:
    cleaned = _strip_urls(fragment)
    if at_line_start:
        cleaned = _HEADING_RE.sub("", cleaned)
        cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
        cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_ITALIC_RE.sub("", cleaned)
    cleaned = cleaned.replace("|", " ")
    cleaned = _EMPTY_PARENS_RE.sub("", cleaned)
    cleaned = _INLINE_MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned


def _find_stream_holdback_index(buf: str, *, at_line_start: bool) -> int:
    """Return earliest index in buf that might belong to an incomplete URL/Markdown span."""
    if at_line_start and _STREAM_LINE_PREFIX_HOLD_RE.match(buf):
        return 0

    cut = len(buf)

    if url_match := _STREAM_URL_HOLD_RE.search(buf):
        cut = min(cut, url_match.start(1))

    if link_match := _STREAM_LINK_HOLD_RE.search(buf):
        cut = min(cut, link_match.start())

    if buf.count("`") % 2 == 1:
        cut = min(cut, buf.rfind("`"))

    if buf.count("~~") % 2 == 1:
        cut = min(cut, buf.rfind("~~"))

    for marker in ("**", "__"):
        if buf.count(marker) % 2 == 1:
            cut = min(cut, buf.rfind(marker))

    # Guard single trailing emphasis characters split across token chunks.
    stripped_no_double = buf.replace("**", "").replace("__", "")
    for ch in ("*", "_"):
        if stripped_no_double.count(ch) % 2 == 1:
            idx = buf.rfind(ch)
            if idx != -1:
                cut = min(cut, idx)

    if buf.endswith(("!", "\\")):
        cut = min(cut, len(buf) - 1)

    return cut


async def sanitize_voice_stream(chunks: AsyncIterable[str]) -> AsyncIterator[str]:
    """Stream-sanitize LLM chunks for TTS with word-level boundary holdback only."""
    buffer = ""
    at_line_start = True
    in_code_fence = False

    async for raw_chunk in chunks:
        if not raw_chunk:
            continue
        buffer += raw_chunk.replace("\r\n", "\n").replace("\r", "\n")

        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            if _CODE_FENCE_LINE_RE.match(line):
                in_code_fence = not in_code_fence
                at_line_start = True
                continue
            if in_code_fence:
                at_line_start = True
                continue

            stripped_line = line.strip()
            if (
                _TABLE_SEP_RE.match(stripped_line)
                or _PIPE_ROW_RE.match(stripped_line)
                or _HR_RE.match(stripped_line)
            ):
                at_line_start = True
                continue

            cleaned = _sanitize_inline_fragment(
                line, at_line_start=at_line_start
            ).strip()
            at_line_start = True
            if cleaned:
                yield f"{cleaned}\n"

        if in_code_fence or not buffer:
            continue

        cut = _find_stream_holdback_index(buffer, at_line_start=at_line_start)
        if cut > 0:
            emit_part = buffer[:cut]
            buffer = buffer[cut:]
            cleaned_part = _sanitize_inline_fragment(
                emit_part, at_line_start=at_line_start
            )
            at_line_start = False
            if cleaned_part:
                yield cleaned_part

    if buffer and not in_code_fence:
        cleaned_tail = _clean_markdown_line(
            _strip_urls(buffer),
            strip_line_prefixes=at_line_start,
            add_terminal_period=False,
        )
        if cleaned_tail:
            yield cleaned_tail


def format_for_voice(text: str, max_sentences: int = 3) -> str:
    """Strip Markdown/URLs/tables and trim text to concise spoken sentences."""
    if max_sentences <= 0 or not text.strip():
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CODE_FENCE_RE.sub(" ", cleaned)
    cleaned = _strip_urls(cleaned)

    processed_lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = _clean_markdown_line(raw_line, add_terminal_period=True)
        if line:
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
