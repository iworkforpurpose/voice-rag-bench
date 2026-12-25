"""Table-preserving Markdown parser and chunker for domain knowledge packs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from rag_core.models import Chunk, DocumentMeta

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_CONTEXT_HEADER_RE = re.compile(
    r"^\[Document:\s*.*?\s*\|\s*Section:\s*.*?\s*\|\s*Year:\s*\d+\]\s*"
)


@dataclass(frozen=True, slots=True)
class _AtomicBlock:
    text: str
    is_table: bool


def parse_markdown_document(path: Path) -> tuple[DocumentMeta, str]:
    """Parse YAML frontmatter and Markdown body from a single file."""
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    lines = raw.split("\n")
    if not lines or lines[0].strip() != "---":
        raise ValueError(
            f"{path.name}: missing opening YAML frontmatter delimiter '---'"
        )

    closing_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_idx = idx
            break

    if closing_idx is None:
        raise ValueError(
            f"{path.name}: missing closing YAML frontmatter delimiter '---'"
        )

    frontmatter_raw = "\n".join(lines[1:closing_idx])
    loaded = yaml.safe_load(frontmatter_raw)
    if not isinstance(loaded, dict):
        raise ValueError(f"{path.name}: YAML frontmatter must deserialize to a mapping")

    meta = DocumentMeta.model_validate(loaded)
    body = "\n".join(lines[closing_idx + 1 :]).strip()
    return meta, body


def _is_table_header(lines: list[str], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    cur = lines[idx].strip()
    nxt = lines[idx + 1].strip()
    return cur.startswith("|") and cur.endswith("|") and bool(_TABLE_SEP_RE.match(nxt))


def _split_into_sections(body: str, fallback_heading: str) -> list[tuple[str, str]]:
    """Split Markdown body by ## and ### headings while respecting code fences."""
    lines = body.split("\n")
    sections: list[tuple[str, str]] = []

    h1_heading = fallback_heading
    current_h2: str | None = None
    current_heading = fallback_heading
    buf: list[str] = []
    in_fence = False
    fence_marker = ""

    def flush() -> None:
        content = "\n".join(buf).strip()
        if content:
            sections.append((current_heading, content))
        buf.clear()

    for line in lines:
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif line.strip().startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            buf.append(line)
            continue

        if not in_fence:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                if level == 1:
                    flush()
                    h1_heading = title
                    current_h2 = None
                    current_heading = h1_heading
                    continue
                if level == 2:
                    flush()
                    current_h2 = title
                    current_heading = title
                    continue
                if level == 3:
                    flush()
                    current_heading = f"{current_h2} > {title}" if current_h2 else title
                    continue

        buf.append(line)

    flush()
    return sections


def _split_section_into_atomic_blocks(section_text: str) -> list[_AtomicBlock]:
    """Segment a section into prose/code blocks and indivisible Markdown tables."""
    lines = section_text.split("\n")
    blocks: list[_AtomicBlock] = []
    buf: list[str] = []
    idx = 0
    in_fence = False
    fence_marker = ""

    def flush_prose() -> None:
        text = "\n".join(buf).strip()
        if text:
            blocks.append(_AtomicBlock(text=text, is_table=False))
        buf.clear()

    while idx < len(lines):
        line = lines[idx]
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif line.strip().startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            buf.append(line)
            idx += 1
            continue

        if not in_fence and _is_table_header(lines, idx):
            flush_prose()
            table_lines = [lines[idx].strip(), lines[idx + 1].strip()]
            idx += 2
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                table_lines.append(lines[idx].strip())
                idx += 1
            blocks.append(_AtomicBlock(text="\n".join(table_lines), is_table=True))
            continue

        if not in_fence and not line.strip():
            flush_prose()
            idx += 1
            continue

        buf.append(line)
        idx += 1

    flush_prose()
    return blocks


def format_chunk_header(title: str, heading: str, effective_year: int) -> str:
    """Build the standardized context prefix prepended to every indexed chunk."""
    return f"[Document: {title} | Section: {heading} | Year: {effective_year}]"


def strip_chunk_header(text: str) -> str:
    """Remove the prepended context header when extracting display snippets."""
    return _CONTEXT_HEADER_RE.sub("", text, count=1).strip()


def chunk_markdown_document(
    meta: DocumentMeta,
    body: str,
    *,
    max_chunk_chars: int = 2400,
) -> list[Chunk]:
    """Chunk a single parsed Markdown document while never splitting tables mid-row."""
    if max_chunk_chars <= 0:
        raise ValueError("max_chunk_chars must be positive")

    sections = _split_into_sections(body, fallback_heading=meta.title)
    if not sections:
        return []

    chunks: list[Chunk] = []
    chunk_idx = 0

    for heading, section_body in sections:
        blocks = _split_section_into_atomic_blocks(section_body)
        if not blocks:
            continue

        header = format_chunk_header(meta.title, heading, meta.effective_year)
        current_blocks: list[_AtomicBlock] = []
        current_len = len(header)

        def emit(
            selected: list[_AtomicBlock],
            section_heading: str = heading,
            context_header: str = header,
        ) -> None:
            nonlocal chunk_idx
            body_text = "\n\n".join(block.text for block in selected)
            full_text = f"{context_header}\n\n{body_text}"
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.doc_id}::chunk_{chunk_idx:03d}",
                    doc_id=meta.doc_id,
                    section_heading=section_heading,
                    text=full_text,
                    has_table=any(block.is_table for block in selected),
                    meta=meta,
                )
            )
            chunk_idx += 1

        for block in blocks:
            addition_len = len(block.text) + 2
            if current_blocks and current_len + addition_len > max_chunk_chars:
                emit(current_blocks)
                current_blocks = [block]
                current_len = len(header) + len(block.text) + 2
            else:
                current_blocks.append(block)
                current_len += addition_len

        if current_blocks:
            emit(current_blocks)

    return chunks


def load_and_chunk_pack(
    pack_dir: Path,
    *,
    max_chunk_chars: int = 2400,
) -> list[Chunk]:
    """Load and chunk every Markdown file in a knowledge pack directory."""
    if not pack_dir.is_dir():
        raise FileNotFoundError(f"Knowledge pack directory not found: {pack_dir}")

    md_files = sorted(pack_dir.glob("*.md"))
    if not md_files:
        raise ValueError(f"No Markdown files found in knowledge pack: {pack_dir}")

    seen_doc_ids: set[str] = set()
    all_chunks: list[Chunk] = []

    for path in md_files:
        meta, body = parse_markdown_document(path)
        if meta.doc_id in seen_doc_ids:
            raise ValueError(f"Duplicate doc_id {meta.doc_id!r} in {path.name}")
        seen_doc_ids.add(meta.doc_id)
        all_chunks.extend(
            chunk_markdown_document(meta, body, max_chunk_chars=max_chunk_chars)
        )

    return all_chunks
