"""Structure-aware parsing: turn a file into sections (heading path + blocks) before chunking.

The fixed-size splitter sees a document as flat text, so a chunk can start in the middle of one
section and end in the next, and a table becomes a list of loose cells. Here every supported
format is first read into the same small block model (heading, paragraph, table, caption), the
blocks are grouped into sections by heading level, and each section becomes its own Document
whose ``section`` metadata (the heading path, e.g. "2. Methods > 2.1 Goals") is embedded and
indexed together with every chunk cut from it.

Structure is detected in three tiers: declared (Word heading styles, Markdown ``#``), inferred
(numbered headings such as "1.2", "Chương II", "Điều 5" in plain text) and none. When no
plausible structure is found the caller falls back to the plain page-based loader, so a document
without structure is chunked exactly as before.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from llama_index.core.schema import Document

from docqa.images import CaptionService, docx_paragraph_images, format_description

logger = logging.getLogger(__name__)

STRUCTURED_EXTENSIONS = (".docx", ".md", ".txt", ".pdf")  # .pdf: legal texts only
SECTION_SEPARATOR = " > "
PARAGRAPH_SEPARATOR = "\n\n"

# Captions are recognised by their text, whatever style the author used (some templates style
# captions as headings, which would otherwise open bogus sections).
CAPTION_RE = re.compile(
    r"^(hình|bảng|biểu đồ|sơ đồ|figure|fig\.|table|chart)\s*\d+(\.\d+)*\s*[.:\-–]", re.IGNORECASE
)
# "Hình 2 Sơ đồ tổ chức" (no punctuation) is common too; accepted only for short lines that do
# not end like a sentence, so body text such as "Hình 2 cho thấy ... ." is not taken as a caption.
_LOOSE_CAPTION_RE = re.compile(
    r"^(hình|bảng|biểu đồ|sơ đồ|figure|fig\.|table|chart)\s*\d+(\.\d+)*\s+\S", re.IGNORECASE
)
MAX_CAPTION_CHARS = 150
_LIST_ITEM_RE = re.compile(r"^([-*•●▪–]|\d+[.)]|[a-zA-Z][.)])\s+")
_SENTENCE_END = (".", "!", "?", ":", ";", "…")
_WORD_HEADING_RE = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_TABLE_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$")
# Numbered headings in plain text: "2.1 Goals", "Chương II ...", "Điều 5. ..."
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,4})\.?\s+(\S.*)$")
_LEGAL_LEVELS = {"phần": 1, "chương": 2, "mục": 3, "điều": 4}
_LEGAL_HEADING_RE = re.compile(
    r"^(phần|chương|mục|điều)\s+([0-9]+|[ivxlcdm]+)\b[.:]?\s*(.*)$", re.IGNORECASE
)
MAX_HEADING_CHARS = 150

# Vietnamese legal documents: "Phần thứ nhất", "Chương I", "Mục 1", "Điều 34. Tên điều". Official
# files usually format these as bold body text rather than heading styles, and their clauses are
# numbered "1.", "2." (khoản) and "a)", "b)" (điểm), which must stay inside the article.
_ARTICLE_RE = re.compile(r"^điều\s+\d+[a-zđ]?\s*[.:]", re.IGNORECASE)
_LEGAL_STRICT_RE = re.compile(
    r"^(?:(phần)\s+(?:thứ\s+\S+|[0-9]+|[ivxlcdm]+)|(chương)\s+(?:[0-9]+|[ivxlcdm]+)"
    r"|(mục)\s+[0-9]+|(điều)\s+\d+[a-zđ]?\s*[.:])(?=\s|$|[.:])",
    re.IGNORECASE,
)
LEGAL_MIN_ARTICLES = 3
# Article titles can be long ("Điều 105. Sửa đổi, bổ sung điểm a khoản 2a Điều 45 của Luật ..."
# runs past 300 characters); "Điều N." at the start of a paragraph is unambiguous in legal text.
MAX_LEGAL_HEADING_CHARS = 600
MAX_LEGAL_TITLE_CHARS = 400
# Signature block closing a legal text ("CHỦ TỊCH QUỐC HỘI", "TM. CHÍNH PHỦ", "Nơi nhận:").
_SIGNATURE_RE = re.compile(
    r"^(?:(?:PHÓ\s+)?CHỦ TỊCH(?:\s+QUỐC HỘI|\s+NƯỚC)?|TM\.\s|KT\.\s|Nơi nhận\s*:)"
)


def is_legal_text(lines: list[str]) -> bool:
    """True for texts with several "Điều N." article headings (laws, decrees, regulations)."""
    return sum(1 for line in lines if _ARTICLE_RE.match(line.strip())) >= LEGAL_MIN_ARTICLES


def legal_heading_level(line: str) -> int | None:
    """Phần=1, Chương=2, Mục=3, Điều=4 for a legal heading line; clauses are never headings."""
    line = line.strip()
    if len(line) > MAX_LEGAL_HEADING_CHARS:
        return None
    match = _LEGAL_STRICT_RE.match(line)
    if not match:
        return None
    kind = next(g for g in match.groups() if g)
    return _LEGAL_LEVELS[kind.lower()]


def _is_title_line(text: str) -> bool:
    """A chapter title on its own line, e.g. "QUY ĐỊNH CHUNG" (mostly upper case)."""
    letters = [c for c in text if c.isalpha()]
    return (
        bool(letters)
        and len(text) <= MAX_LEGAL_TITLE_CHARS
        and (sum(c.isupper() for c in letters) / len(letters) > 0.8)
    )


def _merge_legal_titles(blocks: list[Block]) -> list[Block]:
    """Join "Chương I" with its title on the next line ("Chương I QUY ĐỊNH CHUNG"), collapse
    line breaks inside headings, and give the closing signature block its own section so it is
    not cited as part of the last article."""
    merged: list[Block] = []
    for block in blocks:
        if block.kind == "heading":
            block.text = " ".join(block.text.split())
        previous = merged[-1] if merged else None
        bare = (
            previous is not None
            and previous.kind == "heading"
            and previous.level < 4
            and _LEGAL_STRICT_RE.fullmatch(previous.text.strip()) is not None
        )
        if bare and block.kind in ("paragraph", "heading") and _is_title_line(block.text):
            previous.text = f"{previous.text} {' '.join(block.text.split())}"
            continue
        cells = (
            [c.strip() for row in block.rows for c in row]
            if block.kind == "table"
            else [block.text.strip()]
        )
        if block.kind in ("paragraph", "table") and any(_SIGNATURE_RE.match(c) for c in cells):
            # Signatures are often laid out in a table; either way they get their own section.
            merged.append(Block("heading", "Phần ký ban hành", level=1))
        merged.append(block)
    return merged


@dataclass
class Block:
    kind: Literal["heading", "paragraph", "table", "caption", "image"]
    text: str = ""  # for images: the generated description
    level: int = 0
    rows: list[list[str]] = field(default_factory=list)
    label: str = ""  # for images: the figure caption, when there is one


@dataclass
class Section:
    path: list[str]
    blocks: list[Block] = field(default_factory=list)
    is_table: bool = False

    @property
    def label(self) -> str:
        return SECTION_SEPARATOR.join(self.path)

    def text(self) -> str:
        return PARAGRAPH_SEPARATOR.join(render_block(b) for b in self.blocks if render_block(b))


# ----------------------------------------------------------------------------- readers
def read_docx(path: Path, captions: CaptionService | None = None) -> list[Block]:
    import docx
    from docx.table import Table

    blocks: list[Block] = []
    budget = captions.new_budget() if captions else None
    for item in docx.Document(str(path)).iter_inner_content():
        if isinstance(item, Table):
            rows = [_row_cells(row) for row in item.rows]
            rows = [r for r in rows if any(r)]
            if rows:
                blocks.append(Block("table", rows=rows))
            continue
        text = item.text.strip()
        if text:
            style = (item.style.name if item.style is not None else "") or ""
            blocks.append(_classify(text, _word_heading_level(item, style), style))
        if captions is not None:
            images = docx_paragraph_images(item)
            if images:
                context = path.name + "\n" + "\n".join(b.text for b in blocks[-3:] if b.text)
                for description in captions.describe_all(images, context, budget):
                    blocks.append(Block("image", description))
    _label_images(blocks)
    return _promote_legal_headings(blocks)


def _promote_legal_headings(blocks: list[Block]) -> list[Block]:
    """Official legal .docx files mark "Chương I" / "Điều 5." with bold text, not heading styles.

    When a document has no usable heading styles but reads as a legal text, its Phần/Chương/
    Mục/Điều lines become headings, and chapter titles on the following line are joined.
    """
    if sum(b.kind == "heading" for b in blocks) >= 2:
        return blocks
    if not is_legal_text([b.text for b in blocks if b.kind == "paragraph"]):
        return blocks
    promoted = []
    for block in blocks:
        level = legal_heading_level(block.text) if block.kind == "paragraph" else None
        promoted.append(Block("heading", block.text, level=level) if level else block)
    return _merge_legal_titles(promoted)


def _label_images(blocks: list[Block]) -> None:
    """Name each figure description after its caption ("Hình 5. ..."), which in Word
    usually follows the picture and sometimes precedes it."""
    for i, block in enumerate(blocks):
        if block.kind != "image":
            continue
        for j in (i + 1, i - 1):
            if 0 <= j < len(blocks) and blocks[j].kind == "caption":
                block.label = blocks[j].text
                break


def _word_heading_level(paragraph, style: str) -> int | None:
    match = _WORD_HEADING_RE.match(style.strip())
    if match:
        return int(match.group(1))
    # Direct outline level (w:outlineLvl is 0-based) also marks a heading.
    levels = paragraph._p.xpath("./w:pPr/w:outlineLvl/@w:val")
    if levels and levels[0].isdigit() and int(levels[0]) < 9:
        return int(levels[0]) + 1
    return None


def _row_cells(row) -> list[str]:
    """Cell texts of a row, keeping a horizontally merged cell once.

    python-docx returns a merged cell once per grid column it spans. Duplicates are recognised by
    the underlying XML element, never by text: two adjacent cells may legitimately both say "Có".
    """
    seen: set[int] = set()
    cells = []
    for cell in row.cells:
        if id(cell._tc) in seen:
            continue
        seen.add(id(cell._tc))
        cells.append(cell.text.strip())
    return cells


def read_markdown(text: str) -> list[Block]:
    blocks: list[Block] = []
    paragraph: list[str] = []
    table: list[list[str]] = []

    def flush() -> None:
        if paragraph:
            blocks.append(_classify(" ".join(paragraph), None, ""))
            paragraph.clear()
        if table:
            blocks.append(Block("table", rows=[row[:] for row in table]))
            table.clear()

    for raw in text.splitlines():
        line = raw.strip()
        heading = _MD_HEADING_RE.match(line)
        if heading:
            flush()
            blocks.append(_classify(heading.group(2), len(heading.group(1)), ""))
        elif line.startswith("|"):
            if paragraph:
                flush()
            if not _MD_TABLE_SEPARATOR_RE.match(line):
                table.append([c.strip() for c in line.strip("|").split("|")])
        elif not line:
            flush()
        else:
            if table:
                flush()
            paragraph.append(line)
    flush()
    return blocks


def read_plain_text(text: str) -> list[Block]:
    """Numbered or legal-style lines become headings, wherever they are.

    Text copied from Word has one paragraph per line and no blank lines, while text extracted
    from PDFs wraps sentences across lines. So every line is checked: headings, list items and
    lines after a finished sentence start a new block; other lines continue the previous one.
    """
    blocks: list[Block] = []
    paragraph: list[str] = []
    lines = text.splitlines()
    # In legal texts only Phần/Chương/Mục/Điều are headings: "1." starts a clause, not a section.
    heading_level = legal_heading_level if is_legal_text(lines) else infer_heading_level

    def flush() -> None:
        if paragraph:
            blocks.append(_classify(" ".join(paragraph), None, ""))
            paragraph.clear()

    for raw in lines:
        line = raw.strip()
        if not line:
            flush()
            continue
        level = heading_level(line)
        if level is not None:
            flush()
            blocks.append(Block("heading", line, level=level))
            continue
        if paragraph and (_LIST_ITEM_RE.match(line) or paragraph[-1].endswith(_SENTENCE_END)):
            flush()
        paragraph.append(line)
    flush()
    return _merge_legal_titles(blocks) if heading_level is legal_heading_level else blocks


def infer_heading_level(line: str) -> int | None:
    """Level of a numbered heading ("2.1 Goals" -> 2, "Điều 5. ..." -> 4), else None."""
    if len(line) > MAX_HEADING_CHARS or line.endswith((".", ",", ";", ":")):
        return None
    legal = _LEGAL_HEADING_RE.match(line)
    if legal:
        return _LEGAL_LEVELS[legal.group(1).lower()]
    numbered = _NUMBERED_HEADING_RE.match(line)
    if numbered and len(numbered.group(2).split()) <= 15:
        return numbered.group(1).count(".") + 1
    return None


def _classify(text: str, heading_level: int | None, style: str) -> Block:
    loose_caption = (
        _LOOSE_CAPTION_RE.match(text)
        and len(text) <= MAX_CAPTION_CHARS
        and not text.endswith((".", "!", "?"))
    )
    if CAPTION_RE.match(text) or loose_caption or style.strip().lower() == "caption":
        return Block("caption", text)
    if heading_level is not None and len(text) <= MAX_HEADING_CHARS:
        return Block("heading", text, level=heading_level)
    return Block("paragraph", text)


# ----------------------------------------------------------------------------- sections
def render_block(block: Block) -> str:
    if block.kind == "table":
        return render_table(block.rows)
    if block.kind == "image":
        return format_description(block.text, block.label or "hình")
    return block.text


def render_table(rows: list[list[str]]) -> str:
    """One line per data row as "header: value" pairs, so every cell keeps its row and column.

    A flat dump ("Chatbase", "Không", "Hạn chế") loses which value belongs to which product;
    "Tiêu chí: Đa mô hình LLM; Chatbase: Hạn chế (1 model/bot)" does not, and rows can be
    split between chunks without losing the header.
    """
    width = max(len(r) for r in rows)
    if len(rows) < 2 or width < 2:
        return PARAGRAPH_SEPARATOR.join(" | ".join(c for c in r if c) for r in rows)
    header = rows[0]
    lines = []
    for row in rows[1:]:
        pairs = []
        for i, value in enumerate(row):
            if not value:
                continue
            name = header[i] if i < len(header) and header[i] and header[i] != value else ""
            pairs.append(f"{name}: {value}" if name else value)
        if pairs:
            lines.append("; ".join(pairs))
    return PARAGRAPH_SEPARATOR.join(lines)


def build_sections(blocks: list[Block]) -> list[Section] | None:
    """Group blocks under their heading path. Returns None when the structure is not plausible."""
    blocks = _demote_document_title(blocks)
    headings = [b for b in blocks if b.kind == "heading"]
    content = [b for b in blocks if b.kind in ("paragraph", "table", "image")]
    if len(headings) < 2 or len(headings) > 2 * max(len(content), 1):
        # No structure, or "headings" everywhere (e.g. bold lines misread as titles). One heading
        # per paragraph (FAQ-style documents) is still a plausible structure.
        return None

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    current = Section(path=[])
    pending_caption: Block | None = None

    def close() -> None:
        nonlocal current
        if current.blocks:
            sections.append(current)
        current = Section(path=[title for _, title in stack])

    for block in blocks:
        if block.kind == "heading":
            close()
            while stack and stack[-1][0] >= block.level:
                stack.pop()
            stack.append((block.level, block.text))
            current = Section(path=[title for _, title in stack])
        elif block.kind == "caption":
            pending_caption = block
            current.blocks.append(block)
        elif block.kind == "table":
            # A table is its own section, titled by its caption when it has one, so its chunks
            # never mix with prose and always carry the table name.
            caption = pending_caption.text if pending_caption else None
            if caption and current.blocks and current.blocks[-1] is pending_caption:
                current.blocks.pop()
            close()
            path = current.path + ([caption] if caption else [])
            sections.append(Section(path=path, blocks=[block], is_table=bool(caption)))
            pending_caption = None
        else:
            pending_caption = None
            current.blocks.append(block)
    close()
    return sections


def _demote_document_title(blocks: list[Block]) -> list[Block]:
    """A lone top-level heading that opens the document is its title, not a section.

    Kept in the path it would be repeated in every chunk's breadcrumb, where its generic words
    ("company", "policy") add BM25 noise; the file name already identifies the document.
    """
    headings = [b for b in blocks if b.kind == "heading"]
    if len(headings) < 2:
        return blocks
    top = min(h.level for h in headings)
    first = headings[0]
    if first.level != top or sum(h.level == top for h in headings) != 1:
        return blocks
    return [Block("paragraph", b.text) if b is first else b for b in blocks]


def merge_short_sections(sections: list[Section], min_chars: int) -> list[list[Section]]:
    """Group a short prose section (often a parent's intro line) with the following sections.

    Captioned tables always stay on their own; short uncaptioned tables (cover pages, signature
    boxes) are merged like prose so they do not become tiny chunks that BM25 over-scores.
    Legal articles ("Điều N.") also stay on their own, however short: a chunk that mixes two
    articles cannot be cited precisely.
    """
    groups: list[list[Section]] = []
    current: list[Section] = []
    for section in sections:
        if section.path and _ARTICLE_RE.match(section.path[-1]):
            if current:
                groups.append(current)
                current = []
            groups.append([section])
            continue
        if section.is_table:
            if current:
                groups.append(current)
                current = []
            groups.append([section])
            continue
        current.append(section)
        if sum(len(s.text()) for s in current) >= min_chars:
            groups.append(current)
            current = []
    if current:
        if groups and not groups[-1][0].is_table:
            groups[-1].extend(current)
        else:
            groups.append(current)
    return groups


def _group_label(group: list[Section]) -> str:
    labels = list(dict.fromkeys(s.label for s in group if s.label))
    if not labels:
        return ""
    if len(labels) == 1:
        return labels[0]
    # Shared prefix once, then the distinct leaf titles: "1. Overview > 1.1 A; 1.1.1 B".
    paths = [s.path for s in group if s.path]
    prefix: list[str] = []
    for parts in zip(*paths, strict=False):
        if len(set(parts)) != 1:
            break
        prefix.append(parts[0])
    leaves = list(dict.fromkeys(SECTION_SEPARATOR.join(p[len(prefix) :]) for p in paths))
    leaves = [leaf for leaf in leaves if leaf]
    label = SECTION_SEPARATOR.join(prefix)
    if leaves:
        label = (label + SECTION_SEPARATOR if label else "") + "; ".join(leaves)
    return label[:300]


# ----------------------------------------------------------------------------- entry point
def read_legal_pdf(path: Path) -> list[Block]:
    """Structure for PDFs that are legal texts; other PDFs keep page-based splitting.

    A PDF has no heading markup and wraps lines, so generic numbered-heading inference would take
    wrapped clauses ("1. Nhà nước thu hồi đất trong các trường hợp") for headings. Legal texts
    have unambiguous article headings, so only they are parsed structurally; for any other PDF
    no blocks are returned and the page-based loader is used.
    """
    from pypdf import PdfReader

    text = "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    if not is_legal_text(text.splitlines()):
        return []
    return read_plain_text(text)


def read_blocks(path: Path, captions: CaptionService | None = None) -> list[Block]:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return read_docx(path, captions)
    if suffix == ".pdf":
        return read_legal_pdf(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return read_markdown(text) if suffix == ".md" else read_plain_text(text)


# ----------------------------------------------------------------------------- legal clauses
# Inside an article: clauses (khoản) "1.", "2a." and points (điểm) "a)", "đ)", "a1)".
_CLAUSE_RE = re.compile(r"^(\d+[a-zđ]?)\.\s")
_POINT_RE = re.compile(r"^([a-zđ]\d?)\)\s")
# Text budget of one legal unit: leaves room in a 512-token chunk for the heading path.
LEGAL_UNIT_TOKENS = 380


@dataclass
class _Clause:
    number: str | None  # None for points that hang directly off the article
    lead: list[str] = field(default_factory=list)  # "1. Xây dựng trụ sở ..., bao gồm:" (+ notes)
    points: list[tuple[str, str]] = field(default_factory=list)  # ("a", "a) Xây dựng ...")

    def text(self) -> str:
        return PARAGRAPH_SEPARATOR.join(self.lead + [p for _, p in self.points])


def _parse_clauses(paragraphs: list[str]) -> tuple[list[str], list[_Clause]]:
    """Split an article's paragraphs into its lead-in and its clauses with their points."""
    intro: list[str] = []
    clauses: list[_Clause] = []
    for text in paragraphs:
        clause, point = _CLAUSE_RE.match(text), _POINT_RE.match(text)
        if clause:
            clauses.append(_Clause(clause.group(1), [text]))
        elif point:
            if not clauses:
                clauses.append(_Clause(None))
            clauses[-1].points.append((point.group(1), text))
        elif clauses and clauses[-1].points:  # continuation of the last point
            label, previous = clauses[-1].points[-1]
            clauses[-1].points[-1] = (label, previous + PARAGRAPH_SEPARATOR + text)
        elif clauses:
            clauses[-1].lead.append(text)
        else:
            intro.append(text)
    return intro, clauses


def legal_units(paragraphs: list[str], budget: int = LEGAL_UNIT_TOKENS) -> list[tuple[str, str]]:
    """Pack an article into (label, text) units along its clause and point boundaries.

    Whole clauses are packed together up to ``budget`` tokens and never cut. A clause longer
    than that is split into groups of points, each repeating the clause's lead-in so it keeps
    its context ("1. Xây dựng trụ sở cơ quan, ..., bao gồm:"). Labels name what a unit covers:
    "Khoản 2", "Khoản 2–4", "Khoản 1 (điểm a–e)". A short article stays a single unit.
    """
    from llama_index.core.utils import get_tokenizer

    tokenize = get_tokenizer()

    def size(text: str) -> int:
        return len(tokenize(text))

    whole = PARAGRAPH_SEPARATOR.join(paragraphs)
    intro, clauses = _parse_clauses(paragraphs)
    if size(whole) <= budget or not clauses:
        return [("", whole)]

    units: list[tuple[str, str]] = []
    pending: list[str] = list(intro)
    numbers: list[str] = []

    def label(nums: list[str]) -> str:
        nums = [n for n in nums if n]
        if not nums:
            return ""
        return f"Khoản {nums[0]}" if len(nums) == 1 else f"Khoản {nums[0]}–{nums[-1]}"

    def flush() -> None:
        if pending:
            units.append((label(numbers), PARAGRAPH_SEPARATOR.join(pending)))
        pending.clear()
        numbers.clear()

    for clause in clauses:
        text = clause.text()
        if size(text) <= budget:
            if pending and size(PARAGRAPH_SEPARATOR.join([*pending, text])) > budget:
                flush()
            pending.append(text)
            numbers.append(clause.number or "")
            continue
        # A long clause: emit what is pending, then groups of points under the clause's lead.
        flush()
        lead = PARAGRAPH_SEPARATOR.join(clause.lead)
        if not clause.points:
            units.append((label([clause.number or ""]), text))  # the splitter cuts it later
            continue
        group: list[tuple[str, str]] = []
        for point in clause.points:
            candidate = PARAGRAPH_SEPARATOR.join([lead] + [p for _, p in group] + [point[1]])
            if group and size(candidate) > budget:
                units.append(_point_unit(clause.number, lead, group))
                group = []
            group.append(point)
        if group:
            units.append(_point_unit(clause.number, lead, group))
    flush()
    return units


def _point_unit(number: str | None, lead: str, points: list[tuple[str, str]]) -> tuple[str, str]:
    """A group of points under its clause's lead-in, labelled "Khoản 1 (điểm a–e)"."""
    body = PARAGRAPH_SEPARATOR.join(([lead] if lead else []) + [p for _, p in points])
    first, last = points[0][0], points[-1][0]
    span = f"điểm {first}" if first == last else f"điểm {first}–{last}"
    return (f"Khoản {number} ({span})" if number else span.capitalize()), body


def _token_count(text: str) -> int:
    from llama_index.core.utils import get_tokenizer

    return len(get_tokenizer()(text))


def _is_article(section: Section) -> bool:
    return bool(section.path) and bool(_ARTICLE_RE.match(section.path[-1]))


def structured_documents(
    path: Path,
    source: str,
    min_chars: int,
    excluded_embed: list[str],
    excluded_llm: list[str],
    captions: CaptionService | None = None,
    chunk_tokens: int = 512,
) -> list[Document] | None:
    """One Document per (merged) section, or None when the file has no usable structure.

    Legal articles longer than one chunk become one Document per group of clauses or points,
    labelled down to the clause: "Chương V … > Điều 34. … > Khoản 1 (điểm a–e)". The text
    budget of each unit is the chunk size minus the heading path embedded with it, so a unit is
    never cut again by the sentence splitter unless a single point is itself too long.
    """
    if path.suffix.lower() not in STRUCTURED_EXTENSIONS:
        return None
    sections = build_sections(read_blocks(path, captions))
    if not sections:
        return None

    def make(part: int, text: str, label: str) -> Document:
        metadata = {"file_name": path.name, "source": source}
        if label:
            metadata["section"] = label
        return Document(
            id_=f"{source}::{part}",
            text=text,
            metadata=metadata,
            excluded_embed_metadata_keys=list(excluded_embed),
            excluded_llm_metadata_keys=list(excluded_llm),
        )

    documents: list[Document] = []
    for group in merge_short_sections(sections, min_chars):
        if len(group) == 1 and _is_article(group[0]):
            article = group[0]
            paragraphs = [render_block(b) for b in article.blocks if render_block(b)]
            header = f"file_name: {path.name}\nsection: {article.label} > Khoản 99 (điểm a–z)\n\n"
            budget = max(chunk_tokens - _token_count(header) - 24, chunk_tokens // 3)
            for unit_label, text in legal_units(paragraphs, budget):
                label = article.label + (SECTION_SEPARATOR + unit_label if unit_label else "")
                if text.strip():
                    documents.append(make(len(documents), text, label))
            continue
        text = PARAGRAPH_SEPARATOR.join(s.text() for s in group if s.text())
        if text.strip():
            documents.append(make(len(documents), text, _group_label(group)))
    logger.info("%s: %d sections -> %d parts", source, len(sections), len(documents))
    return documents or None
