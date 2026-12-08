"""Vietnamese legal references: parse section labels and questions, match chunks exactly.

Structure-aware chunking labels every chunk of a legal text with its path, e.g.
"Chương VIII … > Điều 63. Đăng ký lần đầu và đăng ký biến động > Khoản 2 (điểm a–d)". This
module turns such labels into fields (chapter, article, clauses, points) for citations and
source cards, recognises references in questions ("khoản 2 điều 63", "điểm a khoản 1 Điều 34",
"Chương VIII") and decides whether a chunk is part of what was referenced, so that a question
naming an article is answered from that article rather than from whatever ranks highest.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Points (điểm) follow the Vietnamese alphabet without f, j, w, z.
POINT_LETTERS = ["a", "b", "c", "d", "đ", "e", "g", "h", "i", "k", "l", "m", "n", "o", "p",
                 "q", "r", "s", "t", "u", "v", "x", "y"]  # fmt: skip
_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
_DASH = r"[–\-]"


def roman_to_int(value: str) -> int | None:
    value = value.lower()
    if value.isdigit():
        return int(value)
    if not value or any(c not in _ROMAN for c in value):
        return None
    total = 0
    for i, c in enumerate(value):
        n = _ROMAN[c]
        total += -n if i + 1 < len(value) and _ROMAN[value[i + 1]] > n else n
    return total


def _expand_points(first: str, last: str | None) -> list[str]:
    if last is None or first not in POINT_LETTERS or last not in POINT_LETTERS:
        return [first]
    a, b = POINT_LETTERS.index(first), POINT_LETTERS.index(last)
    return POINT_LETTERS[a : b + 1] if a <= b else [first]


# ----------------------------------------------------------------------------- section labels
@dataclass
class LegalSection:
    """What one chunk covers, parsed from its heading path."""

    chapter: str = ""  # "Chương VIII"
    chapter_title: str = ""
    group: str = ""  # "Mục 2 GIÁ ĐẤT"
    article: int | None = None
    article_title: str = ""  # "Đăng ký lần đầu và đăng ký biến động"
    clauses: list[str] = field(default_factory=list)  # ["2"] or ["2", "3", "4"]; [] = whole article
    points: list[str] = field(default_factory=list)  # ["a", "b", "c", "d"]; [] = whole clause
    unit: str = ""  # the original unit label, e.g. "Khoản 2 (điểm a–d)"

    @property
    def is_legal(self) -> bool:
        return self.article is not None

    def citation(self, point: str | None = None) -> str:
        """Human citation: "Điều 63, Khoản 2, Điểm a"."""
        if self.article is None:
            return ""
        parts = [f"Điều {self.article}"]
        if len(self.clauses) == 1:
            parts.append(f"Khoản {self.clauses[0]}")
        elif self.clauses:
            parts.append(f"Khoản {self.clauses[0]}–{self.clauses[-1]}")
        if point:
            parts.append(f"Điểm {point}")
        elif self.points and len(self.points) == 1:
            parts.append(f"Điểm {self.points[0]}")
        return ", ".join(parts)


_ARTICLE_PART_RE = re.compile(r"^Điều\s+(\d+)[a-zđ]?\s*[.:]\s*(.*)$", re.IGNORECASE)
_CHAPTER_PART_RE = re.compile(r"^(Chương\s+[IVXLC\d]+)\s*(.*)$", re.IGNORECASE)
_UNIT_RE = re.compile(
    rf"^(?:Khoản\s+(\d+[a-zđ]?)(?:\s*{_DASH}\s*(\d+[a-zđ]?))?)?\s*"
    rf"(?:\(?\s*điểm\s+([a-zđ])(?:\s*{_DASH}\s*([a-zđ]))?\s*\)?)?$",
    re.IGNORECASE,
)


def parse_section(label: str | None) -> LegalSection:
    result = LegalSection()
    if not label:
        return result
    for part in (p.strip() for p in label.split(" > ")):
        if match := _CHAPTER_PART_RE.match(part):
            result.chapter, result.chapter_title = match.group(1), match.group(2).strip()
        elif part.lower().startswith("mục "):
            result.group = part
        elif match := _ARTICLE_PART_RE.match(part):
            result.article, result.article_title = int(match.group(1)), match.group(2).strip()
        elif result.article is not None and (match := _UNIT_RE.match(part)) and part:
            first, last, p_first, p_last = match.groups()
            if first:
                if last and first.isdigit() and last.isdigit():
                    result.clauses = [str(n) for n in range(int(first), int(last) + 1)]
                else:
                    result.clauses = [first]
            if p_first:
                result.points = _expand_points(p_first.lower(), p_last.lower() if p_last else None)
            result.unit = part
    return result


def source_fields(label: str | None) -> dict:
    """Fields for API sources and UI cards; empty for non-legal documents."""
    section = parse_section(label)
    if not section.is_legal:
        return {}
    return {
        "article": section.article,
        "article_title": section.article_title,
        "chapter": section.chapter,
        "clauses": section.clauses,
        "points": section.points,
        "citation": section.citation(),
    }


# "[2]", "[2:a]" (point of the source's clause), "[2:3]" (clause 3), "[2:1.a]" (point a, clause 1).
_CITE_TAIL = r"(?::\s*(?:\d+[a-zđ]?(?:\.\s*[a-zđ]\d?)?|[a-zđ]\d?))?"
_CITATION_RUN_RE = re.compile(r"(?:\[\d{1,2}" + _CITE_TAIL + r"\])+")
_ONE_CITATION_RE = re.compile(
    r"\[(\d{1,2})(?::\s*(?:(\d+[a-zđ]?)(?:\.\s*([a-zđ]\d?))?|([a-zđ]\d?)))?\]"
)


def cited_units(answer: str, source_id: int) -> list[tuple[str | None, str | None]]:
    """Return the distinct clauses and points cited within a numbered source."""
    units = dict.fromkeys(
        (clause, clause_point or point)
        for number, clause, clause_point, point in _ONE_CITATION_RE.findall(answer)
        if int(number) == source_id and (clause or point)
    )
    return [(clause or None, point or None) for clause, point in units]


def render_citations(answer: str, sources: list[dict], template: str = "[{}]") -> str:
    """Replace "[2]", "[2:a]", "[2:3]", "[2:1.a]" with legal citations ("Điều 70, Khoản 1, Điểm a").

    ``sources`` are API source dicts; citations to non-legal sources are left as they are.
    Consecutive citations that resolve to the same label ("[1][2]" from one clause split in two
    chunks) are shown once.
    """
    by_id = {s.get("id"): s for s in sources}

    def label(match: re.Match) -> str:
        source = by_id.get(int(match.group(1)))
        if not source or not source.get("citation"):
            return match.group(0)
        clause, clause_point, point = match.group(2), match.group(3), match.group(4)
        if clause and source.get("article") is not None:
            text = f"Điều {source['article']}, Khoản {clause}"
            point = clause_point
        else:
            text = source["citation"]
        if point and "Điểm" not in text:
            text += f", Điểm {point}"
        return template.format(text)

    def run(match: re.Match) -> str:
        labels = [label(m) for m in _ONE_CITATION_RE.finditer(match.group(0))]
        return " ".join(dict.fromkeys(labels)) if any(" " in x for x in labels) else "".join(labels)

    return _CITATION_RUN_RE.sub(run, answer)


def article_label(label: str | None) -> str | None:
    """The heading path down to the article: "Chương V … > Điều 34. …" (clause part removed)."""
    if not label:
        return label
    parts = label.split(" > ")
    for i, part in enumerate(parts):
        if _ARTICLE_PART_RE.match(part.strip()):
            return " > ".join(parts[: i + 1])
    return label


def describe_units(units: list[str], point: str | None = None) -> str:
    """Compact description of what a source covers.

    ["Khoản 1 (điểm a)", "Khoản 1 (điểm b–c)", "Khoản 3"] -> "Khoản 1 (điểm a, b, c) · Khoản 3".
    With ``point`` (asked in the question) and a single clause: "Khoản 2 · Điểm d".
    """
    clauses: dict[str, list[str]] = {}
    for unit in units:
        section = parse_section("Điều 1. x > " + unit) if unit else LegalSection()
        if not section.clauses:
            if unit:
                clauses.setdefault(unit, [])
            continue
        key = section.clauses[0] if len(section.clauses) == 1 else unit.split(" (")[0]
        points = clauses.setdefault(key if key.startswith("Khoản") else f"Khoản {key}", [])
        points.extend(p for p in section.points if p not in points)
    if point and len(clauses) == 1:
        return f"{next(iter(clauses))} · Điểm {point}"
    return " · ".join(
        f"{name} (điểm {', '.join(points)})" if points else name for name, points in clauses.items()
    )


# ----------------------------------------------------------------------------- question references
@dataclass
class LegalReference:
    article: int | None = None
    clause: str | None = None
    point: str | None = None
    chapter: int | None = None


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


_REF_PATTERNS = [
    # điểm a khoản 1 điều 34 / điểm a, khoản 1 của điều 34
    re.compile(
        r"điểm\s+([a-zđ])\b[\s,]*(?:của\s+)?khoản\s+(\d+[a-zđ]?)\b[\s,]*(?:của\s+)?điều\s+(\d+)"
    ),
    # khoản 2 điều 63 / khoản 2 của điều 63
    re.compile(r"()khoản\s+(\d+[a-zđ]?)\b[\s,]*(?:của\s+)?điều\s+(\d+)"),
]
_ARTICLE_FIRST_RE = re.compile(
    r"điều\s+(\d+)\b(?:[\s,]*khoản\s+(\d+[a-zđ]?)\b)?(?:[\s,]*điểm\s+([a-zđ])\b)?"
)
_CHAPTER_RE = re.compile(r"chương\s+([ivxlc]+|\d+)\b")


def find_references(question: str) -> list[LegalReference]:
    """References named in a question, e.g. "Điều 63 khoản 2" -> article 63, clause 2."""
    text = _normalize(question)
    refs: list[LegalReference] = []
    taken: list[tuple[int, int]] = []

    def overlaps(span: tuple[int, int]) -> bool:
        return any(s < span[1] and span[0] < e for s, e in taken)

    for pattern in _REF_PATTERNS:  # most specific first; later patterns skip matched text
        for m in pattern.finditer(text):
            if overlaps(m.span()):
                continue
            point, clause, article = m.groups()
            refs.append(LegalReference(int(article), clause, point or None))
            taken.append(m.span())
    for m in _ARTICLE_FIRST_RE.finditer(text):
        if overlaps(m.span()):
            continue
        article, clause, point = m.groups()
        refs.append(LegalReference(int(article), clause, point))
    for m in _CHAPTER_RE.finditer(text):
        number = roman_to_int(m.group(1))
        if number:
            refs.append(LegalReference(chapter=number))
    return refs


def specificity(label: str | None, ref: LegalReference) -> int:
    """How precisely a matching chunk is labelled for the reference (higher is more precise).

    An article split into clauses can have a chunk labelled with the article only (its lead-in
    sentence). It matches "khoản 2" like a whole-article chunk would, so callers keep only the
    most specific matches: labelled clause chunks beat it when they exist.
    """
    section = parse_section(label)
    return int(bool(ref.clause and section.clauses)) + int(bool(ref.point and section.points))


def matches(label: str | None, ref: LegalReference) -> bool:
    """Whether a chunk with this section label is part of the referenced text."""
    section = parse_section(label)
    if ref.chapter is not None:
        if not section.chapter or roman_to_int(section.chapter.split()[-1]) != ref.chapter:
            return False
        if ref.article is None:
            return True
    if ref.article is None or section.article != ref.article:
        return False
    if ref.clause is None or not section.clauses:
        return True  # whole article asked, or the chunk is the whole article / its lead-in
    if ref.clause not in section.clauses:
        return False
    if ref.point is None or not section.points:
        return True
    return ref.point in section.points
