"""Exact UTF-8 byte-aligned segmentation of clause raw text at sentence/semicolon boundaries.

The legacy memo builder kept only the prefix before the first ``。``/``；``, which
silently dropped post-semicolon exception and amplification clauses (e.g.
``设置自动灭火系统时，可按规定增加1.0倍。``). Segmenting first lets the checklist
select the precise segment(s) answering each question point while every emitted
span stays an exact substring with matching character and UTF-8 byte offsets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Counter as TCounter

from ..clause_hybrid_retriever.clause_scorer import tokenize_fire_text
from ..fire_dialog_rewriter.lexicon import (
    DOUBLING_RE,
    EXCEPTION_MARKER_RE,
    FIRE_RESISTANCE_PATTERNS,
)

SEGMENT_DELIMITERS = ("。", "；")
MULTIPLIER_RE = re.compile(r"增加\s*\d+(?:\.\d+)?\s*倍|加倍|翻倍|增加1\.0倍")
GRADE_QUALIFIER_RE = re.compile(r"一、二级|[一二三四]级耐火等级|耐火等级[一二三四]?级?|[一二三四]级")
BASE_AREA_RE = re.compile(r"(?:最大允许)?建筑面积|防火分区|平方米|㎡|m2|m²")
SYSTEM_TRIGGER_RE = re.compile(r"自动(?:喷水|灭火)|喷淋|自喷|设置自动")


@dataclass(frozen=True)
class ClauseSegment:
    """One atomic clause segment (delimiter retained) with exact span coordinates."""

    segment_index: int
    text: str
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int
    delimiter: str

    def to_dict(self) -> dict[str, object]:
        return {
            "segment_index": self.segment_index,
            "text": self.text,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "byte_start": self.byte_start,
            "byte_end": self.byte_end,
            "delimiter": self.delimiter,
        }


def segment_clause_text(raw_text: str) -> tuple[ClauseSegment, ...]:
    """Split raw clause text at every ``。``/``；`` retaining the delimiter.

    Coordinates are half-open Python character ranges and half-open UTF-8 byte
    ranges; slicing ``raw_text.encode('utf-8')[byte_start:byte_end]`` and
    decoding must reproduce ``text`` byte-for-byte.
    """
    raw_bytes = raw_text.encode("utf-8")
    segments: list[ClauseSegment] = []
    char_start = 0
    segment_index = 0

    def _byte_offset(char_pos: int) -> int:
        return len(raw_text[:char_pos].encode("utf-8"))

    i = 0
    n = len(raw_text)
    while i < n:
        ch = raw_text[i]
        if ch in SEGMENT_DELIMITERS:
            char_end = i + 1
            text = raw_text[char_start:char_end]
            segments.append(
                ClauseSegment(
                    segment_index=segment_index,
                    text=text,
                    char_start=char_start,
                    char_end=char_end,
                    byte_start=_byte_offset(char_start),
                    byte_end=len(raw_text[:char_end].encode("utf-8")),
                    delimiter=ch,
                )
            )
            segment_index += 1
            char_start = char_end
        i += 1

    if char_start < n:
        text = raw_text[char_start:n]
        segments.append(
            ClauseSegment(
                segment_index=segment_index,
                text=text,
                char_start=char_start,
                char_end=n,
                byte_start=_byte_offset(char_start),
                byte_end=len(raw_bytes),
                delimiter="",
            )
        )
    return tuple(segments)


def merge_segment_span(
    raw_text: str,
    segments: tuple[ClauseSegment, ...] | list[ClauseSegment],
    indexes: tuple[int, ...] | list[int],
) -> tuple[str, int, int, int, int]:
    """Merge adjacent selected segments into one exact contiguous quote span.

    Returns ``(excerpt, char_start, char_end, byte_start, byte_end)``. The
    selected indexes must form a contiguous run in segment order; overlapping
    or adjacent delimiter-retained segments concatenate into an exact substring.
    """
    ordered = sorted(indexes)
    if not ordered:
        raise ValueError("merge_segment_span requires at least one segment index")
    selected = [segments[idx] for idx in ordered]
    char_start = selected[0].char_start
    char_end = selected[-1].char_end
    excerpt = raw_text[char_start:char_end]
    byte_start = len(raw_text[:char_start].encode("utf-8"))
    byte_end = len(raw_text[:char_end].encode("utf-8"))
    # Sanity: byte coordinates must decode back to the excerpt.
    if raw_text.encode("utf-8")[byte_start:byte_end].decode("utf-8") != excerpt:
        raise ValueError("merged segment span is not byte-aligned")
    return excerpt, char_start, char_end, byte_start, byte_end


def segment_relevance_score(
    segment_text: str,
    point_text: str,
    intent_tags: tuple[str, ...] = (),
    context_terms: tuple[str, ...] = (),
) -> float:
    """Lexical + intent score for one segment against a question point."""
    query_blob = " ".join([point_text, *context_terms])
    q_tokens = tokenize_fire_text(query_blob)
    s_tokens = tokenize_fire_text(segment_text)
    q_counts: TCounter[str] = TCounter(q_tokens)
    s_counts: TCounter[str] = TCounter(s_tokens)

    overlap = 0.0
    matched_rare = 0
    for token, q_tf in q_counts.items():
        tf = s_counts.get(token, 0)
        if tf:
            # Bigram/CJK content tokens weigh more than single characters.
            weight = 1.6 if len(token) >= 2 else 0.7
            overlap += weight * min(tf, q_tf, 2)
            if any(ch.isdigit() for ch in token):
                matched_rare += 2.0 * min(tf, q_tf)

    score = overlap + matched_rare

    # Intent-driven bonuses ensure the exact governing segment is selected.
    intent_blob = " ".join(intent_tags)
    intent_patterns = {
        "DOUBLING": MULTIPLIER_RE,
        "ELEVATOR_LOAD": re.compile(r"载重量|载重|800"),
        "EXIT_DISTANCE": re.compile(r"安全出口|直线距离|疏散距离|距离"),
        "GARAGE": re.compile(r"地下车库|汽车库|车库|敞开式"),
        "LOCAL_FACILITY": re.compile(r"收集池|泡沫|排烟|防火卷帘"),
        "SECRET_FACILITY": re.compile(r"七氟丙烷|气体灭火|泄压口"),
        "STAIR": re.compile(r"防烟楼梯间|楼梯间|前室"),
        "ALARM": re.compile(r"火灾自动报警|消防控制室|联动"),
        "AREA_LIMIT": BASE_AREA_RE,
        "GRADE_LIMIT": GRADE_QUALIFIER_RE,
        "SPRINKLER": SYSTEM_TRIGGER_RE,
    }
    for tag in intent_tags:
        pattern = intent_patterns.get(tag)
        if pattern is not None and pattern.search(segment_text):
            score += 2.5

    # Direct keyword echo from the point text (e.g. 800kg / 4000).
    for number in re.findall(r"\d+(?:\.\d+)?", point_text):
        if number in segment_text:
            score += 2.0

    if EXCEPTION_MARKER_RE.search(segment_text):
        score += 0.35
    return score


def find_doubling_segment(segments: tuple[ClauseSegment, ...]) -> int | None:
    """Index of the segment carrying the multiplier/amplification rule."""
    for seg in segments:
        if MULTIPLIER_RE.search(seg.text) or DOUBLING_RE.search(seg.text):
            return seg.segment_index
    return None


def build_doubling_condition_span(
    raw_text: str,
    segments: tuple[ClauseSegment, ...],
    multiplier_index: int,
) -> tuple[str, int, int, int, int, tuple[int, ...]]:
    """Build the minimal contiguous quote preserving doubling condition + grade limit.

    For the canonical clause the multiplier segment (``设置自动灭火系统时，可按
    规定增加1.0倍。``) references the base area and the 一、二级耐火等级限定 in
    the preceding semicolon segment, so the span is expanded left to include that
    qualifier sibling.
    """
    group = {multiplier_index}
    cursor = multiplier_index - 1
    while cursor >= 0:
        prev = segments[cursor]
        carries_qualifier = bool(
            GRADE_QUALIFIER_RE.search(prev.text)
            or BASE_AREA_RE.search(prev.text)
            or re.search(r"民用建筑|厂房|车库|汽车库|住宅|地下|地上|除本规范", prev.text)
        )
        # Only absorb the immediately adjacent qualifier sibling(s); stop at a
        # segment that belongs to an unrelated rule.
        if carries_qualifier and prev.delimiter == "；":
            group.add(cursor)
            cursor -= 1
        else:
            break
    ordered = tuple(sorted(group))
    excerpt, cs, ce, bs, be = merge_segment_span(raw_text, segments, ordered)
    return excerpt, cs, ce, bs, be, ordered


def grade_limit_present(text: str) -> bool:
    """True when a quote text explicitly carries a fire-resistance grade limitation."""
    return bool(GRADE_QUALIFIER_RE.search(text)) or any(
        pattern.search(text) for pattern, _label in FIRE_RESISTANCE_PATTERNS
    )
