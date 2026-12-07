"""Core NFKC/fullwidth offset mapping and multi-turn fire-code coreference resolution."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from .contracts import (
    ContextBoundary,
    DialogTurnContext,
    EntitySpan,
    NormalizedOffsetMap,
    QuestionPoint,
)
from .lexicon import (
    ANAPHORA_MARKERS,
    BUILDING_CATEGORIES,
    CLAUSE_CODE_RE,
    FACILITY_TERMS,
    FIRE_RESISTANCE_PATTERNS,
    HEIGHT_RE,
)
from .query_decomposer import (
    build_standalone_point_query,
    context_prefix_parts,
    decompose_question_points,
    extract_part_location,
    resolve_context_boundary,
)

__all__ = [
    "BUILDING_CATEGORIES",
    "FIRE_RESISTANCE_PATTERNS",
    "FACILITY_TERMS",
    "ANAPHORA_MARKERS",
    "CLAUSE_CODE_RE",
    "HEIGHT_RE",
    "TurnAnalysis",
    "normalize_with_offsets",
    "extract_turn_context",
    "extract_entity_spans",
    "analyze_utterance",
    "rewrite_with_coreference",
    "build_point_query",
]


def normalize_with_offsets(raw_text: str) -> NormalizedOffsetMap:
    """Normalize fullwidth/NFKC characters and combining marks while tracking exact UTF-8 byte spans."""
    norm_chars: list[str] = []
    char_spans: list[tuple[int, int]] = []
    byte_spans: list[tuple[int, int]] = []

    byte_cursor = 0
    for char_idx, ch in enumerate(raw_text):
        ch_byte_len = len(ch.encode("utf-8"))
        ch_byte_start = byte_cursor
        ch_byte_end = byte_cursor + ch_byte_len
        byte_cursor = ch_byte_end

        if unicodedata.category(ch) == "Mn":
            # Attach combining mark (e.g., U+0301) to the preceding normalized glyph span
            if norm_chars:
                prev_c_start, _ = char_spans[-1]
                prev_b_start, _ = byte_spans[-1]
                char_spans[-1] = (prev_c_start, char_idx + 1)
                byte_spans[-1] = (prev_b_start, ch_byte_end)
            continue

        folded = unicodedata.normalize("NFKC", ch)
        if not folded:
            continue
        for sub_ch in folded:
            norm_chars.append(sub_ch)
            char_spans.append((char_idx, char_idx + 1))
            byte_spans.append((ch_byte_start, ch_byte_end))

    return NormalizedOffsetMap(
        raw_text=raw_text,
        normalized_text="".join(norm_chars),
        char_spans=tuple(char_spans),
        byte_spans=tuple(byte_spans),
    )


def extract_turn_context(history_turns: tuple[str, ...]) -> DialogTurnContext:
    """Accumulate nearest valid building category, fire grade, height, part location, and facility."""
    building_category = ""
    fire_grade = ""
    height_m: float | None = None
    has_sprinkler: bool | None = None
    facility_focus = ""
    part_location = ""
    clause_codes: list[str] = []

    for turn in history_turns:
        norm = normalize_with_offsets(turn).normalized_text
        for cat in BUILDING_CATEGORIES:
            if cat in norm:
                building_category = cat
                break
        for pattern, grade_label in FIRE_RESISTANCE_PATTERNS:
            if pattern.search(norm):
                fire_grade = grade_label
                break
        h_match = HEIGHT_RE.search(norm)
        if h_match:
            height_m = float(h_match.group(1))
        location = extract_part_location(norm)
        if location:
            part_location = location
        if "自动喷水" in norm or "自动灭火" in norm:
            has_sprinkler = True
        elif "未设自喷" in norm or "无自动灭火" in norm:
            has_sprinkler = False
        for fac in FACILITY_TERMS:
            if fac in norm:
                facility_focus = fac
                break
        for c_match in CLAUSE_CODE_RE.finditer(norm):
            code = c_match.group(1)
            if code not in clause_codes:
                clause_codes.append(code)

    return DialogTurnContext(
        building_category=building_category,
        fire_resistance_grade=fire_grade,
        building_height_m=height_m,
        has_sprinkler=has_sprinkler,
        facility_focus=facility_focus,
        referenced_clause_codes=tuple(clause_codes),
        part_location=part_location,
    )


def extract_entity_spans(offset_map: NormalizedOffsetMap, context: DialogTurnContext) -> tuple[EntitySpan, ...]:
    """Locate clause codes, building types, fire grades, and anaphora with raw byte offsets."""
    norm = offset_map.normalized_text
    spans: list[EntitySpan] = []
    seen_ranges: set[tuple[int, int]] = set()

    def _add_span(etype: str, val: str, start: int, end: int, resolved_to: str = "") -> None:
        if (start, end) in seen_ranges:
            return
        seen_ranges.add((start, end))
        oc_s, oc_e, ob_s, ob_e, recovered = offset_map.slice_raw_by_norm_span(start, end)
        spans.append(
            EntitySpan(
                entity_type=etype,
                normalized_value=val,
                raw_substring=recovered,
                norm_start=start,
                norm_end=end,
                orig_char_start=oc_s,
                orig_char_end=oc_e,
                orig_byte_start=ob_s,
                orig_byte_end=ob_e,
                resolved_to=resolved_to,
            )
        )

    for match in CLAUSE_CODE_RE.finditer(norm):
        _add_span("CLAUSE_CODE", match.group(1), match.start(), match.end())

    for cat in BUILDING_CATEGORIES:
        idx = norm.find(cat)
        if idx >= 0:
            _add_span("BUILDING_CATEGORY", cat, idx, idx + len(cat))
            break

    for pattern, grade_label in FIRE_RESISTANCE_PATTERNS:
        m = pattern.search(norm)
        if m:
            _add_span("FIRE_RESISTANCE_GRADE", grade_label, m.start(), m.end())
            break

    for marker in ANAPHORA_MARKERS:
        idx = norm.find(marker)
        if idx >= 0:
            target = context.building_category or context.facility_focus or ""
            if "耐火等级" in marker and context.fire_resistance_grade:
                target = f"{context.fire_resistance_grade}耐火等级"
            _add_span("ANAPHORA", marker, idx, idx + len(marker), resolved_to=target)

    spans.sort(key=lambda item: item.orig_byte_start)
    return tuple(spans)


@dataclass(frozen=True)
class TurnAnalysis:
    """Full rewrite analysis: offsets, cumulative/effective context, points, and final query."""

    offset_map: NormalizedOffsetMap
    merged_context: DialogTurnContext
    effective_context: DialogTurnContext
    boundary: ContextBoundary
    spans: tuple[EntitySpan, ...]
    resolved_text: str
    rewritten_query: str
    coreference_applied: bool
    question_points: tuple[QuestionPoint, ...]


def _build_effective_context(
    utterance: str,
    prior_ctx: DialogTurnContext,
    boundary: ContextBoundary,
) -> DialogTurnContext:
    """Boundary-scoped context: current-turn facts win; dropped old slots stay empty."""
    if not boundary.switched:
        return prior_ctx

    current_ctx = extract_turn_context((utterance,))
    dropped = set(boundary.dropped_slots)
    return DialogTurnContext(
        building_category="" if "building_category" in dropped else (
            current_ctx.building_category or boundary.new_category
        ),
        fire_resistance_grade="" if "fire_resistance_grade" in dropped else current_ctx.fire_resistance_grade,
        building_height_m=None if "building_height_m" in dropped else current_ctx.building_height_m,
        has_sprinkler=None if "has_sprinkler" in dropped else current_ctx.has_sprinkler,
        facility_focus=current_ctx.facility_focus or prior_ctx.facility_focus,
        referenced_clause_codes=current_ctx.referenced_clause_codes,
        part_location="" if "part_location" in dropped else (
            current_ctx.part_location or boundary.new_part_location
        ),
    )


def analyze_utterance(utterance: str, history_turns: tuple[str, ...]) -> TurnAnalysis:
    """Normalize, resolve coreference, detect part-switch boundary, and decompose question points."""
    offset_map = normalize_with_offsets(utterance)
    norm = offset_map.normalized_text
    prior_ctx = extract_turn_context(history_turns)
    merged_ctx = extract_turn_context(history_turns + (utterance,))

    boundary = resolve_context_boundary(norm, prior_ctx)
    effective_ctx = _build_effective_context(utterance, prior_ctx, boundary)

    # Entity/anaphora resolution uses the boundary-effective context so that a
    # switched follow-up does not resolve "该车库" against the old high-rise.
    spans = extract_entity_spans(offset_map, effective_ctx)

    resolved = norm
    coref_applied = False
    for span in spans:
        if span.entity_type == "ANAPHORA" and span.resolved_to:
            resolved = resolved.replace(span.normalized_value, span.resolved_to)
            coref_applied = True

    prefix_parts = context_prefix_parts(effective_ctx, resolved)
    if prefix_parts:
        coref_applied = True
    rewritten_query = f"[{' '.join(prefix_parts)}] {resolved}" if prefix_parts else resolved

    question_points = decompose_question_points(resolved)
    return TurnAnalysis(
        offset_map=offset_map,
        merged_context=merged_ctx,
        effective_context=effective_ctx,
        boundary=boundary,
        spans=spans,
        resolved_text=resolved,
        rewritten_query=rewritten_query,
        coreference_applied=coref_applied,
        question_points=question_points,
    )


def rewrite_with_coreference(
    utterance: str,
    history_turns: tuple[str, ...],
) -> tuple[NormalizedOffsetMap, DialogTurnContext, tuple[EntitySpan, ...], str, bool]:
    """Normalize text, resolve multi-turn coreferences, and synthesize standalone retrieval query."""
    analysis = analyze_utterance(utterance, history_turns)
    return (
        analysis.offset_map,
        analysis.merged_context,
        analysis.spans,
        analysis.rewritten_query,
        analysis.coreference_applied,
    )


def build_point_query(context: DialogTurnContext, point: QuestionPoint) -> str:
    """Build the per-point retrieval query with boundary-resolved context prefix."""
    return build_standalone_point_query(context, point.text)
