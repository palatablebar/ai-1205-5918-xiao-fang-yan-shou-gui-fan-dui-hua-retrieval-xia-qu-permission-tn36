"""Composite-question decomposition and building-part context boundary resolution.

Two failure modes are addressed here:

1. A composite utterance carrying two inspection question points (e.g.
   "防火分区面积以及消防电梯载重要求") must be split into standalone points so
   that recall/ranking/checklist can cover *both* instead of letting the global
   ranking bury the secondary point.
2. A follow-up that switches building part (e.g. a 58m 一类高层公共建筑(地上)
   turn followed by "那地下车库……") must open a new context boundary: the old
   building height / grade / sprinkler state must not be blindly prefixed into
   the new retrieval query.
"""

from __future__ import annotations

import re

from .contracts import ContextBoundary, DialogTurnContext, QuestionPoint
from .lexicon import (
    BUILDING_CATEGORIES,
    CATEGORY_FAMILIES,
    DOUBLING_RE,
    FIRE_RESISTANCE_PATTERNS,
    HEIGHT_RE,
    PART_CATEGORY_HINTS,
    PART_LOCATION_RE,
    QUALIFIER_AXES,
    SWITCH_DISCOURSE_RE,
    TOPIC_AXIS_TERMS,
    INTENT_PATTERNS,
)

STRONG_CONNECTOR_RE = re.compile(r"以及|并且|而且|同时|另外|还有")
# Weak coordination includes the enumeration comma "、"; cuts are only accepted
# when both sides name distinct concrete topic axes, so grade enumerations like
# "一、二级耐火等级" are never shattered.
WEAK_CONNECTOR_RE = re.compile(r"[、和与及]")
CLAUSE_BOUNDARY_RE = re.compile(r"[。！？!?；;]+")
EDGE_TRIM_RE = re.compile(
    r"^[\s，,、：:；;。！？!?“”\"'‘’（）()\[\]【】《》<>~～]+"
    r"|[\s，,、：:；;。！？!?“”\"'‘’（）()\[\]【】《》<>~～]+$"
)
QUALIFIER_TAIL_RE = re.compile(r"(条件|限定|要求|规定|标准|依据|怎么查|如何|怎样|多少|是什么|呢|吗|啥|怎么样)")
_CJK_OR_ALNUM_RE = re.compile(r"[一-鿿A-Za-z0-9]")


def detect_intents(text: str) -> tuple[str, ...]:
    """Return ordered canonical intent tags present in a question fragment."""
    tags: list[str] = []
    for tag, pattern in INTENT_PATTERNS:
        if pattern.search(text) and tag not in tags:
            tags.append(tag)
    return tuple(tags)


def topic_axes_of(text: str) -> frozenset[str]:
    """Return the domain topic axes activated by a text fragment."""
    axes: set[str] = set()
    for axis, terms in TOPIC_AXIS_TERMS.items():
        if any(term in text for term in terms):
            axes.add(axis)
    if FIRE_RESISTANCE_PATTERNS[0][0].search(text) or any(
        pattern.search(text) for pattern, _label in FIRE_RESISTANCE_PATTERNS[1:]
    ):
        axes.add("GRADE")
    if HEIGHT_RE.search(text):
        axes.add("HEIGHT")
    if DOUBLING_RE.search(text):
        axes.add("DOUBLING")
    return frozenset(axes)


def concrete_axes(text: str) -> frozenset[str]:
    """Topic axes that name a concrete inspected object (grade/height are qualifiers)."""
    return topic_axes_of(text) - QUALIFIER_AXES - {"HEIGHT"}


def extract_part_location(text: str) -> str:
    """Return the 地上/地下 part-location axis mentioned in text, or ''."""
    match = PART_LOCATION_RE.search(text)
    if not match:
        return ""
    token = match.group(1)
    if token in ("地下", "半地下"):
        return "地下"
    if token == "地上":
        return "地上"
    return ""


def first_building_category(text: str) -> str:
    """First canonical building category mentioned in text (lexicon order)."""
    for category in BUILDING_CATEGORIES:
        if category in text:
            return category
    for hint, canonical in PART_CATEGORY_HINTS:
        if hint and hint in text and canonical:
            return canonical
    return ""


def _split_at_pattern(text: str, pattern: re.Pattern[str]) -> list[str]:
    pieces: list[str] = []
    last = 0
    for match in pattern.finditer(text):
        pieces.append(text[last:match.start()])
        last = match.end()
    pieces.append(text[last:])
    return [piece.strip() for piece in pieces if piece.strip()]


def _split_weak_connectors(piece: str) -> list[str]:
    """Split on 和/与/及 only when the two sides name distinct concrete topics.

    A doubling question keeps its condition/grade wording in one point so the
    condition-preserving citation can be assembled from the same clause.
    """
    if DOUBLING_RE.search(piece):
        return [piece]
    matches = list(WEAK_CONNECTOR_RE.finditer(piece))
    if not matches:
        return [piece]
    cuts: list[tuple[int, int]] = []
    for match in matches:
        left = piece[: match.start()]
        right = piece[match.end():]
        left_axes = concrete_axes(left)
        right_axes = concrete_axes(right)
        if left_axes and right_axes and left_axes.isdisjoint(right_axes):
            cuts.append((match.start(), match.end()))
    if not cuts:
        return [piece]
    parts: list[str] = []
    last = 0
    for start, end in cuts:
        parts.append(piece[last:start])
        last = end
    parts.append(piece[last:])
    return [part.strip() for part in parts if part.strip()]


def _split_clause(clause: str) -> list[str]:
    pieces = _split_at_pattern(clause, STRONG_CONNECTOR_RE)
    fragments: list[str] = []
    for piece in pieces:
        fragments.extend(_split_weak_connectors(piece))
    return fragments


def _is_qualifier_tail(fragment: str) -> bool:
    axes = topic_axes_of(fragment)
    has_concrete = bool(axes - QUALIFIER_AXES - {"HEIGHT", "DOUBLING"})
    return (not has_concrete) and bool(QUALIFIER_TAIL_RE.search(fragment)) and len(fragment) <= 20


def decompose_question_points(normalized_text: str) -> tuple[QuestionPoint, ...]:
    """Split a normalized composite utterance into ordered standalone question points.

    The decomposition is deliberately conservative: explicit coordination
    conjunctions (以及/并且/同时/另外/还有) always split; weak conjunctions
    (和/与/及) split only between distinct concrete topic axes; short
    condition/qualifier tails are merged back into the preceding point.
    """
    text = (normalized_text or "").strip()
    if not text:
        return ()

    fragments: list[str] = []
    for clause in CLAUSE_BOUNDARY_RE.split(text):
        clause = clause.strip()
        if clause:
            fragments.extend(_split_clause(clause))

    cleaned: list[str] = []
    for fragment in fragments:
        trimmed = EDGE_TRIM_RE.sub("", fragment).strip()
        if len(trimmed) >= 2 and _CJK_OR_ALNUM_RE.search(trimmed):
            cleaned.append(trimmed)

    merged: list[str] = []
    for fragment in cleaned:
        if merged and _is_qualifier_tail(fragment):
            merged[-1] = f"{merged[-1]}，{fragment}"
        else:
            merged.append(fragment)

    points: list[QuestionPoint] = []
    for index, point_text in enumerate(merged, start=1):
        axes = topic_axes_of(point_text)
        points.append(
            QuestionPoint(
                point_id=f"Q{index}",
                point_index=index,
                text=point_text,
                intent_tags=detect_intents(point_text),
                topic_axes=tuple(sorted(axes)),
            )
        )
    return tuple(points)


def resolve_context_boundary(
    current_norm: str,
    prior_context: DialogTurnContext,
) -> ContextBoundary:
    """Decide whether the current turn opens a new building-part context boundary."""
    current_category = first_building_category(current_norm)
    current_location = extract_part_location(current_norm)
    prior_category = prior_context.building_category
    prior_location = prior_context.part_location

    signals: list[str] = []
    switched = False
    boundary_type = "NONE"

    if current_location and prior_location and current_location != prior_location:
        switched = True
        boundary_type = "BUILDING_PART"
        signals.append(f"PART_LOCATION_SWITCH:{prior_location}->{current_location}")

    if current_category and prior_category:
        current_family = CATEGORY_FAMILIES.get(current_category, current_category)
        prior_family = CATEGORY_FAMILIES.get(prior_category, prior_category)
        if current_family != prior_family:
            switched = True
            boundary_type = "BUILDING_PART"
            signals.append(
                f"CATEGORY_FAMILY_SWITCH:{prior_category}({prior_family})->"
                f"{current_category}({current_family})"
            )

    if (
        not switched
        and SWITCH_DISCOURSE_RE.search(current_norm)
        and (current_category or current_location)
    ):
        switched = True
        boundary_type = "BUILDING_PART"
        signals.append("DISCOURSE_PART_SWITCH")

    dropped: list[str] = []
    if switched:
        # Slots inherited from the old boundary are only reused when the new
        # utterance explicitly restates them. Building height is the canonical
        # stale attribute (e.g. 58m high-rise must not follow a garage switch).
        if not HEIGHT_RE.search(current_norm):
            dropped.append("building_height_m")
        if not any(pattern.search(current_norm) for pattern, _label in FIRE_RESISTANCE_PATTERNS):
            dropped.append("fire_resistance_grade")
        if "自动喷水" not in current_norm and "自动灭火" not in current_norm and "喷淋" not in current_norm:
            dropped.append("has_sprinkler")
        if not current_category:
            dropped.append("building_category")
        if not current_location:
            dropped.append("part_location")

    return ContextBoundary(
        switched=switched,
        boundary_type=boundary_type,
        reason_code="CONTEXT_BOUNDARY_SWITCH" if switched else "CONTEXT_CONTINUED",
        inherited_category=prior_category,
        new_category=current_category,
        inherited_part_location=prior_location,
        new_part_location=current_location,
        dropped_slots=tuple(dropped),
        signals=tuple(signals),
    )


def context_prefix_parts(context: DialogTurnContext, target_text: str) -> list[str]:
    """Build deduplicated context prefix parts that are not already in target_text."""
    parts: list[str] = []
    if context.building_category and context.building_category not in target_text:
        parts.append(context.building_category)
    grade_label = context.fire_resistance_grade
    if grade_label:
        grade_phrase = f"{grade_label}耐火等级"
        if grade_phrase not in target_text and grade_label not in target_text:
            parts.append(grade_phrase)
    if context.building_height_m is not None:
        height_token = f"{int(context.building_height_m)}"
        if height_token not in target_text:
            parts.append(f"建筑高度{context.building_height_m:g}m")
    if context.has_sprinkler is True and "自动" not in target_text and "喷淋" not in target_text:
        parts.append("设置自动喷水灭火系统")
    return parts


def build_standalone_point_query(context: DialogTurnContext, point_text: str) -> str:
    """Augment one decomposed point with boundary-resolved context for recall."""
    parts = context_prefix_parts(context, point_text)
    if parts:
        return f"[{' '.join(parts)}] {point_text}"
    return point_text
