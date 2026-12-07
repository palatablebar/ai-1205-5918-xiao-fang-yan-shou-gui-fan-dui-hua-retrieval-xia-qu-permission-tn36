"""Typed contracts for fire-inspection dialog state tracking and byte-offset entity spans."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DialogTurnContext:
    """Extracted building and fire-protection attributes from prior inspector turns."""

    building_category: str = ""
    fire_resistance_grade: str = ""
    building_height_m: float | None = None
    has_sprinkler: bool | None = None
    facility_focus: str = ""
    referenced_clause_codes: tuple[str, ...] = ()
    # Part-location axis of the latest context-bearing turn: "地上" / "地下" / "".
    part_location: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "building_category": self.building_category,
            "fire_resistance_grade": self.fire_resistance_grade,
            "building_height_m": self.building_height_m,
            "has_sprinkler": self.has_sprinkler,
            "facility_focus": self.facility_focus,
            "referenced_clause_codes": list(self.referenced_clause_codes),
            "part_location": self.part_location,
        }


@dataclass(frozen=True)
class QuestionPoint:
    """A single question point decomposed from a composite inspector utterance."""

    point_id: str
    point_index: int
    text: str
    intent_tags: tuple[str, ...] = ()
    topic_axes: tuple[str, ...] = ()
    connectors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": self.point_id,
            "point_index": self.point_index,
            "text": self.text,
            "intent_tags": list(self.intent_tags),
            "topic_axes": list(self.topic_axes),
            "connectors": list(self.connectors),
        }


@dataclass(frozen=True)
class ContextBoundary:
    """Boundary verdict for a follow-up turn that switches building part/context."""

    switched: bool
    boundary_type: str = "NONE"  # "BUILDING_PART" or "NONE"
    reason_code: str = "CONTEXT_CONTINUED"
    inherited_category: str = ""
    new_category: str = ""
    inherited_part_location: str = ""
    new_part_location: str = ""
    dropped_slots: tuple[str, ...] = ()
    signals: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "switched": self.switched,
            "boundary_type": self.boundary_type,
            "reason_code": self.reason_code,
            "inherited_category": self.inherited_category,
            "new_category": self.new_category,
            "inherited_part_location": self.inherited_part_location,
            "new_part_location": self.new_part_location,
            "dropped_slots": list(self.dropped_slots),
            "signals": list(self.signals),
        }


@dataclass(frozen=True)
class EntitySpan:
    """Entity or anaphora mention mapped to both character and UTF-8 byte offsets in raw text."""

    entity_type: str
    normalized_value: str
    raw_substring: str
    norm_start: int
    norm_end: int
    orig_char_start: int
    orig_char_end: int
    orig_byte_start: int
    orig_byte_end: int
    resolved_to: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_type": self.entity_type,
            "normalized_value": self.normalized_value,
            "raw_substring": self.raw_substring,
            "norm_start": self.norm_start,
            "norm_end": self.norm_end,
            "orig_char_start": self.orig_char_start,
            "orig_char_end": self.orig_char_end,
            "orig_byte_start": self.orig_byte_start,
            "orig_byte_end": self.orig_byte_end,
            "resolved_to": self.resolved_to,
        }


@dataclass(frozen=True)
class NormalizedOffsetMap:
    """Normalized string along with per-character raw character and UTF-8 byte boundaries."""

    raw_text: str
    normalized_text: str
    char_spans: tuple[tuple[int, int], ...]
    byte_spans: tuple[tuple[int, int], ...]

    def slice_raw_by_norm_span(self, norm_start: int, norm_end: int) -> tuple[int, int, int, int, str]:
        """Recover exact raw character/byte offsets and original substring from a normalized span."""
        if norm_start < 0 or norm_end > len(self.normalized_text) or norm_start >= norm_end:
            raise ValueError(f"Invalid normalized span ({norm_start}, {norm_end}) for length {len(self.normalized_text)}")
        orig_c_start = self.char_spans[norm_start][0]
        orig_c_end = self.char_spans[norm_end - 1][1]
        orig_b_start = self.byte_spans[norm_start][0]
        orig_b_end = self.byte_spans[norm_end - 1][1]
        raw_bytes = self.raw_text.encode("utf-8")
        recovered = raw_bytes[orig_b_start:orig_b_end].decode("utf-8")
        return orig_c_start, orig_c_end, orig_b_start, orig_b_end, recovered


@dataclass(frozen=True)
class DialogRewriteRequest:
    """Input payload for resolving multi-turn fire inspection queries."""

    session_id: str
    utterance: str
    history_turns: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.session_id.strip():
            raise ValueError("session_id must be non-empty")
        if not self.utterance.strip():
            raise ValueError("utterance must be non-empty")


@dataclass(frozen=True)
class DialogRewriteResult:
    """Resolved query with inherited architectural context and exact UTF-8 entity spans."""

    session_id: str
    raw_utterance: str
    normalized_utterance: str
    rewritten_query: str
    context: DialogTurnContext
    entity_spans: tuple[EntitySpan, ...] = field(default_factory=tuple)
    coreference_applied: bool = False
    reason_code: str = "OK"
    # Composite-question decomposition and part-switch boundary (new in checklist pipeline).
    question_points: tuple[QuestionPoint, ...] = field(default_factory=tuple)
    context_boundary: ContextBoundary | None = None
    effective_context: DialogTurnContext | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "raw_utterance": self.raw_utterance,
            "normalized_utterance": self.normalized_utterance,
            "rewritten_query": self.rewritten_query,
            "context": self.context.to_dict(),
            "entity_spans": [span.to_dict() for span in self.entity_spans],
            "coreference_applied": self.coreference_applied,
            "reason_code": self.reason_code,
            "question_points": [point.to_dict() for point in self.question_points],
            "context_boundary": self.context_boundary.to_dict() if self.context_boundary else None,
            "effective_context": self.effective_context.to_dict() if self.effective_context else None,
        }
