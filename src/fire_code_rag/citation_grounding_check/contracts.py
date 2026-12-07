"""Typed contracts for sentence-by-sentence fire-code span verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..clause_hybrid_retriever.contracts import RetrievalResult


@dataclass(frozen=True)
class MemoSentence:
    """Single statement in an inspection verification memo referencing an exact clause span."""

    sentence_index: int
    statement_text: str
    cited_clause_id: str
    quoted_excerpt: str
    span_char_start: int
    span_char_end: int
    span_byte_start: int
    span_byte_end: int
    # Composite-checklist linkage (defaults keep the legacy flat memo contract).
    question_point_id: str = ""
    question_point_index: int = 0
    quote_role: str = "PRIMARY"
    segment_indexes: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence_index": self.sentence_index,
            "statement_text": self.statement_text,
            "cited_clause_id": self.cited_clause_id,
            "quoted_excerpt": self.quoted_excerpt,
            "span_char_start": self.span_char_start,
            "span_char_end": self.span_char_end,
            "span_byte_start": self.span_byte_start,
            "span_byte_end": self.span_byte_end,
            "question_point_id": self.question_point_id,
            "question_point_index": self.question_point_index,
            "quote_role": self.quote_role,
            "segment_indexes": list(self.segment_indexes),
        }


@dataclass(frozen=True)
class ChecklistPointInput:
    """One decomposed question point together with its independent retrieval result."""

    point_id: str
    point_index: int
    question_text: str
    intent_tags: tuple[str, ...]
    retrieval_result: RetrievalResult
    context_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChecklistPoint:
    """Coverage verdict and citations for one question point on the checklist."""

    point_id: str
    point_index: int
    question_text: str
    intent_tags: tuple[str, ...]
    status: str  # COVERED / NO_EVIDENCE / OOD_REJECTED / EMPTY_CORPUS
    clause_ids: tuple[str, ...]
    retrieved_clause_ids: tuple[str, ...]
    citation_sentence_indexes: tuple[int, ...]
    coverage_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_id": self.point_id,
            "point_index": self.point_index,
            "question_text": self.question_text,
            "intent_tags": list(self.intent_tags),
            "status": self.status,
            "clause_ids": list(self.clause_ids),
            "retrieved_clause_ids": list(self.retrieved_clause_ids),
            "citation_sentence_indexes": list(self.citation_sentence_indexes),
            "coverage_score": round(self.coverage_score, 6),
        }


@dataclass(frozen=True)
class QuestionChecklist:
    """The per-question-point verification checklist with globally numbered quotes."""

    points: tuple[ChecklistPoint, ...]
    memo_sentences: tuple[MemoSentence, ...]
    coverage_complete: bool
    covered_point_count: int
    total_point_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "coverage_complete": self.coverage_complete,
            "covered_point_count": self.covered_point_count,
            "total_point_count": self.total_point_count,
            "points": [point.to_dict() for point in self.points],
            "memo_sentences": [sent.to_dict() for sent in self.memo_sentences],
        }


@dataclass(frozen=True)
class ChecklistSynthesis:
    """Checklist plan plus the independent byte-span audit verdict for every quote."""

    checklist: QuestionChecklist
    audit: GroundingAuditResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "checklist": self.checklist.to_dict(),
            "audit": self.audit.to_dict(),
        }


@dataclass(frozen=True)
class SentenceAuditDetail:
    """Verification verdict for a single memo sentence against active corpus spans."""

    sentence_index: int
    cited_clause_id: str
    grounded: bool
    is_revoked_citation: bool
    span_exact_match: bool
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentence_index": self.sentence_index,
            "cited_clause_id": self.cited_clause_id,
            "grounded": self.grounded,
            "is_revoked_citation": self.is_revoked_citation,
            "span_exact_match": self.span_exact_match,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class GroundingAuditRequest:
    """Input bundle for grounding verification over synthesized or candidate memo sentences."""

    memo_sentences: tuple[MemoSentence, ...]
    active_clauses: tuple[dict[str, Any], ...]
    all_clauses: tuple[dict[str, Any], ...] = ()
    abstained: bool = False
    abstain_reason: str = ""


@dataclass(frozen=True)
class GroundingAuditResult:
    """Complete verification audit confirming exact active-clause spans and zero revoked citations."""

    verdict: str
    grounded_pass: bool
    total_sentences: int
    grounded_count: int
    ungrounded_count: int
    revoked_citation_count: int
    memo_sentences: tuple[MemoSentence, ...] = field(default_factory=tuple)
    details: tuple[SentenceAuditDetail, ...] = field(default_factory=tuple)
    reason_code: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "grounded_pass": self.grounded_pass,
            "total_sentences": self.total_sentences,
            "grounded_count": self.grounded_count,
            "ungrounded_count": self.ungrounded_count,
            "revoked_citation_count": self.revoked_citation_count,
            "reason_code": self.reason_code,
            "memo_sentences": [s.to_dict() for s in self.memo_sentences],
            "details": [d.to_dict() for d in self.details],
        }
