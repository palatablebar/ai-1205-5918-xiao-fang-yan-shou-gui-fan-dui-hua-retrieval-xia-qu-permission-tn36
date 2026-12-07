"""Public facade for pre-pruned hybrid fire-code retrieval, stable softmax, and OOD gating."""

from __future__ import annotations

from .contracts import (
    CalibrationReport,
    CompositePointResult,
    CompositeRetrievalResult,
    RetrievalCandidate,
    RetrievalEvalMetrics,
    RetrievalRequest,
    RetrievalResult,
)
from .clause_scorer import merge_coverage_candidates
from .service import ClauseHybridRetrieverService

__all__ = [
    "RetrievalCandidate",
    "RetrievalRequest",
    "RetrievalResult",
    "CompositePointResult",
    "CompositeRetrievalResult",
    "CalibrationReport",
    "RetrievalEvalMetrics",
    "ClauseHybridRetrieverService",
    "merge_coverage_candidates",
]
