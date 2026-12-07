"""Public facade for multi-turn fire-code dialog rewriting and UTF-8 offset alignment."""

from __future__ import annotations

from .contracts import (
    ContextBoundary,
    DialogRewriteRequest,
    DialogRewriteResult,
    DialogTurnContext,
    EntitySpan,
    NormalizedOffsetMap,
    QuestionPoint,
)
from .query_decomposer import (
    build_standalone_point_query,
    context_prefix_parts,
    decompose_question_points,
    detect_intents,
    resolve_context_boundary,
)
from .service import FireDialogRewriterService

__all__ = [
    "DialogTurnContext",
    "EntitySpan",
    "NormalizedOffsetMap",
    "DialogRewriteRequest",
    "DialogRewriteResult",
    "QuestionPoint",
    "ContextBoundary",
    "FireDialogRewriterService",
    "decompose_question_points",
    "resolve_context_boundary",
    "detect_intents",
    "build_standalone_point_query",
    "context_prefix_parts",
]
