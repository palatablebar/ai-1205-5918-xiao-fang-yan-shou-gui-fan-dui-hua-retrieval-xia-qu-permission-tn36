"""Service facade for multi-turn fire-code query rewriting and UTF-8 offset recovery."""

from __future__ import annotations

from .contracts import DialogRewriteRequest, DialogRewriteResult, NormalizedOffsetMap
from .dialog_rewriter import analyze_utterance, normalize_with_offsets, rewrite_with_coreference


class FireDialogRewriterService:
    """Stateless-safe service resolving architectural context and exact UTF-8 byte offsets."""

    def rewrite(self, request: DialogRewriteRequest) -> DialogRewriteResult:
        """Validate request, resolve multi-turn anaphora, and emit exact entity spans."""
        request.validate()
        analysis = analyze_utterance(
            utterance=request.utterance,
            history_turns=request.history_turns,
        )
        return DialogRewriteResult(
            session_id=request.session_id,
            raw_utterance=request.utterance,
            normalized_utterance=analysis.offset_map.normalized_text,
            rewritten_query=analysis.rewritten_query,
            context=analysis.merged_context,
            entity_spans=analysis.spans,
            coreference_applied=analysis.coreference_applied,
            reason_code="OK",
            question_points=analysis.question_points,
            context_boundary=analysis.boundary,
            effective_context=analysis.effective_context,
        )

    def rewrite_with_legacy_coreference(
        self,
        utterance: str,
        history_turns: tuple[str, ...],
    ):
        """Expose the legacy 5-tuple coreference helper for backward-compatible callers."""
        return rewrite_with_coreference(utterance, history_turns)

    def rewrite_session_turns(self, session_id: str, turns: list[str]) -> list[DialogRewriteResult]:
        """Rewrite a sequence of turns incrementally, accumulating architectural context."""
        results: list[DialogRewriteResult] = []
        history: list[str] = []
        for turn in turns:
            res = self.rewrite(
                DialogRewriteRequest(
                    session_id=session_id,
                    utterance=turn,
                    history_turns=tuple(history),
                )
            )
            results.append(res)
            history.append(turn)
        return results

    def inspect_offsets(self, raw_text: str) -> NormalizedOffsetMap:
        """Expose character and UTF-8 byte offset alignment map for verification."""
        return normalize_with_offsets(raw_text)
