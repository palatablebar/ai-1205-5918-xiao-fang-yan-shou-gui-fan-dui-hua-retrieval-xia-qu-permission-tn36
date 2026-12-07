"""Per-question-point checklist synthesis with semicolon-aware exact spans.

Allocation rule (the "trade-off" called out by the inspection workflow):

* A composite inquiry is decomposed into question points FIRST; each point runs
  its own retrieval so the secondary point cannot be lost to global ranking.
* Each point receives only the minimal segment span(s) that answer it. A quote
  is never a whole paragraph unless condition preservation forces a contiguous
  run (e.g. the sprinkler doubling rule needs the preceding
  一、二级耐火等级 / 2500平方米 qualifier sibling).
* Post-semicolon exception/amplification segments are selected explicitly
  (``SEMICOLON_EXCEPTION`` / ``DOUBLING_CONDITION`` roles) instead of being
  truncated away.
* Every emitted span carries real character and UTF-8 byte coordinates and is
  re-verified by :mod:`citation_grounding_check.grounding_auditor`.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..clause_hybrid_retriever.contracts import RetrievalCandidate
from .clause_segments import (
    MULTIPLIER_RE,
    SYSTEM_TRIGGER_RE,
    ClauseSegment,
    build_doubling_condition_span,
    find_doubling_segment,
    segment_clause_text,
    segment_relevance_score,
)
from .contracts import (
    ChecklistPoint,
    ChecklistPointInput,
    MemoSentence,
    QuestionChecklist,
)

# A primary segment must clear this lexical/intent relevance bar to be cited.
MIN_PRIMARY_SCORE = 2.0
MAX_QUOTES_PER_POINT = 3


@dataclass(frozen=True)
class QuotePlan:
    """One selected exact span destined to become a MemoSentence."""

    candidate: RetrievalCandidate
    excerpt: str
    char_start: int
    char_end: int
    byte_start: int
    byte_end: int
    segment_indexes: tuple[int, ...]
    role: str
    score: float


def _question_label(question_text: str) -> str:
    return question_text.strip(" ，,、：:。！？!?；;")


def _make_statement(global_index: int, local_index: int, point: ChecklistPointInput, plan: QuotePlan) -> str:
    label = _question_label(point.question_text)
    return (
        f"核查依据[问点{point.point_index}-{local_index}#{global_index}]："
        f"针对「{label}」，依据《{plan.candidate.standard_code}》"
        f"第{plan.candidate.clause_code}条（版本{plan.candidate.version_tag}），"
        f"{plan.excerpt}"
    )


def _doubling_quote_plan(point: ChecklistPointInput, candidates: tuple[RetrievalCandidate, ...]) -> QuotePlan | None:
    """Build the condition-preserving doubling citation (multiplier + grade limit)."""
    for candidate in candidates:
        raw_text = candidate.raw_text
        segments = segment_clause_text(raw_text)
        multiplier_index = find_doubling_segment(segments)
        if multiplier_index is None:
            continue
        excerpt, cs, ce, bs, be, indexes = build_doubling_condition_span(
            raw_text, segments, multiplier_index
        )
        score = segment_relevance_score(
            segments[multiplier_index].text,
            point.question_text,
            point.intent_tags,
            point.context_terms,
        )
        return QuotePlan(
            candidate=candidate,
            excerpt=excerpt,
            char_start=cs,
            char_end=ce,
            byte_start=bs,
            byte_end=be,
            segment_indexes=indexes,
            role="DOUBLING_CONDITION",
            score=score + 3.0,
        )
    return None


def _exception_extra_plan(
    point: ChecklistPointInput,
    candidate: RetrievalCandidate,
    segments: tuple[ClauseSegment, ...],
    primary_index: int,
) -> QuotePlan | None:
    """Select a relevant post-semicolon exception/amplification sibling as a tight quote."""
    signal_blob = " ".join([point.question_text, *point.context_terms, *point.intent_tags])
    wants_system_exception = bool(SYSTEM_TRIGGER_RE.search(signal_blob) or MULTIPLIER_RE.search(signal_blob))
    if not wants_system_exception:
        return None
    for seg in segments:
        if seg.segment_index == primary_index:
            continue
        is_amplification = bool(MULTIPLIER_RE.search(seg.text))
        is_exception_rule = ("除外" in seg.text or "除" in seg.text) and (
            "自动" in seg.text or "灭火" in seg.text or "不应大于" in seg.text
        )
        if not (is_amplification or is_exception_rule):
            continue
        score = segment_relevance_score(
            seg.text, point.question_text, point.intent_tags, point.context_terms
        )
        if score < MIN_PRIMARY_SCORE * 0.6:
            continue
        return QuotePlan(
            candidate=candidate,
            excerpt=seg.text,
            char_start=seg.char_start,
            char_end=seg.char_end,
            byte_start=seg.byte_start,
            byte_end=seg.byte_end,
            segment_indexes=(seg.segment_index,),
            role="SEMICOLON_EXCEPTION",
            score=score,
        )
    return None


def _best_segment_plan(
    point: ChecklistPointInput,
    candidate: RetrievalCandidate,
) -> tuple[QuotePlan, tuple[ClauseSegment, ...]]:
    """Choose the best segment WITHIN one retrieval-ranked candidate using point text only.

    Inherited architectural context is already applied in the per-point recall
    query; re-scoring segments against that context would let a context-heavy
    sibling segment (or clause) crowd out the segment that directly answers the
    point's wording.
    """
    segments = segment_clause_text(candidate.raw_text)
    scored = [
        (
            seg,
            segment_relevance_score(
                seg.text,
                point.question_text,
                point.intent_tags,
                (),  # segment localization ignores inherited context terms
            ),
        )
        for seg in segments
    ]
    best_seg, best_score = max(scored, key=lambda item: item[1])
    plan = QuotePlan(
        candidate=candidate,
        excerpt=best_seg.text,
        char_start=best_seg.char_start,
        char_end=best_seg.char_end,
        byte_start=best_seg.byte_start,
        byte_end=best_seg.byte_end,
        segment_indexes=(best_seg.segment_index,),
        role="PRIMARY",
        score=best_score,
    )
    return plan, segments


def _select_point_plans(point: ChecklistPointInput) -> list[QuotePlan]:
    """Select the primary quote from the highest-ranked candidate with a matching segment.

    Candidate clauses stay in per-point retrieval rank order (the hybrid scorer
    already does BM25/dense/IDF ranking); the segment scorer only localizes the
    exact span inside the chosen clause.
    """
    candidates = point.retrieval_result.candidates
    if not candidates:
        return []

    fallback: tuple[QuotePlan, tuple[ClauseSegment, ...]] | None = None
    chosen: tuple[QuotePlan, tuple[ClauseSegment, ...]] | None = None
    for candidate in candidates:
        plan, segments = _best_segment_plan(point, candidate)
        if fallback is None:
            fallback = (plan, segments)
        if plan.score >= MIN_PRIMARY_SCORE:
            chosen = (plan, segments)
            break

    if chosen is None:
        # No segment cleared the relevance bar; still cite the top-ranked
        # candidate's best exact span so the point has an auditable basis.
        chosen = fallback
    assert chosen is not None
    primary, primary_segments = chosen

    result = [primary]
    extra = _exception_extra_plan(
        point,
        primary.candidate,
        primary_segments,
        primary.segment_indexes[0],
    )
    if extra is not None:
        result.append(extra)
    return result


def plan_checklist(
    point_inputs: tuple[ChecklistPointInput, ...] | list[ChecklistPointInput],
    active_clauses: tuple[dict[str, Any], ...],
    all_clauses: tuple[dict[str, Any], ...] = (),
) -> QuestionChecklist:
    """Build the per-point checklist and globally numbered exact-span memo sentences."""
    _ = active_clauses, all_clauses  # clause text travels on RetrievalCandidate

    memo_sentences: list[MemoSentence] = []
    point_views: list[ChecklistPoint] = []
    global_index = 0

    for point in point_inputs:
        retrieval = point.retrieval_result
        retrieved_ids = tuple(candidate.clause_id for candidate in retrieval.candidates)

        if retrieval.ood_rejected:
            point_views.append(
                ChecklistPoint(
                    point_id=point.point_id,
                    point_index=point.point_index,
                    question_text=point.question_text,
                    intent_tags=point.intent_tags,
                    status="OOD_REJECTED",
                    clause_ids=(),
                    retrieved_clause_ids=retrieved_ids,
                    citation_sentence_indexes=(),
                    coverage_score=0.0,
                )
            )
            continue
        if retrieval.empty_set_count > 0 or not retrieval.candidates:
            point_views.append(
                ChecklistPoint(
                    point_id=point.point_id,
                    point_index=point.point_index,
                    question_text=point.question_text,
                    intent_tags=point.intent_tags,
                    status="EMPTY_CORPUS" if retrieval.empty_set_count > 0 else "NO_EVIDENCE",
                    clause_ids=(),
                    retrieved_clause_ids=retrieved_ids,
                    citation_sentence_indexes=(),
                    coverage_score=0.0,
                )
            )
            continue

        if "DOUBLING" in point.intent_tags:
            doubling_plan = _doubling_quote_plan(point, retrieval.candidates)
            plans = [doubling_plan] if doubling_plan is not None else _select_point_plans(point)
        else:
            plans = _select_point_plans(point)

        plans = plans[:MAX_QUOTES_PER_POINT]
        sentence_indexes: list[int] = []
        clause_ids: list[str] = []
        best_score = 0.0
        for local_index, plan in enumerate(plans, start=1):
            global_index += 1
            memo_sentences.append(
                MemoSentence(
                    sentence_index=global_index,
                    statement_text=_make_statement(global_index, local_index, point, plan),
                    cited_clause_id=plan.candidate.clause_id,
                    quoted_excerpt=plan.excerpt,
                    span_char_start=plan.char_start,
                    span_char_end=plan.char_end,
                    span_byte_start=plan.byte_start,
                    span_byte_end=plan.byte_end,
                    question_point_id=point.point_id,
                    question_point_index=point.point_index,
                    quote_role=plan.role,
                    segment_indexes=plan.segment_indexes,
                )
            )
            sentence_indexes.append(global_index)
            if plan.candidate.clause_id not in clause_ids:
                clause_ids.append(plan.candidate.clause_id)
            best_score = max(best_score, plan.score)

        status = "COVERED" if sentence_indexes else "NO_EVIDENCE"
        point_views.append(
            ChecklistPoint(
                point_id=point.point_id,
                point_index=point.point_index,
                question_text=point.question_text,
                intent_tags=point.intent_tags,
                status=status,
                clause_ids=tuple(clause_ids),
                retrieved_clause_ids=retrieved_ids,
                citation_sentence_indexes=tuple(sentence_indexes),
                coverage_score=best_score,
            )
        )

    total = len(point_views)
    covered = sum(1 for view in point_views if view.status == "COVERED")
    return QuestionChecklist(
        points=tuple(point_views),
        memo_sentences=tuple(memo_sentences),
        coverage_complete=total > 0 and covered == total,
        covered_point_count=covered,
        total_point_count=total,
    )
