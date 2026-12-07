"""Service facade for hybrid retrieval, max-shift Softmax, empty-corpus guard, and OOD gating."""

from __future__ import annotations

from ..core import REASON_EMPTY_CORPUS, REASON_OK, REASON_OOD_REJECTED
from .clause_scorer import (
    calibrate_temperature,
    compute_ece,
    compute_normalized_free_energy,
    evaluate_retrieval_metrics,
    merge_coverage_candidates,
    score_authorized_clauses,
    stable_logsumexp,
    stable_softmax,
)
from .contracts import (
    CalibrationReport,
    CompositePointResult,
    CompositeRetrievalResult,
    RetrievalEvalMetrics,
    RetrievalRequest,
    RetrievalResult,
)


class ClauseHybridRetrieverService:
    """Retrieves top-k authorized active fire clauses with free-energy OOD rejection."""

    def __init__(
        self,
        sparse_weight: float = 0.58,
        dense_weight: float = 0.42,
        clause_number_boost: float = 3.5,
    ) -> None:
        self.sparse_weight = sparse_weight
        self.dense_weight = dense_weight
        self.clause_number_boost = clause_number_boost

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """Score pre-pruned active clauses, enforcing empty-set safety and OOD rejection."""
        request.validate()
        if not request.authorized_active_clauses:
            return RetrievalResult(
                query=request.rewritten_query,
                config_hash=request.config_hash,
                status_code=REASON_EMPTY_CORPUS,
                ood_rejected=False,
                free_energy=0.0,
                max_alignment=0.0,
                max_confidence=0.0,
                empty_set_count=1,
                candidates=(),
            )

        candidates, free_energy, max_alignment = score_authorized_clauses(
            query=request.rewritten_query,
            clauses=request.authorized_active_clauses,
            sparse_weight=self.sparse_weight,
            dense_weight=self.dense_weight,
            clause_number_boost=self.clause_number_boost,
            temperature=request.temperature,
        )

        is_ood = (
            free_energy > request.ood_energy_threshold
            and max_alignment < request.ood_min_alignment
        )
        if is_ood:
            return RetrievalResult(
                query=request.rewritten_query,
                config_hash=request.config_hash,
                status_code=REASON_OOD_REJECTED,
                ood_rejected=True,
                free_energy=free_energy,
                max_alignment=max_alignment,
                max_confidence=0.0,
                empty_set_count=0,
                candidates=(),
            )

        top_candidates = tuple(candidates[: request.top_k])
        max_conf = top_candidates[0].calibrated_prob if top_candidates else 0.0
        return RetrievalResult(
            query=request.rewritten_query,
            config_hash=request.config_hash,
            status_code=REASON_OK,
            ood_rejected=False,
            free_energy=free_energy,
            max_alignment=max_alignment,
            max_confidence=max_conf,
            empty_set_count=0,
            candidates=top_candidates,
        )

    def retrieve_composite(
        self,
        point_queries: tuple[tuple[str, str], ...] | list[tuple[str, str]],
        authorized_active_clauses: tuple[dict[str, Any], ...],
        config_hash: str = "",
        composite_query: str = "",
        top_k: int = 4,
        temperature: float = 1.35,
        ood_energy_threshold: float = 0.45,
        ood_min_alignment: float = 0.40,
    ) -> CompositeRetrievalResult:
        """Fan out one retrieval per decomposed question point and merge with coverage guarantees.

        Each point is scored independently against the same ACL-pruned active
        corpus, so a secondary question point is never lost to global ranking
        distortion. The merged candidate list reserves every point leader.
        """
        if not point_queries:
            raise ValueError("point_queries must contain at least one question point")

        point_results: list[CompositePointResult] = []
        bundles: list[tuple[str, tuple[RetrievalCandidate, ...]]] = []
        for point_index, (point_id, point_query) in enumerate(point_queries, start=1):
            request = RetrievalRequest(
                rewritten_query=point_query,
                authorized_active_clauses=authorized_active_clauses,
                config_hash=config_hash,
                top_k=top_k,
                temperature=temperature,
                ood_energy_threshold=ood_energy_threshold,
                ood_min_alignment=ood_min_alignment,
            )
            result = self.retrieve(request)
            point_results.append(
                CompositePointResult(
                    point_id=point_id,
                    point_index=point_index,
                    query=point_query,
                    result=result,
                )
            )
            bundles.append((point_id, result.candidates))

        merged = merge_coverage_candidates(
            bundles,
            global_top_k=max(top_k * 2, len(point_queries) * 2, 6),
        )
        covered_ids = tuple(
            point.point_id
            for point in point_results
            if not point.result.ood_rejected
            and point.result.empty_set_count == 0
            and point.result.candidates
        )
        all_ood = all(point.result.ood_rejected for point in point_results)
        all_empty = all(point.result.empty_set_count > 0 for point in point_results)
        if all_ood:
            status_code = REASON_OOD_REJECTED
            ood_rejected = True
            empty_set_count = 0
        elif all_empty:
            status_code = REASON_EMPTY_CORPUS
            ood_rejected = False
            empty_set_count = sum(point.result.empty_set_count for point in point_results)
        else:
            status_code = REASON_OK
            ood_rejected = False
            empty_set_count = sum(point.result.empty_set_count for point in point_results)

        return CompositeRetrievalResult(
            query=composite_query or point_results[0].query,
            config_hash=config_hash,
            points=tuple(point_results),
            candidates=merged,
            status_code=status_code,
            ood_rejected=ood_rejected,
            empty_set_count=empty_set_count,
            coverage_point_ids=covered_ids,
        )

    def softmax(self, logits: list[float], temperature: float = 1.0) -> list[float]:
        """Expose numerically stable max-shift Softmax."""
        return stable_softmax(logits, temperature=temperature)

    def logsumexp(self, values: list[float]) -> float:
        """Expose numerically stable max-shift LogSumExp."""
        return stable_logsumexp(values)

    def free_energy(self, logits: list[float], temperature: float = 1.0) -> float:
        """Expose size-invariant free energy score."""
        return compute_normalized_free_energy(logits, temperature=temperature)

    def calibrate(self, logit_rows: list[list[float]], target_indices: list[int]) -> CalibrationReport:
        """Fit optimal temperature and compare pre/post ECE."""
        return calibrate_temperature(logit_rows, target_indices)

    def expected_calibration_error(self, confidences: list[float], labels: list[int], n_bins: int = 10) -> float:
        """Compute Expected Calibration Error."""
        return compute_ece(confidences, labels, n_bins=n_bins)

    def evaluate_offline(
        self,
        ranked_predictions: list[list[str]],
        relevant_sets: list[set[str]],
        k: int = 3,
    ) -> RetrievalEvalMetrics:
        """Compute offline retrieval metrics with empty positive-set safety."""
        return evaluate_retrieval_metrics(ranked_predictions, relevant_sets, k=k)
