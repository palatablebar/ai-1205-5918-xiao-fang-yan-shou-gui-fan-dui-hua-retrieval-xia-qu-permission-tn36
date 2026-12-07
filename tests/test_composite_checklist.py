"""Regression tests for composite-question checklists, semicolon exceptions,
context-boundary recomputation, and byte-aligned citations.

These tests guard the six behaviors called out in the inspection workflow:

1. Post-semicolon exception/amplification clauses are never truncated away.
2. Every decomposed question point on the checklist has its own tight basis.
3. Composite recall/ranking/checklist cover both points (coverage merge).
4. Sprinkler area-doubling quotes keep the doubling condition and the
   fire-resistance-grade limitation in one exact span.
5. A follow-up switching building part recomputes recall on the new boundary
   instead of inheriting the old building height.
6. Every quoted sentence is byte-for-byte aligned with the clause raw text.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fire_code_rag.citation_grounding_check import ChecklistPointInput, CitationGroundingCheckService
from fire_code_rag.clause_hybrid_retriever import (
    ClauseHybridRetrieverService,
    RetrievalCandidate,
    RetrievalRequest,
    merge_coverage_candidates,
)
from fire_code_rag.fire_dialog_rewriter import (
    DialogRewriteRequest,
    FireDialogRewriterService,
    decompose_question_points,
)
from fire_code_rag.server import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "sample_data"

HZ_PRINCIPAL = {"brigade_id": "HZ-ZHIDUI-01", "battalion_id": "XH-DADUI-01", "role": "FIELD_INSPECTOR"}
NB_PRINCIPAL = {"brigade_id": "NB-ZHIDUI-02", "battalion_id": "BL-DADUI-02", "role": "FIELD_INSPECTOR"}
HZ_HIGHRISE_HISTORY = [
    "正在验收西湖区某58米一级耐火等级一类高层公共建筑，地上已设自动喷水灭火系统。"
]

DOUBLING_QUERY = "自喷面积加倍怎么规定？"
COMPOSITE_QUERY = "请核查该建筑地上防火分区最大允许建筑面积以及消防电梯载重要求。"
SWITCH_QUERY = "那地下车库的防火分区最大允许建筑面积是多少？"
NINGBO_COMPOSITE_QUERY = "这类厂房安全出口直线距离和事故废水收集池怎么查？"
NINGBO_HISTORY = ["北仑港区二级耐火等级丙类多层厂房及临港仓储区准备竣工验收。"]


def assert_every_quote_byte_aligned(testcase: unittest.TestCase, router, result: dict) -> None:
    """Independently re-slice every memo quote by char and UTF-8 byte offsets."""
    clauses = {c["clause_id"]: c for c in router.store.load_all_clauses()}
    sentences = result["payload"]["grounding"]["memo_sentences"]
    testcase.assertGreaterEqual(len(sentences), 1)
    for sent in sentences:
        clause = clauses[sent["cited_clause_id"]]
        raw_text = clause["raw_text"]
        char_slice = raw_text[sent["span_char_start"] : sent["span_char_end"]]
        byte_slice = raw_text.encode("utf-8")[sent["span_byte_start"] : sent["span_byte_end"]].decode(
            "utf-8"
        )
        testcase.assertEqual(char_slice, sent["quoted_excerpt"], f"char span mismatch: {sent}")
        testcase.assertEqual(byte_slice, sent["quoted_excerpt"], f"byte span mismatch: {sent}")
        testcase.assertEqual(
            len(raw_text[: sent["span_char_start"]].encode("utf-8")),
            sent["span_byte_start"],
            f"byte_start inconsistent with char_start: {sent}",
        )


def _candidate(clause_id: str, raw_logit: float, prob: float = 0.5) -> RetrievalCandidate:
    return RetrievalCandidate(
        clause_id=clause_id,
        clause_code=clause_id.rsplit("-", 1)[-1],
        standard_code="GB TEST",
        version_tag="v1",
        raw_text="测试条文原文",
        sparse_score=1.0,
        dense_score=0.5,
        exact_code_bonus=0.0,
        raw_logit=raw_logit,
        calibrated_prob=prob,
        matched_terms=("测试",),
    )


class TestCompositeDecomposition(unittest.TestCase):
    """Query decomposition and conservative connector handling."""

    def setUp(self) -> None:
        self.rewriter = FireDialogRewriterService()

    def test_canonical_double_question_splits_into_two_points(self) -> None:
        points = decompose_question_points(COMPOSITE_QUERY)
        self.assertEqual([p.point_id for p in points], ["Q1", "Q2"])
        self.assertIn("防火分区", points[0].text)
        self.assertIn("建筑面积", points[0].text)
        self.assertIn("消防电梯", points[1].text)
        self.assertIn("载重", points[1].text)

    def test_doubling_question_keeps_condition_and_grade_together(self) -> None:
        query = (
            "设置自动喷水灭火系统时，防火分区最大允许建筑面积能否加倍？"
            "加倍的条件和耐火等级有什么限定？"
        )
        points = decompose_question_points(query)
        self.assertEqual(len(points), 1)
        self.assertIn("DOUBLING", points[0].intent_tags)
        self.assertIn("GRADE_LIMIT", points[0].intent_tags)
        self.assertIn("耐火等级", points[0].text)

    def test_weak_connector_between_distinct_topics_splits(self) -> None:
        points = decompose_question_points(NINGBO_COMPOSITE_QUERY)
        self.assertEqual(len(points), 2)
        self.assertIn("安全出口", points[0].text)
        self.assertIn("直线距离", points[0].text)
        self.assertIn("收集池", points[1].text)

    def test_out_of_domain_finance_food_query_not_falsely_split(self) -> None:
        points = decompose_question_points("今天沪深300指数涨跌幅和红烧肉冰糖炒糖色火候是多少")
        self.assertEqual(len(points), 1)

    def test_enumeration_comma_splits_distinct_topics_but_not_grade_list(self) -> None:
        points = decompose_question_points("防火分区面积、消防电梯载重以及安全出口距离分别怎么查？")
        self.assertGreaterEqual(len(points), 3)
        texts = " ".join(p.text for p in points)
        self.assertIn("防火分区", texts)
        self.assertIn("消防电梯", texts)
        self.assertIn("安全出口", texts)

        grade_points = decompose_question_points("一、二级耐火等级民用建筑防火分区面积是多少")
        self.assertEqual(len(grade_points), 1)
        self.assertIn("一、二级", grade_points[0].text)

    def test_service_result_exposes_points_and_boundary(self) -> None:
        res = self.rewriter.rewrite(
            DialogRewriteRequest(
                session_id="decomp-1",
                utterance=COMPOSITE_QUERY,
                history_turns=tuple(HZ_HIGHRISE_HISTORY),
            )
        )
        self.assertEqual(len(res.question_points), 2)
        self.assertIsNotNone(res.context_boundary)
        self.assertFalse(res.context_boundary.switched)


class TestContextBoundarySwitch(unittest.TestCase):
    """Follow-up part switches must reset stale context slots."""

    def setUp(self) -> None:
        self.rewriter = FireDialogRewriterService()

    def test_switch_from_highrise_above_ground_to_underground_garage(self) -> None:
        res = self.rewriter.rewrite(
            DialogRewriteRequest(
                session_id="boundary-1",
                utterance=SWITCH_QUERY,
                history_turns=tuple(HZ_HIGHRISE_HISTORY),
            )
        )
        boundary = res.context_boundary
        self.assertTrue(boundary.switched)
        self.assertEqual(boundary.boundary_type, "BUILDING_PART")
        self.assertIn("building_height_m", boundary.dropped_slots)
        self.assertEqual(res.effective_context.building_category, "地下车库")
        self.assertIsNone(res.effective_context.building_height_m)
        self.assertEqual(res.effective_context.part_location, "地下")
        # The stale 58m high-rise height must not leak into the recall query.
        self.assertNotIn("58", res.rewritten_query)
        self.assertNotIn("建筑高度", res.rewritten_query)
        # Cumulative merged context remains available for audit, but the
        # boundary-scoped effective context drives retrieval.
        self.assertEqual(res.context.building_category, "地下车库")

    def test_continued_turn_keeps_inherited_height(self) -> None:
        res = self.rewriter.rewrite(
            DialogRewriteRequest(
                session_id="boundary-2",
                utterance=COMPOSITE_QUERY,
                history_turns=tuple(HZ_HIGHRISE_HISTORY),
            )
        )
        self.assertFalse(res.context_boundary.switched)
        self.assertEqual(res.effective_context.building_height_m, 58.0)
        self.assertIn("58", res.rewritten_query)

    def test_fullwidth_emoji_offset_case_does_not_falsely_switch(self) -> None:
        raw = "请按ＧＢ５５０３７　４．１．４核查🔥该建筑地上防火分区面积，注意é标志。"
        res = self.rewriter.rewrite(
            DialogRewriteRequest(
                session_id="boundary-3",
                utterance=raw,
                history_turns=("核验一级耐火等级一类高层公共建筑（建筑高度６２ｍ）。",),
            )
        )
        self.assertFalse(res.context_boundary.switched)
        self.assertEqual(res.effective_context.building_height_m, 62.0)


class TestCoverageMerge(unittest.TestCase):
    """Coverage-preserving merge must retain every point leader despite score gaps."""

    def test_leader_of_secondary_point_guaranteed(self) -> None:
        primary_leader = _candidate("CLAUSE-A", raw_logit=9.9, prob=0.9)
        primary_second = _candidate("CLAUSE-A2", raw_logit=8.0, prob=0.05)
        secondary_leader = _candidate("CLAUSE-B", raw_logit=-2.0, prob=0.01)
        merged = merge_coverage_candidates(
            [("Q1", (primary_leader, primary_second)), ("Q2", (secondary_leader,))],
            global_top_k=4,
        )
        ids = [c.clause_id for c in merged]
        self.assertEqual(ids[:2], ["CLAUSE-A", "CLAUSE-B"])
        self.assertIn("CLAUSE-A2", ids)

    def test_retrieve_composite_covers_both_question_points_on_real_corpus(self) -> None:
        with (SAMPLE_DIR / "fire_code_clauses.json").open("r", encoding="utf-8") as handle:
            clauses = tuple(c for c in json.load(handle) if c["status"] == "ACTIVE")
        service = ClauseHybridRetrieverService()
        composite = service.retrieve_composite(
            point_queries=(
                ("Q1", "一类高层公共建筑地上防火分区最大允许建筑面积"),
                ("Q2", "消防电梯载重要求"),
            ),
            authorized_active_clauses=clauses,
            config_hash="test-hash",
            top_k=4,
        )
        self.assertEqual(composite.status_code, "OK")
        self.assertEqual(set(composite.coverage_point_ids), {"Q1", "Q2"})
        merged_ids = [c.clause_id for c in composite.candidates]
        self.assertIn("GB55037-2022-4.1.4", merged_ids)
        self.assertIn("GB55037-2022-2.2.8", merged_ids)
        # Each point's own leader is the clause that answers it.
        q1_leader = composite.points[0].result.candidates[0].clause_id
        q2_leader = composite.points[1].result.candidates[0].clause_id
        self.assertEqual(q1_leader, "GB55037-2022-4.1.4")
        self.assertEqual(q2_leader, "GB55037-2022-2.2.8")


class TestCompositeChecklistEndToEnd(unittest.TestCase):
    """Router-level checklist behavior for the prompt's exact scenarios."""

    def _router(self, tmpdir: str) -> object:
        return create_app(db_path=Path(tmpdir) / "checklist.db", sample_dir=SAMPLE_DIR)

    def _ask(self, router, query: str, principal: dict | None = None, history: list[str] | None = None) -> dict:
        payload = {
            "session_id": f"test-{query[:8]}",
            "query": query,
            "query_time": "2026-05-15T10:00:00Z",
        }
        payload.update(principal or HZ_PRINCIPAL)
        if history is not None:
            payload["history_turns"] = history
        return router.ask_pipeline(payload)

    def test_composite_two_points_each_have_tight_basis_and_both_topics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            router = self._router(tmpdir)
            res = self._ask(router, COMPOSITE_QUERY, history=HZ_HIGHRISE_HISTORY)

            self.assertTrue(res["grounded_pass"])
            self.assertEqual(res["revoked_citation_count"], 0)
            # Checklist is exposed both at the top-level record and under payload.
            self.assertEqual(res["checklist"]["total_point_count"], 2)
            checklist = res["payload"]["checklist"]
            self.assertTrue(checklist["coverage_complete"])
            self.assertEqual(checklist["total_point_count"], 2)
            self.assertEqual(checklist["covered_point_count"], 2)

            points = {p["point_id"]: p for p in checklist["points"]}
            self.assertEqual(points["Q1"]["status"], "COVERED")
            self.assertEqual(points["Q2"]["status"], "COVERED")
            self.assertIn("GB55037-2022-4.1.4", points["Q1"]["clause_ids"])
            self.assertIn("GB55037-2022-2.2.8", points["Q2"]["clause_ids"])
            self.assertTrue(points["Q1"]["citation_sentence_indexes"])
            self.assertTrue(points["Q2"]["citation_sentence_indexes"])

            sentences = res["payload"]["grounding"]["memo_sentences"]
            excerpts = [s["quoted_excerpt"] for s in sentences]
            joined = "\n".join(excerpts)
            # Q1 basis keeps the base area and the post-semicolon doubling exception.
            self.assertIn("2500", joined)
            self.assertIn("增加1.0倍", joined)
            self.assertTrue(
                any(s["quote_role"] == "SEMICOLON_EXCEPTION" and "增加1.0倍" in s["quoted_excerpt"]
                    for s in sentences)
            )
            # Q2 basis keeps the elevator load number (the actual second question).
            q2_quotes = [s for s in sentences if s["question_point_id"] == "Q2"]
            self.assertTrue(any("800kg" in s["quoted_excerpt"] for s in q2_quotes))

            cited_ids = {s["cited_clause_id"] for s in sentences}
            self.assertNotIn("GB50016-2014-5.3.1", cited_ids)
            self.assertNotIn("HZ-SECRET-2025-01", cited_ids)
            assert_every_quote_byte_aligned(self, router, res)

            # The HTTP dispatch path exposes the same checklist payload.
            code, body = router.dispatch(
                "POST",
                "/api/v1/fire-rag/ask",
                {"query": COMPOSITE_QUERY, "history_turns": HZ_HIGHRISE_HISTORY,
                 "query_time": "2026-05-15T10:30:00Z", **HZ_PRINCIPAL},
            )
            self.assertEqual(code, 200)
            self.assertEqual(body["payload"]["checklist"]["total_point_count"], 2)

    def test_doubling_quote_preserves_condition_and_grade_limitation(self) -> None:
        for query in (DOUBLING_QUERY,
                      "设置自动喷水灭火系统时，防火分区最大允许建筑面积能否加倍？"
                      "加倍的条件和耐火等级有什么限定？"):
            with tempfile.TemporaryDirectory() as tmpdir:
                router = self._router(tmpdir)
                res = self._ask(router, query)
                self.assertTrue(res["grounded_pass"], msg=query)
                sentences = res["payload"]["grounding"]["memo_sentences"]
                doubling = [s for s in sentences if s["quote_role"] == "DOUBLING_CONDITION"]
                self.assertTrue(doubling, msg=f"no doubling quote for {query}")
                quote = doubling[0]["quoted_excerpt"]
                # The single condition-preserving citation must carry BOTH the
                # doubling condition and the 一、二级 fire-resistance limit.
                self.assertIn("增加1.0倍", quote)
                self.assertIn("一、二级", quote)
                self.assertIn("2500", quote)
                self.assertEqual(doubling[0]["cited_clause_id"], "GB55037-2022-4.1.4")
                assert_every_quote_byte_aligned(self, router, res)

    def test_followup_part_switch_recomputes_recall_without_old_height(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            router = self._router(tmpdir)
            res = self._ask(router, SWITCH_QUERY, history=HZ_HIGHRISE_HISTORY)
            self.assertTrue(res["grounded_pass"])

            rewrite = res["payload"]["rewrite"]
            self.assertTrue(rewrite["context_boundary"]["switched"])
            self.assertNotIn("58", rewrite["rewritten_query"])
            self.assertIsNone(rewrite["effective_context"]["building_height_m"])

            checklist = res["payload"]["checklist"]
            point = checklist["points"][0]
            self.assertEqual(point["point_id"], "Q1")
            self.assertEqual(point["status"], "COVERED")
            self.assertEqual(point["clause_ids"], ["GB50067-2014-5.1.1"])
            # New-boundary recall ranks the garage clause first.
            self.assertEqual(
                res["payload"]["retrieval"]["candidates"][0]["clause_id"],
                "GB50067-2014-5.1.1",
            )
            quote = res["payload"]["grounding"]["memo_sentences"][0]["quoted_excerpt"]
            # The post-semicolon garage area rule keeps its 除敞开式 exception
            # and the 4000 square-meter limit.
            self.assertIn("敞开式", quote)
            self.assertIn("自动灭火系统", quote)
            self.assertIn("4000", quote)
            assert_every_quote_byte_aligned(self, router, res)

    def test_ningbo_composite_covers_distance_and_local_collection_pool(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            router = self._router(tmpdir)
            res = self._ask(router, NINGBO_COMPOSITE_QUERY, principal=NB_PRINCIPAL,
                            history=NINGBO_HISTORY)
            self.assertTrue(res["grounded_pass"])
            checklist = res["payload"]["checklist"]
            self.assertTrue(checklist["coverage_complete"])
            points = {p["point_id"]: p for p in checklist["points"]}
            self.assertEqual(points["Q1"]["clause_ids"], ["GB55037-2022-4.2.3"])
            self.assertEqual(points["Q2"]["clause_ids"], ["NB-LOCAL-2024-03"])

            sentences = res["payload"]["grounding"]["memo_sentences"]
            q1 = [s for s in sentences if s["question_point_id"] == "Q1"]
            q2 = [s for s in sentences if s["question_point_id"] == "Q2"]
            self.assertTrue(any("安全出口" in s["quoted_excerpt"] and "60米" in s["quoted_excerpt"]
                                for s in q1))
            self.assertTrue(any("事故废水导流收集池" in s["quoted_excerpt"] for s in q2))
            # Jurisdiction/secret clauses of the HZ principal must not leak into
            # the Ningbo session checklist.
            cited = {s["cited_clause_id"] for s in sentences}
            self.assertNotIn("HZ-LOCAL-2025-12", cited)
            self.assertNotIn("HZ-SECRET-2025-01", cited)
            assert_every_quote_byte_aligned(self, router, res)

    def test_checklist_persisted_in_transcript_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            router = self._router(tmpdir)
            res = self._ask(router, COMPOSITE_QUERY, history=HZ_HIGHRISE_HISTORY)
            self.assertTrue(res["grounded_pass"])
            recent = router.transcripts.recent_transcripts(limit=5)
            self.assertEqual(len(recent), 1)
            payload = recent[0]["payload"]
            self.assertEqual(payload["checklist"]["total_point_count"], 2)
            self.assertEqual(
                [s["question_point_id"] for s in payload["grounding"]["memo_sentences"]],
                ["Q1", "Q1", "Q2"],
            )

    def test_cli_ask_code_doubling_outputs_aligned_condition_quote(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "cli-checklist.db"
            proc = subprocess.run(
                [
                    sys.executable, "-m", "fire_code_rag.cli", "ask-code",
                    "--query", DOUBLING_QUERY,
                    "--brigade", "HZ-ZHIDUI-01",
                    "--battalion", "XH-DADUI-01",
                    "--role", "FIELD_INSPECTOR",
                    "--db-path", str(db_path),
                ],
                cwd=str(PROJECT_ROOT),
                env={"PYTHONPATH": str(PROJECT_ROOT / "src"), "PATH": os.environ["PATH"]},
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
            self.assertTrue(data["grounded_pass"])
            quotes = [s["quoted_excerpt"] for s in data["payload"]["grounding"]["memo_sentences"]]
            self.assertTrue(any("增加1.0倍" in q and "一、二级" in q for q in quotes))


class TestGroundingServiceChecklistDirect(unittest.TestCase):
    """The new service facade audits every generated span as grounded."""

    def test_synthesize_checklist_returns_passing_audit(self) -> None:
        with (SAMPLE_DIR / "fire_code_clauses.json").open("r", encoding="utf-8") as handle:
            all_clauses = tuple(json.load(handle))
        active = tuple(c for c in all_clauses if c["status"] == "ACTIVE")
        retriever = ClauseHybridRetrieverService()
        q1 = retriever.retrieve(
            RetrievalRequest(
                rewritten_query="自喷面积加倍怎么规定",
                authorized_active_clauses=active,
                config_hash="h",
                top_k=4,
            )
        )
        synthesis = CitationGroundingCheckService().synthesize_checklist(
            (
                ChecklistPointInput(
                    point_id="Q1",
                    point_index=1,
                    question_text="自喷面积加倍怎么规定",
                    intent_tags=("DOUBLING", "AREA_LIMIT"),
                    retrieval_result=q1,
                ),
            ),
            active,
            all_clauses,
        )
        self.assertTrue(synthesis.audit.grounded_pass)
        self.assertEqual(synthesis.audit.ungrounded_count, 0)
        self.assertTrue(synthesis.checklist.coverage_complete)
        self.assertEqual(synthesis.audit.total_sentences, 1)


if __name__ == "__main__":
    unittest.main()
