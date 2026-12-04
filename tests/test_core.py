from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from grounded_summary.alignment import char_offsets_to_bytes, common_end_anchors
from grounded_summary.cli import main, synthetic_demo
from grounded_summary.data import audit_splits, load_records, longmemeval_oracle, qmsum, ragtruth, write_jsonl
from grounded_summary.distillation import cosine_representation_loss, fit_procrustes
from grounded_summary.evaluation import structural_grounding_report
from grounded_summary.policy import human_training_target, validate_config
from grounded_summary.prompting import render_input


def memory_fixture():
    return {"question_id": "q1", "question_type": "knowledge-update", "question": "When is launch?",
            "question_date": "2026-03-03", "answer": "SECRET_REFERENCE_VALUE",
            "haystack_session_ids": ["s1"], "haystack_dates": ["2026-03-02"],
            "haystack_sessions": [[{"role": "user", "content": "Launch is March 20.", "has_answer": True}]],
            "answer_session_ids": ["s1"]}


def meeting_fixture():
    return {"meeting_transcripts": [{"speaker": "A", "content": "We should launch in June."},
                                     {"speaker": "B", "content": "Agreed; June is the launch month."},
                                     {"speaker": "A", "content": "Other business follows."}],
            "specific_query_list": [{"query": "What was agreed about launch?",
                                     "answer": "The participants agreed to a June launch.",
                                     "relevant_text_span": [["0", "1"]]}]}


class DatasetTests(unittest.TestCase):
    def test_oracle_labels_are_separate(self):
        row = longmemeval_oracle([memory_fixture()])[0]
        prompt = render_input(row)
        self.assertNotIn("SECRET_REFERENCE_VALUE", prompt)
        self.assertNotIn("has_answer", prompt)
        self.assertNotIn("answer_session_ids", prompt)
        self.assertIn("Launch is March 20.", prompt)
        self.assertIsNone(row["reference_summary"])
        self.assertEqual(row["split"], "test")
        self.assertEqual(row["eval_metadata"]["evidence_turns"], [{"doc_id": "s1", "turn_index": 0}])

    def test_mismatched_oracle_arrays_fail(self):
        raw = memory_fixture()
        raw["haystack_dates"] = []
        with self.assertRaises(ValueError):
            longmemeval_oracle([raw])

    def test_missing_oracle_session_fails(self):
        raw = memory_fixture()
        raw["answer_session_ids"] = ["missing"]
        with self.assertRaises(ValueError):
            longmemeval_oracle([raw])

    def test_abstention_can_have_no_documents(self):
        raw = memory_fixture()
        raw.update(question_id="q_abs", haystack_session_ids=[], haystack_dates=[],
                   haystack_sessions=[], answer_session_ids=[])
        row = longmemeval_oracle([raw])[0]
        self.assertTrue(row["eval_metadata"]["is_abstention"])
        self.assertEqual(row["documents"], [])

    def test_qmsum_inclusive_ranges_and_human_provenance(self):
        row = qmsum([meeting_fixture()], "train")[0]
        self.assertEqual([doc["doc_id"] for doc in row["documents"]], ["utterance-0", "utterance-1"])
        self.assertEqual(human_training_target(row), meeting_fixture()["specific_query_list"][0]["answer"])
        self.assertNotIn("participants agreed", render_input(row))

    def test_qmsum_group_stays_same_across_queries(self):
        raw = meeting_fixture()
        raw["specific_query_list"].append({"query": "When is the launch?", "answer": "June.",
                                            "relevant_text_span": [["0", "0"]]})
        rows = qmsum([raw], "train")
        self.assertNotEqual(rows[0]["example_id"], rows[1]["example_id"])
        self.assertEqual(rows[0]["group_id"], rows[1]["group_id"])

    def test_qmsum_range_validation(self):
        raw = meeting_fixture()
        raw["specific_query_list"][0]["relevant_text_span"] = [[0, 3]]
        with self.assertRaises(ValueError):
            qmsum([raw], "train")

    def test_ragtruth_join_preserves_annotations_without_targets(self):
        source = {"source_id": "1", "task_type": "QA", "source": "MARCO",
                  "source_info": {"question": "When?", "passages": "passage 1: launch is June."}}
        response = {"id": "r1", "source_id": "1", "response": "CANDIDATE_HALLUCINATION",
                    "split": "train", "quality": "good", "labels": [{"implicit_true": True}]}
        row = ragtruth([source], [response])[0]
        self.assertEqual(row["eval_metadata"]["candidates"], [response])
        self.assertNotIn("CANDIDATE_HALLUCINATION", render_input(row))
        self.assertIsNone(row["reference_summary"])
        with self.assertRaises(ValueError):
            human_training_target(row)

    def test_ragtruth_summary_is_not_query_focused(self):
        source = {"source_id": "1", "task_type": "Summary", "source_info": "Some news source."}
        response = {"id": "1", "source_id": "1", "split": "test"}
        row = ragtruth([source], [response])[0]
        self.assertFalse(row["eval_metadata"]["query_focused"])
        self.assertEqual(row["evidence_origin"], "supplied_source")

    def test_ragtruth_mixed_response_splits_fail(self):
        source = {"source_id": "1", "task_type": "Summary", "source_info": "News."}
        responses = [{"id": "r1", "source_id": "1", "split": "train"},
                     {"id": "r2", "source_id": "1", "split": "test"}]
        with self.assertRaises(ValueError):
            ragtruth([source], responses)

    def test_group_leakage_is_rejected(self):
        first = qmsum([meeting_fixture()], "train")[0]
        second = copy.deepcopy(first)
        second.update(example_id="different-query", split="test")
        with self.assertRaisesRegex(ValueError, "Group leakage"):
            audit_splits([first, second])

    def test_document_leakage_across_dataset_ids_is_rejected(self):
        first = qmsum([meeting_fixture()], "train")[0]
        first["documents"][0]["text"] = "Substantial shared source material. " * 10
        second = copy.deepcopy(first)
        second.update(example_id="other:q", group_id="other:group", dataset="other", split="test")
        with self.assertRaisesRegex(ValueError, "Document leakage"):
            audit_splits([first, second])

    def test_jsonl_round_trip_unicode(self):
        row = qmsum([meeting_fixture()], "train")[0]
        row["query"] += " café 😀"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.jsonl"
            write_jsonl(path, [row])
            self.assertEqual(load_records(path), [row])


class AlignmentTests(unittest.TestCase):
    def test_unicode_byte_coordinates(self):
        self.assertEqual(char_offsets_to_bytes("aé😀", [(0, 0), (0, 1), (1, 2), (2, 3)]),
                         [(0, 0), (0, 1), (1, 3), (3, 7)])

    def test_unequal_token_indices_match_same_text_end(self):
        anchors = common_end_anchors("abcdef", [(0, 2), (2, 4), (4, 6)],
                                     [(0, 1), (1, 4), (4, 5), (5, 6)], [4, 6])
        self.assertEqual([(a.byte_end, a.teacher_token_index, a.student_token_index) for a in anchors],
                         [(4, 1, 1), (6, 2, 3)])

    def test_no_future_token_crossing_anchor(self):
        anchors = common_end_anchors("abcdef", [(0, 3), (3, 6)], [(0, 2), (2, 3), (3, 6)],
                                     [4], max_retreat_bytes=1)
        self.assertEqual(anchors[0].byte_end, 3)
        self.assertEqual(anchors[0].teacher_token_index, 0)

    def test_excessive_retreat_is_dropped(self):
        self.assertEqual(common_end_anchors("abcdef", [(0, 6)], [(0, 3), (3, 6)], [3]), [])
        self.assertEqual(common_end_anchors("abcdef", [(0, 2), (2, 6)], [(0, 2), (2, 6)],
                                           [5], max_retreat_bytes=2), [])

    def test_special_tokens_and_shared_unicode_subtokens(self):
        anchor = common_end_anchors("é", [(0, 0), (0, 1), (0, 1)], [(0, 1)], [1])[0]
        self.assertEqual((anchor.byte_end, anchor.teacher_token_index), (2, 2))

    def test_invalid_offsets_fail(self):
        with self.assertRaises(ValueError):
            char_offsets_to_bytes("a", [(0, 2)])
        with self.assertRaises(ValueError):
            common_end_anchors("abcd", [(0, 4), (0, 2)], [(0, 4)], [4])


class DistillationTests(unittest.TestCase):
    def test_known_rotation_and_scale_recover_held_out_states(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(80, 5))
        rotation, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        bias = rng.normal(size=5)
        mapping = fit_procrustes(x, 2.3 * x @ rotation + bias)
        held_out = rng.normal(size=(10, 5))
        np.testing.assert_allclose(mapping.transform(held_out), 2.3 * held_out @ rotation + bias, atol=1e-10)
        self.assertEqual(mapping.effective_rank, 5)

    def test_rectangular_reduction_is_semi_orthogonal(self):
        rng = np.random.default_rng(11)
        x, y = rng.normal(size=(100, 7)), rng.normal(size=(100, 3))
        mapping = fit_procrustes(x, y)
        self.assertEqual(mapping.rotation.shape, (7, 3))
        np.testing.assert_allclose(mapping.rotation.T @ mapping.rotation, np.eye(3), atol=1e-10)
        self.assertEqual(mapping.transform(x).shape, y.shape)

    def test_least_squares_scale_is_best_for_fixed_rotation(self):
        rng = np.random.default_rng(13)
        x, y = rng.normal(size=(100, 6)), rng.normal(size=(100, 2))
        frob, least_squares = fit_procrustes(x, y), fit_procrustes(x, y, "least_squares")
        self.assertLessEqual(np.mean((least_squares.transform(x) - y) ** 2),
                             np.mean((frob.transform(x) - y) ** 2) + 1e-12)

    def test_collapsed_or_unpaired_states_rejected(self):
        with self.assertRaises(ValueError):
            fit_procrustes(np.ones((3, 4)), np.ones((3, 2)))
        with self.assertRaises(ValueError):
            fit_procrustes(np.ones((3, 4)), np.ones((4, 2)))

    def test_cosine_masks_zero_anchors(self):
        x = np.array([[1, 2], [0, 0]], dtype=float)
        self.assertAlmostEqual(cosine_representation_loss(x, 3 * x), 0)
        with self.assertRaises(ValueError):
            cosine_representation_loss(np.zeros((2, 3)), np.zeros((2, 3)))


class PolicyAndEvaluationTests(unittest.TestCase):
    def test_config_rejects_sequence_kd_and_requires_pins_for_runs(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "configs" / "study.json").read_text())
        self.assertEqual(validate_config(config), [])
        self.assertEqual(validate_config(config, require_pins=True), [])
        config["teacher"]["revision"] = None
        with self.assertRaises(ValueError):
            validate_config(config, require_pins=True)
        config["policy"]["sequence_kd"] = True
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_experiment_cannot_enable_teacher_generation(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "configs" / "study.json").read_text())
        config["experiments"][0]["teacher_generation_probability"] = 0.1
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_evaluation_data_cannot_be_configured_for_generator_training(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "configs" / "study.json").read_text())
        config["data"]["generator_train"] = "longmemeval/test"
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_teacher_targets_rejected(self):
        row = qmsum([meeting_fixture()], "train")[0]
        row["target_provenance"]["kind"] = "teacher"
        with self.assertRaises(ValueError):
            human_training_target(row)

    def test_exact_quote_does_not_claim_semantic_grounding(self):
        demo = synthetic_demo()
        report = demo["structural_report"]
        self.assertTrue(report["valid"])
        self.assertEqual(report["semantic_support"], "not_evaluated")
        demo["prediction"]["claims"][0]["text"] = "The launch is on Mars."
        self.assertTrue(structural_grounding_report(demo["record"], demo["prediction"])["valid"])

    def test_quote_mismatch_unknown_doc_and_bool_offsets_fail(self):
        demo = synthetic_demo()
        prediction = demo["prediction"]
        citation = prediction["claims"][0]["citations"][0]
        citation["quote"] = "fabricated"
        self.assertFalse(structural_grounding_report(demo["record"], prediction)["valid"])
        citation["doc_id"] = "invented"
        self.assertFalse(structural_grounding_report(demo["record"], prediction)["valid"])
        citation.update(doc_id="s2", start=True)
        self.assertFalse(structural_grounding_report(demo["record"], prediction)["valid"])

    def test_abstention_schema(self):
        row = longmemeval_oracle([memory_fixture()])[0]
        self.assertTrue(structural_grounding_report(row, {"abstain": True, "claims": []})["valid"])
        self.assertFalse(structural_grounding_report(row, {"abstain": False, "claims": []})["valid"])
        self.assertFalse(structural_grounding_report(row, {"abstain": True, "claims": [], "summary": "extra"})["valid"])

    def test_cli_demo_writes_checked_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo.json"
            main(["demo", "--output", str(path)])
            result = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(result["structural_report"]["valid"])
            self.assertLess(result["procrustes"]["held_out_max_abs_error"], 1e-10)


if __name__ == "__main__":
    unittest.main()
