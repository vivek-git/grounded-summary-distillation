import copy
from collections import Counter
import unittest

from grounded_summary.collection import content_keys, hotpot_rows, locomo_rows, ordered_group_splits, parse_references, perltqa_rows, sample_rows, squad_rows


class CollectionTests(unittest.TestCase):
    def test_hotpot_keeps_only_oracle_documents_and_valid_spans(self):
        raw = {"id": "h1", "question": "Which city?", "answer": "Paris", "type": "bridge",
               "context": {"title": ["A", "B", "Distractor"], "sentences": [["A links to B. "], ["B is in Paris."], ["No evidence."]]},
               "supporting_facts": {"title": ["A", "B"], "sent_id": [0, 0]}}
        row = next(hotpot_rows([raw], "train", Counter()))
        self.assertEqual(len(row["documents"]), 2)
        self.assertEqual(len(row["eval_metadata"]["evidence_spans"]), 2)
        self.assertNotIn("No evidence.", str(row["documents"]))

    def test_hotpot_bad_support_is_excluded(self):
        rejected = Counter()
        raw = {"id": "h1", "question": "Q", "answer": "A", "context": [["A", ["text"]]], "supporting_facts": [["A", 4]]}
        self.assertEqual(list(hotpot_rows([raw], "train", rejected)), [])
        self.assertEqual(rejected["hotpotqa:invalid_support_reference"], 1)

    def test_squad_abstention_does_not_include_plausible_answer(self):
        raw = {"data": [{"title": "T", "paragraphs": [{"context": "Paris is in France.", "qas": [
            {"id": "q1", "question": "Where in Germany?", "is_impossible": True, "answers": [],
             "plausible_answers": [{"text": "Paris", "answer_start": 0}]}]}]}]}
        row = next(squad_rows(raw, "train", Counter()))
        self.assertTrue(row["eval_metadata"]["is_abstention"])
        self.assertEqual(row["eval_metadata"]["reference_answers"], [])
        self.assertNotIn("plausible_answers", row["eval_metadata"])

    def test_squad_rejects_bad_offsets(self):
        raw = {"data": [{"title": "T", "paragraphs": [{"context": "Paris", "qas": [
            {"id": "q1", "question": "Where?", "answers": [{"text": "Paris", "answer_start": 1}]}]}]}]}
        self.assertEqual(list(squad_rows(raw, "train", Counter())), [])

    def test_person_split_is_deterministic_and_disjoint(self):
        groups = [f"person-{i}" for i in range(10)]
        first, second = ordered_group_splits(groups, 1, 1), ordered_group_splits(list(reversed(groups)), 1, 1)
        self.assertEqual(first, second)
        self.assertEqual(Counter(first.values()), {"train": 8, "validation": 1, "test": 1})

    def test_perltqa_resolves_references_and_preserves_only_reward_labels(self):
        memories = {name: {"profile": {"Age": 30}, "events": {"e1": {"content": "The appointment is on Tuesday."}}}
                    for name in ["A", "B", "C", "D"]}
        raw = [{name: {"events": [{"e1": [{"Question": "When is the appointment?", "Answer": "Tuesday",
                                           "Reference Memory": "['e1']"}]}]}} for name in memories]
        rows = list(perltqa_rows(memories, raw, Counter()))
        self.assertEqual(len(rows), 4)
        self.assertIn("Tuesday", rows[0]["documents"][0]["text"])
        self.assertIsNone(rows[0]["reference_summary"])

    def test_reference_parsing_does_not_execute_code(self):
        self.assertEqual(parse_references("['e1', 'e2']"), ["e1", "e2"])
        self.assertEqual(parse_references("Gender"), ["Gender"])
        self.assertEqual(parse_references("__import__('os').getcwd()"), ["__import__('os').getcwd()"])

    def test_title_keys_block_same_article_across_corpora(self):
        base = {"group_id": "dataset-a:g", "documents": [{"text": "Short text"}], "source_group_keys": ["wiki:shared"]}
        other = {**base, "group_id": "dataset-b:g"}
        self.assertEqual(content_keys(base) & content_keys(other), {"wiki:shared"})

    def test_squad_sampler_controls_abstention_share(self):
        rows = [{"example_id": str(i), "eval_metadata": {"is_abstention": i < 50}} for i in range(100)]
        chosen = sample_rows(rows, 20, "squad_v2")
        self.assertEqual(sum(row["eval_metadata"]["is_abstention"] for row in chosen), 4)
        self.assertEqual(len({row["example_id"] for row in chosen}), 20)
