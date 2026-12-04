"""Benchmark coverage, native full-depth judging, and cached-generation parity."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"), "training runtime unavailable")
class OracleEvaluationTests(unittest.TestCase):
    def test_full_depth_streamed_judge_matches_native_shared_kv_model(self):
        import torch
        from safetensors.torch import save_file
        from transformers import Gemma4TextConfig, Gemma4ForCausalLM
        from grounded_summary.oracle_judge import FullGemmaBinaryJudge
        torch.manual_seed(22)
        config = Gemma4TextConfig(vocab_size=64, vocab_size_per_layer_input=64, hidden_size=32,
            intermediate_size=64, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, global_head_dim=8, hidden_size_per_layer_input=4, num_kv_shared_layers=2,
            layer_types=["sliding_attention", "full_attention"] * 3, sliding_window=16,
            max_position_embeddings=128, final_logit_softcapping=30.0, tie_word_embeddings=True)
        config._attn_implementation = "sdpa"
        native = Gemma4ForCausalLM(config).eval().requires_grad_(False)
        class Tokenizer:
            pad_token_id = 0
            def __call__(self, text, **kwargs):
                return {"input_ids": [{"yes": 3, "Yes": 5, "no": 7, "No": 9}[text]]}
        sequences = [[2, 4, 6, 8, 10], [2, 5, 7]]
        ids = torch.tensor([[2, 4, 6, 8, 10], [2, 5, 7, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        with torch.inference_mode():
            logits = native(input_ids=ids, attention_mask=mask, use_cache=False).logits
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            config.save_pretrained(snapshot)
            save_file({key: value.detach().cpu().clone().contiguous() for key, value in native.state_dict().items()},
                      str(snapshot / "model.safetensors"))
            judge = FullGemmaBinaryJudge(snapshot, Tokenizer(), device="cpu")
            actual = judge.score_ids(sequences)
            for index, sequence in enumerate(sequences):
                expected = logits[index, len(sequence) - 1, [3, 5, 7, 9]]
                torch.testing.assert_close(torch.tensor(actual[index]["label_variant_logits"]), expected, atol=1e-6, rtol=1e-5)
                self.assertEqual(actual[index]["label"], expected[:2].max() > expected[2:].max())
            judge.close()

    def test_chunked_prefill_and_kv_expansion_match_native_generation(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from grounded_summary.longmemeval_eval import native_kv_expansion
        torch.manual_seed(42)
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, pad_token_id=0, eos_token_id=63, bos_token_id=1)
        config._attn_implementation = "sdpa"
        model = Qwen3ForCausalLM(config).eval()
        ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8], [0, 0, 0, 2, 3, 4, 5]])
        mask = (ids != 0).long()
        with torch.inference_mode():
            ordinary = model.generate(ids, attention_mask=mask, max_new_tokens=3, do_sample=False,
                                      return_dict_in_generate=True, output_scores=True)
            with native_kv_expansion():
                chunked = model.generate(ids, attention_mask=mask, max_new_tokens=3, do_sample=False,
                    prefill_chunk_size=3, return_dict_in_generate=True, output_scores=True)
        self.assertTrue(torch.equal(ordinary.sequences, chunked.sequences))
        for left, right in zip(ordinary.scores, chunked.scores, strict=True):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)

    def test_official_rule_variants_are_preserved(self):
        from grounded_summary.oracle_judge import official_prompt_function
        root = Path(__file__).resolve().parents[1]
        prompt, _ = official_prompt_function(root, "configs/longmemeval-eval.sources.lock.json")
        self.assertIn("off-by-one", prompt("temporal-reasoning", "Q", "A", "P"))
        self.assertIn("previous information", prompt("knowledge-update", "Q", "A", "P"))
        self.assertIn("does not need to reflect all", prompt("single-session-preference", "Q", "A", "P"))
        self.assertIn("unanswerable", prompt("multi-session", "Q", "A", "P", True))

    def test_complete_case_accounting_and_paired_uncertainty(self):
        from grounded_summary.oracle_judge import paired_bootstrap, summarize_metrics
        rows = [{"example_id": "longmemeval:q1", "eval_metadata": {"reference_answer": "Paris", "question_type": "multi-session", "is_abstention": False}},
                {"example_id": "longmemeval:q2_abs", "eval_metadata": {"reference_answer": "unknown", "question_type": "single-session-user", "is_abstention": True}}]
        predictions = {"q1": {"status": "generated", "hypothesis": "Paris", "input_tokens": 20},
                       "q2_abs": {"status": "generated", "hypothesis": "unknown", "input_tokens": 20}}
        labels = {"q1": {"label": True}, "q2_abs": {"label": False}}
        metrics, _ = summarize_metrics(rows, predictions, labels)
        self.assertEqual(metrics["overall_accuracy"], 0.5)
        self.assertEqual(metrics["task_averaged_accuracy"], 0.5)
        self.assertEqual(metrics["abstention"]["accuracy"], 0.0)
        with self.assertRaises(ValueError):
            summarize_metrics(rows, {"q1": predictions["q1"]}, labels)
        base, kd = np.array([1, 0, 1, 0]), np.array([1, 1, 1, 0])
        result = paired_bootstrap(base, kd, 1000, 17)
        self.assertEqual(result["kd_minus_base"], 0.25)
        self.assertEqual(result["kd_only_correct"], 1)
        self.assertEqual(result, paired_bootstrap(base, kd, 1000, 17))
