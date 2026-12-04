"""Architecture, alignment and gradient checks for the real-model KD runner."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

from grounded_summary.kd_encoding import content_boundaries, requested_boundaries, segment_offsets
from grounded_summary.prompting import render_input


class NativeOffsetTests(unittest.TestCase):
    def test_template_indices_are_preserved_when_rebased(self):
        result = segment_offsets("<user>café</user>", "café", [(0, 6), (6, 9), (9, 10), (10, 17)])
        self.assertEqual(result, [(0, 0), (0, 3), (3, 4), (0, 0)])

    def test_ambiguous_or_missing_payload_fails(self):
        with self.assertRaises(ValueError):
            segment_offsets("same same", "same", [(0, 4)])
        with self.assertRaises(ValueError):
            segment_offsets("missing", "other", [(0, 7)])

    def test_boundary_subsampling_keeps_last_end(self):
        text = "One. Two. Three. Four. Five. Six."
        values = requested_boundaries(text, 3)
        self.assertEqual(len(values), 3)
        self.assertEqual(values[-1], len(text))

    def test_input_anchors_are_in_query_or_evidence_text(self):
        row = {"example_id": "test:1", "dataset": "test", "split": "train", "group_id": "test:g", "query": "When is launch?",
               "evidence_origin": "oracle", "documents": [{"doc_id": "d1", "text": "Launch is Tuesday.\nIt was moved from Monday."}]}
        prompt = render_input(row)
        ends = content_boundaries(row, prompt, 8)
        self.assertIn(prompt.index("When is launch?") + len("When is launch?"), ends)
        self.assertTrue(all(prompt[end - 1] in ".?n" for end in ends))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"), "training runtime not installed")
class StudentGradientTests(unittest.TestCase):
    def test_prefix_kd_and_human_ce_update_student_adapters(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from grounded_summary.platos_kd import representation_loss, student_forward, validate_pilot_config

        torch.manual_seed(3)
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        config._attn_implementation = "sdpa"
        model = get_peft_model(Qwen3ForCausalLM(config), LoraConfig(r=2, lora_alpha=4,
                                                                target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        example = {"student_ids": [2, 3, 4, 5, 6], "anchors": [{"student_token_index": 1}, {"student_token_index": 3}],
                   "human_target_positions": []}
        own, ce, tokens = student_forward(model, [example], 2, 0, "cpu", True)
        teacher_target = torch.randn(2, 32, requires_grad=True)
        loss, _, _ = representation_loss(own[0], teacher_target)
        loss.backward()
        self.assertIsNone(teacher_target.grad)
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad))
        model.zero_grad(set_to_none=True)
        example["human_target_positions"] = [3, 4]
        _, ce, tokens = student_forward(model, [example], 2, 0, "cpu", True)
        self.assertEqual(tokens, 2)
        (ce / tokens).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"), "training runtime not installed")
class StreamedTeacherParityTests(unittest.TestCase):
    def test_exact_native_gemma_prefix_matches_streamed_prefix(self):
        import torch
        self._assert_parity("cpu", torch.float32, 1e-6, 1e-5)

    def test_bfloat16_cuda_prefix_matches_native_gemma(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        self._assert_parity("cuda", torch.bfloat16, 1e-4, 1e-4)

    def _assert_parity(self, device, dtype, atol, rtol):
        import torch
        from safetensors.torch import save_file
        from transformers import Gemma4Config, Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel
        from grounded_summary.streaming_teacher import StreamingGemmaTeacher

        torch.manual_seed(17)
        text_config = Gemma4TextConfig(vocab_size=64, vocab_size_per_layer_input=64, hidden_size=32,
                                      intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=8, global_head_dim=8,
                                      hidden_size_per_layer_input=4, num_kv_shared_layers=0,
                                      layer_types=["sliding_attention", "full_attention", "full_attention"],
                                      sliding_window=16, max_position_embeddings=64)
        text_config._attn_implementation = "sdpa"
        native = Gemma4TextModel(text_config).eval()
        for parameter in native.parameters():
            parameter.data = parameter.data.to(dtype=dtype)
        native.to(device)
        input_ids = torch.tensor([[2, 4, 6, 8, 10], [2, 5, 7, 0, 0]])
        attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        indices = [[1, 4], [1, 2]]
        states = []
        handle = native.layers[1].register_forward_hook(lambda module, args, output: states.append(output.detach().clone()))
        with torch.no_grad():
            native(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device), use_cache=False)
        handle.remove()
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder)
            Gemma4Config(text_config=text_config.to_dict()).save_pretrained(snapshot)
            save_file({"model.language_model." + key: value.detach().cpu().contiguous() for key, value in native.state_dict().items()},
                      str(snapshot / "model.safetensors"))
            streamed = StreamingGemmaTeacher(snapshot, layer=2, device=device)
            actual = streamed.encode(input_ids, attention_mask, indices)
            for row, anchors in enumerate(indices):
                torch.testing.assert_close(actual[row], states[0][row, anchors].float().cpu(), atol=atol, rtol=rtol)
            self.assertTrue(all(parameter.device.type == "meta" for block in streamed.model.layers for parameter in block.parameters()))
            self.assertFalse(any(parameter.requires_grad for parameter in streamed.model.parameters()))
            streamed.close()
            # Residency changes lifetime, never native checkpoint operations.
            from grounded_summary.full_kd import ResidentPrefixTeacher
            resident = ResidentPrefixTeacher(snapshot, layer=2, device=device)
            for outputs in [resident.encode(input_ids, attention_mask, indices),
                            resident.encode(input_ids, attention_mask, indices)]:
                for row, anchors in enumerate(indices):
                    torch.testing.assert_close(outputs[row], states[0][row, anchors].float().cpu(), atol=atol, rtol=rtol)
            resident.release_prefix()
            outputs = resident.encode(input_ids, attention_mask, indices)
            for row, anchors in enumerate(indices):
                torch.testing.assert_close(outputs[row], states[0][row, anchors].float().cpu(), atol=atol, rtol=rtol)
            resident.close()
