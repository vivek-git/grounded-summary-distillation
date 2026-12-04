"""Full-run checks: exact streaming map, corpus coverage, and checkpointed gradients."""

import importlib.util
import unittest

import numpy as np

from grounded_summary.distillation import fit_procrustes
from grounded_summary.kd_encoding import segment_offsets


class AssistantOffsetTests(unittest.TestCase):
    def test_repeated_reference_can_select_only_the_assistant_occurrence(self):
        rendered = "user: yes; assistant: yes"
        offsets = [(6, 9), (22, 25)]
        values = segment_offsets(rendered, "yes", offsets, start=22)
        self.assertEqual(values, [(0, 0), (0, 3)])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"), "training runtime not installed")
class FullRuntimeTests(unittest.TestCase):
    def test_explicit_causal_mask_preserves_native_qwen_states_and_gradients(self):
        import torch
        self._assert_explicit_mask_parity("cpu", torch.float32, 1e-6, 1e-5)

    def test_cuda_explicit_mask_checkpointing_preserves_native_qwen(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self._assert_explicit_mask_parity("cuda", torch.bfloat16, 5e-3, 3e-2)

    def _assert_explicit_mask_parity(self, device, dtype, atol, rtol):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from grounded_summary.platos_kd import student_forward
        torch.manual_seed(64)
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        config._attn_implementation = "sdpa"
        model = get_peft_model(Qwen3ForCausalLM(config).to(device=device, dtype=dtype), LoraConfig(r=2, lora_alpha=4,
                               target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        examples = [{"student_ids": [2, 3, 4, 5, 6], "anchors": [{"student_token_index": 2}], "human_target_positions": [3, 4]},
                    {"student_ids": [2, 3, 4], "anchors": [{"student_token_index": 1}], "human_target_positions": []}]
        outputs, gradients = [], []
        for explicit in [False, True]:
            model.zero_grad(set_to_none=True)
            if explicit:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            states, ce, tokens = student_forward(model, examples, 2, 0, device, True,
                checkpoint_human_head=explicit, explicit_causal_mask=explicit)
            objective = ce / tokens + sum(value.square().mean() for value in states)
            objective.backward()
            outputs.append([value.detach().clone() for value in states] + [ce.detach().clone()])
            gradients.append({name: value.grad.clone() for name, value in model.named_parameters()
                              if value.requires_grad and value.grad is not None})
        for left, right in zip(outputs[0], outputs[1], strict=True):
            torch.testing.assert_close(left, right, atol=atol, rtol=rtol)
        for name in gradients[0]:
            torch.testing.assert_close(gradients[0][name], gradients[1][name], atol=atol, rtol=rtol)

    def test_streaming_statistics_match_dense_procrustes(self):
        from grounded_summary.full_kd import ProcrustesMoments
        rng = np.random.default_rng(67)
        x, y = rng.normal(size=(101, 9)), rng.normal(size=(101, 4))
        x += np.arange(9)
        y += np.arange(4)
        dense = fit_procrustes(x, y)
        streaming = ProcrustesMoments(9, 4)
        for start in range(0, len(x), 13):
            streaming.add(x[start:start + 13], y[start:start + 13])
        actual, rank = streaming.fit()
        self.assertEqual(rank, dense.effective_rank)
        self.assertEqual(streaming.n, 101)
        np.testing.assert_allclose(actual["rotation"], dense.rotation, atol=1e-7)
        np.testing.assert_allclose(actual["teacher_mean"], dense.teacher_mean, rtol=1e-7)
        self.assertAlmostEqual(actual["scale"], dense.scale, places=12)

    def test_epoch_and_microbatches_cover_all_training_records(self):
        from types import SimpleNamespace
        from grounded_summary.full_kd import epoch_order, microbatches
        data = SimpleNamespace(rows=[{"split": "train" if i < 37 else "validation",
            "human_summary_target": i % 7 == 0, "student_tokens": 3 * i + 2} for i in range(42)])
        config = {"student_microbatch_size": 4, "student_microbatch_tokens": 180}
        order = epoch_order(data, 12, 0)
        self.assertEqual(set(order), set(range(37)))
        self.assertEqual(order, epoch_order(data, 12, 0))
        self.assertNotEqual(order, epoch_order(data, 12, 1))
        batches = list(microbatches(order, data, config))
        visited = [i for batch in batches for i in batch]
        self.assertEqual(sorted(visited), list(range(37)))
        for batch in batches:
            if any(data.rows[i]["human_summary_target"] for i in batch):
                self.assertEqual(len(batch), 1)
            self.assertLessEqual(max(data.rows[i]["student_tokens"] for i in batch) * len(batch), 180)

    def test_native_checkpointing_and_chunked_head_preserve_adapter_gradients(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from grounded_summary.platos_kd import representation_loss, student_forward
        torch.manual_seed(57)
        config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        config._attn_implementation = "sdpa"
        model = get_peft_model(Qwen3ForCausalLM(config), LoraConfig(r=2, lora_alpha=4,
                               target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        example = {"student_ids": [2, 3, 4, 5, 6], "anchors": [{"student_token_index": 1}, {"student_token_index": 3}],
                   "human_target_positions": [3, 4]}
        target = torch.randn(2, 32)
        gradients, losses = [], []
        for checkpointed in [False, True]:
            model.zero_grad(set_to_none=True)
            model.train()
            if checkpointed:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            own, ce, tokens = student_forward(model, [example], 2, 0, "cpu", True,
                                              checkpoint_human_head=checkpointed)
            rep, _, _ = representation_loss(own[0], target)
            loss = 0.1 * rep + ce / tokens
            loss.backward()
            losses.append(loss.detach())
            gradients.append({name: value.grad.clone() for name, value in model.named_parameters()
                              if value.requires_grad and value.grad is not None})
        torch.testing.assert_close(losses[0], losses[1])
        self.assertEqual(gradients[0].keys(), gradients[1].keys())
        self.assertTrue(any(value.abs().sum() > 0 for value in gradients[1].values()))
        for name in gradients[0]:
            torch.testing.assert_close(gradients[0][name], gradients[1][name])

    def test_adapter_optimizer_checkpoint_resumes_the_same_update(self):
        from pathlib import Path
        import tempfile
        import torch
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from grounded_summary.full_kd import save_checkpoint
        from grounded_summary.platos_kd import student_forward

        def create():
            torch.manual_seed(16)
            config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                num_attention_heads=2, num_key_value_heads=1, head_dim=8)
            config._attn_implementation = "sdpa"
            model = get_peft_model(Qwen3ForCausalLM(config), LoraConfig(r=2, lora_alpha=4,
                                   target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
            return model, torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

        example = {"student_ids": [2, 3, 4, 5], "anchors": [{"student_token_index": 1}], "human_target_positions": [2, 3]}

        def update(model, optimizer):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            _, ce, tokens = student_forward(model, [example], 1, 0, "cpu", True)
            (ce / tokens).backward()
            optimizer.step()

        original, optimizer = create()
        update(original, optimizer)
        with tempfile.TemporaryDirectory() as directory:
            save_checkpoint(Path(directory), original, optimizer, 1, {"best_epoch": None}, "fixed-signature")
            saved = torch.load(Path(directory) / "checkpoint.pt", weights_only=True, map_location="cpu")
            self.assertEqual(saved["step"], 1)
            self.assertEqual(saved["selection_signature"], "fixed-signature")
            update(original, optimizer)
            resumed, restored_optimizer = create()
            set_peft_model_state_dict(resumed, saved["adapter"])
            restored_optimizer.load_state_dict(saved["optimizer"])
            update(resumed, restored_optimizer)
            for (name, expected), (_, actual) in zip(original.named_parameters(), resumed.named_parameters(), strict=True):
                torch.testing.assert_close(expected, actual, msg=f"Resumed parameter mismatch: {name}")
