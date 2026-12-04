"""Exact Gemma text-prefix inference with checkpoint tensors streamed from disk.

This does not quantize or approximate the teacher. Only requested embedding rows
and one decoder block at a time are resident. Native HF decoder operations, PLE,
rotary embeddings and attention masks are retained. Prefix parity must pass on a
small native Gemma model before using this path on a large checkpoint.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open


class PrefixCaptured(Exception):
    pass


def contiguous_runs(ids: list[int]) -> list[tuple[int, int]]:
    runs = []
    for index in ids:
        if runs and index == runs[-1][1]:
            runs[-1] = (runs[-1][0], index + 1)
        else:
            runs.append((index, index + 1))
    return runs


class TensorStore:
    def __init__(self, files: list[Path]):
        self.stack = ExitStack()
        self.entries = {}
        for path in files:
            handle = self.stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            for key in handle.keys():
                if key in self.entries:
                    raise ValueError(f"Ambiguous checkpoint key: {key}")
                self.entries[key] = handle

    def tensor(self, key: str, device):
        return self.entries[key].get_tensor(key).to(device=device)

    def rows(self, key: str, input_ids: torch.Tensor, device):
        cpu_ids = input_ids.detach().to(device="cpu", dtype=torch.int64)
        unique, inverse = torch.unique(cpu_ids, sorted=True, return_inverse=True)
        slices = self.entries[key].get_slice(key)
        selected = torch.cat([slices[start:end] for start, end in contiguous_runs(unique.tolist())], dim=0).to(device)
        return F.embedding(inverse.to(device), selected)

    def close(self):
        self.stack.close()


class DiskEmbedding(nn.Module):
    def __init__(self, store: TensorStore, key: str, scale: float, device):
        super().__init__()
        self.store, self.key, self.scale, self.device = store, key, scale, device

    def forward(self, input_ids):
        values = self.store.rows(self.key, input_ids, self.device)
        scale = torch.tensor(self.scale, device=values.device, dtype=values.dtype)
        return values * scale


def load_component(module: nn.Module, prefix: str, store: TensorStore, device):
    # assign=True binds individual mmapped checkpoint tensors without creating a
    # second full CPU state dict. Each component is at most a decoder block.
    state = {}
    for name, current in module.state_dict().items():
        key = prefix + name
        if key not in store.entries:
            raise KeyError(f"Checkpoint has no tensor for native component: {key}")
        state[name] = store.tensor(key, device)
    module.load_state_dict(state, strict=True, assign=True)
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    # Move nonpersistent rotary/scaling buffers as well.
    for submodule in module.modules():
        for name, value in submodule._buffers.items():
            if value is not None and value.device.type != "meta":
                submodule._buffers[name] = value.to(device)


class StreamingGemmaTeacher:
    def __init__(self, snapshot: Path, layer: int, device="cuda"):
        from accelerate import init_empty_weights
        from transformers import AutoConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

        config = AutoConfig.from_pretrained(snapshot, local_files_only=True).get_text_config()
        if not 1 <= layer <= config.num_hidden_layers:
            raise ValueError("Teacher layer is a one-based decoder block index")
        config._attn_implementation = "sdpa"
        self.device, self.layer = torch.device(device), layer
        self.store = TensorStore(sorted(snapshot.glob("*.safetensors")))
        suffix = "embed_tokens_per_layer.weight"
        candidates = [key[:-len(suffix)] for key in self.store.entries if key.endswith(suffix)]
        if len(candidates) != 1:
            raise ValueError("Could not identify the Gemma text backbone prefix")
        self.prefix = candidates[0]
        with init_empty_weights(include_buffers=False):
            self.model = Gemma4TextModel(config)
        self.model.eval().requires_grad_(False)
        self.model.embed_tokens = DiskEmbedding(self.store, self.prefix + "embed_tokens.weight", config.hidden_size ** 0.5, self.device)
        self.model.embed_tokens_per_layer = DiskEmbedding(self.store, self.prefix + suffix, config.hidden_size_per_layer_input ** 0.5, self.device)
        self.model.rotary_emb.to(self.device)
        for name in ("per_layer_model_projection", "per_layer_projection_norm"):
            load_component(getattr(self.model, name), self.prefix + name + ".", self.store, self.device)

    @torch.no_grad()
    def encode(self, input_ids, attention_mask, anchor_indices: list[list[int]]) -> list[torch.Tensor]:
        captured = []
        handles = []

        def before(index):
            def hook(module, args):
                load_component(module, self.prefix + f"layers.{index}.", self.store, self.device)
            return hook

        def after(index):
            def hook(module, args, output):
                if index + 1 == self.layer:
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured.extend(hidden[i, indices].detach().float().cpu() for i, indices in enumerate(anchor_indices))
                module.to_empty(device="meta")
                if index + 1 == self.layer:
                    raise PrefixCaptured()
            return hook

        try:
            for index in range(self.layer):
                block = self.model.layers[index]
                handles.append(block.register_forward_pre_hook(before(index)))
                handles.append(block.register_forward_hook(after(index)))
            try:
                self.model(input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device), use_cache=False)
            except PrefixCaptured:
                pass
            if len(captured) != input_ids.shape[0]:
                raise RuntimeError("Teacher prefix capture did not finish")
            return captured
        finally:
            for handle in handles:
                handle.remove()
            for block in self.model.layers[:self.layer]:
                if any(parameter.device.type != "meta" for parameter in block.parameters()):
                    block.to_empty(device="meta")

    def close(self):
        self.store.close()
