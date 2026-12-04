"""Memory-bounded inference for the released Gemma and mT5 checkpoints."""

from __future__ import annotations

import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .streaming_teacher import StreamingGemmaTeacher, load_component


class Float8Linear(nn.Module):
    """Scale a frozen weight to FP8 once and perform the linear operation in BF16."""

    def __init__(self, weight, bias):
        super().__init__()
        maximum = weight.abs().max().item()
        self.scale = 2.0 ** math.ceil(math.log2(maximum / 448)) if maximum else 1.0
        self.register_buffer("packed_weight", (weight / self.scale).to(torch.float8_e4m3fn))
        self.register_buffer("bias", bias)

    def forward(self, values):
        # Power-of-two scaling avoids an additional pass over the unpacked weight.
        return F.linear(values * self.scale, self.packed_weight.to(values.dtype), self.bias)


def load_gemma(snapshot, pack_decoder):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, GenerationConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    cfg = AutoConfig.from_pretrained(snapshot, local_files_only=True).get_text_config()
    cfg._attn_implementation = "sdpa"
    source = StreamingGemmaTeacher(snapshot, cfg.num_hidden_layers)
    cfg = source.model.config
    try:
        with init_empty_weights(include_buffers=False):
            generator = Gemma4ForCausalLM(cfg)
        generator.model = source.model
        for index, block in enumerate(source.model.layers):
            prefix = source.prefix + f"layers.{index}."
            load_component(block, prefix, source.store, source.device)
            if pack_decoder:
                for name, child in list(block.named_modules()):
                    if isinstance(child, nn.Linear):
                        block.set_submodule(name, Float8Linear(child.weight.detach(), child.bias))
        load_component(source.model.norm, source.prefix + "norm.", source.store, source.device)
        if not cfg.tie_word_embeddings:
            raise ValueError("Expected the original Gemma tied output weights")
        head = source.store.tensor(source.prefix + "embed_tokens.weight", source.device)
        generator.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, device="meta")
        generator.lm_head.weight = nn.Parameter(head, requires_grad=False)
        from .streaming_teacher import DiskEmbedding
        class TiedEmbedding(DiskEmbedding):
            def forward(self, input_ids):
                return F.embedding(input_ids, head) * torch.tensor(self.scale, device=head.device, dtype=head.dtype)
        source.model.embed_tokens = TiedEmbedding(source.store, source.prefix + "embed_tokens.weight",
                                                  cfg.hidden_size ** 0.5, source.device)
        generator.generation_config = GenerationConfig.from_pretrained(snapshot, local_files_only=True)
        generator.eval().requires_grad_(False)
        return generator, source
    except BaseException:
        source.close()
        raise


def chunk_mt5_encoder_attention(model, query_chunk=256):
    """Preserve full bidirectional attention and its learned relative-position bias."""

    bias_module = model.encoder.block[0].layer[0].SelfAttention

    def forward(attention, hidden_states, mask=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        shape = (batch, length, attention.n_heads, attention.key_value_proj_dim)
        query = attention.q(hidden_states).reshape(shape).transpose(1, 2)
        key = attention.k(hidden_states).reshape(shape).transpose(1, 2)
        value = attention.v(hidden_states).reshape(shape).transpose(1, 2)

        # Position buckets depend only on the signed distance, so compute a 1D lookup.
        device = hidden_states.device
        distances = torch.arange(1 - length, length, device=device)
        buckets = bias_module._relative_position_bucket(distances,
            bidirectional=True, num_buckets=bias_module.relative_attention_num_buckets,
            max_distance=bias_module.relative_attention_max_distance)
        bias_table = bias_module.relative_attention_bias(buckets).T.contiguous()
        keys = torch.arange(length, device=device)[None, :]
        outputs = []
        for start in range(0, length, query_chunk):
            end = min(start + query_chunk, length)
            offsets = keys - torch.arange(start, end, device=device)[:, None] + length - 1
            bias = bias_table[:, offsets].unsqueeze(0).to(query.dtype)
            if mask is not None:
                chunk_mask = mask[..., start:end, :] if mask.shape[-2] > 1 else mask
                if chunk_mask.dtype == torch.bool:
                    bias = bias.masked_fill(~chunk_mask, torch.finfo(bias.dtype).min)
                else:
                    bias = bias + chunk_mask
            # Pad storage stride for efficient CUDA SDPA while retaining every key.
            tail = (-length) % 8
            if tail:
                bias = F.pad(bias, (0, tail))[..., :length]
            outputs.append(F.scaled_dot_product_attention(query[:, :, start:end], key, value,
                attn_mask=bias, dropout_p=0.0, scale=attention.scaling))
        values = torch.cat(outputs, dim=2).transpose(1, 2).reshape(batch, length, -1)
        return attention.o(values), None, None

    for block in model.encoder.block:
        module = block.layer[0].SelfAttention
        module.forward = MethodType(forward, module)
