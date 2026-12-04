"""Native-tokenizer representation KD inspired by Hazy Research's Plato's Key.

Stages: select/encode -> exact teacher prefix cache -> frozen Procrustes map ->
Qwen LoRA updates with representation loss and independently human summary CE.
There is no teacher generation call or vocabulary-index KL in this module.
"""

from __future__ import annotations

from collections import Counter
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .collection import file_hash
from .distillation import fit_procrustes
from .kd_encoding import cache_key, encode_pair, load_tokenizer
from .streaming_teacher import PrefixCaptured, StreamingGemmaTeacher


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def validate_pilot_config(config: dict):
    if config.get("sequence_kd") is not False or config.get("teacher_generated_targets") is not False:
        raise ValueError("This runner forbids sequence KD and teacher-generated targets")
    for name in ("teacher_layer", "student_layer", "anchors_per_segment", "train_per_source", "validation_per_source", "steps", "gradient_accumulation"):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(f"Invalid positive-integer setting: {name}")
    if config["anchors_per_segment"] < 2:
        raise ValueError("At least two candidate anchors per text segment are required")
    if config["summary_format"] != "plain_text_content_pilot":
        raise ValueError("Human references have no claim/citation JSON annotations")


def prepare(root: Path, config: dict, output: Path):
    lock = json.loads((root / config["model_lock"]).read_text(encoding="utf-8"))["models"]
    tokenizers = {role: load_tokenizer(root / info["snapshot"]) for role, info in lock.items()}
    manifest_path = root / config["data_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = []
    rejected = Counter()
    counts = {}
    sources = {"hotpotqa", "squad_v2", "perltqa", "locomo", "qmsum", "ragtruth"}
    for split, quota_key in [("train", "train_per_source"), ("validation", "validation_per_source")]:
        entry = manifest["files"][split]
        path = root / entry["path"]
        if file_hash(path) != entry["sha256"]:
            raise ValueError("Dataset checksum mismatch")
        quota = config[quota_key]
        count = Counter()
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["split"] != split or row["dataset"] not in sources:
                    raise ValueError("Unexpected dataset or split in training/development input")
                if count[row["dataset"]] >= quota:
                    continue
                try:
                    encoded = encode_pair(row, tokenizers["teacher"], tokenizers["student"], config)
                except OverflowError:
                    rejected[f"{split}/{row['dataset']}:native_token_overflow"] += 1
                    continue
                except ValueError as error:
                    rejected[f"{split}/{row['dataset']}:{error}"] += 1
                    continue
                selected.append(encoded)
                count[row["dataset"]] += 1
                if all(count[source] == quota for source in sources):
                    break
        if any(count[source] < quota for source in sources):
            raise ValueError(f"Insufficient native-token-budget examples for {split}: {dict(count)}")
        counts[split] = dict(sorted(count.items()))
    provenance = {"dataset_manifest_sha256": file_hash(manifest_path), "model_revisions": {role: info["revision"] for role, info in lock.items()},
                  "config": config, "counts": counts, "rejected": dict(rejected),
                  "tokenizer_classes": {role: type(value).__name__ for role, value in tokenizers.items()},
                  "tokenizer_sizes": {role: len(value) for role, value in tokenizers.items()},
                  "teacher_generated_targets": 0, "longmemeval_examples_used": 0}
    feature_key = {"teacher_layer": config["teacher_layer"], "student_layer": config["student_layer"],
                   "models": provenance["model_revisions"], "encoded": selected, "torch_version": torch.__version__,
                   "transformers_version": importlib.metadata.version("transformers"),
                   "streamed_loader_sha256": file_hash(Path(__file__).with_name("streaming_teacher.py"))}
    signature = hashlib.sha256(json.dumps(feature_key, sort_keys=True).encode()).hexdigest()
    previous_path = output / "cache.provenance.json"
    if previous_path.exists() and json.loads(previous_path.read_text())["signature"] != signature:
        raise ValueError("Cached representations belong to a different model/layer/prompt selection; use a new output directory")
    write_json(previous_path, {"signature": signature, "teacher_layer": config["teacher_layer"], "student_layer": config["student_layer"]})
    write_json(output / "encoded.json", selected)
    write_json(output / "selection.json", provenance)
    return selected, tokenizers, lock


def pad_inputs(examples, role, pad_id, device):
    sequences = [example[f"{role}_ids"] for example in examples]
    length = max(map(len, sequences))
    ids = torch.full((len(examples), length), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for index, sequence in enumerate(sequences):
        ids[index, :len(sequence)] = torch.tensor(sequence, device=device)
        mask[index, :len(sequence)] = 1
    return ids, mask


def backbone(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model


def student_forward(model, examples, layer, pad_id, device, need_human_ce=False, checkpoint_human_head=False,
                    explicit_causal_mask=False):
    ids, mask = pad_inputs(examples, "student", pad_id, device)
    captured = []
    base = backbone(model)
    if explicit_causal_mask:
        if any(kind != "full_attention" for kind in base.config.layer_types):
            raise ValueError("Explicit Qwen mask path requires full-attention decoder layers")
        positions = torch.arange(ids.shape[1], device=device)
        causal = positions[:, None] >= positions[None, :]
        # An explicit mask makes native HF SDPA repeat KV heads instead of
        # enabling GQA, which falls back to quadratic math on this Windows build.
        mask = {"full_attention": causal[None, None, :, :] & mask.bool()[:, None, None, :]}
    human = need_human_ce and any(example["human_target_positions"] for example in examples)

    def capture(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.extend(hidden[index, [a["student_token_index"] for a in example["anchors"]]]
                        for index, example in enumerate(examples))
        if not human:
            raise PrefixCaptured()

    handle = base.layers[layer - 1].register_forward_hook(capture)
    result = None
    try:
        try:
            result = base(input_ids=ids, attention_mask=mask, use_cache=False)
        except PrefixCaptured:
            pass
    finally:
        handle.remove()
    if len(captured) != len(examples):
        raise RuntimeError("Student intermediate-state hook did not capture every example")
    ce_sum = torch.zeros((), device=device)
    ce_tokens = 0
    if human:
        unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
        for row, example in enumerate(examples):
            positions = example["human_target_positions"]
            # Chunk only the vocabulary projection; prompt tokens are never CE targets.
            for start in range(0, len(positions), 16):
                indices = torch.tensor(positions[start:start + 16], device=device)
                hidden = result.last_hidden_state[row, indices - 1]
                if checkpoint_human_head and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    ce_sum = ce_sum + checkpoint(
                        lambda vectors, labels: F.cross_entropy(unwrapped.lm_head(vectors).float(), labels, reduction="sum"),
                        hidden, ids[row, indices], use_reentrant=False)
                else:
                    logits = unwrapped.lm_head(hidden).float()
                    ce_sum = ce_sum + F.cross_entropy(logits, ids[row, indices], reduction="sum")
                ce_tokens += len(indices)
    return captured, ce_sum, ce_tokens


def collect_cache(root, config, output, examples, tokenizers, lock):
    from transformers import AutoModelForCausalLM

    cache = output / "cache"
    cache.mkdir(exist_ok=True)
    missing = [example for example in examples if not (cache / f"{cache_key(example['example_id'])}.npz").exists()]
    if not missing:
        return
    student = AutoModelForCausalLM.from_pretrained(root / lock["student"]["snapshot"], local_files_only=True,
                                                  dtype=torch.bfloat16, device_map={"": config["student_device"]}, attn_implementation="sdpa")
    student.eval().requires_grad_(False)
    teacher = StreamingGemmaTeacher(root / lock["teacher"]["snapshot"], config["teacher_layer"], config["teacher_device"])
    batch_size = config["teacher_batch_size"]
    started = time.time()
    try:
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            ids, mask = pad_inputs(batch, "teacher", tokenizers["teacher"].pad_token_id, "cpu")
            targets = teacher.encode(ids, mask, [[a["teacher_token_index"] for a in example["anchors"]] for example in batch])
            with torch.no_grad():
                initial, _, _ = student_forward(student, batch, config["student_layer"], tokenizers["student"].pad_token_id, config["student_device"])
            for example, target, own in zip(batch, targets, initial, strict=True):
                t, s = target.numpy(), own.detach().float().cpu().numpy()
                if not np.isfinite(t).all() or not np.isfinite(s).all():
                    raise ValueError("Nonfinite checkpoint hidden states")
                target_path = cache / f"{cache_key(example['example_id'])}.npz"
                temporary = target_path.with_suffix(".npz.partial")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, teacher=t, student_initial=s)
                temporary.replace(target_path)
            print(json.dumps({"stage": "cache", "completed": min(start + len(batch), len(missing)), "total": len(missing),
                              "elapsed_seconds": round(time.time() - started, 1), "gpu_peak_bytes": torch.cuda.max_memory_allocated()}), flush=True)
    finally:
        teacher.close()
        del teacher, student
        gc.collect()
        torch.cuda.empty_cache()


def load_cached(output, example, name):
    with np.load(output / "cache" / f"{cache_key(example['example_id'])}.npz", allow_pickle=False) as data:
        return data[name].copy()


def fit_map(config, output, examples):
    training = [example for example in examples if example["split"] == "train"]
    teacher = np.concatenate([load_cached(output, example, "teacher") for example in training])
    student = np.concatenate([load_cached(output, example, "student_initial") for example in training])
    fitted = fit_procrustes(teacher, student, config["scale_rule"])
    np.savez_compressed(output / "procrustes.npz", teacher_mean=fitted.teacher_mean.astype(np.float32),
                        student_mean=fitted.student_mean.astype(np.float32), rotation=fitted.rotation.astype(np.float32), scale=fitted.scale)
    diagnostics = {"calibration_examples": len(training), "paired_anchors": len(teacher), "teacher_width": teacher.shape[1],
                   "student_width": student.shape[1], "effective_cross_covariance_rank": fitted.effective_rank,
                   "scale": fitted.scale, "scale_rule": fitted.scale_rule,
                   "fit_uses_validation_or_test": False, "teacher_layer": config["teacher_layer"], "student_layer": config["student_layer"]}
    write_json(output / "map.json", diagnostics)
    print(json.dumps({"stage": "fit", **diagnostics}), flush=True)


class FrozenMap(nn.Module):
    def __init__(self, path: Path, device):
        super().__init__()
        with np.load(path, allow_pickle=False) as data:
            for name in ("teacher_mean", "student_mean", "rotation", "scale"):
                self.register_buffer(name, torch.tensor(data[name], device=device, dtype=torch.float32))

    def forward(self, teacher):
        return self.student_mean + self.scale * (teacher.detach().float() - self.teacher_mean) @ self.rotation


def representation_loss(student, mapped_teacher):
    student, target = student.float(), mapped_teacher.detach().float()
    cosine = (1 - F.cosine_similarity(student, target, dim=-1)).mean()
    relative_mse = F.mse_loss(student, target) / target.square().mean().clamp_min(1e-8)
    return cosine + 0.1 * relative_mse, cosine, relative_mse


@torch.no_grad()
def evaluate(model, mapping, examples, config, output, pad_id):
    model.eval()
    totals = Counter()
    for example in examples:
        states, ce_sum, tokens = student_forward(model, [example], config["student_layer"], pad_id, config["student_device"], True)
        teacher = torch.tensor(load_cached(output, example, "teacher"), device=config["student_device"])
        loss, cosine, mse = representation_loss(states[0], mapping(teacher))
        totals["examples"] += 1
        totals["representation_loss_sum"] += loss.item()
        totals["cosine_loss_sum"] += cosine.item()
        totals["relative_mse_sum"] += mse.item()
        totals["human_ce_sum"] += ce_sum.item()
        totals["human_target_tokens"] += tokens
    n = totals["examples"]
    return {"examples": n, "representation_loss": totals["representation_loss_sum"] / n,
            "cosine_loss": totals["cosine_loss_sum"] / n, "relative_mse": totals["relative_mse_sum"] / n,
            "human_summary_nll": totals["human_ce_sum"] / totals["human_target_tokens"] if totals["human_target_tokens"] else None,
            "human_target_tokens": totals["human_target_tokens"]}


def train(root, config, output, examples, tokenizers, lock):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    model = AutoModelForCausalLM.from_pretrained(root / lock["student"]["snapshot"], local_files_only=True,
                                               dtype=torch.bfloat16, device_map={"": config["student_device"]}, attn_implementation="sdpa")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=0.0,
                                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    mapping = FrozenMap(output / "procrustes.npz", config["student_device"])
    training = [example for example in examples if example["split"] == "train"]
    validation = [example for example in examples if example["split"] == "validation"]
    pad_id = tokenizers["student"].pad_token_id
    before = evaluate(model, mapping, validation, config, output, pad_id)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["learning_rate"])
    initial = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
    rng = random.Random(config["seed"])
    schedule = list(training)
    rng.shuffle(schedule)
    history = []
    started = time.time()
    for step in range(config["steps"]):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total, rep_value, ce_value = 0.0, 0.0, 0.0
        for micro in range(config["gradient_accumulation"]):
            position = (step * config["gradient_accumulation"] + micro) % len(schedule)
            example = schedule[position]
            if example["split"] != "train":
                raise AssertionError("Validation example reached the optimizer")
            own, ce_sum, ce_tokens = student_forward(model, [example], config["student_layer"], pad_id, config["student_device"], True)
            target = mapping(torch.tensor(load_cached(output, example, "teacher"), device=config["student_device"]))
            rep, _, _ = representation_loss(own[0], target)
            ce = ce_sum / ce_tokens if ce_tokens else torch.zeros((), device=config["student_device"])
            loss = config["representation_weight"] * rep + config["human_ce_weight"] * ce
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite KD loss")
            (loss / config["gradient_accumulation"]).backward()
            total += loss.item() / config["gradient_accumulation"]
            rep_value += rep.item() / config["gradient_accumulation"]
            ce_value += ce.item() / config["gradient_accumulation"]
        gradient_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        if not torch.isfinite(gradient_norm) or (gradient_norm.item() <= 0 and config["representation_weight"] > 0):
            raise FloatingPointError("Student adapters received no finite gradient")
        optimizer.step()
        record = {"step": step + 1, "loss": total, "representation_loss": rep_value, "human_ce": ce_value,
                  "gradient_norm": gradient_norm.item(), "elapsed_seconds": round(time.time() - started, 1)}
        history.append(record)
        if step == 0 or (step + 1) % 8 == 0:
            print(json.dumps({"stage": "train", **record}), flush=True)
            write_json(output / "history.json", history)
    after = evaluate(model, mapping, validation, config, output, pad_id)
    changed = sum(not torch.equal(initial[name], value.detach()) for name, value in model.named_parameters() if value.requires_grad)
    if changed == 0:
        raise RuntimeError("Optimizer did not update any student adapter")
    model.peft_config["default"].base_model_name_or_path = lock["student"]["model_id"]
    model.peft_config["default"].revision = lock["student"]["revision"]
    model.save_pretrained(output / "adapter", safe_serialization=True, save_embedding_layers=False)
    tokenizers["student"].save_pretrained(output / "adapter")
    report = {"status": "pilot_completed", "representation_weight": config["representation_weight"],
              "model_ids": {role: info["model_id"] for role, info in lock.items()},
              "revisions": {role: info["revision"] for role, info in lock.items()}, "train_examples": len(training),
              "validation_examples": len(validation), "optimizer_steps": config["steps"], "updated_adapter_tensors": changed,
              "teacher_trainable_parameters": 0, "teacher_generated_targets": 0, "sequence_kd": False,
              "longmemeval_used_for_training_or_selection": False, "before": before, "after": after,
              "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "claim": "mechanistic_and_human_nll_pilot_only_not_a_grounded_summary_benchmark",
              "limitations": ["short native-token-budget cohort", "single seed and fixed layer pair; no shuffled-map control",
                              "no semantic grounding, citation, QA-utility, or LongMemEval score measured"]}
    write_json(output / "history.json", history)
    write_json(output / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def run(root: Path, config_path: Path, stage="all"):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_pilot_config(config)
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot configuration requires the local CUDA GPU")
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    output = root / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    examples, tokenizers, lock = prepare(root, config, output)
    if stage == "prepare":
        return
    for role, info in lock.items():
        expected_id = "google/gemma-4-E4B-it" if role == "teacher" else "Qwen/Qwen3-0.6B"
        if info["model_id"] != expected_id:
            raise ValueError("Checkpoint is not the requested teacher/student")
        weights = [name for name in info["files"] if name.endswith(".safetensors")]
        if not weights:
            raise ValueError(f"No complete checkpoint weights for {role}")
        for name in weights:
            if file_hash(root / info["snapshot"] / name) != info["files"][name]["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch: {role}/{name}")
    feature_source = config.get("feature_source")
    if feature_source:
        source = root / feature_source
        original_signature = json.loads((source / "cache.provenance.json").read_text())["signature"]
        own_signature = json.loads((output / "cache.provenance.json").read_text())["signature"]
        if original_signature != own_signature:
            raise ValueError("Feature reuse requires exactly the same models, layers, prompts and selected examples")
        (output / "cache").mkdir(exist_ok=True)
        for example in examples:
            name = f"{cache_key(example['example_id'])}.npz"
            shutil.copyfile(source / "cache" / name, output / "cache" / name)
    collect_cache(root, config, output, examples, tokenizers, lock)
    if stage == "cache":
        return
    if feature_source:
        shutil.copyfile(root / feature_source / "procrustes.npz", output / "procrustes.npz")
        shutil.copyfile(root / feature_source / "map.json", output / "map.json")
    else:
        fit_map(config, output, examples)
    if stage == "fit":
        return
    return train(root, config, output, examples, tokenizers, lock)
