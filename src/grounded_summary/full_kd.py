"""Full-corpus representation KD with bounded host memory and restartable stages."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .collection import file_hash
from .kd_encoding import cache_key, encode_pair, load_tokenizer
from .platos_kd import FrozenMap, load_cached, pad_inputs, representation_loss, student_forward
from .streaming_teacher import PrefixCaptured, StreamingGemmaTeacher, load_component


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def progress(output, stage, **fields):
    value = {"stage": stage, "updated_at_utc": datetime.now(timezone.utc).isoformat(), **fields}
    write_json(output / "progress.json", value)
    print(json.dumps(value), flush=True)


class EncodedDataset:
    """Seek by line offset instead of retaining millions of Python token integers."""

    def __init__(self, path):
        self.path = path
        self.rows = []
        with path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                row = json.loads(line)
                self.rows.append({k: row[k] for k in ["example_id", "dataset", "split", "human_summary_target"]}
                                 | {"offset": offset, "teacher_tokens": len(row["teacher_ids"]),
                                    "student_tokens": len(row["student_ids"]), "anchors": len(row["anchors"])})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.rows[index]["offset"])
            return json.loads(stream.readline())


def prepare(root, config, output, lock, tokenizers):
    manifest_path = root / config["data_manifest"]
    manifest = json.loads(manifest_path.read_text())
    for split in ["train", "validation"]:
        entry = manifest["files"][split]
        if file_hash(root / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {split}")
    identity = {"config": config, "manifest_sha256": file_hash(manifest_path),
                "revisions": {role: info["revision"] for role, info in lock.items()},
                "versions": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "tokenizers"]},
                "encoder_sha256": file_hash(Path(__file__).with_name("kd_encoding.py")),
                "loader_sha256": file_hash(Path(__file__).with_name("streaming_teacher.py"))}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    selected_path, encoded_path = output / "selection.json", output / "encoded.jsonl"
    if selected_path.exists() and encoded_path.exists():
        previous = json.loads(selected_path.read_text())
        if previous["signature"] != signature or previous["encoded_sha256"] != file_hash(encoded_path):
            raise ValueError("Full-run selection/config changed; use a new output directory")
        return EncodedDataset(encoded_path)
    counts, lengths, anchors, seen = Counter(), {role: [] for role in lock}, 0, set()
    temporary = encoded_path.with_suffix(".jsonl.partial")
    started = time.time()
    with temporary.open("w", encoding="utf-8") as destination:
        for split, expected in [("train", config["expected_train_records"]), ("validation", config["expected_validation_records"])]:
            split_count = 0
            with (root / manifest["files"][split]["path"]).open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["split"] != split or row["dataset"] == "longmemeval" or row["example_id"] in seen:
                        raise ValueError("Invalid, held-out, or duplicate row in full training input")
                    # Fail on any encoding/length problem. Full training never drops records.
                    try:
                        encoded = encode_pair(row, tokenizers["teacher"], tokenizers["student"], config)
                    except (ValueError, OverflowError) as error:
                        raise ValueError(f"Full-corpus encoding failed for {row['example_id']}: {error}") from error
                    destination.write(json.dumps(encoded, separators=(",", ":")) + "\n")
                    seen.add(row["example_id"])
                    split_count += 1
                    counts[f"{split}/{row['dataset']}"] += 1
                    for role in lengths:
                        lengths[role].append(len(encoded[f"{role}_ids"]))
                    anchors += len(encoded["anchors"])
                    if len(seen) % 1000 == 0:
                        destination.flush()
                        progress(output, "prepare", encoded=len(seen), elapsed_seconds=round(time.time() - started, 1))
            if split_count != expected:
                raise ValueError(f"Full corpus count mismatch: {split_count} != {expected}")
    temporary.replace(encoded_path)
    selection = {"signature": signature, "identity": identity, "counts": dict(counts),
                 "encoded_sha256": file_hash(encoded_path), "train_examples": config["expected_train_records"],
                 "validation_examples": config["expected_validation_records"], "dropped_records": 0,
                 "truncated_records": 0, "longmemeval_examples_used": 0, "total_anchors": anchors,
                 "native_tokens": {role: {"sum": sum(values), "max": max(values),
                     "p50_p90_p99": np.percentile(values, [50, 90, 99]).tolist()} for role, values in lengths.items()}}
    write_json(selected_path, selection)
    progress(output, "prepared", **{k: v for k, v in selection.items() if k != "identity"})
    return EncodedDataset(encoded_path)


def token_batches(indices, metadata, role, max_batch, max_tokens):
    batch, longest = [], 0
    for index in indices:
        length = metadata[index][f"{role}_tokens"]
        next_longest = max(longest, length)
        if batch and (len(batch) >= max_batch or next_longest * (len(batch) + 1) > max_tokens):
            yield batch
            batch, longest = [], 0
        batch.append(index)
        longest = max(longest, length)
    if batch:
        yield batch


class ResidentPrefixTeacher(StreamingGemmaTeacher):
    """Keep just the requested decoder prefix resident when VRAM permits."""

    def __init__(self, snapshot, layer, device="cuda"):
        super().__init__(snapshot, layer, device)
        self.resident = True
        for index, block in enumerate(self.model.layers[:self.layer]):
            load_component(block, self.prefix + f"layers.{index}.", self.store, self.device)

    def release_prefix(self):
        for block in self.model.layers[:self.layer]:
            block.to_empty(device="meta")
        self.resident = False

    @torch.no_grad()
    def encode(self, input_ids, attention_mask, anchor_indices):
        if not self.resident:
            return super().encode(input_ids, attention_mask, anchor_indices)
        captured = []

        def capture(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured.extend(hidden[i, indices].detach().float().cpu() for i, indices in enumerate(anchor_indices))
            raise PrefixCaptured()

        handle = self.model.layers[self.layer - 1].register_forward_hook(capture)
        try:
            try:
                self.model(input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device), use_cache=False)
            except PrefixCaptured:
                pass
            if len(captured) != input_ids.shape[0]:
                raise RuntimeError("Resident teacher prefix did not capture the full batch")
            return captured
        finally:
            handle.remove()


def collect_cache(root, config, output, data, tokenizers, lock):
    from transformers import AutoModelForCausalLM

    cache = output / "cache"
    cache.mkdir(exist_ok=True)
    missing = [i for i, row in enumerate(data.rows) if not (cache / f"{cache_key(row['example_id'])}.npz").exists()]
    if not missing:
        return
    # Similar lengths reduce padding. Every train/validation input is cached.
    missing.sort(key=lambda i: data.rows[i]["teacher_tokens"])
    student = AutoModelForCausalLM.from_pretrained(root / lock["student"]["snapshot"], local_files_only=True,
        dtype=torch.bfloat16, device_map={"": config["student_device"]}, attn_implementation="sdpa")
    student.eval().requires_grad_(False)
    teacher = ResidentPrefixTeacher(root / lock["teacher"]["snapshot"], config["teacher_layer"], config["teacher_device"])
    write_json(output / "teacher-cache-runtime.json", {"exact_checkpoint_tensors": True,
        "initial_strategy": "selective_disk_embeddings_and_resident_decoder_prefix",
        "fallback_to_block_streaming_on_oom": True, "quantization": False})
    started, completed = time.time(), len(data) - len(missing)

    def encode_batch(indices):
        examples = [data[i] for i in indices]
        try:
            ids, mask = pad_inputs(examples, "teacher", tokenizers["teacher"].pad_token_id, "cpu")
            targets = teacher.encode(ids, mask, [[a["teacher_token_index"] for a in row["anchors"]] for row in examples])
            with torch.no_grad():
                initial, _, _ = student_forward(student, examples, config["student_layer"],
                    tokenizers["student"].pad_token_id, config["student_device"], explicit_causal_mask=True)
            for example, target, own in zip(examples, targets, initial, strict=True):
                t, s = target.numpy(), own.detach().float().cpu().numpy()
                if not np.isfinite(t).all() or not np.isfinite(s).all():
                    raise ValueError("Nonfinite checkpoint states")
                target_path = cache / f"{cache_key(example['example_id'])}.npz"
                temporary = target_path.with_suffix(".npz.partial")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, teacher=t, student_initial=s, student_explicit_causal_mask=np.bool_(True))
                temporary.replace(target_path)
            return len(indices)
        except torch.OutOfMemoryError:
            if teacher.resident:
                teacher.release_prefix()
                torch.cuda.empty_cache()
                write_json(output / "teacher-cache-runtime.json", {"exact_checkpoint_tensors": True,
                    "initial_strategy": "selective_disk_embeddings_and_resident_decoder_prefix",
                    "fell_back_to_block_streaming": True, "quantization": False})
                return encode_batch(indices)
            gc.collect()
            torch.cuda.empty_cache()
            if len(indices) == 1:
                raise
            cut = len(indices) // 2
            return encode_batch(indices[:cut]) + encode_batch(indices[cut:])

    try:
        for indices in token_batches(missing, data.rows, "teacher", config["teacher_batch_size"], config["teacher_batch_tokens"]):
            completed += encode_batch(indices)
            # WDDM can page oversized reserved pools into shared host memory
            # before CUDA reports OOM. Release unused blocks between batches.
            torch.cuda.empty_cache()
            if completed % 128 < len(indices) or completed == len(data):
                progress(output, "cache", completed=completed, total=len(data),
                         elapsed_seconds=round(time.time() - started, 1),
                         gpu_peak_bytes=torch.cuda.max_memory_allocated())
    finally:
        teacher.close()
        del teacher, student
        gc.collect()
        torch.cuda.empty_cache()


def refresh_student_cache(root, config, output, data, tokenizers, lock):
    """Migrate initial states made before the Windows GQA-memory fix; keep teacher tensors."""
    from transformers import AutoModelForCausalLM
    stale = []
    for i, row in enumerate(data.rows):
        with np.load(output / "cache" / f"{cache_key(row['example_id'])}.npz", allow_pickle=False) as cached:
            if "student_explicit_causal_mask" not in cached.files or not bool(cached["student_explicit_causal_mask"]):
                stale.append(i)
    if not stale:
        return
    stale.sort(key=lambda i: data.rows[i]["student_tokens"])
    model = AutoModelForCausalLM.from_pretrained(root / lock["student"]["snapshot"], local_files_only=True,
        dtype=torch.bfloat16, device_map={"": config["student_device"]}, attn_implementation="sdpa")
    model.eval().requires_grad_(False)
    completed = 0
    try:
        for indices in token_batches(stale, data.rows, "student", 16, 8192):
            examples = [data[i] for i in indices]
            with torch.no_grad():
                states, _, _ = student_forward(model, examples, config["student_layer"], tokenizers["student"].pad_token_id,
                    config["student_device"], explicit_causal_mask=True)
            for example, hidden in zip(examples, states, strict=True):
                target = output / "cache" / f"{cache_key(example['example_id'])}.npz"
                with np.load(target, allow_pickle=False) as old:
                    teacher = old["teacher"].copy()
                with target.with_suffix(".npz.partial").open("wb") as stream:
                    np.savez_compressed(stream, teacher=teacher, student_initial=hidden.float().cpu().numpy(),
                                        student_explicit_causal_mask=np.bool_(True))
                target.with_suffix(".npz.partial").replace(target)
            completed += len(indices)
            torch.cuda.empty_cache()
            if completed % 256 < len(indices) or completed == len(stale):
                progress(output, "student_cache_refresh", completed=completed, total=len(stale))
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


class ProcrustesMoments:
    """Sufficient statistics for an exact global centered rectangular map."""

    def __init__(self, teacher_width, student_width):
        self.n = 0
        self.x = np.zeros(teacher_width, dtype=np.float64)
        self.y = np.zeros(student_width, dtype=np.float64)
        self.xy = np.zeros((teacher_width, student_width), dtype=np.float64)
        self.xx = self.yy = 0.0

    def add(self, teacher, student):
        x, y = np.asarray(teacher, dtype=np.float64), np.asarray(student, dtype=np.float64)
        if x.shape[0] != y.shape[0] or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid paired states for calibration")
        self.n += len(x)
        self.x += x.sum(axis=0)
        self.y += y.sum(axis=0)
        self.xy += x.T @ y
        self.xx += np.einsum("ij,ij->", x, x)
        self.yy += np.einsum("ij,ij->", y, y)

    def fit(self):
        if self.n < 2:
            raise ValueError("Insufficient calibration anchors")
        covariance = self.xy - np.outer(self.x, self.y) / self.n
        u, singular, vt = np.linalg.svd(covariance, full_matrices=False)
        x_variance = self.xx - self.x @ self.x / self.n
        y_variance = self.yy - self.y @ self.y / self.n
        if min(x_variance, y_variance) <= 0:
            raise ValueError("Collapsed calibration states")
        return {"teacher_mean": (self.x / self.n).astype(np.float32),
                "student_mean": (self.y / self.n).astype(np.float32),
                "rotation": (u @ vt).astype(np.float32), "scale": math.sqrt(y_variance / x_variance)}, int(
                np.count_nonzero(singular > singular[0] * max(covariance.shape) * np.finfo(np.float64).eps))


def fit_map(config, output, data):
    target = output / "procrustes.npz"
    if target.exists() and (output / "map.json").exists():
        if json.loads((output / "map.json").read_text()).get("student_initial_attention") == "explicit_causal_mask":
            return
    moments = ProcrustesMoments(2560, 1024)
    xs, ys, pending, examples = [], [], 0, 0
    for i, row in enumerate(data.rows):
        if row["split"] != "train":
            continue
        example = data[i]
        x, y = load_cached(output, example, "teacher"), load_cached(output, example, "student_initial")
        xs.append(x)
        ys.append(y)
        pending += len(x)
        examples += 1
        if pending >= 2048:
            moments.add(np.concatenate(xs), np.concatenate(ys))
            xs, ys, pending = [], [], 0
        if examples % 2000 == 0:
            progress(output, "fit", examples=examples, paired_anchors=moments.n + pending)
    if pending:
        moments.add(np.concatenate(xs), np.concatenate(ys))
    fitted, rank = moments.fit()
    with target.with_suffix(".npz.partial").open("wb") as stream:
        np.savez_compressed(stream, **fitted)
    target.with_suffix(".npz.partial").replace(target)
    write_json(output / "map.json", {"calibration_examples": examples, "paired_anchors": moments.n,
        "teacher_width": 2560, "student_width": 1024, "effective_cross_covariance_rank": rank,
        "scale": fitted["scale"], "scale_rule": "frobenius_ratio", "fit_uses_validation_or_test": False,
        "student_initial_attention": "explicit_causal_mask"})


def microbatches(indices, data, config):
    """Keep human CE separate so non-human inputs stop at the KD layer."""
    for human in [False, True]:
        selected = sorted((i for i in indices if data.rows[i]["human_summary_target"] == human),
                          key=lambda i: data.rows[i]["student_tokens"])
        yield from token_batches(selected, data.rows, "student", 1 if human else config["student_microbatch_size"],
                                 config["student_microbatch_tokens"])


@torch.no_grad()
def evaluate(model, mapping, data, config, output, pad_id, label):
    model.eval()
    totals, per_source = Counter(), {}
    indices = [i for i, row in enumerate(data.rows) if row["split"] == "validation"]
    completed, started = 0, time.time()
    for batch in microbatches(indices, data, config):
        examples = [data[i] for i in batch]
        states, ce_sum, tokens = student_forward(model, examples, config["student_layer"], pad_id,
                                                config["student_device"], True, explicit_causal_mask=True)
        for example, own in zip(examples, states, strict=True):
            teacher = torch.tensor(load_cached(output, example, "teacher"), device=config["student_device"])
            loss, cosine, mse = representation_loss(own, mapping(teacher))
            source = per_source.setdefault(example["dataset"], Counter())
            for accumulator in [totals, source]:
                accumulator["examples"] += 1
                accumulator["representation_loss_sum"] += loss.item()
                accumulator["cosine_loss_sum"] += cosine.item()
                accumulator["relative_mse_sum"] += mse.item()
        totals["human_ce_sum"] += ce_sum.item()
        totals["human_target_tokens"] += tokens
        completed += len(batch)
        if completed % 200 < len(batch) or completed == len(indices):
            progress(output, "validation", label=label, completed=completed, total=len(indices),
                     elapsed_seconds=round(time.time() - started, 1))
    n = totals["examples"]
    return {"examples": n, "representation_loss": totals["representation_loss_sum"] / n,
            "cosine_loss": totals["cosine_loss_sum"] / n, "relative_mse": totals["relative_mse_sum"] / n,
            "human_summary_nll": totals["human_ce_sum"] / totals["human_target_tokens"],
            "human_target_tokens": totals["human_target_tokens"],
            "per_source_representation_loss": {source: values["representation_loss_sum"] / values["examples"]
                                               for source, values in per_source.items()}}


def epoch_order(data, seed, epoch):
    order = [i for i, row in enumerate(data.rows) if row["split"] == "train"]
    random.Random(seed + epoch).shuffle(order)
    return order


def learning_rate(config, step, total):
    warmup = max(1, round(total * config["warmup_fraction"]))
    if step < warmup:
        return config["learning_rate"] * (step + 1) / warmup
    fraction = min(1.0, (step - warmup) / max(1, total - warmup - 1))
    return config["min_learning_rate"] + (config["learning_rate"] - config["min_learning_rate"]) * (1 + math.cos(math.pi * fraction)) / 2


def save_checkpoint(output, model, optimizer, step, state, selection_signature):
    from peft import get_peft_model_state_dict

    value = {"step": step, "state": state, "selection_signature": selection_signature,
             "adapter": {name: tensor.detach().cpu().clone() for name, tensor in get_peft_model_state_dict(model).items()},
             "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all()}
    path = output / "checkpoint.pt"
    torch.save(value, path.with_suffix(".pt.partial"))
    path.with_suffix(".pt.partial").replace(path)


def save_adapter(output, model, tokenizer, info, directory):
    model.peft_config["default"].base_model_name_or_path = info["model_id"]
    model.peft_config["default"].revision = info["revision"]
    model.save_pretrained(output / directory, safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(output / directory)


def train(root, config, output, data, tokenizers, lock):
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM

    completed_report = output / "report.json"
    if completed_report.exists():
        report = json.loads(completed_report.read_text())
        if report["status"] == "full_training_completed":
            print(json.dumps(report, indent=2), flush=True)
            return report
    torch.manual_seed(config["seed"])
    model = AutoModelForCausalLM.from_pretrained(root / lock["student"]["snapshot"], local_files_only=True,
        dtype=torch.bfloat16, device_map={"": config["student_device"]}, attn_implementation="sdpa")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    mapping = FrozenMap(output / "procrustes.npz", config["student_device"])
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    n = sum(row["split"] == "train" for row in data.rows)
    group_size = config["effective_batch_size"]
    steps_per_epoch = math.ceil(n / group_size)
    total_steps = config["epochs"] * steps_per_epoch
    signature = json.loads((output / "selection.json").read_text())["signature"]
    code_identity = {"full_runner_sha256": file_hash(Path(__file__)),
                     "student_forward_sha256": file_hash(Path(__file__).with_name("platos_kd.py")),
                     "config": config, "selection_signature": signature}
    code_path = output / "training-provenance.json"
    if code_path.exists() and json.loads(code_path.read_text()) != code_identity:
        raise ValueError("Training code/config changed after optimizer initialization; use a new run")
    write_json(code_path, code_identity)
    state, step = {"evaluations": [], "best_nll": float("inf"), "best_epoch": None}, 0
    checkpoint = output / "checkpoint.pt"
    pad_id = tokenizers["student"].pad_token_id
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=config["student_device"], weights_only=True)
        if saved["selection_signature"] != signature:
            raise ValueError("Optimizer checkpoint belongs to another experiment")
        set_peft_model_state_dict(model, saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([value.cpu() for value in saved["cuda_rng"]])
        state, step = saved["state"], saved["step"]
        del saved
        progress(output, "resumed", step=step, total_steps=total_steps)
    if "before" not in state:
        state["before"] = evaluate(model, mapping, data, config, output, pad_id, "initial")
        write_json(output / "initial-validation.json", state["before"])
        save_checkpoint(output, model, optimizer, step, state, signature)
    history_path = output / "history.jsonl"
    if history_path.exists():
        retained = [line for line in history_path.read_text().splitlines() if json.loads(line)["step"] <= step]
        history_path.write_text("\n".join(retained) + ("\n" if retained else ""), encoding="utf-8")
    started = time.time()
    initial_step = step
    with history_path.open("a", encoding="utf-8") as history:
        for epoch in range(step // steps_per_epoch, config["epochs"]):
            order = epoch_order(data, config["seed"], epoch)
            if len(set(order)) != n or any(data.rows[i]["split"] != "train" for i in order):
                raise AssertionError("Epoch schedule does not cover the training corpus exactly once")
            write_json(output / f"epoch-{epoch + 1}-coverage.json", {"epoch": epoch + 1,
                "training_records": n, "unique_training_records": len(set(order)), "validation_records": 0,
                "ordered_example_ids_sha256": hashlib.sha256("\n".join(data.rows[i]["example_id"] for i in order).encode()).hexdigest()})
            start_group = step % steps_per_epoch if step // steps_per_epoch == epoch else 0
            for group_number in range(start_group, steps_per_epoch):
                group = order[group_number * group_size:(group_number + 1) * group_size]
                model.train()
                optimizer.zero_grad(set_to_none=True)
                lr = learning_rate(config, step, total_steps)
                for item in optimizer.param_groups:
                    item["lr"] = lr
                rep_value, ce_value, total, human_count = 0.0, 0.0, 0.0, 0
                batches = list(microbatches(group, data, config))
                if sorted(i for batch in batches for i in batch) != sorted(group):
                    raise AssertionError("Microbatch schedule dropped or duplicated training examples")
                for batch in batches:
                    examples = [data[i] for i in batch]
                    own, ce_sum, ce_tokens = student_forward(model, examples, config["student_layer"], pad_id,
                        config["student_device"], True, checkpoint_human_head=True, explicit_causal_mask=True)
                    losses = []
                    for example, hidden in zip(examples, own, strict=True):
                        target = mapping(torch.tensor(load_cached(output, example, "teacher"), device=config["student_device"]))
                        rep, _, _ = representation_loss(hidden, target)
                        losses.append(config["representation_weight"] * rep)
                        rep_value += rep.item() / len(group)
                    # Human microbatches contain exactly one independently human reference.
                    ce = ce_sum / ce_tokens if ce_tokens else torch.zeros((), device=config["student_device"])
                    loss = (torch.stack(losses).sum() + config["human_ce_weight"] * ce) / len(group)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite full-corpus loss")
                    loss.backward()
                    total += loss.item()
                    ce_value += ce.item() / len(group)
                    human_count += bool(ce_tokens)
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                if not torch.isfinite(norm) or norm.item() <= 0:
                    raise FloatingPointError("Student gradient is absent or nonfinite")
                optimizer.step()
                torch.cuda.empty_cache()
                step += 1
                record = {"step": step, "epoch": epoch + 1, "epoch_examples_seen": min((group_number + 1) * group_size, n),
                          "total_examples_seen": epoch * n + min((group_number + 1) * group_size, n),
                          "loss": total, "representation_loss": rep_value, "human_ce_weighted": ce_value,
                          "human_references_in_group": human_count, "gradient_norm": norm.item(), "learning_rate": lr,
                          "elapsed_seconds_this_session": round(time.time() - started, 1)}
                history.write(json.dumps(record) + "\n")
                if step % 10 == 0 or step == initial_step + 1:
                    history.flush()
                    progress(output, "train", total_steps=total_steps, **record)
                if step % config["checkpoint_every_steps"] == 0 and group_number + 1 != steps_per_epoch:
                    save_checkpoint(output, model, optimizer, step, state, signature)
            metrics = evaluate(model, mapping, data, config, output, pad_id, f"epoch-{epoch + 1}")
            evaluation = {"epoch": epoch + 1, "step": step, **metrics}
            state["evaluations"].append(evaluation)
            write_json(output / "evaluations.json", state["evaluations"])
            if metrics["human_summary_nll"] < state["best_nll"]:
                state["best_nll"], state["best_epoch"] = metrics["human_summary_nll"], epoch + 1
                save_adapter(output, model, tokenizers["student"], lock["student"], "adapter")
                write_json(output / "best-validation.json", evaluation)
            save_checkpoint(output, model, optimizer, step, state, signature)
            progress(output, "epoch_completed", epoch=epoch + 1, step=step, total_steps=total_steps,
                     validation=metrics, best_epoch=state["best_epoch"])
    save_adapter(output, model, tokenizers["student"], lock["student"], "last-adapter")
    report = {"status": "full_training_completed", "model_ids": {role: info["model_id"] for role, info in lock.items()},
              "revisions": {role: info["revision"] for role, info in lock.items()}, "config": config,
              "train_examples": n, "validation_examples": config["expected_validation_records"],
              "epochs": config["epochs"], "training_example_presentations": n * config["epochs"],
              "optimizer_steps": step, "steps_per_epoch": steps_per_epoch,
              "human_summary_training_references": sum(row["split"] == "train" and row["human_summary_target"] for row in data.rows),
              "dropped_records": 0, "truncated_records": 0, "teacher_trainable_parameters": 0,
              "teacher_generated_targets": 0, "sequence_kd": False,
              "longmemeval_used_for_training_or_selection": False, "before": state["before"],
              "epoch_validation": state["evaluations"], "best_epoch": state["best_epoch"],
              "best_human_summary_nll": state["best_nll"], "adapter": "adapter", "last_adapter": "last-adapter",
              "selection_metric": "validation human-summary token NLL",
              "gpu_peak_allocated_bytes_this_session": torch.cuda.max_memory_allocated(),
              "student_attention_policy": "explicit_causal_mask_with_native_KV_expansion",
              "limitations": ["one seed and fixed layer pair", "full-run matched human-only control not run",
                              "plain-text content training; citation annotations unavailable",
                              "no functional grounding, downstream QA, or LongMemEval score measured"]}
    write_json(output / "report.json", report)
    progress(output, "completed", optimizer_steps=step, best_epoch=state["best_epoch"], best_human_summary_nll=state["best_nll"])
    print(json.dumps(report, indent=2), flush=True)
    return report


def run(root, config_path, stage="all"):
    config = json.loads(config_path.read_text())
    if config.get("sequence_kd") is not False or config.get("teacher_generated_targets") is not False:
        raise ValueError("Sequence KD and teacher-generated targets are forbidden")
    if config["epochs"] < 1 or config["expected_train_records"] != 20000 or config["scale_rule"] != "frobenius_ratio":
        raise ValueError("Invalid full-corpus experiment configuration")
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    # Leave room for the Windows desktop/driver and force an explicit OOM
    # fallback instead of relying on slow implicit shared-memory spill.
    torch.cuda.set_per_process_memory_fraction(0.85)
    torch.cuda.reset_peak_memory_stats()
    output = root / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    lock = json.loads((root / config["model_lock"]).read_text())["models"]
    for role, expected in [("teacher", "google/gemma-4-E4B-it"), ("student", "Qwen/Qwen3-0.6B")]:
        info = lock[role]
        if info["model_id"] != expected or len(info["revision"]) != 40:
            raise ValueError("Unexpected or unpinned checkpoint")
    tokenizers = {role: load_tokenizer(root / info["snapshot"]) for role, info in lock.items()}
    data = prepare(root, config, output, lock, tokenizers)
    if stage == "prepare":
        return
    for info in lock.values():
        for name, entry in info["files"].items():
            if file_hash(root / info["snapshot"] / name) != entry["sha256"]:
                raise ValueError(f"Checkpoint/tokenizer checksum mismatch: {name}")
    collect_cache(root, config, output, data, tokenizers, lock)
    refresh_student_cache(root, config, output, data, tokenizers, lock)
    if stage == "cache":
        return
    fit_map(config, output, data)
    if stage == "fit":
        return
    return train(root, config, output, data, tokenizers, lock)
