"""Train independent mT5 students aligned at encoder blocks 2, 4, and 6."""

import argparse
from collections import Counter
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from transformers import AutoModelForSeq2SeqLM, T5Tokenizer

import evaluate_oracle_baselines as baseline
from grounded_summary.alignment import char_offsets_to_bytes, common_end_anchors
from grounded_summary.collection import file_hash
from grounded_summary.data import load_records
from grounded_summary.full_kd import ProcrustesMoments, ResidentPrefixTeacher, learning_rate, save_adapter, save_checkpoint
from grounded_summary.kd_encoding import CONTENT_SYSTEM, cache_key, content_boundaries, encode_native, load_tokenizer, segment_offsets
from grounded_summary.longmemeval_eval import progress, write_json
from grounded_summary.oracle_baseline_models import chunk_mt5_encoder_attention
from grounded_summary.platos_kd import FrozenMap, representation_loss
from grounded_summary.policy import human_training_target
from grounded_summary.prompting import render_input
from grounded_summary.streaming_teacher import PrefixCaptured

CONFIG = json.loads((ROOT / "configs/platos-kd.mt5-layers.json").read_text())
OUT = ROOT / "runs/platos-kd-mt5-layers"
FULL = ROOT / "runs/platos-kd-full20k"
DATA = ROOT / "data/processed/mixed20k"
LAYERS = CONFIG["student_encoder_layers"]


def mt5_tokenizer(snapshot):
    return T5Tokenizer.from_pretrained(snapshot, local_files_only=True, legacy=True, model_max_length=131072)


def mt5_prompt(payload):
    return "summarize: " + CONTENT_SYSTEM + "\n\n" + payload


def cpu_prepare(mt5):
    prepared = OUT / "encoded.jsonl"
    manifest = json.loads((DATA / "manifest.json").read_text())
    previous = json.loads((FULL / "selection.json").read_text())
    if file_hash(DATA / "manifest.json") != previous["identity"]["manifest_sha256"]:
        raise ValueError("Teacher cache and training dataset manifests differ")
    if file_hash(FULL / "encoded.jsonl") != previous["encoded_sha256"]:
        raise ValueError("Teacher anchor metadata checksum mismatch")
    teacher_info = json.loads((ROOT / baseline.CONFIG["model_lock"]).read_text())["models"]["teacher"]
    if (teacher_info["revision"] != previous["identity"]["revisions"]["teacher"] or
            CONFIG["teacher_layer"] != previous["identity"]["config"]["teacher_layer"]):
        raise ValueError("Teacher cache must come from the same model and block")
    identity = {"config": CONFIG, "teacher_cache_signature": previous["signature"],
                "runner_sha256": file_hash(Path(__file__)), "mt5_tokenizer_sha256": file_hash(Path(mt5.name_or_path) / "spiece.model")}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    selection = OUT / "selection.json"
    if prepared.exists() and selection.exists():
        metadata = json.loads(selection.read_text())
        if metadata["signature"] != signature or metadata["encoded_sha256"] != file_hash(prepared):
            raise ValueError("Prepared mT5 records belong to another run")
        return load_records(prepared), signature
    train = load_records(DATA / "train.jsonl")
    validation = load_records(DATA / "validation.jsonl")
    for name in ["train", "validation"]:
        path = DATA / f"{name}.jsonl"
        item = next(item for item in manifest["files"].values() if Path(item["path"]).name == path.name)
        if file_hash(path) != item["sha256"]:
            raise ValueError(f"Dataset file differs from the manifest: {name}")
    selected = [row for row in train if row["dataset"] == "qmsum"]
    if len(selected) != 987:
        raise ValueError("Expected all 987 human targets")
    rng = random.Random(CONFIG["seed"])
    for source in sorted({row["dataset"] for row in train} - {"qmsum"}):
        selected.extend(rng.sample([row for row in train if row["dataset"] == source], CONFIG["non_summary_records_per_source"]))
    selected.extend(validation)
    ids = {row["example_id"] for row in selected}
    if len(ids) != len(selected) or any(row["dataset"] == "longmemeval" or row["split"] == "test" for row in selected):
        raise ValueError("Unexpected test or duplicate training record")
    with (FULL / "encoded.jsonl").open(encoding="utf-8") as stream:
        original = {}
        for line in stream:
            item = json.loads(line)
            if item["example_id"] in ids:
                original[item["example_id"]] = item["anchors"]
    gemma = load_tokenizer(ROOT / teacher_info["snapshot"])
    result = []
    teacher_dir = OUT / "teacher"
    teacher_dir.mkdir(exist_ok=True)
    fallback_count = 0
    for row in selected:
        payload = render_input(row)
        prompt = mt5_prompt(payload)
        encoded = mt5(prompt, return_offsets_mapping=True, truncation=False)
        offsets = segment_offsets(prompt, payload, [tuple(pair) for pair in encoded["offset_mapping"]])
        ends = {end: index for index, (start, end) in enumerate(char_offsets_to_bytes(payload, offsets)) if end > start}
        aligned = [(i, ends[anchor["byte_end"]]) for i, anchor in enumerate(original[row["example_id"]])
                   if anchor["zone"] == "input" and anchor["byte_end"] in ends]
        key = cache_key(row["example_id"])
        item = {"example_id": row["example_id"], "dataset": row["dataset"], "split": row["split"],
                "input_ids": encoded["input_ids"], "target_ids": [], "cache_key": key}
        if aligned:
            previous_cache = FULL / "cache" / (key + ".npz")
            with np.load(previous_cache, allow_pickle=False) as cache:
                state = cache["teacher"]
                if state.shape != (len(original[row["example_id"]]), 2560):
                    raise ValueError("Teacher feature array does not match saved anchors")
                indices, positions = zip(*aligned)
                np.save(teacher_dir / (key + ".npy"), state[list(indices)], allow_pickle=False)
            item["positions"] = list(positions)
        else:
            native = encode_native(gemma, payload, None)
            gemma_offsets = segment_offsets(native["rendered"], payload, native["offsets"])
            anchors = common_end_anchors(payload, gemma_offsets, offsets, content_boundaries(row, payload, 24), 32)
            if not anchors:
                raise ValueError(f"No common tokenizer boundary for {row['example_id']}")
            item.update(positions=[a.student_token_index for a in anchors],
                        teacher_ids=native["input_ids"], teacher_positions=[a.teacher_token_index for a in anchors])
            fallback_count += 1
        if row["dataset"] == "qmsum":
            if row["split"] == "train":
                target = human_training_target(row)
            elif (row.get("target_provenance") or {}).get("kind") == "human":
                target = row["reference_summary"]
            else:
                raise ValueError("Expected an independently human development summary")
            item["target_ids"] = mt5(target.strip(), truncation=False)["input_ids"]
        result.append(item)
    temporary = prepared.with_suffix(".partial")
    with temporary.open("w", encoding="utf-8") as out:
        for item in result:
            out.write(json.dumps(item, separators=(",", ":")) + "\n")
    temporary.replace(prepared)
    write_json(selection, {"signature": signature, "identity": identity, "encoded_sha256": file_hash(prepared),
        "counts": dict(Counter(row["split"] for row in result)), "counts_by_source": {split: dict(Counter(
            row["dataset"] for row in result if row["split"] == split)) for split in ["train", "validation"]},
        "matched_anchors": sum(len(row["positions"]) for row in result), "teacher_cache_fallback_examples": fallback_count,
        "human_training_targets": sum(bool(row["target_ids"]) for row in result if row["split"] == "train"),
        "longmemeval_training_cases": 0, "maximum_mt5_input_tokens": max(len(row["input_ids"]) for row in result)})
    return result, signature


def complete_teacher(rows):
    pending = [row for row in rows if "teacher_ids" in row and not (OUT / "teacher" / (row["cache_key"] + ".npy")).exists()]
    if not pending:
        return
    _, snapshot = baseline.checkpoint("gemma_e4b")
    owner = ResidentPrefixTeacher(snapshot, CONFIG["teacher_layer"])
    try:
        for row in pending:
            ids = torch.tensor([row["teacher_ids"]])
            hidden, = owner.encode(ids, torch.ones_like(ids), [row["teacher_positions"]])
            np.save(OUT / "teacher" / (row["cache_key"] + ".npy"), hidden.numpy(), allow_pickle=False)
    finally:
        owner.close()
        del owner
        gc.collect()
        torch.cuda.empty_cache()


def load_mt5(snapshot):
    model = AutoModelForSeq2SeqLM.from_pretrained(snapshot, local_files_only=True, use_safetensors=False,
        dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa", tie_word_embeddings=False)
    chunk_mt5_encoder_attention(model, query_chunk=128)
    return model


def inputs(row):
    ids = torch.tensor([row["input_ids"]], device="cuda")
    return ids, torch.ones_like(ids)


def encoder_states(model, row, layers, complete_encoder=False):
    ids, mask = inputs(row)
    states = {}
    handles = []
    positions = torch.tensor(row["positions"], device=ids.device)

    def capture(layer):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            states[layer] = hidden[0, positions]
            if layer == max(layers) and not complete_encoder:
                raise PrefixCaptured()
        return hook

    for layer in layers:
        handles.append(model.encoder.block[layer - 1].register_forward_hook(capture(layer)))
    result = None
    try:
        result = model.encoder(input_ids=ids, attention_mask=mask, return_dict=True)
    except PrefixCaptured:
        pass
    finally:
        for handle in handles:
            handle.remove()
    if set(states) != set(layers) or (complete_encoder and result is None):
        raise RuntimeError("Failed to capture requested mT5 encoder states")
    return states, result, mask


def cached_teacher(row):
    return np.load(OUT / "teacher" / (row["cache_key"] + ".npy"), allow_pickle=False)


@torch.inference_mode()
def calibrate(snapshot, rows, signature):
    destinations = {layer: OUT / f"layer-{layer}" / "procrustes.npz" for layer in LAYERS}
    if all(path.exists() for path in destinations.values()):
        return
    model = load_mt5(snapshot).eval()
    accumulators = {layer: ProcrustesMoments(2560, model.config.d_model) for layer in LAYERS}
    train = [row for row in rows if row["split"] == "train"]
    teachers, students = [], {layer: [] for layer in LAYERS}
    for index, row in enumerate(train, 1):
        states, _, _ = encoder_states(model, row, LAYERS)
        teachers.append(cached_teacher(row))
        for layer in LAYERS:
            students[layer].append(states[layer].float().cpu().numpy())
        if len(teachers) == 64 or index == len(train):
            teacher = np.concatenate(teachers)
            for layer in LAYERS:
                accumulators[layer].add(teacher, np.concatenate(students[layer]))
                students[layer].clear()
            teachers.clear()
        if index % 100 == 0 or index == len(train):
            progress(OUT, "calibration", completed=index, total=len(train))
    for layer, destination in destinations.items():
        mapping, rank = accumulators[layer].fit()
        destination.parent.mkdir(exist_ok=True)
        temporary = destination.with_suffix(".partial")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **mapping)
        temporary.replace(destination)
        write_json(destination.with_name("map.json"), {"selection_signature": signature, "teacher_block": 16,
            "student_encoder_block": layer, "training_anchors": accumulators[layer].n, "rank": rank, "scale": mapping["scale"]})
    del model
    gc.collect()
    torch.cuda.empty_cache()


def objectives(model, mapping, row, layer):
    human = bool(row["target_ids"])
    states, encoded, mask = encoder_states(model, row, [layer], complete_encoder=human)
    teacher = torch.as_tensor(cached_teacher(row), device="cuda")
    with torch.no_grad():
        target = mapping(teacher)
    representation = representation_loss(states[layer], target)[0]
    if human:
        labels = torch.tensor([row["target_ids"]], device="cuda")
        ce = model(encoder_outputs=encoded, attention_mask=mask, labels=labels, use_cache=False).loss
    else:
        ce = representation.new_zeros(())
    return representation, ce


@torch.inference_mode()
def validate(model, mapping, development, layer):
    model.eval()
    rep_sum, ce_sum, count = 0.0, 0.0, 0
    for row in development:
        rep, ce = objectives(model, mapping, row, layer)
        tokens = len(row["target_ids"])
        rep_sum += rep.item()
        ce_sum += tokens * ce.item()
        count += tokens
    return {"representation_loss": rep_sum / len(development), "human_summary_nll": ce_sum / count,
            "validation_records": len(development), "human_target_tokens": count}


def train_layer(layer, rows, snapshot, model_info, tokenizer, signature):
    output = OUT / f"layer-{layer}"
    if (output / "training-report.json").exists():
        return
    torch.manual_seed(CONFIG["seed"])
    original = load_mt5(snapshot)
    model = get_peft_model(original, LoraConfig(task_type="SEQ_2_SEQ_LM", r=CONFIG["lora_rank"],
        lora_alpha=CONFIG["lora_alpha"], lora_dropout=0.0, target_modules=["q", "k", "v", "o"]))
    original.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=CONFIG["learning_rate"])
    mapping = FrozenMap(output / "procrustes.npz", "cuda")
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "validation"]
    batch_size = CONFIG["effective_batch_size"]
    steps_per_epoch = math.ceil(len(train) / batch_size)
    total = steps_per_epoch * CONFIG["epochs"]
    step = 0
    stem = f"{signature}:{layer}"
    state = {"initial": None, "evaluations": [], "best_nll": float("inf"), "best_epoch": None}
    checkpoint = output / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["selection_signature"] != stem:
            raise ValueError("Optimizer checkpoint belongs to a different experiment")
        set_peft_model_state_dict(model, saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        step, state = saved["step"], saved["state"]
    if state["initial"] is None:
        state["initial"] = validate(original, mapping, dev, layer)
        save_checkpoint(output, model, optimizer, 0, state, stem)
        progress(OUT, "initial_validation", layer=layer, metrics=state["initial"])
    for epoch in range(step // steps_per_epoch, CONFIG["epochs"]):
        order = list(range(len(train)))
        random.Random(CONFIG["seed"] + epoch).shuffle(order)
        first_group = step % steps_per_epoch if step // steps_per_epoch == epoch else 0
        model.train()
        for group_num in range(first_group, steps_per_epoch):
            group = order[group_num * batch_size:(group_num + 1) * batch_size]
            optimizer.zero_grad(set_to_none=True)
            for params in optimizer.param_groups:
                params["lr"] = learning_rate(CONFIG, step, total)
            for index in group:
                rep, ce = objectives(original, mapping, train[index], layer)
                loss = (CONFIG["representation_weight"] * rep + CONFIG["human_ce_weight"] * ce) / len(group)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite mT5 training loss")
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step % 10 == 0 or step == total:
                progress(OUT, "training", layer=layer, epoch=epoch + 1, completed_steps=step, total=total,
                         peak_cuda_bytes=torch.cuda.max_memory_allocated())
            if step % CONFIG["checkpoint_every_steps"] == 0 and (group_num + 1) < steps_per_epoch:
                save_checkpoint(output, model, optimizer, step, state, stem)
        metrics = validate(original, mapping, dev, layer)
        state["evaluations"].append({"epoch": epoch + 1, **metrics})
        if metrics["human_summary_nll"] < state["best_nll"]:
            state["best_epoch"], state["best_nll"] = epoch + 1, metrics["human_summary_nll"]
            save_adapter(output, model, tokenizer, {"model_id": model_info["repository"], "revision": model_info["revision"]}, "adapter")
        save_checkpoint(output, model, optimizer, step, state, stem)
        progress(OUT, "epoch_validated", layer=layer, epoch=epoch + 1, metrics=metrics)
    write_json(output / "training-report.json", {"status": "completed", "teacher_block": CONFIG["teacher_layer"],
        "student_encoder_block": layer, "training_records": len(train), "epochs": CONFIG["epochs"], "optimizer_steps": step,
        "qa_test_used_for_selection": False, "teacher_generated_targets": False, "sequence_kd": False,
        "adapter_sha256": file_hash(output / "adapter" / "adapter_model.safetensors"), **state})
    del original, model, optimizer, mapping
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def generate_oracle(layer, snapshot, tokenizer, oracle):
    alias = f"mt5_layer_{layer}"
    directory = OUT / "predictions" / alias
    directory.mkdir(exist_ok=True, parents=True)
    pending = [row for row in oracle if not (directory / (baseline.question_id(row) + ".json")).exists()]
    if not pending:
        return
    model = PeftModel.from_pretrained(load_mt5(snapshot), OUT / f"layer-{layer}" / "adapter").eval()
    for count, row in enumerate(pending, len(oracle) - len(pending) + 1):
        prompt = mt5_prompt(render_input(row, baseline.CONFIG["word_budget"]))
        tokens = tokenizer(prompt, return_tensors="pt", truncation=False)
        tokens = {key: value.to("cuda") for key, value in tokens.items() if key in {"input_ids", "attention_mask"}}
        output = model.generate(**tokens, do_sample=False, num_beams=1, use_cache=True,
                               max_new_tokens=baseline.CONFIG["max_new_tokens"])[0, 1:].tolist()
        eos = model.generation_config.eos_token_id
        stop = output.index(eos) if eos in output else None
        text = tokenizer.decode(output[:stop], skip_special_tokens=True).strip()
        qid = baseline.question_id(row)
        write_json(directory / f"{qid}.json", {"question_id": qid, "hypothesis": text,
            "input_truncated": False, "input_tokens": int(tokens["input_ids"].numel()),
            "generated_tokens": len(output[:stop]), "word_count": len(text.split()),
            "status": "generated" if text else "empty_output", "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "reached_token_cap": stop is None and len(output) == baseline.CONFIG["max_new_tokens"]})
        if count % 20 == 0 or count == len(oracle):
            progress(OUT, "oracle_generation", layer=layer, completed=count, total=len(oracle))
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    info, snapshot = baseline.checkpoint("mt5_small")
    tokenizer = mt5_tokenizer(snapshot)
    encoded, signature = cpu_prepare(tokenizer)
    if args.prepare_only:
        return
    if not json.loads((baseline.OUTPUT / "report.json").read_text())["complete"]:
        raise ValueError("Complete the four released-model baseline runs first")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.83)
    complete_teacher(encoded)
    calibrate(snapshot, encoded, signature)
    oracle = baseline.original_data()
    for layer in LAYERS:
        train_layer(layer, encoded, snapshot, info, tokenizer, signature)
        generate_oracle(layer, snapshot, tokenizer, oracle)
    aliases = [f"mt5_layer_{layer}" for layer in LAYERS]
    baseline_report = json.loads((baseline.OUTPUT / "report.json").read_text())
    baseline.OUTPUT = OUT
    baseline.score(oracle, aliases)
    results = {alias: json.loads((OUT / f"{alias}-metrics.json").read_text()) for alias in aliases}
    results["mt5_small_untuned"] = baseline_report["metrics"]["mt5_small"]
    write_json(OUT / "report.json", {"status": "complete", "test_cases_per_condition": len(oracle),
        "teacher_block": CONFIG["teacher_layer"], "student_encoder_blocks": LAYERS, "metrics": results,
        "judge": baseline_report["local_judge"], "official_gpt4o_score": False})
    progress(OUT, "complete", correct={alias: metrics["correct"] for alias, metrics in results.items()})


if __name__ == "__main__":
    main()
