"""Fixed oracle evaluation of summary answer content, with a local surrogate judge."""

from __future__ import annotations

import ast
from contextlib import contextmanager, nullcontext
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch

from .collection import file_hash
from .data import load_records
from .kd_encoding import CONTENT_SYSTEM, load_tokenizer
from .prompting import render_input


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def progress(output, stage, **fields):
    value = {"stage": stage, "updated_at_utc": datetime.now(timezone.utc).isoformat(), **fields}
    write_json(output / "progress.json", value)
    print(json.dumps(value), flush=True)


@contextmanager
def native_kv_expansion():
    """Use native KV repetition/packing instead of Windows' math-only GQA path."""
    from transformers.integrations import sdpa_attention
    original = sdpa_attention.use_gqa_in_sdpa
    sdpa_attention.use_gqa_in_sdpa = lambda mask, key, value: False if key.device.type == "cuda" else original(mask, key, value)
    try:
        yield
    finally:
        sdpa_attention.use_gqa_in_sdpa = original


def prepare(root, config, output, lock, tokenizer):
    path = root / config["data"]
    manifest = json.loads((root / config["dataset_manifest"]).read_text())
    entries = [entry for entry in manifest["files"].values() if Path(entry["path"]) == Path(config["data"])]
    if len(entries) != 1 or entries[0]["sha256"] != file_hash(path):
        raise ValueError("Held-out oracle dataset checksum mismatch")
    rows = load_records(path)
    if len(rows) != config["expected_examples"] or any(row["dataset"] != "longmemeval" or row["split"] != "test" for row in rows):
        raise ValueError("Expected all 500 held-out LongMemEval records")
    if len({row["example_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate test ID")
    if file_hash(root / config["adapter"] / "adapter_model.safetensors") != config["expected_adapter_sha256"]:
        raise ValueError("The validation-selected checkpoint changed")
    capacity = json.loads((root / lock["student"]["snapshot"] / "config.json").read_text())["max_position_embeddings"]
    encoded = []
    for row in rows:
        rendered = tokenizer.apply_chat_template(
            [{"role": "system", "content": CONTENT_SYSTEM},
             {"role": "user", "content": render_input(row, config["word_budget"])}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        encoded.append({"example_id": row["example_id"], "input_ids": ids,
                        "prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                        "overflow": len(ids) + config["max_new_tokens"] > capacity})
    identity = {"config": config, "data_sha256": file_hash(path), "capacity": capacity,
                "revisions": {role: info["revision"] for role, info in lock.items()},
                "versions": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "tokenizers", "peft"]},
                "prompt_encoder_sha256": file_hash(Path(__file__).with_name("prompting.py")),
                "system_prompt": CONTENT_SYSTEM,
                "generator_sha256": hashlib.sha256((inspect.getsource(generate) + inspect.getsource(native_kv_expansion)
                                                     + inspect.getsource(generation_batches)).encode()).hexdigest()}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    existing = output / "selection.json"
    if existing.exists() and json.loads(existing.read_text())["signature"] != signature and (output / "predictions").exists():
        raise ValueError("Evaluation protocol changed; use a new output directory")
    lengths = [len(item["input_ids"]) for item in encoded]
    selection = {"signature": signature, "identity": identity, "examples": len(rows),
                 "question_types": dict(Counter(row["eval_metadata"]["question_type"] for row in rows)),
                 "abstention_examples": sum(row["eval_metadata"]["is_abstention"] for row in rows),
                 "native_input_tokens": {"sum": sum(lengths), "max": max(lengths),
                     "p50_p90_p99": np.percentile(lengths, [50, 90, 99]).tolist()},
                 "overflow_examples": sum(item["overflow"] for item in encoded), "truncated_inputs": 0,
                 "input_fields": ["query", "as_of", "word_budget", "documents"],
                 "answer_and_evidence_labels_in_generation_input": False,
                 "checkpoint_selected_before_test": True, "source": "LongMemEval cleaned oracle, 500 cases"}
    write_json(existing, selection)
    write_json(output / "encoded.json", encoded)
    progress(output, "prepared", **{key: value for key, value in selection.items() if key != "identity"})
    return rows, encoded


def generation_batches(items, config):
    batch, longest = [], 0
    for item in sorted(items, key=lambda row: len(row["input_ids"])):
        length = len(item["input_ids"])
        proposed = max(longest, length)
        if batch and (len(batch) == config["max_batch_size"] or proposed * (len(batch) + 1) > config["max_batch_input_tokens"]):
            yield batch
            batch, longest = [], 0
        batch.append(item)
        longest = max(longest, length)
    if batch:
        yield batch


def generate(root, config, output, lock, tokenizer, rows, encoded):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(root / lock["student"]["snapshot"], local_files_only=True,
        dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, root / config["adapter"], is_trainable=False).eval().requires_grad_(False)
    by_id = {row["example_id"]: row for row in rows}
    prediction_dir = output / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    started = time.time()
    try:
        for condition in config["conditions"]:
            directory = prediction_dir / condition
            directory.mkdir(exist_ok=True)
            pending = [item for item in encoded if not (directory / f"{item['example_id'].split(':', 1)[1]}.json").exists()]
            for item in pending:
                if item["overflow"]:
                    qid = item["example_id"].split(":", 1)[1]
                    write_json(directory / f"{qid}.json", {"question_id": qid, "hypothesis": "", "status": "context_overflow",
                        "input_tokens": len(item["input_ids"]), "generated_tokens": 0, "input_truncated": False})

            def process(batch):
                sequences = [item["input_ids"] for item in batch]
                length = max(map(len, sequences))
                ids = torch.full((len(batch), length), tokenizer.pad_token_id, dtype=torch.long, device="cuda")
                mask = torch.zeros_like(ids)
                for index, sequence in enumerate(sequences):
                    ids[index, -len(sequence):] = torch.tensor(sequence, device="cuda")
                    mask[index, -len(sequence):] = 1
                context = model.disable_adapter() if condition == "base_summary" else nullcontext()
                torch.cuda.synchronize()
                begin = time.perf_counter()
                with context, native_kv_expansion(), torch.inference_mode():
                    result = model.generate(input_ids=ids, attention_mask=mask, use_cache=True,
                        max_new_tokens=config["max_new_tokens"], do_sample=False, pad_token_id=tokenizer.pad_token_id,
                        prefill_chunk_size=2048)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - begin
                eos = model.generation_config.eos_token_id
                eos = set(eos if isinstance(eos, list) else [eos])
                for index, item in enumerate(batch):
                    generated = result[index, length:].tolist()
                    stop = next((i for i, token in enumerate(generated) if token in eos), None)
                    token_ids = generated[:stop] if stop is not None else generated
                    text = tokenizer.decode(token_ids, skip_special_tokens=True).strip()
                    qid = item["example_id"].split(":", 1)[1]
                    value = {"question_id": qid, "hypothesis": text, "status": "generated" if text else "empty_output",
                             "input_tokens": len(item["input_ids"]), "generated_tokens": len(token_ids),
                             "word_count": len(text.split()), "reached_token_cap": stop is None and len(generated) >= config["max_new_tokens"],
                             "input_truncated": False, "batch_seconds": elapsed, "batch_size": len(batch),
                             "equal_share_batch_latency_seconds": elapsed / len(batch), "prompt_sha256": item["prompt_sha256"],
                             "condition": condition, "question_type": by_id[item["example_id"]]["eval_metadata"]["question_type"]}
                    write_json(directory / f"{qid}.json", value)

            for batch in generation_batches([item for item in pending if not item["overflow"]], config):
                # Retry with smaller microbatches only. Evidence is never clipped.
                def guarded(items):
                    try:
                        process(items)
                    except torch.OutOfMemoryError:
                        gc.collect()
                        torch.cuda.empty_cache()
                        if len(items) == 1:
                            raise
                        middle = len(items) // 2
                        guarded(items[:middle])
                        guarded(items[middle:])
                guarded(batch)
                torch.cuda.empty_cache()
                completed = sum((directory / f"{item['example_id'].split(':', 1)[1]}.json").exists() for item in encoded)
                progress(output, "generation", condition=condition, completed=completed, total=len(rows),
                         elapsed_seconds=round(time.time() - started, 1), gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated())
            predictions = [json.loads((directory / f"{item['example_id'].split(':', 1)[1]}.json").read_text(encoding="utf-8")) for item in encoded]
            (output / f"{condition}.hypotheses.jsonl").write_text("".join(json.dumps({"question_id": p["question_id"], "hypothesis": p["hypothesis"]}, ensure_ascii=False) + "\n" for p in predictions), encoding="utf-8")
    finally:
        del model, base
        gc.collect()
        torch.cuda.empty_cache()


def run(root, config, stage="all"):
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    torch.cuda.set_per_process_memory_fraction(0.85)
    torch.cuda.reset_peak_memory_stats()
    output = root / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    lock = json.loads((root / config["model_lock"]).read_text())["models"]
    if stage == "calibrate":
        torch.cuda.set_per_process_memory_fraction(0.2)
        from .oracle_judge import calibrate_only
        return calibrate_only(root, config, output, lock)
    tokenizer = load_tokenizer(root / lock["student"]["snapshot"])
    tokenizer.padding_side = "left"
    rows, encoded = prepare(root, config, output, lock, tokenizer)
    if stage == "prepare":
        return
    if stage in {"generate", "all"}:
        generate(root, config, output, lock, tokenizer, rows, encoded)
    if stage == "generate":
        return
    from .oracle_judge import judge_and_report
    return judge_and_report(root, config, output, lock, rows)
