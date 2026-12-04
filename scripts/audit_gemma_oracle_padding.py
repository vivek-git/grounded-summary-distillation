"""Audit and replay Gemma oracle batches affected by a CUDA input-width artifact."""

import gc
import hashlib
import json

import torch

import evaluate_oracle_baselines as baseline
from grounded_summary.kd_encoding import CONTENT_SYSTEM, load_tokenizer
from grounded_summary.longmemeval_eval import generation_batches, native_kv_expansion, progress, write_json
from grounded_summary.oracle_baseline_models import load_gemma
from grounded_summary.prompting import render_input
from grounded_summary.safetensor_file_reader import FileTensorStore
from unittest.mock import patch


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(row, tokenizer):
    payload = render_input(row, baseline.CONFIG["word_budget"])
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": CONTENT_SYSTEM}, {"role": "user", "content": payload}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    return {"qid": baseline.question_id(row), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "input_ids": tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"]}


@torch.inference_mode()
def predict(model, tokenizer, batch, length, max_new_tokens, chunk_size=768):
    ids = torch.full((len(batch), length), tokenizer.pad_token_id, dtype=torch.long, device="cuda")
    mask = torch.zeros_like(ids)
    for index, item in enumerate(batch):
        sequence = torch.tensor(item["input_ids"], device="cuda")
        ids[index, -len(sequence):] = sequence
        mask[index, -len(sequence):] = 1
    with native_kv_expansion():
        output = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, num_beams=1,
            max_new_tokens=max_new_tokens, use_cache=True, prefill_chunk_size=chunk_size)[:, length:].tolist()
    stop_ids = model.generation_config.eos_token_id
    stop_ids = set(stop_ids if isinstance(stop_ids, (list, tuple)) else [stop_ids])
    records = []
    for item, tokens in zip(batch, output, strict=True):
        end = next((i for i, token in enumerate(tokens) if token in stop_ids), None)
        text = tokenizer.decode(tokens[:end], skip_special_tokens=True).strip()
        records.append({"question_id": item["qid"], "hypothesis": text,
            "raw_generation": tokenizer.decode(tokens[:end], skip_special_tokens=False),
            "status": "generated" if text else "empty_output", "input_truncated": False,
            "input_tokens": len(item["input_ids"]), "generated_tokens": len(tokens[:end]),
            "word_count": len(text.split()), "prompt_sha256": item["prompt_sha256"],
            "reached_token_cap": end is None and len(tokens) == max_new_tokens,
            "padding_audit_batch_width": length})
    return records, [tokens[0] for tokens in output]


def repair(alias, rows):
    _, snapshot = baseline.checkpoint(alias)
    tokenizer = load_tokenizer(snapshot)
    encoded = [encode(row, tokenizer) for row in rows]
    directory = baseline.OUTPUT / "predictions" / alias
    backups = baseline.OUTPUT / "gemma-padding-audit" / alias
    batches = list(generation_batches(encoded, {"max_batch_size": 4, "max_batch_input_tokens": 24576}))
    affected = []
    for batch in batches:
        original = [read((backups if (backups / (item["qid"] + ".json")).exists() else directory) /
                         (item["qid"] + ".json")) for item in batch]
        if any(record["prompt_sha256"] != item["prompt_sha256"] or record["input_tokens"] != len(item["input_ids"])
               for item, record in zip(batch, original, strict=True)):
            raise ValueError(f"Recorded {alias} prompts differ from the audit prompts")
        width = len(batch[-1]["input_ids"])
        if width % 32 == 1 and all(record["generated_tokens"] == 0 for record in original):
            affected.append((batch, width, original))
    result = {"model": alias, "batches_checked": len(batches), "cases_checked": len(encoded), "replayed_batches": []}
    if not affected:
        return result
    model, owner = load_gemma(snapshot, pack_decoder=alias == "gemma_e4b")
    try:
        for batch, width, original in affected:
            adjusted = (width + 31) // 32 * 32
            _, first_original = predict(model, tokenizer, batch, width, 1)
            corrected, first_adjusted = predict(model, tokenizer, batch, adjusted, baseline.CONFIG["max_new_tokens"])
            if first_original == first_adjusted or all(record["generated_tokens"] == 0 for record in corrected):
                raise RuntimeError(f"Padding did not resolve the empty {alias} batch at input width {width}")
            for old, new in zip(original, corrected, strict=True):
                name = old["question_id"] + ".json"
                path = directory / name
                if not (backups / name).exists():
                    write_json(backups / name, old)
                if read(path) != new:
                    label = baseline.OUTPUT / "judgments" / alias / name
                    if label.exists():
                        write_json(backups / "judgments" / name, read(label))
                        label.unlink()
                    write_json(path, new)
            result["replayed_batches"].append({"original_width": width, "masked_padded_width": adjusted,
                "questions": [record["question_id"] for record in corrected], "first_tokens_at_original_width": first_original,
                "first_tokens_at_adjusted_width": first_adjusted,
                "recovered_nonempty": sum(record["status"] == "generated" for record in corrected)})
            progress(baseline.OUTPUT, "padding_replay", model=alias, recovered=result["replayed_batches"][-1]["recovered_nonempty"],
                     original_width=width, masked_padded_width=adjusted)
    finally:
        del model
        owner.close()
        del owner
        gc.collect()
        torch.cuda.empty_cache()
    return result


def main():
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.83)
    rows = baseline.original_data()
    aliases = ["gemma_e2b", "gemma_e4b"]
    with patch("grounded_summary.streaming_teacher.TensorStore", FileTensorStore):
        summaries = [repair(alias, rows) for alias in aliases]
        updated = [result["model"] for result in summaries if result["replayed_batches"]]
        if updated:
            baseline.score(rows, updated)
    baseline.aggregate()
    write_json(baseline.OUTPUT / "gemma-padding-audit" / "report.json", {"models": summaries, "complete": True})


if __name__ == "__main__":
    main()
