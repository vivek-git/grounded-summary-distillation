"""Run the released-model baselines on the experiment's fixed oracle protocol."""

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(ROOT / "src"))

import torch

from grounded_summary.collection import file_hash
from grounded_summary.data import load_records
from grounded_summary.kd_encoding import CONTENT_SYSTEM, load_tokenizer
from grounded_summary.longmemeval_eval import generation_batches, native_kv_expansion, progress, write_json
from grounded_summary.oracle_baseline_models import chunk_mt5_encoder_attention, load_gemma
from grounded_summary.oracle_judge import FullGemmaBinaryJudge, official_prompt_function, run_calibration, summarize_metrics
from grounded_summary.prompting import render_input

CONFIG = json.loads((ROOT / "configs/longmemeval-oracle.eval.json").read_text())
PREVIOUS = ROOT / CONFIG["output"]
CACHE = ROOT / ".cache-kd/oracle-baselines"
OUTPUT = ROOT / "runs/longmemeval-oracle-baselines"
NEW_MODELS = ("mt5_small", "gemma_e2b", "gemma_e4b")
NAMES = {"base_summary": "Qwen3-0.6B", "mt5_small": "mT5-small", "gemma_e2b": "Gemma 4 E2B IT", "gemma_e4b": "Gemma 4 E4B IT"}


def question_id(row):
    return row["example_id"].split(":", 1)[1]


def original_data():
    data = ROOT / CONFIG["data"]
    selection = json.loads((PREVIOUS / "selection.json").read_text())
    if file_hash(data) != selection["identity"]["data_sha256"]:
        raise ValueError("Oracle dataset differs from the original experiment")
    rows = load_records(data)
    if len(rows) != 500 or len({question_id(row) for row in rows}) != 500:
        raise ValueError("Expected 500 unique cases")
    return rows


def checkpoint(alias):
    if alias == "gemma_e4b":
        info = json.loads((ROOT / CONFIG["model_lock"]).read_text())["models"]["teacher"]
    else:
        info = json.loads((CACHE / f"{alias}.json").read_text())
    path = ROOT / info["snapshot"]
    for name, item in info["files"].items():
        if file_hash(path / name) != item["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
    return info, path


def load_model(alias, path):
    if alias != "mt5_small":
        model, owner = load_gemma(path, pack_decoder=alias == "gemma_e4b")
        tokenizer = load_tokenizer(path)
        tokenizer.padding_side = "left"
        return tokenizer, model, owner
    from transformers import AutoModelForSeq2SeqLM, T5Tokenizer
    tokenizer = T5Tokenizer.from_pretrained(path, local_files_only=True, legacy=True, model_max_length=131072)
    model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True, use_safetensors=False,
        dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa").eval()
    chunk_mt5_encoder_attention(model)
    return tokenizer, model, None


def generate(alias, rows, limit):
    info, path = checkpoint(alias)
    directory = OUTPUT / "predictions" / alias
    directory.mkdir(parents=True, exist_ok=True)
    precision = {"mt5_small": "BF16 (FP32 for native sensitive modules)", "gemma_e2b": "Original BF16 weights",
                 "gemma_e4b": "FP8 E4M3 decoder linear weights, BF16 computation and output head"}[alias]
    provenance = {"name": NAMES[alias], "precision": precision, "checkpoint": info,
        "max_new_tokens": CONFIG["max_new_tokens"], "word_budget": CONFIG["word_budget"],
        "system_prompt": CONTENT_SYSTEM, "runner_sha256": file_hash(Path(__file__)),
        "model_loader_sha256": file_hash(ROOT / "src/grounded_summary/oracle_baseline_models.py")}
    provenance_path = directory / "provenance.json"
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError(f"Generation implementation changed for {alias}")
    pending = [row for row in rows if not (directory / f"{question_id(row)}.json").exists()]
    if not pending:
        return
    tokenizer, model, owner = load_model(alias, path)
    write_json(provenance_path, provenance)
    seq2seq = alias == "mt5_small"
    encoded = []
    for row in pending:
        payload = render_input(row, CONFIG["word_budget"])
        if seq2seq:
            prompt = "summarize: " + CONTENT_SYSTEM + "\n\n" + payload
        else:
            prompt = tokenizer.apply_chat_template([{"role": "system", "content": CONTENT_SYSTEM},
                {"role": "user", "content": payload}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(prompt, add_special_tokens=seq2seq, truncation=False)["input_ids"]
        if not seq2seq and len(ids) + CONFIG["max_new_tokens"] > model.config.max_position_embeddings:
            raise ValueError("Full oracle context exceeds the released checkpoint context length")
        encoded.append({"qid": question_id(row), "input_ids": ids, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()})
    batches = generation_batches(encoded, {"max_batch_size": 1 if seq2seq else 4,
                                           "max_batch_input_tokens": 24576})
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])

    def process(batch):
        length = max(len(item["input_ids"]) for item in batch)
        ids = torch.full((len(batch), length), tokenizer.pad_token_id, dtype=torch.long, device="cuda")
        mask = torch.zeros_like(ids)
        for index, item in enumerate(batch):
            sequence = torch.tensor(item["input_ids"], device="cuda")
            ids[index, -len(sequence):], mask[index, -len(sequence):] = sequence, 1
        chunk_config = {} if seq2seq else {"prefill_chunk_size": 768}
        with torch.inference_mode(), native_kv_expansion() if not seq2seq else nullcontext():
            generated = model.generate(input_ids=ids, attention_mask=mask, do_sample=False, num_beams=1,
                max_new_tokens=CONFIG["max_new_tokens"], use_cache=True, **chunk_config)
        for item, tokens in zip(batch, generated, strict=True):
            output = tokens[1 if seq2seq else length:].tolist()
            stop = next((i for i, token in enumerate(output) if token in eos), None)
            tokens_only = output if stop is None else output[:stop]
            answer = tokenizer.decode(tokens_only, skip_special_tokens=True).strip()
            write_json(directory / f"{item['qid']}.json", {"question_id": item["qid"],
                "hypothesis": answer, "raw_generation": tokenizer.decode(tokens_only, skip_special_tokens=False),
                "status": "generated" if answer else "empty_output", "input_truncated": False,
                "input_tokens": len(item["input_ids"]), "generated_tokens": len(tokens_only),
                "word_count": len(answer.split()), "prompt_sha256": item["prompt_sha256"],
                "reached_token_cap": stop is None and len(output) >= CONFIG["max_new_tokens"]})

    def safe_process(batch):
        try:
            process(batch)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
        else:
            return
        gc.collect()
        torch.cuda.empty_cache()
        middle = len(batch) // 2
        safe_process(batch[:middle])
        safe_process(batch[middle:])

    completed = len(rows) - len(pending)
    try:
        for batch in batches:
            safe_process(batch)
            completed += len(batch)
            if completed % 10 < len(batch) or completed == len(rows) or limit:
                progress(OUTPUT, "generation", model=alias, completed=completed, total=500,
                         peak_cuda_bytes=torch.cuda.max_memory_allocated())
            if limit and completed >= limit:
                break
    finally:
        del model
        if owner is not None:
            owner.close()
            del owner
        gc.collect()
        torch.cuda.empty_cache()


def score(rows, aliases):
    info, path = checkpoint("gemma_e4b")
    old_provenance = json.loads((PREVIOUS / "judge-provenance.json").read_text())
    prompt_fn, protocol = official_prompt_function(ROOT, CONFIG["protocol_lock"])
    if protocol["revision"] != old_provenance["official_prompt_revision"] or info["revision"] != old_provenance["revision"]:
        raise ValueError("The local judge differs from the original experiment")
    judge = FullGemmaBinaryJudge(path, load_tokenizer(path))
    try:
        calibration = run_calibration(judge, prompt_fn, CONFIG)
        write_json(OUTPUT / "judge-calibration.json", calibration)
        if calibration["accuracy"] < 0.8:
            raise ValueError("Local judge failed its sanity check")
        for alias in aliases:
            predictions = {}
            labels = {}
            pending = []
            pred_dir = OUTPUT / "predictions" / alias
            label_dir = OUTPUT / "judgments" / alias
            label_dir.mkdir(parents=True, exist_ok=True)
            for row in rows:
                qid = question_id(row)
                prediction = json.loads((pred_dir / f"{qid}.json").read_text(encoding="utf-8"))
                predictions[qid] = prediction
                meta = row["eval_metadata"]
                prompt = prompt_fn(meta["question_type"], row["query"], meta["reference_answer"], prediction["hypothesis"], meta["is_abstention"])
                prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
                target = label_dir / f"{qid}.json"
                if target.exists():
                    labels[qid] = json.loads(target.read_text())
                    if labels[qid]["judge_prompt_sha256"] != prompt_hash:
                        raise ValueError("Stale judgment")
                elif prediction["status"] == "empty_output":
                    labels[qid] = {"question_id": qid, "label": False, "reason": "empty_output", "judge_prompt_sha256": prompt_hash}
                    write_json(target, labels[qid])
                else:
                    pending.append({"qid": qid, "input_ids": judge.encode_prompt(prompt), "hash": prompt_hash})
            batch_config = {"max_batch_size": CONFIG["judge_batch_size"], "max_batch_input_tokens": CONFIG["judge_batch_tokens"]}
            for batch in generation_batches(pending, batch_config):
                scores = judge.score_ids([item["input_ids"] for item in batch])
                for item, result in zip(batch, scores, strict=True):
                    qid = item["qid"]
                    labels[qid] = {"question_id": qid, "judge_prompt_sha256": item["hash"], **result}
                    write_json(label_dir / f"{qid}.json", labels[qid])
                progress(OUTPUT, "scoring", model=alias, completed=len(labels), total=500)
            metrics, _ = summarize_metrics(rows, predictions, labels)
            write_json(OUTPUT / f"{alias}-metrics.json", metrics)
            hypothesis_path = OUTPUT / f"{alias}.hypotheses.jsonl"
            with hypothesis_path.open("w", encoding="utf-8") as stream:
                for qid, pred in predictions.items():
                    stream.write(json.dumps({"question_id": qid, "hypothesis": pred["hypothesis"]}, ensure_ascii=False) + "\n")
            progress(OUTPUT, "scored", model=alias, correct=metrics["correct"], total=500)
    finally:
        judge.close()


def aggregate():
    previous = json.loads((PREVIOUS / "report.json").read_text())
    metrics = {"base_summary": previous["metrics"]["base_summary"]}
    for alias in NEW_MODELS:
        path = OUTPUT / f"{alias}-metrics.json"
        if path.exists():
            metrics[alias] = json.loads(path.read_text())
    write_json(OUTPUT / "report.json", {"dataset": previous["dataset"], "examples_per_model": 500,
        "complete": len(metrics) == 4, "local_judge": previous["judge"], "official_gpt4o_score": False,
        "model_names": NAMES, "matched_decoding": "Greedy, 512 new tokens, requested 128 words, no thinking",
        "qwen_source": (PREVIOUS / "report.json").relative_to(ROOT).as_posix(), "metrics": metrics})
    print(json.dumps({NAMES[name]: {"correct": values["correct"], "overall": values["overall_accuracy"],
        "task_average": values["task_averaged_accuracy"], "abstention": values["abstention"]["accuracy"]}
        for name, values in metrics.items()}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", nargs="+", choices=NEW_MODELS)
    parser.add_argument("--score", nargs="+", choices=NEW_MODELS)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.set_per_process_memory_fraction(0.83)
    rows = original_data()
    for alias in args.generate or []:
        generate(alias, rows, args.limit)
    if args.score:
        score(rows, args.score)
    aggregate()
