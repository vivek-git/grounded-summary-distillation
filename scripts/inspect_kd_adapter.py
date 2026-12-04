"""Verify the saved student adapter reloads; generate held-out inputs without references."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache-kd/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/platos-kd-pilot")
    args = parser.parse_args()
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM
    from grounded_summary.collection import file_hash
    from grounded_summary.kd_encoding import CONTENT_SYSTEM, load_tokenizer
    from grounded_summary.prompting import render_input

    torch.set_num_threads(4)
    torch.manual_seed(1729)
    output = ROOT / args.run
    adapter = output / "adapter"
    lock = json.loads((ROOT / "configs/kd-models.lock.json").read_text())["models"]["student"]
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config["base_model_name_or_path"] != lock["model_id"] or config["revision"] != lock["revision"]:
        raise ValueError("Adapter base checkpoint provenance mismatch")
    count, parameters = 0, 0
    with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as tensors:
        for key in tensors.keys():
            value = tensors.get_tensor(key)
            if "lora_" not in key or not torch.isfinite(value).all():
                raise ValueError("Unexpected or nonfinite adapter tensor")
            count += 1
            parameters += value.numel()
    tokenizer = load_tokenizer(adapter)
    base = AutoModelForCausalLM.from_pretrained(ROOT / lock["snapshot"], local_files_only=True,
                                               dtype=torch.bfloat16, device_map={"": "cuda"},
                                               attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    if (output / "encoded.jsonl").exists():
        chosen = []
        with (output / "encoded.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["split"] == "validation":
                    chosen.append({key: row[key] for key in ["example_id", "dataset", "split"]})
    else:
        chosen = json.loads((output / "encoded.json").read_text())
    wanted = {}
    for source in ["qmsum", "hotpotqa", "squad_v2"]:
        example = next(x for x in chosen if x["split"] == "validation" and x["dataset"] == source)
        wanted[example["example_id"]] = source
    samples = []
    with (ROOT / "data/processed/mixed20k/validation.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["example_id"] not in wanted:
                continue
            # Re-render from the canonical input allowlist. Never pass the saved
            # human target IDs, reference_summary, QA answers, or annotation fields.
            rendered = tokenizer.apply_chat_template(
                [{"role": "system", "content": CONTENT_SYSTEM},
                 {"role": "user", "content": render_input(row)}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                           use_cache=True, pad_token_id=tokenizer.pad_token_id)
            new_ids = generated[0, inputs["input_ids"].shape[1]:]
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            if not text:
                raise RuntimeError("Reloaded adapter produced an empty generation")
            samples.append({"example_id": row["example_id"], "dataset": row["dataset"],
                            "split": row["split"], "query": row["query"],
                            "document_ids": [doc["doc_id"] for doc in row["documents"]],
                            "input_tokens": inputs["input_ids"].shape[1],
                            "new_tokens": len(new_ids), "reached_token_cap": len(new_ids) == 128,
                            "student_summary": text})
    if len(samples) != len(wanted):
        raise RuntimeError("Missing held-out inspection inputs")
    report = {"status": "adapter_reloaded_and_generated", "model_id": lock["model_id"],
              "base_revision": lock["revision"], "adapter_sha256": file_hash(adapter / "adapter_model.safetensors"),
              "finite_lora_tensors": count, "adapter_parameters": parameters,
              "teacher_loaded_for_inference": False, "reference_targets_in_generation_input": False,
              "quality_scored": False, "longmemeval_evaluated": False,
              "versions": {name: importlib.metadata.version(name) for name in
                           ["torch", "transformers", "tokenizers", "peft", "safetensors"]},
              "generation": {"do_sample": False, "max_new_tokens": 128, "enable_thinking": False},
              "samples": samples}
    (output / "adapter-inspection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
