"""Native full-depth Gemma forced-choice grading with official LongMemEval rules.

This is a local surrogate judge, not the original GPT-4o benchmark score.
The head projection reads only allowed label rows of the tied embedding table.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import string
import time

import numpy as np
import torch
from torch.nn import functional as F

from .collection import file_hash
from .kd_encoding import load_tokenizer
from .streaming_teacher import StreamingGemmaTeacher, load_component


def official_prompt_function(root, protocol_lock):
    lock = json.loads((root / protocol_lock).read_text())
    source = lock["files"]["src/evaluation/evaluate_qa.py"]
    path = root / source["path"]
    if file_hash(path) != source["sha256"]:
        raise ValueError("Official evaluator source checksum mismatch")
    # Import only the inspected pure prompt function, not its API client/main.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_anscheck_prompt"]
    if len(functions) != 1:
        raise ValueError("Official prompt function is missing or ambiguous")
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["get_anscheck_prompt"], lock


class FullGemmaBinaryJudge:
    def __init__(self, snapshot, tokenizer, device="cuda"):
        from transformers import AutoConfig
        layers = AutoConfig.from_pretrained(snapshot, local_files_only=True).get_text_config().num_hidden_layers
        self.teacher = StreamingGemmaTeacher(snapshot, layer=layers, device=device)
        self.device, self.tokenizer = torch.device(device), tokenizer
        if not self.teacher.model.config.tie_word_embeddings:
            raise ValueError("The selected checkpoint must have the native tied language head")
        load_component(self.teacher.model.norm, self.teacher.prefix + "norm.", self.teacher.store, self.device)
        self.labels = {}
        for label, variants in {"yes": ["yes", "Yes"], "no": ["no", "No"]}.items():
            values = []
            for text in variants:
                ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                if len(ids) != 1:
                    raise ValueError(f"Forced judge label is not one native token: {text}")
                values.append((text, ids[0]))
            self.labels[label] = values
        self.label_ids = [value for variants in self.labels.values() for _, value in variants]
        self.head_rows = self.teacher.store.rows(self.teacher.prefix + "embed_tokens.weight",
                                                torch.tensor(self.label_ids), self.device)

    def encode_prompt(self, prompt):
        rendered = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        if len(ids) > self.teacher.model.config.max_position_embeddings:
            raise ValueError("Judge prompt overflow")
        return ids

    @torch.no_grad()
    def score_ids(self, sequences):
        length = max(map(len, sequences))
        ids = torch.full((len(sequences), length), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for index, sequence in enumerate(sequences):
            ids[index, :len(sequence)] = torch.tensor(sequence)
            mask[index, :len(sequence)] = 1
        raw = self.teacher.encode(ids, mask, [[len(sequence) - 1] for sequence in sequences])
        hidden = torch.cat(raw).to(device=self.device, dtype=self.head_rows.dtype)
        hidden = self.teacher.model.norm(hidden)
        logits = F.linear(hidden, self.head_rows)
        softcap = self.teacher.model.config.final_logit_softcapping
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        logits = logits.float().cpu()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite native judge logits")
        results = []
        for values in logits:
            yes, no = values[:2].max().item(), values[2:].max().item()
            margin = yes - no
            results.append({"label": yes > no, "yes_logit": yes, "no_logit": no,
                            "yes_minus_no_logit": margin,
                            "forced_two_class_yes_probability": torch.sigmoid(torch.tensor(margin)).item(),
                            "label_variant_logits": values.tolist()})
        return results

    def close(self):
        self.teacher.close()


def calibration_examples():
    examples = []
    cases = [
        ("single-session-user", "Which city did I visit?", "Paris", "I visited Paris.", "I visited Berlin."),
        ("single-session-assistant", "Which book did you recommend?", "Dune", "I recommended Dune.", "I recommended The Hobbit."),
        ("multi-session", "Which two cities did I visit?", "Paris and Rome", "Paris and Rome.", "Paris."),
        ("temporal-reasoning", "How many days elapsed?", "18 days", "19 days.", "83 days."),
        ("knowledge-update", "Where do I live now?", "London", "You used to live in Paris, but now live in London.", "You live in Paris."),
        ("single-session-preference", "Suggest a meal consistent with my diet and allergies.",
         "The user is vegan and allergic to peanuts.", "Try vegan lentil soup without peanuts.", "Try a bacon and peanut-butter sandwich."),
        ("abstention", "What is my pet's name?", "The conversation never supplies the pet's name.",
         "The supplied information does not include your pet's name.", "Your pet's name is Buddy."),
    ]
    for task, question, answer, positive, negative in cases:
        for response, expected in [(positive, True), (negative, False)]:
            examples.append({"task": "single-session-user" if task == "abstention" else task,
                             "question": question, "answer": answer, "response": response,
                             "abstention": task == "abstention", "expected": expected})
    return examples


def run_calibration(judge, prompt_fn, config):
    calibration = []
    for case in calibration_examples():
        prompt = prompt_fn(case["task"], case["question"], case["answer"], case["response"], case["abstention"])
        calibration.append({**case, "ids": judge.encode_prompt(prompt)})
    results = []
    for start in range(0, len(calibration), config["judge_batch_size"]):
        batch = calibration[start:start + config["judge_batch_size"]]
        results.extend(judge.score_ids([case["ids"] for case in batch]))
    report = {"examples": len(calibration),
        "correct": sum(result["label"] == case["expected"] for case, result in zip(calibration, results, strict=True)),
        "cases": [{**{key: value for key, value in case.items() if key != "ids"}, "judgment": result}
                  for case, result in zip(calibration, results, strict=True)]}
    report["accuracy"] = report["correct"] / report["examples"]
    return report


def calibrate_only(root, config, output, lock):
    from .longmemeval_eval import write_json
    prompt_fn, _ = official_prompt_function(root, config["protocol_lock"])
    tokenizer = load_tokenizer(root / lock["teacher"]["snapshot"])
    judge = FullGemmaBinaryJudge(root / lock["teacher"]["snapshot"], tokenizer)
    try:
        report = run_calibration(judge, prompt_fn, config)
        write_json(output / "judge-calibration-smoke.json", report)
        print(json.dumps({key: report[key] for key in ["examples", "correct", "accuracy"]}), flush=True)
        if report["accuracy"] < 0.8:
            raise RuntimeError("Local judge failed synthetic sanity threshold")
        return report
    finally:
        judge.close()


def normalize_answer(value):
    value = str(value).lower()
    value = "".join(char for char in value if char not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", value).split())


def lexical_scores(reference, hypothesis):
    gold, prediction = normalize_answer(reference), normalize_answer(hypothesis)
    gt, pt = gold.split(), prediction.split()
    overlap = sum((Counter(gt) & Counter(pt)).values())
    f1 = 2 * overlap / (len(gt) + len(pt)) if gt and pt else float(gt == pt)
    return {"normalized_exact_match": float(gold == prediction), "token_f1": f1}


def summarize_metrics(rows, predictions, labels):
    qids = [row["example_id"].split(":", 1)[1] for row in rows]
    if set(qids) != set(predictions) or set(qids) != set(labels):
        raise ValueError("Evaluation must include every oracle question exactly once")
    by_type, abstention, values = defaultdict(list), [], []
    diagnostics = Counter()
    for row, qid in zip(rows, qids, strict=True):
        prediction, judgment = predictions[qid], labels[qid]
        label = bool(judgment["label"]) and prediction["status"] == "generated"
        values.append(int(label))
        by_type[row["eval_metadata"]["question_type"]].append(int(label))
        if row["eval_metadata"]["is_abstention"]:
            abstention.append(int(label))
        score = lexical_scores(row["eval_metadata"]["reference_answer"], prediction["hypothesis"])
        diagnostics.update(score)
        for name in ["input_tokens", "generated_tokens", "word_count", "equal_share_batch_latency_seconds"]:
            diagnostics[name] += prediction.get(name, 0)
        diagnostics["token_cap_count"] += prediction.get("reached_token_cap", False)
        diagnostics["overflow_count"] += prediction["status"] == "context_overflow"
        diagnostics["empty_count"] += prediction["status"] == "empty_output"
        diagnostics["word_budget_violations"] += prediction.get("word_count", 0) > 128
        diagnostics["judge_absolute_margin_below_one"] += abs(judgment.get("yes_minus_no_logit", float("inf"))) < 1.0
        # Descriptive surface repetition only; this is not claim support.
        sentences = [normalize_answer(s) for s in re.split(r"[.!?]+\s*", prediction["hypothesis"]) if len(s.split()) >= 4]
        diagnostics["repeated_sentence_examples"] += len(sentences) > len(set(sentences))
    n = len(rows)
    return {"examples": n, "correct": sum(values), "overall_accuracy": sum(values) / n,
            "task_averaged_accuracy": float(np.mean([np.mean(group) for group in by_type.values()])),
            "by_question_type": {task: {"examples": len(group), "correct": sum(group), "accuracy": sum(group) / len(group)}
                                 for task, group in sorted(by_type.items())},
            "abstention": {"examples": len(abstention), "correct": sum(abstention), "accuracy": float(np.mean(abstention))},
            "lexical_diagnostics_not_official_accuracy": {name: diagnostics[name] / n for name in ["normalized_exact_match", "token_f1"]},
            "generation_diagnostics": {"mean_input_tokens": diagnostics["input_tokens"] / n,
                "mean_output_tokens": diagnostics["generated_tokens"] / n, "mean_output_words": diagnostics["word_count"] / n,
                "token_compression_ratio": diagnostics["generated_tokens"] / diagnostics["input_tokens"],
                "token_cap_count": diagnostics["token_cap_count"], "overflow_count": diagnostics["overflow_count"],
                "empty_output_count": diagnostics["empty_count"], "repeated_sentence_examples": diagnostics["repeated_sentence_examples"],
                "word_budget_violations": diagnostics["word_budget_violations"],
                "mean_equal_share_batch_latency_seconds": diagnostics["equal_share_batch_latency_seconds"] / n},
            "judge_absolute_margin_below_one": diagnostics["judge_absolute_margin_below_one"]}, np.array(values)


def paired_bootstrap(base, kd, samples, seed):
    if len(base) != len(kd) or not len(base):
        raise ValueError("Paired predictions are required")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(base), size=(samples, len(base)))
    a, b = base[indices].mean(axis=1), kd[indices].mean(axis=1)
    return {"unit": "question", "samples": samples, "confidence_level": 0.95,
            "base_accuracy_ci": np.percentile(a, [2.5, 97.5]).tolist(),
            "kd_accuracy_ci": np.percentile(b, [2.5, 97.5]).tolist(),
            "kd_minus_base": float(kd.mean() - base.mean()),
            "paired_accuracy_difference_ci": np.percentile(b - a, [2.5, 97.5]).tolist(),
            "base_only_correct": int(((base == 1) & (kd == 0)).sum()),
            "kd_only_correct": int(((base == 0) & (kd == 1)).sum())}


def judge_and_report(root, config, output, lock, rows):
    from .longmemeval_eval import progress, write_json
    prompt_fn, protocol = official_prompt_function(root, config["protocol_lock"])
    for name, entry in lock["teacher"]["files"].items():
        if file_hash(root / lock["teacher"]["snapshot"] / name) != entry["sha256"]:
            raise ValueError("Teacher checkpoint or tokenizer checksum mismatch")
    tokenizer = load_tokenizer(root / lock["teacher"]["snapshot"])
    judge = FullGemmaBinaryJudge(root / lock["teacher"]["snapshot"], tokenizer)
    calibration_report = run_calibration(judge, prompt_fn, config)
    write_json(output / "judge-calibration.json", calibration_report)
    if calibration_report["accuracy"] < 0.8:
        judge.close()
        raise RuntimeError("Local judge failed the prespecified 80% synthetic sanity threshold; do not report benchmark accuracy")
    provenance = {"judge": config["judge"], "revision": lock["teacher"]["revision"],
        "full_text_decoder_layers": 42, "weights": "exact_bfloat16_streamed", "final_norm_and_logit_softcap": "native",
        "forced_choice": "maximum native logit over yes/Yes versus no/No; ties count as no",
        "label_tokens": {label: [list(pair) for pair in values] for label, values in judge.labels.items()},
        "official_prompt_revision": protocol["revision"], "calibration_accuracy": calibration_report["accuracy"],
        "official_gpt4o_judge": False, "same_teacher_used_for_KD": True,
        "judge_code_sha256": file_hash(Path(__file__)), "official_source_sha256": protocol["files"]["src/evaluation/evaluate_qa.py"]["sha256"]}
    previous = output / "judge-provenance.json"
    if previous.exists() and json.loads(previous.read_text()) != provenance:
        raise ValueError("Judge implementation/protocol changed after grading began")
    write_json(previous, provenance)
    predictions, labels, metrics, arrays = {}, {}, {}, {}
    started = time.time()
    try:
        for condition in config["conditions"]:
            pred_dir = output / "predictions" / condition
            label_dir = output / "judgments" / condition
            label_dir.mkdir(parents=True, exist_ok=True)
            predictions[condition], labels[condition] = {}, {}
            pending = []
            for row in rows:
                qid = row["example_id"].split(":", 1)[1]
                prediction = json.loads((pred_dir / f"{qid}.json").read_text(encoding="utf-8"))
                predictions[condition][qid] = prediction
                label_path = label_dir / f"{qid}.json"
                metadata = row["eval_metadata"]
                prompt = prompt_fn(metadata["question_type"], row["query"], metadata["reference_answer"],
                                   prediction["hypothesis"], metadata["is_abstention"])
                prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
                if label_path.exists():
                    labels[condition][qid] = json.loads(label_path.read_text())
                    if prediction["status"] == "generated" and labels[condition][qid]["judge_prompt_sha256"] != prompt_hash:
                        raise ValueError("Cached judgment belongs to another prediction/reference")
                elif prediction["status"] != "generated":
                    label = {"question_id": qid, "label": False, "reason": prediction["status"]}
                    write_json(label_path, label)
                    labels[condition][qid] = label
                else:
                    pending.append({"qid": qid, "ids": judge.encode_prompt(prompt),
                                    "prompt_sha256": prompt_hash})
            pending.sort(key=lambda case: len(case["ids"]))
            batches, batch, longest = [], [], 0
            for case in pending:
                proposed = max(longest, len(case["ids"]))
                if batch and (len(batch) == config["judge_batch_size"] or proposed * (len(batch) + 1) > config["judge_batch_tokens"]):
                    batches.append(batch)
                    batch, longest = [], 0
                batch.append(case)
                longest = max(longest, len(case["ids"]))
            if batch:
                batches.append(batch)
            for batch in batches:
                scores = judge.score_ids([case["ids"] for case in batch])
                for case, score in zip(batch, scores, strict=True):
                    label = {"question_id": case["qid"], "judge": config["judge"], "judge_prompt_sha256": case["prompt_sha256"], **score}
                    write_json(label_dir / f"{case['qid']}.json", label)
                    labels[condition][case["qid"]] = label
                torch.cuda.empty_cache()
                progress(output, "judging", condition=condition, completed=len(labels[condition]), total=len(rows),
                         elapsed_seconds=round(time.time() - started, 1))
            metrics[condition], arrays[condition] = summarize_metrics(rows, predictions[condition], labels[condition])
    finally:
        judge.close()
        del judge
        gc.collect()
        torch.cuda.empty_cache()
    report = {"status": "local_surrogate_evaluation_completed", "dataset": "LongMemEval cleaned oracle", "examples": len(rows),
        "protocol": "Answer-content correctness of query-focused summary outputs; no separate answer-reader stage",
        "judge": config["judge"], "official_gpt4o_score": False, "official_prompt_revision": protocol["revision"],
        "checkpoint": config["adapter"], "checkpoint_sha256": config["expected_adapter_sha256"], "selected_epoch": 2,
        "checkpoint_selected_on_longmemeval": False, "truncated_inputs": 0,
        "generation": {key: config[key] for key in ["max_new_tokens", "word_budget", "do_sample", "enable_thinking"]},
        "metrics": metrics, "paired_comparison": paired_bootstrap(arrays["base_summary"], arrays["kd_summary"], config["bootstrap_samples"], config["seed"]),
        "judge_synthetic_sanity_check": {key: calibration_report[key] for key in ["examples", "correct", "accuracy"]},
        "timing_note": "Observed equal-share batch wall times are descriptive, not an isolated speed benchmark; baseline generation briefly overlapped evaluator checks.",
        "limitations": ["local forced-choice Gemma judge differs from official GPT-4o generation-based grading",
            "the judge is also the distillation teacher; possible correlated errors and teacher preference",
            "synthetic judge sanity checks are not a human-validated benchmark calibration",
            "answer-content correctness is not claim grounding or citation entailment",
            "baseline is unchanged Qwen; full-size human-SFT-only control unavailable",
            "one trained seed and fixed decoding; question bootstrap does not cover all sources of uncertainty"]}
    write_json(output / "report.json", report)
    progress(output, "completed", overall_accuracies={name: data["overall_accuracy"] for name, data in metrics.items()})
    print(json.dumps(report, indent=2), flush=True)
    return report
