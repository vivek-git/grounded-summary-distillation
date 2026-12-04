from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .alignment import common_end_anchors
from .data import audit_splits, load_records, longmemeval_oracle, qmsum, ragtruth, write_jsonl
from .distillation import cosine_representation_loss, fit_procrustes
from .evaluation import structural_grounding_report
from .policy import validate_config
from .prompting import messages


def synthetic_demo() -> dict:
    """Synthetic numerical/data smoke run; never labeled a model benchmark."""
    row = longmemeval_oracle([{
        "question_id": "synthetic-update", "question_type": "knowledge-update",
        "question": "What is the current launch date?", "question_date": "2026-03-03",
        "answer": "March 20", "haystack_session_ids": ["s1", "s2"],
        "haystack_dates": ["2026-03-01", "2026-03-02"],
        "haystack_sessions": [
            [{"role": "user", "content": "The launch is March 10."}],
            [{"role": "user", "content": "Correction: the launch is March 20.", "has_answer": True}],
        ], "answer_session_ids": ["s2"],
    }])[0]
    quote = "Correction: the launch is March 20."
    start = row["documents"][1]["text"].index(quote)
    prediction = {"abstain": False, "claims": [{"text": "The launch was updated to March 20.",
                  "citations": [{"doc_id": "s2", "start": start, "end": start + len(quote), "quote": quote}]}]}
    rng = np.random.default_rng(17)
    train = rng.normal(size=(64, 4))
    rotation, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    target = 1.7 * train @ rotation + np.array([1.0, 2.0, -1.0, 0.5])
    mapping = fit_procrustes(train, target)
    test = rng.normal(size=(16, 4))
    expected = 1.7 * test @ rotation + np.array([1.0, 2.0, -1.0, 0.5])
    actual = mapping.transform(test)
    anchors = common_end_anchors("café date", [(0, 2), (2, 4), (4, 9)],
                                 [(0, 4), (4, 5), (5, 7), (7, 9)], [4, 9])
    return {"kind": "synthetic_smoke_test_not_model_benchmark", "record": row,
            "messages": messages(row), "prediction": prediction,
            "structural_report": structural_grounding_report(row, prediction),
            "alignment": [anchor.to_dict() for anchor in anchors],
            "procrustes": {"held_out_max_abs_error": float(np.max(np.abs(actual - expected))),
                           "held_out_cosine_loss": cosine_representation_loss(actual, expected),
                           "rank": mapping.effective_rank}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grounded summary investigation utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    lm = sub.add_parser("prepare-longmemeval")
    lm.add_argument("--input", required=True)
    lm.add_argument("--output", required=True)
    rt = sub.add_parser("prepare-ragtruth")
    rt.add_argument("--sources", required=True)
    rt.add_argument("--responses", required=True)
    rt.add_argument("--output", required=True)
    qm = sub.add_parser("prepare-qmsum")
    qm.add_argument("--input", required=True)
    qm.add_argument("--split", choices=["train", "validation", "test"], required=True)
    qm.add_argument("--output", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("paths", nargs="+")
    config = sub.add_parser("validate-config")
    config.add_argument("path")
    config.add_argument("--require-pins", action="store_true")
    demo = sub.add_parser("demo")
    demo.add_argument("--output")
    args = parser.parse_args(argv)
    if args.command == "prepare-longmemeval":
        rows = longmemeval_oracle(load_records(args.input))
    elif args.command == "prepare-ragtruth":
        rows = ragtruth(load_records(args.sources), load_records(args.responses))
    elif args.command == "prepare-qmsum":
        rows = qmsum(load_records(args.input), args.split)
    elif args.command == "audit":
        print(json.dumps(audit_splits(row for path in args.paths for row in load_records(path)), indent=2))
        return
    elif args.command == "validate-config":
        config_data = json.loads(Path(args.path).read_text(encoding="utf-8"))
        warnings = validate_config(config_data, args.require_pins)
        print(json.dumps({"policy_valid": True, "checkpoints_pinned": not warnings,
                          "model_runner_implemented": True, "runner_scope": "platos_kd_pilot",
                          "warnings": warnings}, indent=2))
        return
    else:
        result = synthetic_demo()
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text + "\n", encoding="utf-8")
            print(json.dumps({"output": str(output), "kind": result["kind"],
                              "structural_valid": result["structural_report"]["valid"],
                              "procrustes": result["procrustes"]}, indent=2))
        else:
            print(text)
        return
    report = audit_splits(rows)
    write_jsonl(args.output, rows)
    print(json.dumps({"output": args.output, **report}, indent=2))
