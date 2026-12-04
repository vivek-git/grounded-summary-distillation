"""Compare completed matched runs; differences are descriptive, not significance tests."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    directories = {"kd": ROOT / "runs/platos-kd-pilot",
                   "human_only": ROOT / "runs/platos-kd-human-sft-control"}
    reports = {name: read(path / "report.json") for name, path in directories.items()}
    selections = {name: read(path / "selection.json") for name, path in directories.items()}
    kd, control = reports["kd"], reports["human_only"]
    ignored = {"name", "output", "feature_source", "representation_weight"}
    settings = [{k: v for k, v in row["config"].items() if k not in ignored}
                for row in selections.values()]
    if settings[0] != settings[1]:
        raise ValueError("Runs differ in more than their KD weight or output/cache location")
    for field in ["status", "model_ids", "revisions", "train_examples", "validation_examples",
                  "optimizer_steps", "before", "teacher_generated_targets", "sequence_kd",
                  "longmemeval_used_for_training_or_selection"]:
        if kd[field] != control[field]:
            raise ValueError(f"Unmatched comparison field: {field}")
    for filename in ["encoded.json", "procrustes.npz", "cache.provenance.json"]:
        if len({digest(path / filename) for path in directories.values()}) != 1:
            raise ValueError(f"Unmatched encoded examples or frozen features: {filename}")
    if (selections["kd"]["config"]["representation_weight"] != 0.1 or
            selections["human_only"]["config"]["representation_weight"] != 0.0):
        raise ValueError("Expected the prespecified KD=0.1 and control=0.0 weights")
    initial = kd["before"]["human_summary_nll"]
    nll_kd = kd["after"]["human_summary_nll"]
    nll_control = control["after"]["human_summary_nll"]
    output = {"status": "matched_runs_verified", "seed": settings[0]["seed"],
              "train_examples_per_run": kd["train_examples"],
              "validation_examples": kd["validation_examples"],
              "human_training_references": sum(x["human_summary_target"] and x["split"] == "train"
                                               for x in read(directories["kd"] / "encoded.json")),
              "human_validation_references": sum(x["human_summary_target"] and x["split"] == "validation"
                                                 for x in read(directories["kd"] / "encoded.json")),
              "human_validation_tokens": kd["after"]["human_target_tokens"],
              "optimizer_steps_per_run": kd["optimizer_steps"],
              "human_summary_nll": {"initial": initial, "human_only": nll_control, "kd": nll_kd,
                                    "kd_minus_human_only": nll_kd - nll_control,
                                    "relative_reduction_vs_human_only": (nll_control - nll_kd) / nll_control},
              "representation_loss": {"initial": kd["before"]["representation_loss"],
                                      "human_only": control["after"]["representation_loss"],
                                      "kd": kd["after"]["representation_loss"]},
              "checks": {"same_encoded_examples": True, "same_frozen_map": True,
                         "same_initial_validation_metrics": True, "same_optimizer_and_schedule": True,
                         "sequence_kd": False, "teacher_generated_targets": 0,
                         "longmemeval_used_for_training_or_selection": False},
              "interpretation": "Working representation transfer; no reliable KD quality advantage established.",
              "limitations": ["one seed, fixed layers, short-context selection",
                              "only eight human validation references and 547 target tokens",
                              "control uses the same schedule including non-human zero-objective steps",
                              "no shuffled-map control or summary grounding/QA/LongMemEval score"],
              "report_note": "Original per-run reports predate this completed control comparison.",
              "run_reports": {name: str((path / "report.json").relative_to(ROOT))
                              for name, path in directories.items()}}
    path = ROOT / "runs/platos-kd-comparison.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
