"""Fail closed on experiment settings that violate this investigation's scope."""

import re


def validate_config(config: dict, require_pins: bool = False) -> list[str]:
    policy = config["policy"]
    required_false = ("sequence_kd", "teacher_generated_targets", "retriever_training", "raw_cross_vocab_kl")
    for key in required_false:
        if policy.get(key) is not False:
            raise ValueError(f"{key} must be false")
    for key in ("teacher_generation_probability", "teacher_target_ce_weight"):
        if policy.get(key) != 0:
            raise ValueError(f"{key} must be zero")
    if policy.get("allowed_target_provenance") != ["human"]:
        raise ValueError("Only human-authored generator targets are allowed")
    if config["teacher"].get("frozen") is not True:
        raise ValueError("The teacher must remain frozen")
    if config["data"].get("retrieval_mode") != "fixed_evidence":
        raise ValueError("Retrieval must remain fixed and external")
    if config["data"].get("generator_train") not in {"qmsum/train", "mixed20k/train"}:
        raise ValueError("Generator training must use an approved training corpus with per-record supervision guards")
    if config["alignment"].get("fit_split") != "train" or config["alignment"].get("selection_split") != "validation":
        raise ValueError("Fit alignment on train and select on validation only")
    expected = {"teacher": "google/gemma-4-E4B-it", "student": "Qwen/Qwen3-0.6B"}
    warnings = []
    for role, model_id in expected.items():
        if config[role]["model_id"] != model_id:
            raise ValueError(f"Unexpected {role} model")
        revision = config[role].get("revision")
        if not isinstance(revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
            if require_pins:
                raise ValueError(f"Pin {role} to a 40-character commit SHA before a model run")
            warnings.append(f"{role} checkpoint revision remains unpinned")
    seen = set()
    methods = {"teacher_zero_shot", "student_zero_shot", "human_sft", "representation_kd", "on_policy_uld"}
    for experiment in config["experiments"]:
        if experiment["id"] in seen:
            raise ValueError("Duplicate experiment ID")
        seen.add(experiment["id"])
        if experiment["method"] not in methods:
            raise ValueError("Unsupported experiment method")
        for key in required_false:
            if key in experiment and experiment[key] is not False:
                raise ValueError(f"Experiment overrides {key}")
        for key in ("teacher_generation_probability", "teacher_target_ce_weight"):
            if experiment.get(key, 0) != 0:
                raise ValueError(f"Experiment overrides {key}")
        if experiment["method"] == "on_policy_uld" and experiment.get("student_rollout_probability") != 1.0:
            raise ValueError("ULD baseline must use student rollouts only")
    return warnings


def human_training_target(row: dict) -> str:
    if row.get("split") != "train" or row.get("dataset") in {"longmemeval", "ragtruth"}:
        raise ValueError("Evaluation/candidate data cannot be generator imitation targets")
    provenance = row.get("target_provenance") or {}
    if provenance.get("kind") != "human":
        raise ValueError("Generator targets must be independently human-authored")
    target = row.get("reference_summary")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("No human summary target")
    return target
