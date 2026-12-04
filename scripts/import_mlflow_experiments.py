"""Import the ten completed grounded-summary conditions into MLflow Tracking."""

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time

from mlflow import MlflowClient
from mlflow.entities import Metric, Param


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
CONFIGS = ROOT / "configs"
BASELINES = RUNS / "longmemeval-oracle-baselines"
QWEN_EVAL = RUNS / "longmemeval-oracle-full20k"
MT5 = RUNS / "platos-kd-mt5-layers"
EXPERIMENT = "Grounded Summary - LongMemEval"


@dataclass
class Condition:
    key: str
    name: str
    params: dict
    metrics: dict
    files: list[Path]
    validation: list[tuple[int, dict]] = field(default_factory=list)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def oracle_metrics(report):
    abstention = report["abstention"]
    if report["examples"] != 500 or abstention["examples"] != 30:
        raise ValueError("Expected the full 500-case oracle benchmark and its 30 abstention cases")
    return {
        "oracle_cases": report["examples"],
        "oracle_answers_correct": report["correct"],
        "oracle_accuracy_pct": 100 * report["overall_accuracy"],
        "oracle_task_average_pct": 100 * report["task_averaged_accuracy"],
        "oracle_abstentions_correct": abstention["correct"],
        "oracle_abstention_cases": abstention["examples"],
        "oracle_abstention_accuracy_pct": 100 * abstention["accuracy"],
        **{
            f"oracle_{name.replace('-', '_')}_accuracy_pct": 100 * values["accuracy"]
            for name, values in report["by_question_type"].items()
        },
    }


def tuned_params(config, teacher, block, count, steps):
    fields = ("seed", "learning_rate", "lora_rank", "lora_alpha", "epochs", "representation_weight",
              "human_ce_weight", "sequence_kd", "teacher_generated_targets")
    return {
        "teacher_model": teacher["model_id"], "teacher_revision": teacher["revision"],
        "teacher_block": config["teacher_layer"], "student_block": block,
        "training_records": count, "optimizer_steps": steps,
        **{key: config[key] for key in fields if key in config},
    }


def conditions():
    baseline_path, qwen_eval_path, mt5_eval_path = (directory / "report.json" for directory in (BASELINES, QWEN_EVAL, MT5))
    baseline, qwen_eval, mt5_eval = map(read, (baseline_path, qwen_eval_path, mt5_eval_path))
    if not baseline["complete"] or qwen_eval["status"] != "local_surrogate_evaluation_completed" or mt5_eval["status"] != "complete":
        raise ValueError("Expected all three evaluation reports to be complete")
    model_lock = CONFIGS / "kd-models.lock.json"
    models = read(model_lock)["models"]
    qwen = {"model": models["student"]["model_id"], "model_revision": models["student"]["revision"]}
    teacher = models["teacher"]
    judge_path = QWEN_EVAL / "judge-provenance.json"
    judge = read(judge_path)
    oracle_selection = QWEN_EVAL / "selection.json"
    oracle = {
        "evaluation_dataset": baseline["dataset"],
        "evaluation_data_sha256": read(oracle_selection)["identity"]["data_sha256"],
        "judge": judge["judge"], "judge_revision": judge["revision"],
        "judge_prompt_revision": judge["official_prompt_revision"], "official_gpt4o_score": False,
    }
    oracle_files = [judge_path, oracle_selection, CONFIGS / "longmemeval-oracle.eval.json"]
    for alias in ("base_summary", "gemma_e2b", "gemma_e4b", "mt5_small"):
        files = [baseline_path, *oracle_files]
        if alias == "base_summary":
            checkpoint, precision = qwen, "BF16"
            files.append(qwen_eval_path)
        else:
            provenance = BASELINES / "predictions" / alias / "provenance.json"
            details = read(provenance)
            source = details["checkpoint"]
            checkpoint = {"model": source.get("repository") or source["model_id"], "model_revision": source["revision"]}
            precision = details["precision"]
            files.extend([provenance, BASELINES / f"{alias}-metrics.json"])
        if alias == "gemma_e2b":
            files.append(BASELINES / "gemma-padding-audit" / "report.json")
        yield Condition(f"baseline-{alias}", f"{baseline['model_names'][alias]} - Released baseline",
                        {**checkpoint, **oracle, "method": "released_baseline", "inference_precision": precision},
                        oracle_metrics(baseline["metrics"][alias]), files)

    for run, config_name, label, method in (
        ("platos-kd-human-sft-control", "platos-kd.human-sft-control", "Human-only fine-tuning control", "human_sft"),
        ("platos-kd-pilot", "platos-kd.pilot", "Procrustes pilot, block 9", "procrustes_kd"),
    ):
        report_path = RUNS / run / "report.json"
        config_path = CONFIGS / f"{config_name}.json"
        report, config = read(report_path), read(config_path)
        yield Condition(run, f"Qwen3-0.6B - {label}",
                        {**qwen, **tuned_params(config, teacher, config["student_layer"],
                         report["train_examples"], report["optimizer_steps"]),
                         "method": method, "development_split": "matched Qwen pilot, 48 records"},
                        {"dev_human_summary_nll": report["after"]["human_summary_nll"],
                         "dev_representation_loss": report["after"]["representation_loss"]},
                        [report_path, config_path, RUNS / "platos-kd-comparison.json", model_lock])

    full_path = RUNS / "platos-kd-full20k" / "report.json"
    full = read(full_path)
    full_config = full["config"]
    yield Condition("platos-kd-full20k", "Qwen3-0.6B - Procrustes full 20K, block 9",
                    {**qwen, **oracle, **tuned_params(full_config, teacher, full_config["student_layer"],
                     full["train_examples"], full["optimizer_steps"]), "method": "procrustes_kd",
                     "selected_epoch": full["best_epoch"], "inference_precision": "BF16",
                     "adapter_sha256": qwen_eval["checkpoint_sha256"], "development_split": "full development, 1000 records"},
                    {**oracle_metrics(qwen_eval["metrics"]["kd_summary"]),
                     "dev_human_summary_nll": full["best_human_summary_nll"]},
                    [full_path, full_path.with_name("selection.json"), full_path.with_name("map.json"),
                     CONFIGS / "platos-kd.full.json", qwen_eval_path, *oracle_files],
                    [(0, full["before"]), *((item["epoch"], item) for item in full["epoch_validation"])])

    mt5_config_path = CONFIGS / "platos-kd.mt5-layers.json"
    mt5_config = read(mt5_config_path)
    mt5_checkpoint = read(BASELINES / "predictions" / "mt5_small" / "provenance.json")["checkpoint"]
    for layer in mt5_config["student_encoder_layers"]:
        directory = MT5 / f"layer-{layer}"
        path = directory / "training-report.json"
        report = read(path)
        if report["status"] != "completed" or report["student_encoder_block"] != layer:
            raise ValueError(f"Incomplete or mismatched mT5 run for block {layer}")
        yield Condition(f"mt5-layer-{layer}", f"mT5-small - Procrustes encoder block {layer}",
                        {**oracle, **tuned_params(mt5_config, teacher, layer, report["training_records"], report["optimizer_steps"]),
                         "model": mt5_checkpoint["repository"], "model_revision": mt5_checkpoint["revision"],
                         "method": "procrustes_kd", "selected_epoch": report["best_epoch"],
                         "inference_precision": "BF16 with native FP32-sensitive modules", "adapter_sha256": report["adapter_sha256"],
                         "development_split": "full development, 1000 records"},
                        {**oracle_metrics(mt5_eval["metrics"][f"mt5_layer_{layer}"]), "dev_human_summary_nll": report["best_nll"]},
                        [path, directory / "map.json", MT5 / "selection.json", mt5_config_path, mt5_eval_path, *oracle_files],
                        [(0, report["initial"]), *((item["epoch"], item) for item in report["evaluations"])])


def import_condition(client, experiment_id, item, previous):
    run = previous.get(item.key)
    if run is None:
        run = client.create_run(experiment_id, run_name=item.name, tags={"project_source_run": item.key})
    run_id = run.info.run_id
    if run.info.status != "FINISHED":
        now = int(time.time() * 1000)
        metrics = [Metric(key, value, now, 0) for key, value in item.metrics.items()]
        for epoch, values in item.validation:
            for key in ("human_summary_nll", "representation_loss"):
                metrics.append(Metric(f"dev_{key}_by_epoch", values[key], now, epoch))
        params = [Param(key, str(value)) for key, value in item.params.items()]
        client.log_batch(run_id, metrics=metrics, params=params)
        for file in item.files:
            directory = file.parent.relative_to(ROOT).as_posix()
            client.log_artifact(run_id, str(file), artifact_path=f"source/{directory}")
        client.set_terminated(run_id)
    verified = client.get_run(run_id)
    if verified.info.status != "FINISHED" or any(
        not math.isclose(verified.data.metrics.get(key, math.nan), value) for key, value in item.metrics.items()
    ):
        raise ValueError(f"Stored MLflow metrics differ from {item.name}")
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    args = parser.parse_args()
    items = list(conditions())
    if len({item.key for item in items}) != 10:
        raise ValueError("Expected ten distinct completed conditions")
    for item in items:
        for file in item.files:
            if not file.is_file():
                raise FileNotFoundError(file)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    previous = {}
    for run in client.search_runs([experiment_id]):
        key = run.data.tags.get("project_source_run")
        if key in previous:
            raise ValueError(f"Duplicate MLflow runs for {key}")
        if key:
            previous[key] = run
    for item in items:
        print(f"{import_condition(client, experiment_id, item, previous)}  {item.name}", flush=True)
    print(f"{args.tracking_uri}/#/experiments/{experiment_id}")


if __name__ == "__main__":
    main()
