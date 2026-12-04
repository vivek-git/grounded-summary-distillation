"""Package complete oracle predictions, local judgments and reproducibility evidence."""

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/longmemeval-oracle-full20k"


def main():
    report = json.loads((RUN / "report.json").read_text())
    if report["status"] != "local_surrogate_evaluation_completed" or report["examples"] != 500:
        raise ValueError("Complete 500-case local evaluation is required")
    source_rows = [json.loads(line) for line in (ROOT / "data/processed/mixed20k/longmemeval.test.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = {row["example_id"].split(":", 1)[1] for row in source_rows}
    references = [{"question_id": row["example_id"].split(":", 1)[1], "question": row["query"],
                   "question_type": row["eval_metadata"]["question_type"], "answer": row["eval_metadata"]["reference_answer"],
                   "is_abstention": row["eval_metadata"]["is_abstention"]} for row in source_rows]
    (RUN / "reference_questions.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in references), encoding="utf-8")
    files = [path for path in RUN.glob("*.json") if path.name not in {"encoded.json", "failure.json"}]
    files += list(RUN.glob("*.jsonl"))
    for condition in ["base_summary", "kd_summary"]:
        if report["metrics"][condition]["examples"] != 500:
            raise ValueError("Incomplete metric denominator")
        for kind in ["predictions", "judgments"]:
            entries = list((RUN / kind / condition).glob("*.json"))
            if {path.stem for path in entries} != expected:
                raise ValueError(f"Incomplete or duplicate case IDs: {kind}/{condition}")
            files += entries
    for directory, pattern in [("src/grounded_summary", "*.py"), ("tests", "*.py"), ("configs", "*.json")]:
        files += list((ROOT / directory).glob(pattern))
    files += [ROOT / name for name in ["scripts/evaluate_longmemeval_oracle.py", "scripts/fetch_longmemeval_evaluator.py",
        "scripts/package_oracle_evaluation.py", "scripts/record_oracle_audit.py", "scripts/run_full_kd.py", "scripts/verify.py",
        "docs/longmemeval-oracle-evaluation.md", "README.md", "pyproject.toml", "requirements-kd.txt", "artifacts/validation.json", "artifacts/validation.txt"]]
    protocol = json.loads((ROOT / "configs/longmemeval-eval.sources.lock.json").read_text())
    files += [ROOT / entry["path"] for entry in protocol["files"].values()]
    files = sorted(set(files))
    manifest = {path.relative_to(ROOT).as_posix(): {"bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files}
    archive_path = ROOT / "artifacts/longmemeval-oracle-local-evaluation-v1.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("package-manifest.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive CRC failure")
        for name, entry in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Archive hash mismatch: {name}")
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    archive_path.with_suffix(".zip.sha256").write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    value = {"archive": archive_path.relative_to(ROOT).as_posix(), "bytes": archive_path.stat().st_size,
             "sha256": digest, "entries": len(files) + 1, "crc_and_hashes_verified": True,
             "cases_per_condition": 500, "prediction_files": 1000, "judgment_files": 1000,
             "official_gpt4o_score": False, "includes_base_model_weights": False}
    (ROOT / "artifacts/oracle-evaluation-package.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
