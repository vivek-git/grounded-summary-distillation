"""Validate completed full training and package the student adapters and evidence."""

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/platos-kd-full20k"


def main():
    report = json.loads((RUN / "report.json").read_text())
    inspection = json.loads((RUN / "adapter-inspection.json").read_text())
    if (report["status"] != "full_training_completed" or report["train_examples"] != 20000 or
            report["training_example_presentations"] != 60000 or report["optimizer_steps"] != 3750 or
            inspection["status"] != "adapter_reloaded_and_generated"):
        raise ValueError("Full three-epoch training and adapter reload must complete first")
    history = [json.loads(line) for line in (RUN / "history.jsonl").read_text().splitlines()]
    if [row["step"] for row in history] != list(range(1, 3751)) or history[-1]["total_examples_seen"] != 60000:
        raise ValueError("Training history does not cover all expected optimizer steps")
    for epoch in range(1, 4):
        coverage = json.loads((RUN / f"epoch-{epoch}-coverage.json").read_text())
        if coverage["training_records"] != 20000 or coverage["unique_training_records"] != 20000 or coverage["validation_records"]:
            raise ValueError("Training epoch coverage mismatch")
    files = [ROOT / name for name in ["README.md", "pyproject.toml", "requirements-kd.txt", ".gitignore",
                                     "artifacts/validation.json", "artifacts/validation.txt"]]
    files += [path for path in RUN.glob("*.json") if path.name != "failure.json"]
    files += [RUN / "history.jsonl", RUN / "procrustes.npz"]
    for adapter in ["adapter", "last-adapter"]:
        files += list((RUN / adapter).glob("*"))
    for directory, pattern in [("src/grounded_summary", "*.py"), ("tests", "*.py"),
                               ("scripts", "*.py"), ("docs", "*.md"), ("configs", "*.json")]:
        files += list((ROOT / directory).glob(pattern))
    files = sorted({path for path in files if path.is_file()})
    manifest = {path.relative_to(ROOT).as_posix(): {"bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files}
    archive_path = ROOT / "artifacts/platos-kd-full20k-v1.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("package-manifest.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive CRC check failed")
        for name, info in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != info["sha256"]:
                raise RuntimeError(f"Archive checksum mismatch: {name}")
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    summary = {"archive": archive_path.relative_to(ROOT).as_posix(), "bytes": archive_path.stat().st_size,
        "sha256": digest, "entries": len(files) + 1, "crc_and_hashes_verified": True,
        "full_optimizer_history_verified": True, "includes_base_weights_or_feature_caches": False,
        "includes_best_and_last_student_adapters": True}
    archive_path.with_suffix(".zip.sha256").write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    (ROOT / "artifacts/full-kd-package.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
