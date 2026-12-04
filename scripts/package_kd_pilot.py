"""Package measured KD pilot outputs and reproduction code, excluding base weights."""

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    comparison = json.loads((ROOT / "runs/platos-kd-comparison.json").read_text())
    inspection = json.loads((ROOT / "runs/platos-kd-pilot/adapter-inspection.json").read_text())
    validation = json.loads((ROOT / "artifacts/validation.json").read_text())
    if (comparison["status"] != "matched_runs_verified" or inspection["status"] != "adapter_reloaded_and_generated"
            or validation["errors"] or validation["failures"]):
        raise RuntimeError("Completed comparison, reload, and passing tests are required")
    files = [ROOT / name for name in ["README.md", "pyproject.toml", "requirements-kd.txt", ".gitignore",
                                     "runs/platos-kd-comparison.json", "artifacts/validation.json", "artifacts/validation.txt"]]
    for run in ["platos-kd-pilot", "platos-kd-human-sft-control"]:
        directory = ROOT / "runs" / run
        files += [directory / name for name in ["report.json", "history.json", "selection.json",
                                                "map.json", "procrustes.npz", "cache.provenance.json"]]
        files += list((directory / "adapter").glob("*"))
    files += [ROOT / "runs/platos-kd-pilot/adapter-inspection.json"]
    for directory, pattern in [("src/grounded_summary", "*.py"), ("tests", "*.py"),
                               ("scripts", "*.py"), ("docs", "*.md"), ("configs", "*.json")]:
        files += list((ROOT / directory).glob(pattern))
    files = sorted({path for path in files if path.is_file()})
    manifest = {str(path.relative_to(ROOT).as_posix()): {"bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files}
    archive_path = ROOT / "artifacts/platos-kd-pilot-v1.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("package-manifest.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive CRC verification failed")
        for name, info in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != info["sha256"]:
                raise RuntimeError(f"Archive hash mismatch: {name}")
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    report = {"archive": str(archive_path.relative_to(ROOT)), "bytes": archive_path.stat().st_size,
              "sha256": digest, "archive_entries": len(files) + 1, "crc_and_hashes_verified": True,
              "includes_student_adapters": True, "includes_base_model_weights": False,
              "includes_raw_feature_caches": False, "includes_corpus": False}
    (archive_path.with_suffix(".zip.sha256")).write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    (ROOT / "artifacts/kd-package.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
