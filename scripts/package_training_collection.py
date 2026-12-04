"""Package the collected data and reproduction tools; no raw downloads or models."""

import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/mixed20k"
ARTIFACTS = ROOT / "artifacts"


def main():
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf-8"))
    if not audit["audit_passed"] or audit["train_records"] != 20000:
        raise RuntimeError("Dataset must pass audit before packaging")
    shutil.copyfile(DATA / "sources.lock.json", ROOT / "configs/dataset20k.sources.lock.json")
    shutil.copyfile(ROOT / "docs/dataset-20k.md", DATA / "DATASET_CARD.md")
    ARTIFACTS.mkdir(exist_ok=True)
    archive_path = ARTIFACTS / "mixed-grounded-summary-20k-v1.zip"
    files = [path for path in DATA.rglob("*") if path.is_file()]
    files += list((ROOT / "src/grounded_summary").glob("*.py"))
    files += list((ROOT / "tests").glob("*.py"))
    files += list((ROOT / "docs").glob("*.md"))
    files += [ROOT / "README.md", ROOT / "pyproject.toml", ROOT / ".gitignore",
              ROOT / "configs/study.json", ROOT / "configs/dataset20k.sources.lock.json"]
    files += [ROOT / "scripts" / name for name in ["fetch_training_sources.py", "build_training_collection.py",
                                                  "audit_training_collection.py", "package_training_collection.py", "verify.py"]]
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(set(files)):
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive CRC verification failed")
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["files"].values():
            content = archive.read(Path(entry["path"]).as_posix())
            if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Archive checksum mismatch: {entry['path']}")
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    report = {"archive": str(archive_path.relative_to(ROOT)), "bytes": archive_path.stat().st_size,
              "sha256": digest, "archive_entries": len(files), "crc_and_corpus_hashes_verified": True,
              "includes_raw_downloads": False, "includes_model_weights": False}
    (ARTIFACTS / "mixed-grounded-summary-20k-v1.zip.sha256").write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    (ARTIFACTS / "dataset-package.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
