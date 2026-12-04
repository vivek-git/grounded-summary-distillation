"""Download public, pinned upstream files for the local 20K research corpus.

No credentials, model inference, remote writes, or package installation. Files
are stored only below data/raw/training_sources. Reruns verify cached hashes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "training_sources"
LOCK = RAW / "sources.lock.json"
HEADERS = {"User-Agent": "grounded-summary-research/0.1", "Accept": "application/vnd.github+json"}


def get_json(url):
    with urlopen(Request(url, headers=HEADERS), timeout=60) as response:
        return json.load(response)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, relative, registry):
    target = RAW / relative
    if not target.resolve().is_relative_to(RAW.resolve()):
        raise ValueError("Download destination escapes raw data directory")
    previous = registry["files"].get(relative)
    if target.exists() and previous:
        if sha256(target) != previous["sha256"]:
            raise ValueError(f"Cached checksum mismatch: {relative}")
        print(f"cached {relative}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    for attempt in range(3):
        try:
            print(f"fetch {relative}", flush=True)
            with urlopen(Request(url, headers={"User-Agent": HEADERS["User-Agent"]}), timeout=60) as response:
                final_url = response.geturl().split("?", 1)[0]
                with partial.open("wb") as handle:
                    while chunk := response.read(1024 * 1024):
                        handle.write(chunk)
            partial.replace(target)
            registry["files"][relative] = {"url": url, "resolved_url": final_url,
                                            "sha256": sha256(target), "bytes": target.stat().st_size}
            LOCK.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
            print(f"saved {relative}: {target.stat().st_size:,} bytes", flush=True)
            return
        except Exception as error:
            if attempt == 2:
                raise
            print(f"retry {relative}: {type(error).__name__}: {error}", flush=True)
            time.sleep(2)


def repository(name, registry):
    if name in registry["repositories"]:
        info = registry["repositories"][name]
    else:
        commit = get_json(f"https://api.github.com/repos/{name}/commits/HEAD")["sha"]
        tree = get_json(f"https://api.github.com/repos/{name}/git/trees/{commit}?recursive=1")
        if tree.get("truncated"):
            raise ValueError(f"Truncated upstream tree: {name}")
        info = {"revision": commit, "paths": [item["path"] for item in tree["tree"] if item["type"] == "blob"]}
        registry["repositories"][name] = info
        LOCK.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    return info


def github_files(name, local_name, wanted, registry):
    info = repository(name, registry)
    selected = [path for path in info["paths"] if wanted(path)]
    if not selected:
        raise ValueError(f"No matching data files in {name}")
    for path in selected:
        download(f"https://raw.githubusercontent.com/{name}/{info['revision']}/{path}",
                 f"{local_name}/{path}", registry)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    pinned_config = ROOT / "configs/dataset20k.sources.lock.json"
    initial_lock = LOCK if LOCK.exists() else pinned_config
    registry = json.loads(initial_lock.read_text(encoding="utf-8")) if initial_lock.exists() else {"repositories": {}, "files": {}}
    # Download small sources first so adapter inspection can run during the large download.
    github_files("snap-research/locomo", "locomo",
                 lambda p: p == "data/locomo10.json" or p.lower() in {"readme.md", "license", "license.txt"}, registry)
    github_files("Elvin-Yiming-Du/PerLTQA", "perltqa",
                 lambda p: p.lower().startswith("dataset/") and p.lower().endswith((".json", ".jsonl", ".csv"))
                 or p.lower() in {"readme.md", "license.txt"}, registry)
    github_files("Yale-LILY/QMSum", "qmsum",
                 lambda p: p in {"data/ALL/jsonl/train.jsonl", "data/ALL/jsonl/val.jsonl", "data/ALL/jsonl/test.jsonl", "README.md", "LICENSE"}, registry)
    github_files("ParticleMedia/RAGTruth", "ragtruth",
                 lambda p: p in {"dataset/source_info.jsonl", "dataset/response.jsonl", "README.md", "LICENSE"}, registry)
    github_files("rajpurkar/SQuAD-explorer", "squad_v2",
                 lambda p: p in {"dataset/train-v2.0.json", "dataset/dev-v2.0.json", "README.md", "LICENSE"}, registry)
    # Evaluation-only: provides a concrete leakage exclusion corpus, never training examples.
    lm_id = "xiaowu0162/longmemeval-cleaned"
    if "longmemeval" not in registry:
        registry["longmemeval"] = {"dataset_id": lm_id, "revision": get_json(f"https://huggingface.co/api/datasets/{lm_id}")["sha"]}
    download(f"https://huggingface.co/datasets/{lm_id}/resolve/{registry['longmemeval']['revision']}/longmemeval_oracle.json",
             "longmemeval/longmemeval_oracle.json", registry)
    # The original CMU host may no longer resolve; use the official Hub release.
    hp_id = "hotpotqa/hotpot_qa"
    if "hotpotqa" not in registry:
        revision = get_json(f"https://huggingface.co/api/datasets/{hp_id}")["sha"]
        tree = get_json(f"https://huggingface.co/api/datasets/{hp_id}/tree/{revision}?recursive=true&limit=1000")
        registry["hotpotqa"] = {"dataset_id": hp_id, "revision": revision,
                                "paths": [item["path"] for item in tree if item["type"] == "file"]}
        LOCK.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    hp = registry["hotpotqa"]
    paths = [p for p in hp["paths"] if p.startswith("distractor/") and p.endswith(".parquet")]
    if not paths:
        raise ValueError("No official HotpotQA distractor Parquet files found")
    for path in paths:
        download(f"https://huggingface.co/datasets/{hp_id}/resolve/{hp['revision']}/{path}", f"hotpotqa/{path}", registry)
    LOCK.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(registry["files"]), "downloaded_bytes": sum(f["bytes"] for f in registry["files"].values()),
                      "lock": str(LOCK.relative_to(ROOT))}, indent=2), flush=True)


if __name__ == "__main__":
    main()
