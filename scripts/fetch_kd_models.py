"""Pin and fetch the requested Gemma/Qwen checkpoints into this workspace."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/kd-models.lock.json"
HEADERS = {"User-Agent": "grounded-summary-kd/0.1"}
MODELS = {"teacher": "google/gemma-4-E4B-it", "student": "Qwen/Qwen3-0.6B"}


def get_json(url):
    with urlopen(Request(url, headers=HEADERS), timeout=60) as response:
        return json.load(response)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {"models": {}}
    for role, model_id in MODELS.items():
        if role not in lock["models"]:
            metadata = get_json(f"https://huggingface.co/api/models/{model_id}?blobs=true")
            lock["models"][role] = {"model_id": model_id, "revision": metadata["sha"], "siblings": metadata["siblings"], "files": {}}
            LOCK.write_text(json.dumps(lock, indent=2) + "\n")
        info = lock["models"][role]
        destination = ROOT / ".cache-kd/models" / role / info["revision"]
        destination.mkdir(parents=True, exist_ok=True)
        info["snapshot"] = str(destination.relative_to(ROOT))
        entries = sorted(info["siblings"], key=lambda item: (item["rfilename"].endswith(".safetensors"), item["rfilename"]))
        for entry in entries:
            name = entry["rfilename"]
            if "/" in name or not name.endswith((".json", ".jinja", ".model", ".safetensors")):
                continue
            if args.metadata_only and name.endswith(".safetensors"):
                continue
            path = destination / name
            previous = info["files"].get(name)
            if path.exists() and previous and path.stat().st_size == previous["bytes"]:
                continue  # Full hashes are checked by the preflight before model use.
            url = f"https://huggingface.co/{model_id}/resolve/{info['revision']}/{name}"
            temporary = path.with_suffix(path.suffix + ".partial")
            for attempt in range(3):
                try:
                    print(f"fetch {role}/{name}", flush=True)
                    hasher, size = hashlib.sha256(), 0
                    total = entry.get("size", 0)
                    chunk_size = 32 * 1024 * 1024
                    with temporary.open("wb") as stream:
                        ranges = range(0, total, chunk_size) if total > chunk_size else [None]
                        for start in ranges:
                            headers = dict(HEADERS)
                            if start is not None:
                                end = min(start + chunk_size, total) - 1
                                headers["Range"] = f"bytes={start}-{end}"
                            with urlopen(Request(url, headers=headers), timeout=120) as response:
                                if start is not None and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-")):
                                    raise RuntimeError("Checkpoint host did not honor the requested byte range")
                                count = 0
                                while block := response.read(1024 * 1024):
                                    stream.write(block)
                                    hasher.update(block)
                                    size += len(block)
                                    count += len(block)
                                if start is not None and count != end - start + 1:
                                    raise RuntimeError("Incomplete checkpoint byte range")
                            if start is not None and (size % (256 * 1024 * 1024) < chunk_size or size == total):
                                print(f"download {role}/{name}: {size:,}/{total:,} bytes", flush=True)
                    expected = entry.get("lfs", {}).get("sha256")
                    if expected and hasher.hexdigest() != expected:
                        raise ValueError("Downloaded checkpoint failed upstream SHA-256 verification")
                    temporary.replace(path)
                    info["files"][name] = {"bytes": size, "sha256": hasher.hexdigest(), "url": url}
                    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
                    print(f"saved {role}/{name}: {size:,} bytes", flush=True)
                    break
                except Exception as error:
                    if attempt == 2:
                        raise
                    print(f"retry {role}/{name}: {type(error).__name__}: {error}", flush=True)
                    time.sleep(2)
        LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps({role: {"model_id": info["model_id"], "revision": info["revision"],
                            "downloaded_bytes": sum(item["bytes"] for item in info["files"].values())}
                      for role, info in lock["models"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
