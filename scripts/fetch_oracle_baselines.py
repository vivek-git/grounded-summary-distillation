"""Fetch the pinned, unadapted checkpoints needed for the oracle baselines."""

from concurrent.futures import ThreadPoolExecutor
import json
from urllib.request import Request, urlopen

from fetch_kd_models import HEADERS, ROOT, digest, get_json

CACHE = ROOT / ".cache-kd/oracle-baselines"
MODELS = {
    "gemma_e2b": ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37",
                  ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors"]),
    "mt5_small": ("google/mt5-small", "73fb5dbe4756edadc8fbe8c769b0a109493acf7a",
                  ["config.json", "generation_config.json", "special_tokens_map.json", "spiece.model", "tokenizer_config.json", "pytorch_model.bin"]),
}


def fetch(url, path, size, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == size and (not expected or digest(path) == expected):
        return
    temporary = path.with_suffix(path.suffix + ".partial")
    if temporary.exists() and temporary.stat().st_size > size:
        temporary.unlink()
    completed = temporary.stat().st_size if temporary.exists() else 0
    with temporary.open("ab") as out:
        while completed < size:
            end = min(completed + 64 * 1024 * 1024, size) - 1
            headers = HEADERS if completed == 0 and end == size - 1 else {
                **HEADERS, "Range": f"bytes={completed}-{end}"
            }
            for attempt in range(4):
                try:
                    with urlopen(Request(url, headers=headers), timeout=120) as data:
                        if "Range" in headers and (data.status != 206 or not data.headers.get("Content-Range", "").startswith(f"bytes {completed}-{end}/")):
                            raise OSError("Server returned the wrong byte range")
                        block = data.read(end - completed + 2)
                    if len(block) != end - completed + 1:
                        raise OSError("Incomplete download range")
                    break
                except OSError:
                    if attempt == 3:
                        raise
            out.write(block)
            completed += len(block)
            if completed == size or completed % (512 * 1024 * 1024) == 0:
                print(f"{path.name} {completed:,}/{size:,}", flush=True)
    if expected and digest(temporary) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    temporary.replace(path)


def fetch_model(item):
    alias, (repo, revision, names) = item
    meta = get_json(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true")
    files = {value["rfilename"]: value for value in meta["siblings"]}
    root = CACHE / alias / revision
    result = {"repository": repo, "revision": revision, "snapshot": root.relative_to(ROOT).as_posix(), "files": {}}
    for name in names:
        size = files[name]["size"]
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        fetch(url, root / name, size, files[name].get("lfs", {}).get("sha256"))
        result["files"][name] = {"bytes": size, "sha256": digest(root / name), "url": url}
    (CACHE / f"{alias}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import sys
    jobs = sys.argv[1:] or list(MODELS)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(fetch_model, (job, MODELS[job])) for job in jobs]
        for future in futures:
            future.result()
