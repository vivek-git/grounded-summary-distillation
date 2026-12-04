"""Download and pin the original MIT-licensed LongMemEval scoring protocol."""

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "grounded-summary-evaluation/0.1"}), timeout=30) as response:
        return response.read()


def main():
    lock_path = ROOT / "configs/longmemeval-eval.sources.lock.json"
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
    else:
        commit = json.loads(fetch("https://api.github.com/repos/xiaowu0162/LongMemEval/commits/main"))["sha"]
        lock = {"repository": "xiaowu0162/LongMemEval", "revision": commit, "files": {}}
    for name in ["src/evaluation/evaluate_qa.py", "src/evaluation/print_qa_metrics.py", "LICENSE", "README.md"]:
        target = ROOT / "data/raw/longmemeval_evaluator" / lock["revision"] / name
        url = f"https://raw.githubusercontent.com/{lock['repository']}/{lock['revision']}/{name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(fetch(url))
        lock["files"][name] = {"path": target.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "url": url}
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"revision": lock["revision"], "files": len(lock["files"])}, indent=2))


if __name__ == "__main__":
    main()
