"""Evaluate the fixed trained checkpoint; no training or test-time model selection."""

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache-kd/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(ROOT / "src"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/longmemeval-oracle.eval.json")
    parser.add_argument("--stage", choices=["prepare", "generate", "calibrate", "judge", "all"], default="all")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    from run_full_kd import Tee
    with (output / "run.log").open("a", encoding="utf-8") as log:
        original_stdout = sys.stdout
        sys.stdout = Tee(original_stdout, log)
        try:
            from grounded_summary.longmemeval_eval import run
            run(ROOT, config, args.stage)
        except Exception:
            (output / "failure.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2), encoding="utf-8")
            raise
        finally:
            sys.stdout = original_stdout
