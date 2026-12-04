import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache-kd/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/platos-kd.pilot.json")
    parser.add_argument("--stage", choices=["all", "prepare", "cache", "fit", "train"], default="all")
    args = parser.parse_args()
    from grounded_summary.platos_kd import run
    run(ROOT, ROOT / args.config, args.stage)
