"""Build the local dataset entirely offline from verified downloaded snapshots."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from grounded_summary.collection import build_collection

if __name__ == "__main__":
    print(json.dumps(build_collection(ROOT), indent=2))
