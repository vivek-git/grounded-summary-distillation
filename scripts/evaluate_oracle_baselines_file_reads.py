"""Run the same evaluation with bounded checkpoint reads on low-commit Windows systems."""

from pathlib import Path
import runpy
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grounded_summary.safetensor_file_reader import FileTensorStore


if __name__ == "__main__":
    with patch("grounded_summary.streaming_teacher.TensorStore", FileTensorStore):
        runpy.run_path(str(ROOT / "scripts/evaluate_oracle_baselines.py"), run_name="__main__")
