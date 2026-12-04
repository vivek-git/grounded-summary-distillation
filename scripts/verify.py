"""Run local checks and save a reproducible validation record, without models."""

from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import importlib.util
import json
from pathlib import Path
import platform
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from grounded_summary.cli import synthetic_demo
from grounded_summary.policy import validate_config


def main():
    log = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    with redirect_stdout(log):
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    config = json.loads((ROOT / "configs" / "study.json").read_text(encoding="utf-8"))
    warnings = validate_config(config)
    demo = synthetic_demo()
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__,
        "tests_run": result.testsRun, "passed": result.testsRun - len(result.skipped) - len(result.errors) - len(result.failures),
        "skipped": len(result.skipped), "failures": len(result.failures), "errors": len(result.errors),
        "skip_reasons": [reason for _, reason in result.skipped], "config_warnings": warnings,
        "synthetic_procrustes": demo["procrustes"], "synthetic_structural_valid": demo["structural_report"]["valid"],
        "model_training_run": False,
    }
    if importlib.util.find_spec("torch"):
        import torch
        report["cuda_attention"] = {"cuda_available": torch.cuda.is_available(),
                                    "flash_attention_built": torch.backends.cuda.is_flash_attention_available(),
                                    "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
                                    "memory_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled()}
        if torch.cuda.is_available():
            from torch.nn.attention import SDPBackend, sdpa_kernel
            probes = {}
            for width in [128, 512]:
                q = torch.zeros((1, 4, 37, width), device="cuda", dtype=torch.bfloat16)
                mask = torch.ones((1, 1, 37, 37), device="cuda", dtype=torch.bool).tril()
                try:
                    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                        torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask)
                    probes[str(width)] = {"available": True}
                except RuntimeError as error:
                    probes[str(width)] = {"available": False, "reason": str(error)}
            report["cuda_attention"]["efficient_kernel_by_head_width"] = probes
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    (output / "validation.txt").write_text(log.getvalue(), encoding="utf-8")
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
