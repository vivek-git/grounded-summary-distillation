"""Run all 20K records with resumable caches and optimizer checkpoints."""

import argparse
from contextlib import redirect_stdout
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache-kd/huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(ROOT / "src"))


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def wait_for_existing_process(pid):
    """Wait for a known cache worker without terminating or changing it."""
    import ctypes
    from ctypes import wintypes
    if sys.platform != "win32":
        raise ValueError("--wait-for-pid is supported only on Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:  # The process already exited.
            return
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        print(f"Waiting for existing feature-cache worker {pid} before training.", flush=True)
        while True:
            status = kernel.WaitForSingleObject(handle, 1000)
            if status == 0:
                break
            if status != 258:
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/platos-kd.full.json")
    parser.add_argument("--stage", choices=["prepare", "cache", "fit", "train", "all"], default="all")
    parser.add_argument("--wait-for-pid", type=int)
    parser.add_argument("--finalize", action="store_true", help="Reload the completed adapter and package outputs")
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.log").open("a", encoding="utf-8") as log, redirect_stdout(Tee(sys.stdout, log)):
        try:
            if args.wait_for_pid:
                wait_for_existing_process(args.wait_for_pid)
            from grounded_summary.full_kd import run
            report = run(ROOT, ROOT / args.config, args.stage)
            if args.finalize:
                if not report or report["status"] != "full_training_completed":
                    raise RuntimeError("Finalization requires a completed training report")
                import torch
                gc.collect()
                torch.cuda.empty_cache()
                subprocess.run([sys.executable, str(ROOT / "scripts/inspect_kd_adapter.py"), "--run", config["output"]], check=True)
                subprocess.run([sys.executable, str(ROOT / "scripts/package_full_kd.py")], check=True)
        except Exception:
            (output / "failure.json").write_text(json.dumps({"stage": args.stage, "traceback": traceback.format_exc()}, indent=2), encoding="utf-8")
            raise
