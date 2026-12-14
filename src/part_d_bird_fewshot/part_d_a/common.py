"""Small shared helpers for Part D-a: seeding, run folders, logging, safe checkpoint writes."""
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from src.data.config import project_root

RUNS_DIR = project_root / "outputs" / "part_d_a" / "runs"
# other parts' evidence: Part D-a never writes inside these
PROTECTED = [project_root / "outputs" / "part_c", project_root / "checkpoints", project_root / "splits",
             project_root / "src" / "part_c_detection", project_root / "src" / "data", project_root / "data"]


def check_writable(path):
    p = Path(path).resolve()
    for d in PROTECTED:
        d = d.resolve()
        if p == d or d in p.parents:
            raise RuntimeError(f"Part D-a refuses to write inside {d}: {p}")


def seed_everything(seed):
    """Seeds Python, NumPy, PyTorch (CPU + GPU); cuDNN deterministic, no autotuning.
    AMP float16 rounding can still make long runs differ in the last bits."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def make_run_id(name=None):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_{name}" if name else stamp


def git_info():
    try:
        run = lambda *a: subprocess.check_output(["git", *a], cwd=project_root, stderr=subprocess.DEVNULL, text=True).strip()
        return {"commit": run("rev-parse", "HEAD"), "dirty_worktree": bool(run("status", "--porcelain"))}
    except Exception:
        return {"commit": None, "dirty_worktree": None}


def atomic_save(obj, path):
    check_writable(path)
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    for attempt in range(12):  # Windows: antivirus / OneDrive can hold the file briefly
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(0.5 * (attempt + 1))


class Logger:
    """Prints and appends to a UTF-8 log file. Use as a context manager, or call close()."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        if self.f.closed:
            raise ValueError("Logger is closed")
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()

    @property
    def closed(self):
        return self.f.closed

    def close(self):
        if not self.f.closed:
            self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
