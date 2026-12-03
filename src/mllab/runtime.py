"""Timing, memory cleanup and seeds."""
import gc
import os
import random
import sys
import time

from mllab import log


def _cuda_ready() -> bool:
    import torch
    return torch.cuda.is_available() and torch.cuda.is_initialized()


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    m, s = divmod(int(round(seconds)), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s"


def _ram_gb() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1024**3


class timer:
    """`with mllab.timer("train"):` time + peak VRAM + RAM of the block, logged to the active MLflow run."""

    def __init__(self, name: str, log_to_mlflow: bool = True, verbose: bool = True,
                 step: int | None = None):
        self.name, self.log_to_mlflow, self.verbose, self.step = name, log_to_mlflow, verbose, step
        self.seconds = self.peak_vram_gb = self.ram_gb = None

    def __enter__(self):
        import torch

        if _cuda_ready():
            torch.cuda.synchronize()               # the GPU runs asynchronously: wait before timing
            torch.cuda.reset_peak_memory_stats()   # note: a nested timer resets the outer peak
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        import torch

        if _cuda_ready():
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            if peak > 0:                           # 0: the block ran without GPU memory (CPU work)
                self.peak_vram_gb = peak / 1024**3
        self.seconds = time.perf_counter() - self._t0
        self.ram_gb = _ram_gb()

        if self.verbose:
            vram = f" | peak VRAM {self.peak_vram_gb:.2f} GB" if self.peak_vram_gb is not None else ""
            msg = f"{self.name}: {_duration(self.seconds)}{vram} | RAM {self.ram_gb:.2f} GB"
            if exc_type is None:
                log.info(msg)
            else:
                log.warning(f"{msg} (interrupted by {exc_type.__name__})")
        if self.log_to_mlflow and "mlflow" in sys.modules:   # no import cost when MLflow is unused
            import mlflow
            if mlflow.active_run() is not None:
                metrics = {f"time_{self.name}_s": self.seconds, f"ram_{self.name}_gb": self.ram_gb}
                if self.peak_vram_gb is not None:
                    metrics[f"peak_vram_{self.name}_gb"] = self.peak_vram_gb
                mlflow.log_metrics(metrics, step=self.step)
        return False


def cleanup(verbose: bool = True) -> dict:
    """Free memory between runs: notebook output cache, last traceback, garbage, CUDA cache."""
    import torch

    ram_before = _ram_gb()
    reserved = torch.cuda.memory_reserved() if _cuda_ready() else 0
    vram_before = reserved / 1024**3 if reserved > 0 else None   # None: no GPU memory to report

    try:
        from IPython import get_ipython
        ip = get_ipython()
    except ImportError:
        ip = None
    if ip is not None and getattr(ip.displayhook, "do_full_cache", False):
        ip.displayhook.flush()                 # Out[] keeps every displayed result alive
    for name in ("last_type", "last_value", "last_traceback", "last_exc"):
        if hasattr(sys, name):
            setattr(sys, name, None)           # a failed cell's traceback keeps its locals alive

    gc.collect()
    if vram_before is not None:
        torch.cuda.empty_cache()

    result = {"ram_gb": _ram_gb(), "ram_freed_gb": max(ram_before - _ram_gb(), 0.0)}
    if vram_before is not None:
        result["vram_reserved_gb"] = torch.cuda.memory_reserved() / 1024**3
        result["vram_freed_gb"] = max(vram_before - result["vram_reserved_gb"], 0.0)
        result["vram_allocated_gb"] = torch.cuda.memory_allocated() / 1024**3
    if verbose:
        msg = f"cleanup: RAM {result['ram_gb']:.2f} GB (freed {result['ram_freed_gb']:.2f})"
        if vram_before is not None:
            msg += (f" | VRAM in use {result['vram_allocated_gb']:.2f} GB, cached "
                    f"{result['vram_reserved_gb']:.2f} GB (freed {result['vram_freed_gb']:.2f})")
        log.info(msg)
    return log._printed(result, verbose)


def seed_globals(seed: int, deterministic: bool = False, verbose: bool = True):
    """Seed random, NumPy and PyTorch; return a seeded NumPy Generator.

    Per-call seeds (random_state=, seed=) of other libraries are not covered; pass the seed there too.
    """
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                                    # CPU and all GPUs
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.backends.cudnn.benchmark = False
        if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):     # must be set before CUDA starts
            log.warning("deterministic=True but CUBLAS_WORKSPACE_CONFIG is not set; GPU matrix "
                        "operations may still vary between runs (set it in the activation env)")
    if verbose:
        log.info(f"Seeds set to {seed}: random, numpy, torch"
                 + (" | deterministic algorithms on" if deterministic else ""))
        if os.environ.get("PYTHONHASHSEED") is None:
            log.warning("PYTHONHASHSEED is not set; string hashing (set/dict order) varies per run")
    return np.random.default_rng(seed)