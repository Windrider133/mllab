"""Environment report."""
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version

from mllab import log

_PACKAGES = ("mllab", "torch", "polars", "numpy", "mlflow", "safetensors", "onnx",
             "onnxruntime", "onnxscript", "tqdm")


class _PrintedReport(dict):
    def _ipython_display_(self):
        pass                                   # already printed; don't show the dict again


def check(verbose: bool = True) -> dict:
    """Report OS, Python, packages, GPU/CUDA, telemetry and encoding settings; return them as a dict."""
    import torch

    import mllab

    report: dict = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "utf8_mode": bool(sys.flags.utf8_mode),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "packages": {},
        "gpu": None,
    }
    for name in _PACKAGES:
        try:
            report["packages"][name] = version(name)
        except PackageNotFoundError:
            report["packages"][name] = None

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        report["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "vram_total_gb": round(total / 1024**3, 2),
            "vram_free_gb": round(free / 1024**3, 2),
        }

    report["telemetry"] = {
        "mlflow_disabled": os.environ.get("MLFLOW_DISABLE_TELEMETRY", "").lower() in ("true", "1"),
        "set_by_environment": mllab._TELEMETRY_FROM_ENV,
        "mlflow_imported_before_mllab": mllab._MLFLOW_IMPORTED_FIRST,
        "do_not_track": os.environ.get("DO_NOT_TRACK"),
    }

    if verbose:
        _print_report(report)
        return _PrintedReport(report)
    return report


def _print_report(r: dict) -> None:
    log.info(f"OS: {r['os']} | Python {r['python']}")
    pk = r["packages"]
    log.info("Packages: " + ", ".join(f"{k} {v}" for k, v in pk.items() if v))
    missing = [k for k, v in pk.items() if v is None]
    if missing:
        log.warning(f"Not installed: {', '.join(missing)}")

    g = r["gpu"]
    if g:
        log.success(f"GPU: {g['name']} | CUDA {g['cuda']} | cuDNN {g['cudnn']} | "
                    f"VRAM {g['vram_free_gb']:.2f} / {g['vram_total_gb']:.2f} GB free")
    else:
        log.warning("No CUDA GPU available, PyTorch will run on CPU")

    t = r["telemetry"]
    if t["mlflow_imported_before_mllab"] and not t["set_by_environment"]:
        log.fail("MLflow was imported before mllab without MLFLOW_DISABLE_TELEMETRY set; "
                 "its telemetry may be active. Restart the kernel and import mllab first.")
    elif not t["set_by_environment"]:
        log.warning("MLflow telemetry is off only via mllab's fallback; "
                    "MLFLOW_DISABLE_TELEMETRY is not set in this environment")
    else:
        log.success("MLflow telemetry disabled by environment")

    if r["utf8_mode"]:
        log.success("Python UTF-8 mode is on")
    else:
        log.warning("Python UTF-8 mode is off (PYTHONUTF8 not set); text encoding may differ "
                    "between Windows and Linux")
    if r["python_hash_seed"] is None:
        log.warning("PYTHONHASHSEED is not set; set/dict iteration order of strings varies per run")
    else:
        log.info(f"PYTHONHASHSEED={r['python_hash_seed']}")