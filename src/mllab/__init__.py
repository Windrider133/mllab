"""mllab: small toolkit for local ML projects. See README.md and README_MLLAB.md."""
import os as _os
import sys as _sys

# Must run before anything imports mlflow; check() reports whether the environment set it.
_TELEMETRY_FROM_ENV = "MLFLOW_DISABLE_TELEMETRY" in _os.environ
_MLFLOW_IMPORTED_FIRST = "mlflow" in _sys.modules
_os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

from importlib.metadata import version as _version  # noqa: E402

from mllab import log  # noqa: E402
from mllab.convert import to_parquet  # noqa: E402
from mllab.data import batches, place, to_tensor  # noqa: E402
from mllab.env import check  # noqa: E402
from mllab.export import export_onnx, verify_onnx  # noqa: E402
from mllab.log import output_line  # noqa: E402
from mllab.overview import overview  # noqa: E402
from mllab.runtime import cleanup, seed_globals, timer  # noqa: E402
from mllab.tracking import load_checkpoint, log_checkpoint, setup_mlflow  # noqa: E402

__version__ = _version("mllab")

__all__ = [
    "batches",
    "check",
    "cleanup",
    "export_onnx",
    "load_checkpoint",
    "log",
    "log_checkpoint",
    "output_line",
    "overview",
    "place",
    "seed_globals",
    "setup_mlflow",
    "timer",
    "to_parquet",
    "to_tensor",
    "verify_onnx",
]