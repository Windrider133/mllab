"""Local MLflow store and Safetensors checkpoints."""
import json
import tempfile
from pathlib import Path

from mllab import log


def setup_mlflow(experiment: str, root: str | Path | None = None, verbose: bool = True) -> str:
    """Use <root>/mlflow.db and <root>/mlartifacts (root = current folder) and select the experiment."""
    import mlflow
    from mlflow.telemetry import get_telemetry_client

    if get_telemetry_client() is not None:
        raise RuntimeError("MLflow telemetry is enabled: set MLFLOW_DISABLE_TELEMETRY=true "
                           "and restart the kernel")

    root = (Path.cwd() if root is None else Path(root)).resolve()
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    exp = mlflow.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else mlflow.create_experiment(
        experiment, artifact_location=(root / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment)
    if verbose:
        log.info(f"MLflow experiment '{experiment}' (id {exp_id}) | store: {root / 'mlflow.db'}")
    return exp_id


def log_checkpoint(state_dict: dict, name: str = "model", metadata: dict | None = None) -> str:
    """Save weights as checkpoints/<name>.safetensors in the active MLflow run."""
    import mlflow
    from safetensors.torch import save_file

    if mlflow.active_run() is None:
        raise RuntimeError("log_checkpoint needs an active MLflow run (use mlflow.start_run())")
    tensors = {k: v.detach().contiguous().cpu() for k, v in state_dict.items()}
    meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}.safetensors"
        save_file(tensors, str(path), metadata=meta)
        mlflow.log_artifact(str(path), artifact_path="checkpoints")
    return f"checkpoints/{name}.safetensors"


def load_checkpoint(run_id: str, name: str = "model") -> tuple[dict, dict]:
    """Return (state_dict, metadata) saved by log_checkpoint."""
    import mlflow
    from safetensors.torch import load

    with tempfile.TemporaryDirectory() as tmp:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=f"checkpoints/{name}.safetensors", dst_path=tmp)
        data = Path(path).read_bytes()   # not load_file(): a memory-mapped file blocks deletion on Windows
    header_len = int.from_bytes(data[:8], "little")
    metadata = json.loads(data[8:8 + header_len]).get("__metadata__", {})
    return load(data), metadata