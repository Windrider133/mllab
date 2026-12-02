import mlflow
import pytest
import torch

import mllab


def test_setup_creates_local_store(mlflow_project):
    mllab.setup_mlflow("unit-test", verbose=False)
    assert (mlflow_project / "mlflow.db").exists()
    assert mlflow.get_experiment_by_name("unit-test") is not None


def test_checkpoint_roundtrip(mlflow_project):
    mllab.setup_mlflow("unit-test", verbose=False)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
    with mlflow.start_run() as run:
        path = mllab.log_checkpoint(model.state_dict(), name="mlp", metadata={"epoch": 3, "val_loss": 0.25})
    assert path == "checkpoints/mlp.safetensors"
    assert (mlflow_project / "mlartifacts" / run.info.run_id / "artifacts" / path).exists()

    state, meta = mllab.load_checkpoint(run.info.run_id, name="mlp")
    assert meta == {"epoch": "3", "val_loss": "0.25"}
    for k, v in model.state_dict().items():
        assert torch.equal(state[k], v)


def test_log_checkpoint_requires_active_run(mlflow_project):
    mllab.setup_mlflow("unit-test", verbose=False)
    with pytest.raises(RuntimeError, match="active MLflow run"):
        mllab.log_checkpoint({"w": torch.zeros(2)})