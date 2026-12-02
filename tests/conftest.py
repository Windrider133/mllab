import pytest


@pytest.fixture
def mlflow_project(tmp_path, monkeypatch):
    """A throwaway project folder with its own MLflow store; the run is always closed."""
    import mlflow

    monkeypatch.chdir(tmp_path)
    yield tmp_path
    if mlflow.active_run() is not None:
        mlflow.end_run()