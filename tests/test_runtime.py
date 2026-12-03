import gc
import random
import sys
import time

import mlflow
import numpy as np
import pytest
import torch

import mllab


def test_timer_prints_and_measures(capsys):
    with mllab.timer("nap") as t:
        time.sleep(0.2)
    assert 0.15 < t.seconds < 1.0 and t.ram_gb > 0
    assert capsys.readouterr().out.startswith("[INFO] nap: 0.2 s")


def test_timer_logs_to_mlflow(mlflow_project):
    mllab.setup_mlflow("unit-test", verbose=False)
    with mlflow.start_run() as run:
        with mllab.timer("train", verbose=False):
            time.sleep(0.05)
    metrics = mlflow.get_run(run.info.run_id).data.metrics
    assert "time_train_s" in metrics and "ram_train_gb" in metrics


def test_timer_step_logs_a_series(mlflow_project):
    mllab.setup_mlflow("unit-test", verbose=False)
    with mlflow.start_run() as run:
        for i in range(3):
            with mllab.timer("eval", verbose=False, step=i):
                pass
    history = mlflow.MlflowClient().get_metric_history(run.info.run_id, "time_eval_s")
    assert sorted(m.step for m in history) == [0, 1, 2]


def test_timer_omits_vram_without_gpu_memory(capsys):
    if torch.cuda.is_available() and torch.cuda.memory_allocated() > 0:
        pytest.skip("GPU memory still allocated by other tests")
    with mllab.timer("cpu_only") as t:
        sum(range(1000))
    assert t.peak_vram_gb is None
    assert "VRAM" not in capsys.readouterr().out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_timer_reports_vram_when_gpu_used(capsys):
    with mllab.timer("gpu") as t:
        x = torch.ones(1024, 1024, device="cuda")
    del x
    assert t.peak_vram_gb > 0
    assert "peak VRAM" in capsys.readouterr().out

def test_timer_reports_interruption(capsys):
    with pytest.raises(KeyboardInterrupt):
        with mllab.timer("loop"):
            raise KeyboardInterrupt
    assert "[WARNING] loop:" in capsys.readouterr().out


def test_cleanup_clears_traceback(capsys):
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        sys.last_traceback = sys.exc_info()[2]
    result = mllab.cleanup()
    assert sys.last_traceback is None
    assert "ram_gb" in result
    assert capsys.readouterr().out.startswith("[INFO] cleanup: RAM")


def test_cleanup_omits_vram_without_gpu_memory(capsys):
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if torch.cuda.memory_reserved() > 0:
            pytest.skip("GPU memory still in use by other tests")
    result = mllab.cleanup()
    assert "vram_reserved_gb" not in result
    assert "VRAM" not in capsys.readouterr().out


def test_cleanup_result_not_displayed_twice(capsys):
    from IPython.core.interactiveshell import InteractiveShell
    ip = InteractiveShell.instance()
    try:
        ip.run_cell("import mllab\nmllab.cleanup()")
        shown = capsys.readouterr().out
        ip.run_cell("mllab.cleanup(verbose=False)")
        quiet = capsys.readouterr().out
    finally:
        InteractiveShell.clear_instance()
    assert shown.startswith("[INFO] cleanup:") and "ram_gb" not in shown   # printed once, dict not shown
    assert "ram_gb" in quiet                                               # verbose=False: plain dict

def test_cleanup_flushes_ipython_output_cache():
    from IPython.core.interactiveshell import InteractiveShell
    ip = InteractiveShell.instance()
    try:
        ip.run_cell("import numpy as np", store_history=True)
        ip.run_cell("np.zeros(3)", store_history=True)                # cached in Out
        assert len(ip.user_ns["Out"]) == 1
        mllab.cleanup(verbose=False)
        assert len(ip.user_ns["Out"]) == 0
    finally:
        InteractiveShell.clear_instance()


def test_seed_globals_reproducible(capsys, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    rng = mllab.seed_globals(7)
    a = (random.random(), np.random.rand(), torch.rand(1).item(), rng.random())
    rng = mllab.seed_globals(7)
    b = (random.random(), np.random.rand(), torch.rand(1).item(), rng.random())
    assert a == b
    out = capsys.readouterr().out
    assert out.startswith("[INFO] Seeds set to 7") and "[WARNING]" not in out


def test_seed_globals_deterministic_toggle(monkeypatch, capsys):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        mllab.seed_globals(1, deterministic=True, verbose=False)
        assert torch.are_deterministic_algorithms_enabled()
    finally:
        mllab.seed_globals(1, deterministic=False, verbose=False)
    assert not torch.are_deterministic_algorithms_enabled()
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    mllab.seed_globals(1)
    assert "[WARNING] PYTHONHASHSEED is not set" in capsys.readouterr().out