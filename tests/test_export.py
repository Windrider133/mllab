import logging
import numpy as np
import torch
from torch import nn

import mllab


class TinyLSTM(nn.Module):
    """Sequence model like the sensor-calibration project: (batch, steps, features) -> (batch,)."""

    def __init__(self, n_features=4, hidden=8):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def test_mlp_export_and_verify(tmp_path, capsys):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(7, 32), nn.ReLU(), nn.Linear(32, 1), nn.Flatten(0))
    path = mllab.export_onnx(model, torch.randn(4, 7), tmp_path / "mlp.onnx")
    out = capsys.readouterr().out
    assert out.startswith("[SUCCESS] Exported ONNX model: mlp.onnx") and out.isascii()
    x = np.random.default_rng(0).standard_normal((1000, 7), dtype=np.float32)   # other batch size
    res = mllab.verify_onnx(model, path, x)
    assert res["ok"] and res["max_abs_diff"] < 1e-4
    assert capsys.readouterr().out.startswith("[SUCCESS] ONNX vs PyTorch")
    from IPython.core.formatters import DisplayFormatter
    assert DisplayFormatter().format(res) == ({}, {})                  # printed once, dict not shown

def test_lstm_export_and_verify(tmp_path):
    torch.manual_seed(0)
    model = TinyLSTM()
    model.train()
    path = mllab.export_onnx(model, torch.randn(2, 6, 4), tmp_path / "lstm.onnx")
    assert model.training                                   # mode restored
    x = np.random.default_rng(1).standard_normal((50, 6, 4), dtype=np.float32)
    assert mllab.verify_onnx(model, path, x, verbose=False)["ok"]


def test_verify_reports_mismatch(tmp_path, capsys):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 1), nn.Flatten(0))
    path = mllab.export_onnx(model, torch.randn(4, 3), tmp_path / "m.onnx", verbose=False)
    with torch.no_grad():
        model[0].bias += 1.0                                 # model changes after export
    res = mllab.verify_onnx(model, path, np.ones((5, 3), dtype=np.float32))
    assert not res["ok"]
    assert capsys.readouterr().out.startswith("[FAIL]")


def test_export_restores_logger_levels(tmp_path):
    lg = logging.getLogger("torch.utils.flop_counter")
    lg.setLevel(logging.INFO)
    try:
        mllab.export_onnx(nn.Linear(2, 1), torch.randn(3, 2), tmp_path / "l.onnx", verbose=False)
        assert lg.level == logging.INFO
    finally:
        lg.setLevel(logging.NOTSET)