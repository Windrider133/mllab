import logging
import numpy as np
import pytest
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


class TinyText(nn.Module):
    """Token ids and padding mask, both (batch, length) -> (batch, 2)."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(50, 8)
        self.head = nn.Linear(8, 2)

    def forward(self, ids, mask):
        m = mask.unsqueeze(-1).float()
        return self.head((self.emb(ids) * m).sum(1) / m.sum(1).clamp(min=1))


def test_two_integer_inputs_with_variable_length(tmp_path, capsys, recwarn):
    torch.manual_seed(0)
    model = TinyText()
    example = (torch.randint(0, 50, (2, 12)), torch.ones(2, 12, dtype=torch.long))
    path = mllab.export_onnx(model, example, tmp_path / "t.onnx", input_name=("ids", "mask"), dynamic_length=True)
    assert "batch dynamic, length dynamic" in capsys.readouterr().out
    assert not [w for w in recwarn if "shape constraints" in str(w.message)]
    for batch, length in ((7, 12), (3, 40), (1, 5)):
        ids, mask = torch.randint(0, 50, (batch, length)), torch.ones(batch, length, dtype=torch.long)
        mask[:, length // 2:] = 0
        assert mllab.verify_onnx(model, path, (ids, mask), verbose=False)["ok"], (batch, length)
    with pytest.raises(ValueError, match="2 inputs but 1 names"):
        mllab.export_onnx(model, example, tmp_path / "x.onnx")
    with pytest.raises(ValueError, match="has 2 inputs"):
        mllab.verify_onnx(model, path, ids)


def test_verify_converts_integers_for_a_float_model(tmp_path):
    model = nn.Sequential(nn.Linear(3, 1), nn.Flatten(0))
    path = mllab.export_onnx(model, torch.randn(4, 3), tmp_path / "m.onnx", verbose=False)
    assert mllab.verify_onnx(model, path, np.ones((5, 3), dtype=np.int64), verbose=False)["ok"]


def test_lstm_with_variable_length(tmp_path):
    model = TinyLSTM()
    path = mllab.export_onnx(model, torch.randn(2, 6, 4), tmp_path / "l.onnx", verbose=False, dynamic_length=True)
    for length in (3, 6, 25):
        assert mllab.verify_onnx(model, path, torch.randn(5, length, 4), verbose=False)["ok"], length
