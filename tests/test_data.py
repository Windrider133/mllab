import polars as pl
import pytest
import torch

import mllab

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")


def test_to_tensor_frame_and_series():
    df = pl.DataFrame({"a": [1, 2, 3], "b": [0.5, 1.5, 2.5], "flag": [True, False, True]})
    t = mllab.to_tensor(df)
    assert t.shape == (3, 3) and t.dtype == torch.float32 and t.is_contiguous()
    assert t[0].tolist() == [1.0, 0.5, 1.0]
    y = mllab.to_tensor(df["a"], dtype=torch.int64)
    assert y.shape == (3,) and y.dtype == torch.int64


def test_to_tensor_rejects_missing_and_text():
    with pytest.raises(ValueError, match="a \\(1\\)"):
        mllab.to_tensor(pl.DataFrame({"a": [1.0, None]}))
    with pytest.raises(TypeError, match="name"):
        mllab.to_tensor(pl.DataFrame({"a": [1], "name": ["x"]}))


def test_place_returns_same_order(capsys):
    x, y = torch.zeros(10, 3), torch.ones(10)
    px, py = mllab.place(x, y)
    assert px.shape == (10, 3) and py.shape == (10,)
    single = mllab.place(x, verbose=False)
    assert isinstance(single, torch.Tensor)
    assert capsys.readouterr().out.startswith("[INFO] Data on ")


@needs_gpu
def test_place_uses_gpu_when_it_fits_and_cpu_when_not():
    x = torch.zeros(1000, 10)
    assert mllab.place(x, verbose=False).is_cuda
    assert not mllab.place(x, vram_fraction=1e-9, verbose=False).is_cuda


def test_batches_cover_everything_once():
    x = torch.arange(10).float().unsqueeze(1)
    y = torch.arange(10)
    b = mllab.batches(x, y, batch_size=4, shuffle=True)
    assert len(b) == 3
    seen = []
    for xb, yb in b:
        assert torch.equal(xb.squeeze(1).long(), yb)               # rows stay aligned
        seen += yb.tolist()
    assert sorted(seen) == list(range(10))
    assert len(mllab.batches(x, batch_size=4, drop_last=True)) == 2


def test_batches_order_and_reproducibility():
    x = torch.arange(10)
    assert torch.cat(list(mllab.batches(x, batch_size=3))).tolist() == list(range(10))
    torch.manual_seed(0)
    first = torch.cat(list(mllab.batches(x, batch_size=3, shuffle=True)))
    torch.manual_seed(0)
    again = torch.cat(list(mllab.batches(x, batch_size=3, shuffle=True)))
    assert torch.equal(first, again) and not torch.equal(first, x)


def test_batches_length_mismatch():
    with pytest.raises(ValueError, match="same number of rows"):
        mllab.batches(torch.zeros(5), torch.zeros(6), batch_size=2)


@needs_gpu
def test_batches_moves_to_device_and_shuffles_on_gpu_data():
    x = torch.arange(100).float().cuda()
    out = list(mllab.batches(x, batch_size=32, shuffle=True))
    assert all(b.is_cuda for b in out)
    cpu_x = torch.arange(100).float()
    assert all(b.is_cuda for b in mllab.batches(cpu_x, batch_size=32, device="cuda"))