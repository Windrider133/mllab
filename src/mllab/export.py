"""ONNX export and verification against PyTorch."""
import logging
import time
import warnings
from pathlib import Path

from mllab import log

# "torchvision is not installed" notices; "triton not found" (Windows builds have no triton)
_QUIET_LOGGERS = ("torch.onnx", "torch.utils.flop_counter")
_DTYPES = {"tensor(float)": "float32", "tensor(double)": "float64", "tensor(int64)": "int64",
           "tensor(int32)": "int32", "tensor(bool)": "bool"}


def export_onnx(model, example, path: str | Path, input_name: str | tuple[str, ...] = "input",
                output_name: str = "output", dynamic_batch: bool = True,
                verbose: bool = True, dynamic_length: bool = False) -> Path:
    """Export to ONNX from an example input, batch first; several inputs: a tuple, with a tuple of names."""
    import onnx
    import torch

    examples = example if isinstance(example, tuple) else (example,)
    names = [input_name] if isinstance(input_name, str) else list(input_name)
    if len(names) != len(examples):
        raise ValueError(f"{len(examples)} inputs but {len(names)} names; pass input_name as a tuple of names")
    dims = ({0: "batch"} if dynamic_batch else {}) | ({1: "length"} if dynamic_length else {})
    path = Path(path)
    was_training = model.training
    model.eval()
    loggers = [logging.getLogger(name) for name in _QUIET_LOGGERS]
    previous_levels = [lg.level for lg in loggers]
    for lg in loggers:
        lg.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)                     # PyTorch internals
            warnings.filterwarnings("ignore", message=".*were assigned during export.*")  # LSTM weights
            warnings.filterwarnings("ignore", message=".*shares the same shape constraints.*")  # same axis, 2 inputs
            program = torch.onnx.export(
                model, examples, dynamo=True, verbose=False,   # verbose=False: no emoji progress lines
                input_names=names, output_names=[output_name],
                dynamic_shapes=(dims,) * len(examples) if dims else None,
            )
        program.save(str(path))
    finally:
        for lg, level in zip(loggers, previous_levels):
            lg.setLevel(level)
        model.train(was_training)

    proto = onnx.load(str(path))
    onnx.checker.check_model(proto)
    if verbose:
        opset = next((o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")), "?")
        log.success(f"Exported ONNX model: {path.name} ({path.stat().st_size / 1024:.0f} KB, opset {opset}, "
                    f"batch {'dynamic' if dynamic_batch else 'fixed'}{', length dynamic' if dynamic_length else ''})")
    return path


def verify_onnx(model, path: str | Path, inputs, atol: float = 1e-4, verbose: bool = True) -> dict:
    """Compare PyTorch and ONNX Runtime (CPU) on the same inputs (several: a tuple); return diff, ok, timings."""
    import numpy as np
    import onnxruntime as ort
    import torch

    # From bytes, not from the path: no file handle stays open (matters on Windows).
    session = ort.InferenceSession(Path(path).read_bytes(), providers=["CPUExecutionProvider"])
    arrays = [x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
              for x in (inputs if isinstance(inputs, tuple) else (inputs,))]
    nodes = session.get_inputs()
    if len(arrays) != len(nodes):
        raise ValueError(f"The ONNX model has {len(nodes)} inputs ({', '.join(n.name for n in nodes)}), "
                         f"got {len(arrays)}")
    arrays = [x.astype(_DTYPES.get(n.type, x.dtype), copy=False) for x, n in zip(arrays, nodes)]
    device = next(model.parameters()).device

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            tensors = [torch.from_numpy(x).to(device) for x in arrays]
            model(*(t[:2] for t in tensors))                  # warm-up
            t0 = time.perf_counter()
            ref = model(*tensors)
            if device.type == "cuda":
                torch.cuda.synchronize()
            torch_ms = (time.perf_counter() - t0) * 1000
            ref = ref.cpu().numpy()
    finally:
        model.train(was_training)

    feed = {n.name: x for n, x in zip(nodes, arrays)}
    session.run(None, {k: v[:2] for k, v in feed.items()})   # warm-up
    t0 = time.perf_counter()
    out = session.run(None, feed)[0]
    ort_ms = (time.perf_counter() - t0) * 1000

    max_diff = float(np.abs(out - ref).max())
    ok = bool(np.allclose(out, ref, atol=atol))
    if verbose:
        msg = (f"ONNX vs PyTorch: max abs diff {max_diff:.2e} (atol {atol:g}) | "
               f"PyTorch ({device.type}) {torch_ms:.1f} ms, ONNX Runtime (cpu) {ort_ms:.1f} ms")
        (log.success if ok else log.fail)(msg)
    return log._printed({"max_abs_diff": max_diff, "ok": ok, "torch_ms": torch_ms,
                         "onnxruntime_ms": ort_ms}, verbose)
