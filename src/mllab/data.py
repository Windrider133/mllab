"""Getting data to the model: tensors, placement, mini-batches."""
import math

from mllab import log


def to_tensor(data, dtype=None):
    """Polars DataFrame/Series -> row-contiguous tensor (float32 by default); refuses nulls and text."""
    import numpy as np
    import polars as pl
    import torch

    dtype = dtype or torch.float32
    frame = data.to_frame() if isinstance(data, pl.Series) else data
    bad = [n for n, t in frame.schema.items() if not (t.is_numeric() or t == pl.Boolean)]
    if bad:
        raise TypeError(f"Non-numeric columns cannot become a tensor: {', '.join(bad)}")
    missing = {n: c for n, c in zip(frame.columns, frame.null_count().row(0)) if c}
    if missing:
        raise ValueError("Missing values must be handled before converting: "
                         + ", ".join(f"{n} ({c})" for n, c in missing.items()))
    np_dtype = torch.empty(0, dtype=dtype).numpy().dtype
    array = data.to_numpy() if isinstance(data, pl.Series) else frame.to_numpy(order="c")
    array = np.require(array.astype(np_dtype, copy=False), requirements=["C", "W"])  # W: no torch warning
    tensor = torch.from_numpy(array)
    if tensor.is_floating_point() and torch.isnan(tensor).any():
        log.warning("Tensor contains NaN values")
    return tensor


def place(*tensors, vram_fraction: float = 0.5, verbose: bool = True):
    """Move tensors to the GPU if together they fit in vram_fraction of free VRAM, else keep them in RAM."""
    import torch

    needed = sum(t.numel() * t.element_size() for t in tensors)
    target = torch.device("cpu")
    reason = "no CUDA GPU"
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        limit = vram_fraction * free
        if needed <= limit:
            target = torch.device("cuda")
        reason = f"{needed / 1024**3:.2f} GB needed, limit {limit / 1024**3:.2f} GB " \
                 f"({vram_fraction:.0%} of {free / 1024**3:.2f} GB free VRAM)"
    moved = tuple(t.to(target) for t in tensors)
    if verbose:
        log.info(f"Data on {'GPU' if target.type == 'cuda' else 'CPU (RAM)'}: {reason}")
    return moved[0] if len(moved) == 1 else moved


class batches:
    """Mini-batches by indexing: `for xb, yb in batches(X, y, batch_size=8192, shuffle=True)`; has len()."""

    def __init__(self, *tensors, batch_size: int, shuffle: bool = False, drop_last: bool = False,
                 device=None, generator=None):
        if not tensors:
            raise ValueError("batches() needs at least one tensor")
        n = tensors[0].shape[0]
        if any(t.shape[0] != n for t in tensors):
            raise ValueError("All tensors must have the same number of rows: "
                             + ", ".join(str(t.shape[0]) for t in tensors))
        self.tensors, self.n, self.batch_size = tensors, n, batch_size
        self.shuffle, self.drop_last, self.device, self.generator = shuffle, drop_last, device, generator

    def __len__(self) -> int:
        return self.n // self.batch_size if self.drop_last else math.ceil(self.n / self.batch_size)

    def __iter__(self):
        import torch

        home = self.tensors[0].device
        # Permutation built on the CPU: on the GPU it needed ~2 GB of temporary VRAM (60M rows).
        order = torch.randperm(self.n, generator=self.generator).to(home) if self.shuffle else None
        for b in range(len(self)):
            start = b * self.batch_size
            idx = order[start:start + self.batch_size] if order is not None \
                else slice(start, start + self.batch_size)
            batch = tuple(t[idx] for t in self.tensors)
            if self.device is not None:
                batch = tuple(t.to(self.device, non_blocking=True) for t in batch)
            yield batch[0] if len(batch) == 1 else batch