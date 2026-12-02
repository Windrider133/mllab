"""Conversion of typical ML data formats to Parquet."""
import os
from pathlib import Path

from mllab import log

_TEXT = {".csv", ".tsv", ".txt"}
_NDJSON = {".ndjson", ".jsonl"}
_EXCEL = {".xlsx", ".xlsm", ".xlsb", ".xls", ".ods"}
_COMPRESSION = {".gz", ".zst", ".zstd", ".bz2", ".xz"}
SUPPORTED = sorted(_TEXT | _NDJSON | _EXCEL | {".json", ".feather", ".arrow", ".ipc", ".avro",
                                              ".parquet", ".npy", ".npz", ".mat", ".h5", ".hdf5"})


def default_destination(src: str | Path) -> Path:
    """data/raw/<sub>/x.csv -> data/processed/<sub>/x.parquet; outside a 'raw' folder: next to the source."""
    src = Path(src)
    parts = src.parts
    lowered = [p.lower() for p in parts]
    if "raw" in lowered[:-1]:
        i = len(lowered) - 2 - lowered[-2::-1].index("raw")      # last 'raw' folder in the path
        return Path(*parts[:i], "processed", *parts[i + 1:-1], _stem(src) + ".parquet")
    return src.with_name(_stem(src) + ".parquet")


def to_parquet(src: str | Path, dst: str | Path | None = None, *, compression: str = "zstd",
               verbose: bool = True, **options) -> Path:
    """Convert a data file to Parquet (overwrites dst) and return the written path.

    options go to the reader: Polars options for tables (null_values="?", separator=";",
    decimal_comma=True, encoding="cp1250", sheet_name=...), or key=/columns= for array files.
    """
    import polars as pl

    src = Path(src)
    if not src.exists():
        raise FileNotFoundError(src)
    dst = default_destination(src) if dst is None else Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffix = _format_suffix(src)
    tmp = dst.with_name(dst.name + ".tmp")       # write, then replace: never a half-written file

    if suffix in _TEXT or suffix in _NDJSON or (suffix == ".json" and not _is_json_array(src)):
        lazy = _scan_text(pl, src, suffix, options)
        if lazy is None:                          # non-UTF-8 CSV can only be decoded in memory
            pl.read_csv(src, infer_schema_length=None, **_csv_defaults(suffix, options)) \
              .write_parquet(tmp, compression=compression)
        else:
            lazy.sink_parquet(tmp, compression=compression)
    elif suffix == ".json":
        pl.read_json(src, infer_schema_length=None, **options).write_parquet(tmp, compression=compression)
    elif suffix in {".feather", ".arrow", ".ipc"}:
        pl.scan_ipc(src, **options).sink_parquet(tmp, compression=compression)
    elif suffix == ".parquet":
        pl.scan_parquet(src, **options).sink_parquet(tmp, compression=compression)
    elif suffix == ".avro":
        pl.read_avro(src, **options).write_parquet(tmp, compression=compression)
    elif suffix in _EXCEL:
        pl.read_excel(src, infer_schema_length=None, **options).write_parquet(tmp, compression=compression)
    elif suffix in {".npy", ".npz", ".mat", ".h5", ".hdf5"}:
        _arrays_to_frame(src, suffix, **options).write_parquet(tmp, compression=compression)
    else:
        raise ValueError(f"Unsupported format '{suffix}'. Supported: {', '.join(SUPPORTED)}")

    try:
        os.replace(tmp, dst)
    except PermissionError as e:
        tmp.unlink(missing_ok=True)
        raise PermissionError(f"Cannot overwrite {dst}: the file is in use, probably still loaded in "
                              f"this kernel. Delete that DataFrame or restart the kernel.") from e

    if verbose:
        rows = pl.scan_parquet(dst).select(pl.len()).collect().item()
        cols = len(pl.read_parquet_schema(dst))
        log.success(f"{src.as_posix()} -> {dst.as_posix()} | {rows:,} rows x {cols} columns | "
                    f"{_mb(src)} -> {_mb(dst)}")
    return dst


def _stem(path: Path) -> str:
    """data.v2.csv.gz -> data.v2"""
    name, sfx = path.name, path.suffixes
    if sfx and sfx[-1].lower() in _COMPRESSION:
        name, sfx = name[: -len(sfx[-1])], sfx[:-1]
    if sfx and sfx[-1].lower() in SUPPORTED:
        name = name[: -len(sfx[-1])]
    return name


def _format_suffix(path: Path) -> str:
    sfx = [s.lower() for s in path.suffixes]
    if sfx and sfx[-1] in _COMPRESSION:
        sfx = sfx[:-1]
    return sfx[-1] if sfx else ""


def _is_json_array(path: Path) -> bool:
    """True for a JSON document ([...]), False for JSON lines."""
    with open(path, "rb") as f:
        head = f.read(4096).lstrip()
    if head.startswith(b"\xef\xbb\xbf"):
        head = head[3:].lstrip()
    return head.startswith(b"[")


def _csv_defaults(suffix: str, options: dict) -> dict:
    opts = dict(options)
    if suffix == ".tsv":
        opts.setdefault("separator", "\t")
    return opts


def _scan_text(pl, src: Path, suffix: str, options: dict):
    # infer_schema_length=None: types from the whole file, so a late '?' does not break reading
    if suffix in _TEXT:
        opts = _csv_defaults(suffix, options)
        if str(opts.get("encoding", "utf8")).lower() not in ("utf8", "utf-8", "utf8-lossy"):
            return None
        opts.pop("encoding", None)
        return pl.scan_csv(src, infer_schema_length=None, **opts)
    return pl.scan_ndjson(src, infer_schema_length=None, **options)


def _arrays_to_frame(src: Path, suffix: str, key: str | None = None, columns: list | None = None):
    import numpy as np
    import polars as pl

    if suffix == ".npy":
        arrays = {"value": np.load(src, allow_pickle=False)}
    elif suffix == ".npz":
        with np.load(src, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    elif suffix == ".mat":
        arrays = _load_mat(src)
    else:
        arrays = _load_h5(src)

    if key is not None:
        if key not in arrays:
            raise KeyError(f"'{key}' not found in {src.name}; available: {', '.join(arrays)}")
        arrays = {key: arrays[key]}
    arrays = {k: _squeeze_vector(np.asarray(v)) for k, v in arrays.items()}

    if len(arrays) == 1:
        (name, a), = arrays.items()
        if a.dtype.names:                         # structured array -> named columns
            return pl.DataFrame({f: a[f] for f in a.dtype.names})
        if a.ndim == 1:
            return pl.DataFrame({name: a})
        if a.ndim == 2:
            names = columns or [f"col_{i}" for i in range(a.shape[1])]
            if len(names) != a.shape[1]:
                raise ValueError(f"columns has {len(names)} names, the array has {a.shape[1]} columns")
            return pl.DataFrame({n: a[:, i] for i, n in enumerate(names)})
        raise ValueError(f"'{name}' has shape {a.shape}; only 1-D and 2-D arrays map to a table")

    if any(v.ndim != 1 for v in arrays.values()) or len({len(v) for v in arrays.values()}) != 1:
        shapes = ", ".join(f"{k} {v.shape}" for k, v in arrays.items())
        raise ValueError(f"{src.name} holds arrays that do not form one table ({shapes}); "
                         f"choose one with key=...")
    return pl.DataFrame(arrays)


def _squeeze_vector(a):
    # MATLAB/HDF5 store vectors as (n, 1) or (1, n)
    return a.ravel() if a.ndim == 2 and 1 in a.shape else a


def _load_mat(src: Path) -> dict:
    from scipy.io import loadmat

    try:
        data = loadmat(src)
    except NotImplementedError:                   # MATLAB v7.3 files are HDF5
        return _load_h5(src)
    return {k: v for k, v in data.items() if not k.startswith("__")}


def _load_h5(src: Path) -> dict:
    try:
        import h5py
    except ImportError as e:
        raise ImportError(f"{src.name} is an HDF5 file; add h5py to the project with: pixi add h5py") from e
    out = {}
    with h5py.File(src, "r") as f:
        f.visititems(lambda name, obj: out.__setitem__(name, obj[()]) if isinstance(obj, h5py.Dataset) else None)
    return out


def _mb(path: Path) -> str:
    size = path.stat().st_size
    return f"{size / 1024**2:.1f} MB" if size >= 1024**2 else f"{size / 1024:.1f} KB"