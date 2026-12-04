"""Dataset overview."""
import re
from pathlib import Path

from mllab import log

_SCHEMA = {"column": "String", "dtype": "String", "nulls": "Int64", "null_%": "Float64",
           "max_null_run": "Int64", "unique": "Int64", "min": "String", "max": "String",
           "mean": "String", "outliers": "Int64", "text_len": "String", "examples": "String",
           "warnings": "String"}


class Overview:
    """overview() result, shown in full in notebooks; .frame is the Polars DataFrame."""

    _DISPLAY = dict(tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=200, tbl_hide_dataframe_shape=True,
                    tbl_hide_column_data_types=True, tbl_width_chars=1000)

    def __init__(self, frame):
        self.frame = frame

    def _repr_html_(self):
        import polars as pl
        with pl.Config(**self._DISPLAY):
            html = self.frame._repr_html_()
        # Centered header: inline style for VS Code/Jupyter, align= survives GitHub's sanitizer.
        start, end = html.find("<thead>"), html.find("</thead>")
        if start != -1 and end != -1:
            head = html[start:end].replace("<th>", '<th style="text-align:center" align="center">') \
                                  .replace("<td>", '<td style="text-align:center" align="center">')
            html = html[:start] + head + html[end:]
        return re.sub(r"<td>&quot;(.*?)&quot;</td>", r"<td>\1</td>", html, flags=re.DOTALL)  # unquote text

    def __repr__(self):
        import polars as pl
        with pl.Config(**self._DISPLAY):
            return repr(self.frame)


def overview(data, *, outlier_iqr: float = 3.0, max_examples: int = 3, verbose: bool = True) -> Overview:
    """Per-column types, missing values, ranges, outliers, examples and warnings.

    data: Polars DataFrame/LazyFrame, pandas DataFrame or a .parquet path.
    """
    import polars as pl

    df = _as_frame(data)
    n = df.height
    rows = [_column_stats(pl, s, n, outlier_iqr, max_examples) for s in df.get_columns()]
    frame = pl.DataFrame(rows, schema={k: getattr(pl, v) for k, v in _SCHEMA.items()}, orient="row")

    if verbose:
        log.info(f"{n:,} rows x {df.width} columns | {df.estimated_size('mb'):.1f} MB in memory")
        try:
            dup = n - df.n_unique()
        except Exception:                         # unhashable column types
            dup = None
        if dup:
            log.warning(f"{dup:,} duplicate rows")
        flagged = frame.filter(pl.col("warnings") != "")["column"].to_list()
        if flagged:
            log.warning(f"{len(flagged)} column(s) with warnings: {', '.join(flagged)}")
        else:
            log.success("No column warnings")
    return Overview(frame)


def _as_frame(data):
    import polars as pl

    if isinstance(data, pl.DataFrame):
        return data
    if isinstance(data, pl.LazyFrame):
        return data.collect()
    if isinstance(data, (str, Path)):
        path = Path(data)
        if path.suffix.lower() != ".parquet":
            raise ValueError("overview() reads .parquet paths; convert first with mllab.to_parquet()")
        return pl.read_parquet(path)
    if type(data).__module__.split(".")[0] == "pandas":
        return pl.from_pandas(data)
    raise TypeError(f"Unsupported input type: {type(data).__name__}")


def _column_stats(pl, s, n: int, k: float, max_examples: int) -> list:
    warnings = []
    nulls = s.null_count()
    max_run = 0
    if nulls:
        runs = s.is_null().rle().struct.unnest()
        max_run = int(runs.filter(pl.col("value"))["len"].max())
    non = s.drop_nulls()
    try:
        unique = non.n_unique()
    except Exception:
        unique = None

    mn = mx = mean = text_len = None
    outliers = None
    dtype = s.dtype

    if nulls == n:
        warnings.append("empty column")
    elif nulls / max(n, 1) >= 0.5:
        warnings.append("mostly missing")
    if unique == 1:
        warnings.append("constant")
    if n > 1 and nulls == 0 and unique == n and (dtype.is_integer() or dtype == pl.String):
        warnings.append("ID? (unique per row)")

    if dtype == pl.Boolean:
        if len(non):
            mn, mx, mean = str(non.min()), str(non.max()), _fmt(non.cast(pl.Float64).mean())
    elif dtype.is_numeric():
        if dtype.is_float():
            nan = int(non.is_nan().sum())
            if nan:
                warnings.append(f"{nan:,} NaN values")
            non = non.filter(non.is_not_nan())
        if len(non):
            mn, mx, mean = _fmt(non.min()), _fmt(non.max()), _fmt(non.mean())
            q1, q3 = non.quantile(0.25), non.quantile(0.75)
            iqr = q3 - q1
            outliers = int(((non < q1 - k * iqr) | (non > q3 + k * iqr)).sum())
            if unique is not None and unique > 2:          # two values: a majority is normal
                value, count = non.value_counts(sort=True).row(0)
                if count >= 0.5 * len(non):
                    warnings.append(f"dominant value {_fmt(value)} ({count / len(non):.0%} of values)")
    elif dtype.is_temporal():
        if len(non):
            mn, mx = str(non.min()), str(non.max())
    elif dtype in (pl.String, pl.Categorical) or isinstance(dtype, pl.Enum):
        text = non.cast(pl.String)
        if len(text):
            lengths = text.str.len_chars()
            text_len = f"{lengths.min()} / {lengths.mean():.1f} / {lengths.max()}"
            warnings += _text_warnings(pl, text, unique)

    examples = ", ".join(_short(v) for v in non.unique(maintain_order=True).head(max_examples).to_list()) \
        if unique is not None else ""
    null_pct = round(100 * nulls / n, 2) if n else 0.0
    return [s.name, str(dtype), nulls, null_pct, max_run, unique, mn, mx, mean, outliers, text_len,
            examples, "; ".join(warnings)]


def _text_warnings(pl, text, unique) -> list:
    out = []
    total = len(text)
    as_num = text.cast(pl.Float64, strict=False)
    parsed = int(as_num.is_not_null().sum())
    if parsed == total:
        out.append("numbers stored as text")
    elif parsed >= 0.9 * total:
        bad = text.filter(as_num.is_null()).unique(maintain_order=True).head(5).to_list()
        out.append(f"numbers stored as text; non-numeric values: {bad}")
    else:
        comma = text.str.replace(",", ".", literal=True).cast(pl.Float64, strict=False)
        if int(comma.is_not_null().sum()) >= 0.9 * total:
            out.append("numbers with decimal comma (read with decimal_comma=True)")
        else:
            sample = text.head(1000)
            try:
                dates = sample.str.to_datetime(strict=False)
                if int(dates.is_not_null().sum()) >= 0.9 * len(sample):
                    out.append("dates/times stored as text (read with try_parse_dates=True)")
            except Exception:
                pass
    if unique is not None and unique / total > 0.5 and unique < total and not out:
        out.append(f"{total - unique:,} duplicate values")
    return out


def _fmt(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _short(v, width: int = 30) -> str:
    text = str(v).replace("\n", " ")
    return text if len(text) <= width else text[: width - 3] + "..."