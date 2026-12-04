import polars as pl
import pytest

import mllab

N = 40


def _frame():
    sensor = [float(i) for i in range(N)]
    for i in range(10, 15):                              # 5 consecutive missing values
        sensor[i] = None
    sensor[3] = None
    sensor[30] = 1000.0                                  # one outlier
    age = [str(20 + i % 10) for i in range(N)]
    age[7] = "?"
    words = [f"headline number {i} about something" for i in range(N)]
    words[5] = words[6] = words[4]                       # 2 duplicate values
    return pl.DataFrame({
        "id": list(range(N)),
        "const": [1] * N,
        "empty": pl.Series([None] * N, dtype=pl.Float64),
        "sensor": sensor,
        "age": age,
        "comma": [f"{i},5" for i in range(N)],
        "when": [f"2025-08-{1 + i % 28:02d} 10:00:00" for i in range(N)],
        "headline": words,
        "label": [i % 2 for i in range(N)],
        "nan_col": [float("nan") if i % 10 == 0 else 1.0 for i in range(N)],
    })


def _row(ov, name):
    return ov.frame.filter(pl.col("column") == name).row(0, named=True)


def test_column_stats_and_warnings(capsys):
    ov = mllab.overview(_frame())
    assert "ID?" in _row(ov, "id")["warnings"]
    assert _row(ov, "const")["warnings"] == "constant"
    assert _row(ov, "empty")["warnings"] == "empty column"

    s = _row(ov, "sensor")
    assert (s["nulls"], s["max_null_run"], s["outliers"]) == (6, 5, 1)
    assert s["null_%"] == 15.0

    assert _row(ov, "age")["warnings"] == "numbers stored as text; non-numeric values: ['?']"
    assert "decimal comma" in _row(ov, "comma")["warnings"]
    assert "dates/times stored as text" in _row(ov, "when")["warnings"]
    h = _row(ov, "headline")
    assert h["warnings"] == "2 duplicate values" and h["text_len"].count("/") == 2
    assert _row(ov, "label")["warnings"] == ""
    assert _row(ov, "nan_col")["warnings"] == "4 NaN values"

    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith(f"[INFO] {N} rows x 10 columns")
    assert "[WARNING] 8 column(s) with warnings: id, const, empty, age, comma, when, headline, nan_col" in out
    assert out.isascii()


def test_display_shows_every_row():
    ov = mllab.overview(_frame(), verbose=False)
    text = repr(ov)
    assert "…" not in text
    html = ov._repr_html_()
    assert all(name in html for name in _frame().columns)
    head, body = html.split("</thead>")
    assert head.count('align="center"') == ov.frame.width          # one centered header row (no type row)
    assert 'align="center"' not in body
    assert "&quot;" not in body                                     # text values shown without quotes


def test_duplicate_rows_warning(capsys):
    df = pl.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    mllab.overview(df)
    assert "[WARNING] 1 duplicate rows" in capsys.readouterr().out


def test_input_types(tmp_path):
    df = pl.DataFrame({"a": [1, 2, 3]})
    df.write_parquet(tmp_path / "a.parquet")
    for data in (df.lazy(), tmp_path / "a.parquet", str(tmp_path / "a.parquet"), df.to_pandas()):
        assert mllab.overview(data, verbose=False).frame.height == 1
    with pytest.raises(ValueError, match="to_parquet"):
        mllab.overview(tmp_path / "a.csv", verbose=False)
    with pytest.raises(TypeError):
        mllab.overview([1, 2, 3], verbose=False)

def test_dominant_value_warning():
    zeros = [0.0] * 70 + [float(i) for i in range(1, 31)]          # 70% of the values are 0
    df = pl.DataFrame({"zeros": zeros, "spread": [float(i) for i in range(100)],
                       "binary": [i % 4 == 0 for i in range(100)], "flag": [int(i < 80) for i in range(100)]})
    ov = mllab.overview(df, verbose=False)
    assert _row(ov, "zeros")["warnings"] == "dominant value 0 (70% of values)"
    assert _row(ov, "spread")["warnings"] == ""
    assert _row(ov, "flag")["warnings"] == ""                       # 2 distinct values: not flagged