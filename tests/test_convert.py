import gzip
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import mllab
from mllab.convert import default_destination

FRAME = pl.DataFrame({"id": [1, 2, 3], "value": [0.5, 1.5, 2.5], "name": ["a", "b", "c"]})


def _same(path, expected=FRAME):
    got = pl.read_parquet(path)
    assert got.shape == expected.shape and got.columns == expected.columns
    return got


# ------------------------------------------------------------------ destination rule

@pytest.mark.parametrize("src, dst", [
    ("data/raw/x.csv", "data/processed/x.parquet"),
    ("data/raw/sensors/m1.xlsx", "data/processed/sensors/m1.parquet"),
    ("proj/data/Raw/a.json", "proj/data/processed/a.parquet"),
    ("elsewhere/f.v2.csv.gz", "elsewhere/f.v2.parquet"),
    ("data/raw.csv", "data/raw.parquet"),
])
def test_default_destination(src, dst):
    assert default_destination(Path(src)) == Path(dst)


def test_raw_goes_to_processed_and_prints(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw" / "sub").mkdir(parents=True)
    FRAME.write_csv("data/raw/sub/t.csv")
    out = mllab.to_parquet("data/raw/sub/t.csv")
    assert out == Path("data/processed/sub/t.parquet")
    _same(out)
    line = capsys.readouterr().out
    assert line.startswith("[SUCCESS] data/raw/sub/t.csv -> data/processed/sub/t.parquet | 3 rows x 3 columns")
    mllab.to_parquet("data/raw/sub/t.csv", verbose=False)            # overwrite works
    assert not list((tmp_path / "data" / "processed" / "sub").glob("*.tmp"))


# ------------------------------------------------------------------ text formats

def test_csv_question_mark_late_in_file(tmp_path):
    n = 300
    vals = [str(i) for i in range(n)]
    vals[250] = "?"                                    # after the first 100 rows
    src = tmp_path / "q.csv"
    src.write_text("age\n" + "\n".join(vals) + "\n")
    as_text = pl.read_parquet(mllab.to_parquet(src, tmp_path / "a.parquet", verbose=False))
    assert as_text["age"].dtype == pl.String               # no crash, overview will flag it
    fixed = pl.read_parquet(mllab.to_parquet(src, tmp_path / "b.parquet", null_values="?", verbose=False))
    assert fixed["age"].dtype == pl.Int64 and fixed["age"].null_count() == 1


def test_tsv_and_gzip(tmp_path):
    (tmp_path / "t.tsv").write_text(FRAME.write_csv(separator="\t"))
    _same(mllab.to_parquet(tmp_path / "t.tsv", verbose=False))
    (tmp_path / "g.csv.gz").write_bytes(gzip.compress(FRAME.write_csv().encode()))
    out = mllab.to_parquet(tmp_path / "g.csv.gz", verbose=False)
    assert out.name == "g.parquet"
    _same(out)


def test_cp1250_csv(tmp_path):
    src = tmp_path / "sr.csv"
    src.write_bytes("grad;vrednost\nČačak;1,5\nNiš;2,5\n".encode("cp1250"))
    got = pl.read_parquet(mllab.to_parquet(src, encoding="cp1250", separator=";", decimal_comma=True,
                                           verbose=False))
    assert got["grad"].to_list() == ["Čačak", "Niš"]
    assert got["vrednost"].to_list() == [1.5, 2.5]


def test_json_variants(tmp_path):
    rows = FRAME.to_dicts()
    import json
    (tmp_path / "arr.json").write_text(json.dumps(rows))
    (tmp_path / "lines.json").write_bytes("\r\n".join(json.dumps(r) for r in rows).encode() + b"\r\n")
    (tmp_path / "lines.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    for name in ("arr.json", "lines.json", "lines.jsonl"):
        _same(mllab.to_parquet(tmp_path / name, verbose=False))


def test_binary_table_formats(tmp_path):
    FRAME.write_ipc(tmp_path / "f.feather")
    FRAME.write_avro(tmp_path / "f.avro")
    FRAME.write_parquet(tmp_path / "in.parquet")
    _same(mllab.to_parquet(tmp_path / "f.feather", verbose=False))
    _same(mllab.to_parquet(tmp_path / "f.avro", tmp_path / "f2.parquet", verbose=False))
    _same(mllab.to_parquet(tmp_path / "in.parquet", tmp_path / "out.parquet", verbose=False))


def _write_min_xlsx(path, header, rows):
    """Tiny valid .xlsx (one sheet named 'Data') without any Excel-writing library."""
    def cell(ref, v):
        if isinstance(v, (int, float)):
            return f'<c r="{ref}"><v>{v}</v></c>'
        return f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>'
    body = "".join(
        f'<row r="{r}">' + "".join(cell(f"{chr(65 + i)}{r}", v) for i, v in enumerate(vals)) + "</row>"
        for r, vals in enumerate([header, *rows], start=1))
    ns = "http://schemas.openxmlformats.org"
    files = {
        "[Content_Types].xml": f'<Types xmlns="{ns}/package/2006/content-types">'
            f'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            f'<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
        "_rels/.rels": f'<Relationships xmlns="{ns}/package/2006/relationships"><Relationship Id="rId1" '
            f'Type="{ns}/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml": f'<workbook xmlns="{ns}/spreadsheetml/2006/main" xmlns:r="{ns}/officeDocument/2006/relationships">'
            f'<sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{ns}/package/2006/relationships"><Relationship Id="rId1" '
            f'Type="{ns}/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{ns}/spreadsheetml/2006/main"><sheetData>{body}</sheetData></worksheet>',
    }
    with zipfile.ZipFile(path, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)


def test_excel(tmp_path):
    _write_min_xlsx(tmp_path / "e.xlsx", ["id", "value", "name"], [[1, 0.5, "a"], [2, 1.5, "b"], [3, 2.5, "c"]])
    got = _same(mllab.to_parquet(tmp_path / "e.xlsx", verbose=False))
    assert got["name"].to_list() == ["a", "b", "c"]
    _same(mllab.to_parquet(tmp_path / "e.xlsx", tmp_path / "e2.parquet", sheet_name="Data", verbose=False))


# ------------------------------------------------------------------ array formats

def test_numpy_formats(tmp_path):
    a = np.arange(12, dtype=np.float32).reshape(4, 3)
    np.save(tmp_path / "m.npy", a)
    got = pl.read_parquet(mllab.to_parquet(tmp_path / "m.npy", columns=["x", "y", "z"], verbose=False))
    assert got.columns == ["x", "y", "z"] and got.height == 4

    np.savez(tmp_path / "v.npz", t=np.arange(5), y=np.ones(5))
    assert pl.read_parquet(mllab.to_parquet(tmp_path / "v.npz", verbose=False)).columns == ["t", "y"]

    np.savez(tmp_path / "bad.npz", a=np.arange(5), b=np.arange(6))
    with pytest.raises(ValueError, match="key="):
        mllab.to_parquet(tmp_path / "bad.npz", verbose=False)
    got = pl.read_parquet(mllab.to_parquet(tmp_path / "bad.npz", tmp_path / "b.parquet", key="b", verbose=False))
    assert got.height == 6


def test_matlab(tmp_path):
    from scipy.io import savemat
    savemat(tmp_path / "s.mat", {"temp": np.arange(4.0).reshape(4, 1), "rh": np.ones((4, 1))})  # column vectors
    got = pl.read_parquet(mllab.to_parquet(tmp_path / "s.mat", verbose=False))
    assert sorted(got.columns) == ["rh", "temp"] and got.height == 4


def test_hdf5_without_h5py_gives_install_hint(tmp_path):
    pytest.importorskip("numpy")
    try:
        import h5py  # noqa: F401
        pytest.skip("h5py is installed")
    except ImportError:
        pass
    (tmp_path / "d.h5").write_bytes(b"not really hdf5")
    with pytest.raises(ImportError, match="pixi add h5py"):
        mllab.to_parquet(tmp_path / "d.h5", verbose=False)


def test_unsupported_and_missing(tmp_path):
    (tmp_path / "x.docx").write_text("?")
    with pytest.raises(ValueError, match="Unsupported format"):
        mllab.to_parquet(tmp_path / "x.docx", verbose=False)
    with pytest.raises(FileNotFoundError):
        mllab.to_parquet(tmp_path / "nope.csv", verbose=False)