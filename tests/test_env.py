import mllab


def test_check_report(capsys):
    r = mllab.check()
    for key in ("os", "python", "utf8_mode", "packages", "gpu", "telemetry"):
        assert key in r
    assert r["packages"]["torch"] is not None
    assert r["telemetry"]["mlflow_disabled"] is True
    out = capsys.readouterr().out
    assert out.isascii()
    assert all(line.startswith(("[INFO]", "[SUCCESS]", "[WARNING]", "[FAIL]")) for line in out.splitlines())