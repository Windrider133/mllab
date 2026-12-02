from mllab import log


def test_tags(capsys):
    log.info("a")
    log.success("b")
    log.warning("c")
    log.fail("d")
    assert capsys.readouterr().out.splitlines() == ["[INFO] a", "[SUCCESS] b", "[WARNING] c", "[FAIL] d"]


def test_non_ascii_is_escaped(capsys):
    log.info("C:/podaci/sačuvano")
    out = capsys.readouterr().out
    assert out.isascii()
    assert "\\u010d" in out