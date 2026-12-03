from tqdm import tqdm

from mllab import log, output_line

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



def test_output_line_outside_notebook_writes_to_stderr(capsys):
    for _ in tqdm(range(3), file=output_line(), desc="loop"):
        pass
    err = capsys.readouterr().err
    assert "loop: 100%" in err and "3/3" in err


class _Handle:
    def __init__(self, shown):
        self.shown = shown

    def update(self, bundle, raw):
        self.shown.append(bundle["text/plain"])


def test_output_line_in_notebook_keeps_last_state(monkeypatch):
    lines = []                                        # one list of shown texts per output line

    def fake_display(bundle, raw, display_id):
        lines.append([bundle["text/plain"]])
        return _Handle(lines[-1])

    monkeypatch.setattr(log, "_in_kernel", lambda: True)
    monkeypatch.setattr("IPython.display.display", fake_display)
    epochs = tqdm(total=10, file=output_line(), desc="train", mininterval=0)
    batch_line = output_line()
    for epoch in range(10):
        for _ in tqdm(range(5), file=batch_line, leave=False, mininterval=0):
            pass
        epochs.update(1)
        if epoch == 6:                                # early stop: the bar ends full, at 7/7
            epochs.total = epochs.n
            break
    epochs.close()
    assert len(lines) == 2                            # the batch line is reused across epochs
    assert lines[0][-1].startswith("train: 100%") and "7/7" in lines[0][-1]
    assert lines[1][-1] == ""                         # leave=False clears the batch line