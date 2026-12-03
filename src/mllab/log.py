"""ASCII status lines ([SUCCESS], [FAIL], [WARNING], [INFO]) and in-place output lines."""
import re
import sys


def _emit(tag: str, message: str) -> None:
    # Escape non-ASCII so printing never fails, whatever the console/file encoding.
    print(f"[{tag}] {message}".encode("ascii", "backslashreplace").decode("ascii"), flush=True)


def info(message: str) -> None:
    _emit("INFO", message)


def success(message: str) -> None:
    _emit("SUCCESS", message)


def warning(message: str) -> None:
    _emit("WARNING", message)


def fail(message: str) -> None:
    _emit("FAIL", message)


class _Printed(dict):
    def _ipython_display_(self):
        pass                                   # already printed; don't show the dict again


def _printed(result: dict, verbose: bool) -> dict:
    return _Printed(result) if verbose else result


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _in_kernel() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    ip = get_ipython()
    return ip is not None and "IPKernelApp" in ip.config     # Jupyter / VS Code kernel, not a terminal


class output_line:
    """`tqdm(..., file=mllab.output_line())`: a notebook output line updated in place, saved as last shown."""

    def __init__(self):
        self._kernel = _in_kernel()
        self._text, self._shown, self._handle = "", None, None

    @property
    def encoding(self) -> str:
        return "utf-8" if self._kernel else (getattr(sys.stderr, "encoding", None) or "utf-8")

    def write(self, s: str) -> int:
        if not self._kernel:
            return sys.stderr.write(s)
        # tqdm writes "\r<bar>", cursor moves for nested bars and "\r<spaces>" to clear (leave=False)
        for part in re.split(r"[\r\n]", _ANSI.sub("", s)):
            if part:
                self._text = part.rstrip()
        return len(s)

    def flush(self) -> None:
        if not self._kernel:
            sys.stderr.flush()
            return
        if self._text == self._shown or (self._handle is None and not self._text):
            return
        from IPython.display import display
        bundle = {"text/plain": self._text}
        if self._handle is None:
            self._handle = display(bundle, raw=True, display_id=True)   # the line stays where it started
        else:
            self._handle.update(bundle, raw=True)
        self._shown = self._text