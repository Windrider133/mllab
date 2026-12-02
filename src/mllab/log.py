"""ASCII status lines: [SUCCESS], [FAIL], [WARNING], [INFO]."""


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