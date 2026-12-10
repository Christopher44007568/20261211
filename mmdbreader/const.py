"""Open-mode constants compatible with common MaxMind reader call sites."""

MODE_AUTO = 0
MODE_MMAP = 2
MODE_FILE = 4
MODE_MEMORY = 8
MODE_FD = 16

_MODES = {
    MODE_AUTO: "auto",
    MODE_MMAP: "mmap",
    MODE_FILE: "file",
    MODE_MEMORY: "memory",
    MODE_FD: "auto",
}


def mode_name(mode: str | int) -> str:
    if isinstance(mode, str):
        if mode not in ("auto", "mmap", "file", "memory"):
            raise ValueError(f"unsupported mode: {mode!r}")
        return mode
    try:
        return _MODES[int(mode)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"unsupported mode: {mode!r}") from exc
