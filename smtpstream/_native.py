"""Load the bundled libsmtpstream shared library (build it on demand)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _candidate_libs():
    env = os.environ.get("SMTPSTREAM_LIB")
    if env:
        yield Path(env)
    yield ROOT / "build" / "libsmtpstream.so"
    yield ROOT / "build" / "libsmtpstream_asan.so"


def ensure_library() -> Path:
    for candidate in _candidate_libs():
        if candidate.is_file():
            return candidate
    build_dir = ROOT / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    out = build_dir / "libsmtpstream.so"
    cc = os.environ.get("CC", "cc")
    cmd = [
        cc, "-O2", "-std=c11", "-D_GNU_SOURCE", "-fPIC", "-shared",
        "-I", str(ROOT / "include"),
        str(ROOT / "src" / "smtp.c"), "-o", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def load_library():
    import ctypes

    lib_path = ensure_library()
    lib = ctypes.CDLL(str(lib_path))

    class SmtpMessage(ctypes.Structure):
        _fields_ = [
            ("index", ctypes.c_uint32),
            ("kind", ctypes.c_int),
            ("status", ctypes.c_int),
            ("data_start", ctypes.c_uint64),
            ("marker_offset", ctypes.c_uint64),
            ("end_offset", ctypes.c_uint64),
            ("body_len", ctypes.c_uint64),
            ("decoded_len", ctypes.c_uint64),
            ("chunk_count", ctypes.c_uint32),
            ("terminator_eol", ctypes.c_int),
            ("eol_mask", ctypes.c_uint),
        ]

    body_cb = ctypes.CFUNCTYPE(
        None, ctypes.c_void_p, ctypes.POINTER(SmtpMessage),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t)
    begin_cb = ctypes.CFUNCTYPE(
        None, ctypes.c_void_p, ctypes.POINTER(SmtpMessage))
    error_cb = ctypes.CFUNCTYPE(
        None, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64,
        ctypes.c_char_p)

    class Callbacks(ctypes.Structure):
        _fields_ = [
            ("on_body", body_cb),
            ("on_decoded", body_cb),
            ("on_message_begin", begin_cb),
            ("on_message_end", begin_cb),
            ("on_error", error_cb),
            ("user", ctypes.c_void_p),
        ]

    lib.smtp_new.argtypes = [ctypes.POINTER(Callbacks), ctypes.c_int]
    lib.smtp_new.restype = ctypes.c_void_p
    lib.smtp_free.argtypes = [ctypes.c_void_p]
    lib.smtp_free.restype = None
    lib.smtp_feed.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.smtp_feed.restype = ctypes.c_int
    lib.smtp_finish.argtypes = [ctypes.c_void_p]
    lib.smtp_finish.restype = ctypes.c_int
    lib.smtp_state_size.argtypes = []
    lib.smtp_state_size.restype = ctypes.c_size_t
    lib.smtp_status_name.argtypes = [ctypes.c_int]
    lib.smtp_status_name.restype = ctypes.c_char_p

    return lib, SmtpMessage, Callbacks, (body_cb, begin_cb, error_cb)
