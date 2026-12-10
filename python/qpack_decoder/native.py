"""Low-level ctypes binding for the standalone QPACK C11 decoder."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path


LIB_PATH = os.environ.get(
    "QPACK_LIB",
    str(Path(__file__).resolve().parents[2] / "build" / "libqpack.so"),
)

QPACK_OK = 0
QPACK_BLOCKED = 1
QPACK_ERR_ARGUMENT = 10
QPACK_ERR_TRUNCATED = 11
QPACK_ERR_INTEGER = 12
QPACK_ERR_STRING = 13
QPACK_ERR_HUFFMAN = 14
QPACK_ERR_STATIC_INDEX = 15
QPACK_ERR_DYNAMIC_INDEX = 16
QPACK_ERR_EVICTED = 17
QPACK_ERR_RIC = 18
QPACK_ERR_BASE = 19
QPACK_ERR_CAPACITY = 20
QPACK_ERR_ENTRY_TOO_LARGE = 21
QPACK_ERR_BLOCKED_LIMIT = 22
QPACK_ERR_STREAM_EXISTS = 23
QPACK_ERR_NO_PENDING = 24
QPACK_ERR_MEMORY = 25
QPACK_ERR_TOO_LARGE = 26
QPACK_ERR_PROTOCOL = 27
QPACK_ERR_DECOMPRESSION = 0x0200
QPACK_ERR_ENCODER_STREAM = 0x0201


class QpackConfig(ctypes.Structure):
    _fields_ = [
        ("max_table_capacity", ctypes.c_uint32),
        ("max_blocked_streams", ctypes.c_uint32),
        ("max_block_bytes", ctypes.c_uint32),
        ("max_field_section_bytes", ctypes.c_uint32),
        ("memory_limit_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class QpackField(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_void_p),
        ("name_len", ctypes.c_size_t),
        ("value", ctypes.c_void_p),
        ("value_len", ctypes.c_size_t),
        ("flags", ctypes.c_uint8),
    ]


class QpackFieldSet(ctypes.Structure):
    _fields_ = [
        ("fields", ctypes.POINTER(QpackField)),
        ("count", ctypes.c_size_t),
    ]


class QpackError(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int),
        ("reason", ctypes.c_int),
        ("stream_id", ctypes.c_uint64),
        ("offset", ctypes.c_size_t),
        ("required_insert_count", ctypes.c_uint64),
        ("message", ctypes.c_char * 128),
    ]


lib = ctypes.CDLL(LIB_PATH)

lib.qpack_config_default.argtypes = [ctypes.POINTER(QpackConfig)]
lib.qpack_config_default.restype = None

lib.qpack_conn_new.argtypes = [ctypes.POINTER(QpackConfig)]
lib.qpack_conn_new.restype = ctypes.c_void_p

lib.qpack_conn_free.argtypes = [ctypes.c_void_p]
lib.qpack_conn_free.restype = None

lib.qpack_conn_feed_encoder.argtypes = [
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_size_t,
]
lib.qpack_conn_feed_encoder.restype = ctypes.c_int

lib.qpack_conn_feed_header.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.POINTER(QpackFieldSet),
]
lib.qpack_conn_feed_header.restype = ctypes.c_int

lib.qpack_conn_resume_header.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint64,
    ctypes.POINTER(QpackFieldSet),
]
lib.qpack_conn_resume_header.restype = ctypes.c_int

lib.qpack_conn_cancel_stream.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
lib.qpack_conn_cancel_stream.restype = ctypes.c_int

lib.qpack_conn_take_decoder.argtypes = [
    ctypes.c_void_p,
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]
lib.qpack_conn_take_decoder.restype = ctypes.c_int

lib.qpack_conn_error.argtypes = [ctypes.c_void_p]
lib.qpack_conn_error.restype = ctypes.POINTER(QpackError)

lib.qpack_conn_memory_bytes.argtypes = [ctypes.c_void_p]
lib.qpack_conn_memory_bytes.restype = ctypes.c_size_t

lib.qpack_conn_memory_peak_bytes.argtypes = [ctypes.c_void_p]
lib.qpack_conn_memory_peak_bytes.restype = ctypes.c_size_t

lib.qpack_conn_insert_count.argtypes = [ctypes.c_void_p]
lib.qpack_conn_insert_count.restype = ctypes.c_uint64

lib.qpack_conn_dynamic_table_size.argtypes = [ctypes.c_void_p]
lib.qpack_conn_dynamic_table_size.restype = ctypes.c_size_t

lib.qpack_conn_dynamic_table_capacity.argtypes = [ctypes.c_void_p]
lib.qpack_conn_dynamic_table_capacity.restype = ctypes.c_uint32

lib.qpack_conn_pending_count.argtypes = [ctypes.c_void_p]
lib.qpack_conn_pending_count.restype = ctypes.c_size_t

lib.qpack_status_name.argtypes = [ctypes.c_int]
lib.qpack_status_name.restype = ctypes.c_char_p

lib.qpack_reason_name.argtypes = [ctypes.c_int]
lib.qpack_reason_name.restype = ctypes.c_char_p
