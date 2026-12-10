"""Stable, persistent string-to-ID dictionary for Python token batches."""

from ._native import IDBuffer, NativeLibraryError, build_library, load_library
from .core import (
    BufferCapacityError,
    Dictionary,
    RecordInfo,
    StringDict,
    StringDictionary,
    StringDictionaryError,
    TokenDictionary,
    UnknownTokenError,
    VersionLimitError,
)

__version__ = "1.0.0"

__all__ = [
    "BufferCapacityError",
    "Dictionary",
    "IDBuffer",
    "NativeLibraryError",
    "RecordInfo",
    "StringDict",
    "StringDictionary",
    "StringDictionaryError",
    "TokenDictionary",
    "UnknownTokenError",
    "VersionLimitError",
    "build_library",
    "load_library",
    "__version__",
]
