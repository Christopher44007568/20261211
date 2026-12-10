"""Strict decomposition for JWT and JWS compact serializations.

The package is intentionally dependency-free.  The core parser works on
bytes so chunked and whole-input parsing use the same offsets.
"""

from .errors import (
    JWTDecompositionError,
    JWTParseError,
    JwsParseError,
    JwtDecompositionError,
)
from .parser import (
    CompactJwtDecomposer,
    Decomposition,
    IncrementalDecomposer,
    JsonObject,
    JwsDecomposer,
    JwtDecomposer,
    Span,
    StreamOutcome,
    StreamJwtDecomposer,
    decompose,
    decompose_jws,
    decompose_many,
    parse_chunks,
    parse_jwt,
    parse_stream,
)

__version__ = "0.1.0"

__all__ = [
    "CompactJwtDecomposer",
    "Decomposition",
    "IncrementalDecomposer",
    "JsonObject",
    "JWTDecompositionError",
    "JWTParseError",
    "JwsParseError",
    "JwsDecomposer",
    "JwtDecomposer",
    "JwtDecompositionError",
    "Span",
    "StreamJwtDecomposer",
    "StreamOutcome",
    "decompose",
    "decompose_jws",
    "decompose_many",
    "parse_chunks",
    "parse_jwt",
    "parse_stream",
    "__version__",
]
