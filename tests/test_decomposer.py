from __future__ import annotations

import base64
import json
import subprocess
import sys
import unittest
from pathlib import Path

from jwt_decomposer import (
    IncrementalDecomposer,
    JWTDecompositionError,
    decompose,
    decompose_many,
    parse_stream,
)

ROOT = Path(__file__).resolve().parents[1]


def b64url(data: bytes, *, padded: bool = False) -> str:
    encoded = base64.urlsafe_b64encode(data)
    return encoded.decode("ascii") if padded else encoded.rstrip(b"=").decode("ascii")


def json_segment(value: object, *, padded: bool = False) -> str:
    return b64url(
        json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        padded=padded,
    )


def make_token(
    *,
    header: object | bytes | None = None,
    payload: object | bytes | None = None,
    signature: bytes = b"signature-bytes",
    padded: bool = False,
) -> str:
    if header is None:
        header = {"alg": "HS256", "typ": "JWT"}
    if payload is None:
        payload = {"sub": "user-1", "iat": 1733900000}
    header_segment = (
        b64url(header, padded=padded)
        if isinstance(header, bytes)
        else json_segment(header, padded=padded)
    )
    payload_segment = (
        b64url(payload, padded=padded)
        if isinstance(payload, bytes)
        else json_segment(payload, padded=padded)
    )
    signature_segment = b64url(signature, padded=padded)
    return f"{header_segment}.{payload_segment}.{signature_segment}"


class DecompositionTest(unittest.TestCase):
    def test_three_segments_ranges_and_decoded_values(self) -> None:
        token = make_token()
        result = decompose(token)

        self.assertEqual(result.header["alg"], "HS256")
        self.assertEqual(result.payload["sub"], "user-1")
        self.assertEqual(result.signature_bytes, b"signature-bytes")
        self.assertEqual(result.signature, token.rsplit(".", 1)[1])
        self.assertEqual(result.header_segment, token.split(".", 1)[0])
        self.assertEqual(
            result.payload_segment, token.split(".")[1]
        )

        self.assertEqual(
            token[result.header_span.start : result.header_span.end],
            result.header_segment,
        )
        self.assertEqual(
            token[result.payload_span.start : result.payload_span.end],
            result.payload_segment,
        )
        self.assertEqual(
            token[result.signature_span.start : result.signature_span.end],
            result.signature_segment,
        )
        self.assertEqual(result.dot_offsets, (len(result.header_segment),
                                              len(result.header_segment) + 1
                                              + len(result.payload_segment)))

    def test_urlsafe_alphabet_valid_padding_and_standard_padding(self) -> None:
        urlsafe_signature = b"\xfb\xff\xfe\x00\x01\x02"
        token = make_token(signature=urlsafe_signature)
        self.assertIn("-", token + "_")
        self.assertEqual(decompose(token).signature_bytes, urlsafe_signature)

        padded_header = json_segment({"alg": "HS256"}, padded=True)
        padded_payload = json_segment({"sub": "user-1"}, padded=True)
        padded_signature = b64url(b"sig", padded=True)
        padded_token = f"{padded_header}.{padded_payload}.{padded_signature}"
        padded_result = decompose(padded_token)
        self.assertIn("=", padded_token)
        self.assertEqual(padded_result.payload["sub"], "user-1")
        self.assertEqual(padded_result.signature_bytes, b"sig")

        unpadded_header = json_segment({"alg": "none"})
        padded_header = json_segment({"alg": "none"}, padded=True)
        self.assertEqual(
            decompose(
                f"{padded_header}.{json_segment({'a': 1}, padded=True)}."
            ).header.as_plain(),
            decompose(
                f"{unpadded_header}.{json_segment({'a': 1})}."
            ).header.as_plain(),
        )

    def test_nested_json_values(self) -> None:
        payload = {
            "user": {"name": "张三", "active": True, "roles": ["admin", None, 3]},
            "limits": {"matrix": [[1, 2], [3, {"x": False}]]},
            "empty": [],
        }
        result = decompose(make_token(payload=payload))
        self.assertEqual(result.payload["user"]["name"], "张三")
        self.assertIs(result.payload["user"]["active"], True)
        self.assertEqual(result.payload["user"]["roles"], ["admin", None, 3])
        self.assertEqual(result.payload["limits"]["matrix"][1][1], {"x": False})
        self.assertEqual(result.payload["empty"], [])

    def test_duplicate_claims_keep_every_identity_and_boundary(self) -> None:
        header_json = (
            b'{"alg":"HS256","alg":"none","typ":"JWT","jwk":{"k":"value"}}'
        )
        payload_json = (
            b'{"sub":"first","profile":{"region":"cn"},"sub":"second","count":2}'
        )
        token = make_token(header=header_json, payload=payload_json)
        result = decompose(token)

        self.assertEqual(result.header["alg"], "none")
        self.assertEqual(result.header.get_all("alg"), ["HS256", "none"])
        self.assertEqual(result.header.duplicate_keys, ("alg",))
        self.assertEqual(result.payload["sub"], "second")
        self.assertEqual(result.payload.get_all("sub"), ["first", "second"])
        self.assertEqual(result.payload.duplicate_keys, ("sub",))
        self.assertEqual(result.payload["profile"], {"region": "cn"})

        self.assertEqual(result.header_span.start, 0)
        self.assertEqual(
            result.payload_span.start - result.header_span.end, 1
        )
        self.assertEqual(
            result.signature_span.start - result.payload_span.end, 1
        )
        self.assertEqual(result.signature_span.end, len(token))

    def test_missing_segments_are_not_filled(self) -> None:
        with self.assertRaises(JWTDecompositionError) as first:
            decompose("")
        self.assertEqual(first.exception.code, "empty_token")
        self.assertEqual(first.exception.offset, 0)

        with self.assertRaises(JWTDecompositionError) as no_dot:
            decompose("header-only")
        self.assertEqual(no_dot.exception.code, "missing_segments")
        self.assertEqual(no_dot.exception.offset, len("header-only"))

        with self.assertRaises(JWTDecompositionError) as missing_signature:
            decompose("header.payload")
        self.assertEqual(
            missing_signature.exception.code, "missing_signature_segment"
        )
        self.assertEqual(missing_signature.exception.offset, len("header.payload"))

        valid_header = json_segment({"alg": "none"})
        valid_payload = json_segment({"sub": "empty-signature"})
        empty_signature_token = f"{valid_header}.{valid_payload}."
        result = decompose(empty_signature_token)
        self.assertEqual(result.signature_segment, "")
        self.assertEqual(result.signature_bytes, b"")

        with self.assertRaises(JWTDecompositionError) as strict_empty:
            decompose(empty_signature_token, allow_empty_signature=False)
        self.assertEqual(strict_empty.exception.code, "empty_signature")
        self.assertEqual(strict_empty.exception.offset, len(empty_signature_token))

    def test_extra_dot_and_signature_boundary_fail(self) -> None:
        token = make_token() + ".extra"
        with self.assertRaises(JWTDecompositionError) as error:
            decompose(token)
        self.assertEqual(error.exception.code, "too_many_segments")
        dot_offsets = [index for index, char in enumerate(token) if char == "."]
        self.assertEqual(len(dot_offsets), 3)
        expected_offset = dot_offsets[2]
        self.assertEqual(error.exception.offset, expected_offset)
        self.assertEqual(error.exception.segment, "signature")

        shifted = make_token(payload={"sub": "correct claims"})
        first_dot = shifted.find(".")
        second_dot = shifted.find(".", first_dot + 1)
        insert_at = second_dot + 1 + 5
        broken_boundary = shifted[:insert_at] + "." + shifted[insert_at:]
        with self.assertRaises(JWTDecompositionError) as boundary_error:
            decompose(broken_boundary)
        self.assertEqual(boundary_error.exception.code, "too_many_segments")
        self.assertEqual(boundary_error.exception.offset, insert_at)

    def test_malformed_padding_and_invalid_character_offsets(self) -> None:
        header = json_segment({"alg": "HS256"})
        payload = json_segment({"sub": "x"})
        bad_padding = f"{header}.{payload}.s=="
        with self.assertRaises(JWTDecompositionError) as error:
            decompose(bad_padding)
        self.assertEqual(error.exception.code, "signature_invalid_padding_length")
        self.assertEqual(error.exception.offset, bad_padding.find("=", len(header) + 1))

        bad_character = f"{header}.{payload}.sig!nature"
        with self.assertRaises(JWTDecompositionError) as char_error:
            decompose(bad_character)
        self.assertEqual(
            char_error.exception.code,
            "signature_invalid_base64url_character",
        )
        self.assertEqual(char_error.exception.offset, bad_character.index("!"))

    def test_chunked_parse_matches_whole_parse(self) -> None:
        valid = make_token(
            payload={
                "sub": "chunk",
                "nested": {"values": [1, 2, {"deep": True}]},
            },
            header={"alg": "HS256", "duplicate": None},
        )
        duplicate_header = (
            b'{"alg":"HS256","alg":"RS256"}'
        )
        duplicate_token = make_token(header=duplicate_header)
        malformed = [
            "",
            "only",
            "a.b",
            "a.b.c.d",
            f"{json_segment({'a': 1})}.{json_segment({'b': 2})}.bad!",
            f"{json_segment({'a': 1})}.{json_segment({'b': 2})}.s==",
            duplicate_token,
            valid,
        ]

        for token in malformed:
            with self.subTest(token=token[:40]):
                whole_error = None
                whole_result = None
                try:
                    whole_result = decompose(token)
                except JWTDecompositionError as exc:
                    whole_error = exc.to_dict()

                for chunk_size in range(1, max(len(token), 1) + 1):
                    parser = IncrementalDecomposer()
                    for start in range(0, len(token), chunk_size):
                        parser.feed(token[start : start + chunk_size])
                    if whole_error is not None:
                        with self.assertRaises(JWTDecompositionError) as chunk_error:
                            parser.finish()
                        self.assertEqual(chunk_error.exception.to_dict(), whole_error)
                    else:
                        chunk_result = parser.finish()
                        self.assertEqual(
                            chunk_result.to_dict(), whole_result.to_dict()
                        )

    def test_stream_bad_token_does_not_contaminate_next_token(self) -> None:
        header = json_segment({"alg": "HS256"})
        payload = json_segment({"sub": "good-next"})
        bad_padding = f"{header}.{payload}.s=="
        good = make_token(payload={"sub": "good-next", "nested": {"ok": True}})
        stream = f"{bad_padding}\n{good}\r\n{good}\n".encode("utf-8")

        outcomes = parse_stream(stream)
        self.assertEqual([outcome.index for outcome in outcomes], [0, 1, 2])
        self.assertFalse(outcomes[0].ok)
        self.assertEqual(outcomes[0].error.code, "signature_invalid_padding_length")
        try:
            decompose(bad_padding)
        except JWTDecompositionError as whole_error:
            expected_bad_offset = whole_error.offset
        else:  # pragma: no cover - the fixture must be invalid
            self.fail("bad_padding was unexpectedly accepted")
        self.assertEqual(
            outcomes[0].error.offset,
            expected_bad_offset,
        )
        self.assertEqual(outcomes[0].start, 0)
        self.assertEqual(outcomes[0].end, len(bad_padding))

        self.assertTrue(outcomes[1].ok)
        first_good = outcomes[1].decomposition
        self.assertEqual(first_good.payload["sub"], "good-next")
        self.assertEqual(first_good.payload["nested"], {"ok": True})
        self.assertEqual(
            first_good.signature_span.start,
            outcomes[1].start + decompose(good).signature_span.start,
        )
        self.assertTrue(outcomes[2].ok)
        self.assertEqual(outcomes[2].decomposition.payload["sub"], "good-next")

        expected = [outcome.to_dict() for outcome in outcomes]
        for chunk_size in (1, 2, 3, 5, 13, 64, 4096):
            chunks = [stream[i : i + chunk_size] for i in range(0, len(stream), chunk_size)]
            chunked = [outcome.to_dict() for outcome in parse_stream(chunks)]
            self.assertEqual(chunked, expected, msg=f"chunk size {chunk_size}")

    def test_decompose_many_and_cli(self) -> None:
        good = make_token()
        results = decompose_many(["broken", good])
        self.assertIsInstance(results[0], JWTDecompositionError)
        self.assertIsNotNone(getattr(results[1], "header", None))

        with self.assertRaises(JWTDecompositionError):
            decompose_many(["broken"], raise_on_error=True)

        completed = subprocess.run(
            [sys.executable, "-m", "jwt_decomposer", "parse", good],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        document = json.loads(completed.stdout)
        self.assertEqual(document["payload"]["sub"], "user-1")

        stream_process = subprocess.run(
            [sys.executable, "-m", "jwt_decomposer", "stream"],
            cwd=ROOT,
            input=f"{good}\n{good}\n",
            check=True,
            capture_output=True,
            text=True,
        )
        lines = [json.loads(line) for line in stream_process.stdout.splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(line["ok"] for line in lines))


if __name__ == "__main__":
    unittest.main()
