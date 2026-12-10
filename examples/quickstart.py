#!/usr/bin/env python3
"""Small end-to-end example for stable-string-dict."""

from __future__ import annotations

import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stringdict import StringDictionary


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tokens.sdd"

        dictionary = StringDictionary(expected_tokens=1024, path=path)
        assert dictionary.add("hello") == 1
        assert dictionary.add("world") == 2
        assert dictionary.add("hello") == 1

        corpus = b"hello\nworld\nhello\n"
        ids = dictionary.encode_bytes(corpus).as_array()
        assert ids.tolist() == [1, 2, 1]

        assert dictionary.delete("world")
        assert dictionary.record_info(2).version == 2
        assert dictionary.decode(2) == "world"
        assert dictionary.add("world") == 2
        assert dictionary.record_info(2).version == 3

        dictionary.save()
        dictionary.close()

        restored = StringDictionary.load(path)
        assert restored.decode(1) == "hello"
        assert restored.record_info(2).active is True
        assert restored.encode_bytes(corpus).as_array().tolist() == [1, 2, 1]
        print("quickstart OK", path)
        restored.close()


if __name__ == "__main__":
    main()
