#!/usr/bin/env python3
"""Throughput benchmark: parse a large note section with elfnote-dump."""

import os
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "elfnote-dump")


def main():
    target = int(os.environ.get("BENCH_BYTES", str(1 << 30)))  # 1 GiB
    name = b"GNU\0"
    desc = bytes(range(256))
    entry = struct.pack("<III", len(name), len(desc), 1) + name + desc
    entry += b"\0" * ((4 - len(entry) % 4) % 4)

    ehsize = 64
    shentsize = 64
    blob_off = 0x1000
    n_entries = (target - blob_off) // len(entry)
    region_size = n_entries * len(entry)

    tmp = tempfile.NamedTemporaryFile(prefix="elfnote-bench-", dir=ROOT,
                                      delete=False)
    path = tmp.name
    try:
        ident = bytearray(16)
        ident[0:4] = b"\x7fELF"
        ident[4], ident[5], ident[6] = 2, 1, 1
        shoff = blob_off + region_size
        eh = struct.pack("<16sHHIQQQIHHHHHH", bytes(ident), 2, 62, 1, 0, 0,
                         shoff, 0, ehsize, 0, 0, shentsize, 1, 0)
        tmp.write(eh)
        tmp.seek(blob_off)
        chunk = entry * 65536
        left = region_size
        while left > 0:
            n = min(left, len(chunk))
            tmp.write(chunk[:n])
            left -= n
        sh = struct.pack("<IIQQQQIIQQ", 0, 7, 0, 0, blob_off, region_size,
                         0, 0, 4, 0)
        tmp.write(sh)
        tmp.close()

        size = os.path.getsize(path)
        start = time.monotonic()
        proc = subprocess.run([BIN, "--count", path], capture_output=True,
                              text=True)
        elapsed = time.monotonic() - start
        if proc.returncode != 0:
            print("benchmark run failed: %s" % proc.stderr)
            return 1
        mbps = size / elapsed / (1 << 20)
        print("file: %.1f MiB, %s" % (size / (1 << 20), proc.stdout.strip()))
        print("elapsed: %.2f s -> %.0f MiB/s (need >= 572 MiB/s = 600 MB/s)"
              % (elapsed, mbps))
        return 0 if mbps >= 572 else 1
    finally:
        os.unlink(path)


if __name__ == "__main__":
    sys.exit(main())
