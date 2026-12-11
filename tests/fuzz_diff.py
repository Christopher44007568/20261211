#!/usr/bin/env python3
"""Differential fuzz: compiled C parser under arbitrary chunking vs the
independent whole-file Python reference in smtp_oracle.py.

Every generated stream is parsed once by the reference and then fed to the
C core through ctypes under several chunk plans (one-shot, bytewise for
small inputs, fixed sizes and random cuts).  Message metadata, both byte
streams and error records must match exactly.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from smtp_oracle import parse_reference  # noqa: E402
from smtpstream import parse_chunks  # noqa: E402

EOLS = [b"\r\n", b"\n", b"\r"]

GENERIC_COMMANDS = [
    b"MAIL FROM:<sender@example.com>",
    b"RCPT TO:<recipient@example.com>",
    b"NOOP", b"RSET", b"QUIT", b"HELO mail.example", b"EHLO client-1",
    b"AUTH PLAIN AHVzZXIARm9vYmFy", b"VRFY someone", b"EXPN ml-list",
    b"STARTTLS",
]

MALFORMED_BDAT = [
    b"BDAT", b"BDAT abc", b"BDAT 99999999999999999999999",
    b"BDAT 10 EXTRA", b"BDAT -3", b"BDAT 0x10", b"BDAT 7 LAST EXTRA",
]


def eol(rng: random.Random) -> bytes:
    return rng.choices(EOLS, weights=[6, 3, 2])[0]


def rand_content(rng: random.Random, length: int, adversarial: bool = False) -> bytes:
    if adversarial:
        alphabet = b"....\r\n..ab\x00\xff "
        return bytes(rng.choice(alphabet) for _ in range(length))
    chars = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .-_:;,<>@/=+!?*()[]"
    out = bytearray(rng.choice(chars) for _ in range(length))
    if length and rng.random() < 0.5:
        pos = rng.randrange(length)
        out[pos] = ord(".")
    return bytes(out)


def gen_data_section(rng: random.Random) -> bytes:
    out = bytearray()
    out += b"DATA" + eol(rng)
    nlines = rng.randint(0, 12)
    for _ in range(nlines):
        kind = rng.randrange(9)
        le = eol(rng)
        if kind == 0:
            out += rand_content(rng, rng.randint(0, 80)) + le
        elif kind == 1:  # dot-stuffed normal line
            out += b".." + rand_content(rng, rng.randint(0, 80)) + le
        elif kind == 2:  # single leading dot, more content (lenient pass)
            out += b"." + rand_content(rng, rng.randint(1, 40)) + le
        elif kind == 3:  # empty line
            out += le
        elif kind == 4:  # stuffed lone dot -> decoded "."
            out += b".." + le
        elif kind == 5:  # runs of dots
            out += b"." * rng.randint(2, 6) + rand_content(rng, rng.randint(0, 20)) + le
        elif kind == 6:  # long overlong line, stuffed
            length = rng.choice([5000, 20000, 120000, rng.randint(1000, 60000)])
            out += b".." + rand_content(rng, length) + le
        elif kind == 7:  # long normal line with embedded dots
            length = rng.choice([4096, 50000, 100000])
            out += rand_content(rng, length) + le
        else:  # high bytes / binary-ish text
            out += rand_content(rng, rng.randint(0, 60), adversarial=True) + le
    out += b"." + eol(rng)
    return bytes(out)


def gen_bdat_section(rng: random.Random) -> bytes:
    out = bytearray()
    nchunks = rng.randint(1, 4)
    sizes = []
    for c in range(nchunks):
        choice = rng.randrange(8)
        if choice == 0:
            size = 0
        elif choice == 1:
            size = rng.choice([1, 2, 3, 63, 64, 65, 255, 256, 257])
        elif choice == 2:
            size = rng.choice([4095, 4096, 4097, 65535, 65536])
        elif choice == 3:
            size = rng.randint(0, 200)
        else:
            size = rng.randint(1, 3000)
        sizes.append(size)
    for c, size in enumerate(sizes):
        last = c == nchunks - 1
        kw = b"LAST"
        if rng.random() < 0.3:
            kw = rng.choice([b"last", b"Last", b"LaSt"])
        cmd = b"BDAT " + str(size).encode()
        if last:
            cmd += b" " + kw
        if rng.random() < 0.2:
            cmd = rng.choice([b"bdat", b"Bdat", b"bDaT"]) + cmd[4:]
        out += cmd + eol(rng)
        if size <= 3000 and rng.random() < 0.5:
            payload = rand_content(rng, size, adversarial=True)
        else:
            payload = bytes((i * 31 + size + c) & 0xFF for i in range(size))
        out += payload
    return bytes(out)


def generate_stream(rng: random.Random, mode: str = "stream") -> bytes:
    out = bytearray()
    if mode == "data":
        for _ in range(rng.randint(1, 5)):
            out += _data_body_only(rng)
        return bytes(out)

    nmsg = rng.randint(1, 6)
    for m in range(nmsg):
        if rng.random() < 0.35 and out:
            out += rng.choice(GENERIC_COMMANDS) + eol(rng)
        if rng.random() < 0.45:
            out += gen_bdat_section(rng)
        else:
            out += gen_data_section(rng)
        if rng.random() < 0.3:
            out += rng.choice(GENERIC_COMMANDS) + eol(rng)
    if rng.random() < 0.25:
        out += rng.choice(MALFORMED_BDAT) + eol(rng)
    if rng.random() < 0.2:
        out += b"DATA" + eol(rng) + rand_content(rng, rng.randint(0, 30))
    return bytes(out)


def _data_body_only(rng: random.Random) -> bytes:
    """A DATA section without its 'DATA<eol>' command line."""
    full = gen_data_section(rng)
    marker = b"DATA"
    idx = full.find(marker)
    rest = full[idx + 4:]
    for le in EOLS:
        if rest.startswith(le):
            return rest[len(le):]
    return rest


def chunk_plans(data: bytes, rng: random.Random):
    n = len(data)
    plans = [None]  # one-shot
    if n <= 4000:
        plans.append([1] * n)
    for _ in range(2):
        max_chunk = rng.choice([1, 2, 3, 5, 7, 13, 16, 31, 64, 257, 1024, 4096])
        sizes = []
        pos = 0
        while pos < n:
            step = rng.randint(1, max_chunk)
            sizes.append(min(step, n - pos))
            pos += sizes[-1]
        plans.append(sizes)
    fixed = rng.choice([2, 3, 7, 16, 64, 256])
    sizes = []
    pos = 0
    while pos < n:
        sizes.append(min(fixed, n - pos))
        pos += sizes[-1]
    plans.append(sizes)
    return plans


def normalize_errors(errs):
    return [(e["code"], e["offset"]) for e in errs]


def compare(ref, got, seed, mode, plan_desc, data):
    rm = ref.messages
    gm = got["messages"]
    if len(rm) != len(gm):
        raise AssertionError(
            f"seed={seed} mode={mode} plan={plan_desc}: message count ref={len(rm)} got={len(gm)}\n"
            f"ref kinds={[(m.kind,m.status,m.end_offset) for m in rm]}\n"
            f"got kinds={[(m['kind'],m['status'],m['end_offset']) for m in gm]}")
    for i, (a, b) in enumerate(zip(rm, gm)):
        pairs = [
            ("kind", a.kind, b["kind"]),
            ("status", a.status, b["status"]),
            ("data_start", a.data_start, b["data_start"]),
            ("marker_offset", a.marker_offset, b["marker_offset"]),
            ("end_offset", a.end_offset, b["end_offset"]),
            ("chunk_count", a.chunk_count, b["chunk_count"]),
            ("eol", a.eol, b["eol"]),
            ("eol_mask", a.eol_mask, b["eol_mask"]),
            ("body", bytes(a.body), b["body"]),
            ("decoded", bytes(a.decoded), b["decoded"]),
        ]
        for name, av, bv in pairs:
            if av != bv:
                ctx = ""
                if isinstance(av, (bytes, bytearray)):
                    ctx = f"\n ref len={len(av)} got len={len(bv)}\n" \
                          f" ref head={bytes(av[:60])!r}\n got head={bytes(bv[:60])!r}"
                raise AssertionError(
                    f"seed={seed} mode={mode} plan={plan_desc} msg={i} field={name} "
                    f"ref={av if not isinstance(av,(bytes,bytearray)) else bytes(av[:80])!r} "
                    f"got={bv if not isinstance(bv,(bytes,bytearray)) else bytes(bv[:80])!r}{ctx}")
    re_ = normalize_errors(ref.errors)
    ge = normalize_errors(got["errors"])
    if re_ != ge:
        raise AssertionError(
            f"seed={seed} mode={mode} plan={plan_desc}: errors ref={re_} got={ge}")
    expected_rc = re_[0][0] if re_ else 0
    if got["finish_rc"] != expected_rc:
        raise AssertionError(
            f"seed={seed} mode={mode} plan={plan_desc}: finish_rc={got['finish_rc']} "
            f"expected first error {expected_rc}")


ADVERSARIAL = [
    b".\r\n.\r\n",
    b"DATA\r\n.\r\n",
    b"DATA\n.\n",
    b"DATA\r.\r",
    b"DATA\r\n..\r\n...\r\n.\r\n",
    b"DATA\n..\n.\n",
    b"DATA\r\nabc\r\n.\r\nTAIL",
    b"BDAT 0 LAST\r\n",
    b"BDAT 1\r\n.",
    b"BDAT 2 LAST\r\n..",
    b"DATA\r\n" + b"." * 1000 + b"\r\n.\r\n",
]


def run_round(seed: int, rng: random.Random, rounds_seen: list, holder: dict | None = None):
    mode = rng.choice(["stream", "stream", "stream", "data"])
    if rng.random() < 0.15:
        data = rng.choice(ADVERSARIAL)
        mode = rng.choice(["stream", "data"])
    else:
        data = generate_stream(rng, mode=mode)
    if holder is not None:
        holder["data"] = data
        holder["mode"] = mode

    ref = parse_reference(data, mode=mode)
    plans = chunk_plans(data, rng)
    for pi, plan in enumerate(plans):
        desc = "one-shot" if plan is None else f"chunks={len(plan)} max={max(plan)}"
        got = parse_chunks(data, mode=mode, chunk_sizes=plan)
        compare(ref, got, seed, mode, desc, data)
        rounds_seen[0] += 1

    # Truncation prefixes of well-formed streams.
    if len(data) > 1 and rng.random() < 0.6:
        cut = rng.randint(0, len(data))
        if rng.random() < 0.5:
            eols = [m for m in range(len(data)) if data[m:m + 1] in (b"\r", b"\n")]
            if eols:
                cut = rng.choice(eols) + 1
        prefix = data[:cut]
        pref_mode = mode
        refp = parse_reference(prefix, mode=pref_mode)
        pref_plans = chunk_plans(prefix, rng)
        trunc_plans = [None, rng.choice(pref_plans)]
        for plan in trunc_plans:
            desc = f"trunc@{cut} " + ("one-shot" if plan is None else f"chunks={len(plan)}")
            got = parse_chunks(prefix, mode=pref_mode, chunk_sizes=plan)
            compare(refp, got, seed + 10_000_000, pref_mode, desc, prefix)
            rounds_seen[0] += 1
    return data, mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args()

    # Sanity: native lib builds/loads and state is within gate.
    from smtpstream import Parser
    with Parser() as p:
        state = p.state_size()
    assert state < 64 * 1024, f"state {state} >= 64KiB"
    print(f"[fuzz] native core loaded; sizeof(smtp_parser)={state} bytes")

    seen = [0]
    for r in range(args.rounds):
        seed = args.seed + r
        rng = random.Random(seed)
        holder = {}
        try:
            run_round(seed, rng, seen, holder)
        except AssertionError as exc:
            print(f"[fuzz] MISMATCH at round {r} seed {seed}:")
            print(exc)
            dump = ROOT / "artifacts" / f"fuzz-fail-{seed}.bin"
            dump.parent.mkdir(exist_ok=True)
            data = holder.get("data", b"")
            if data:
                dump.write_bytes(data)
                print(f"[fuzz] failing stream ({holder.get('mode')}, {len(data)} bytes) "
                      f"written to {dump}")
            return 1
        if (r + 1) % 200 == 0:
            print(f"[fuzz] {r + 1}/{args.rounds} streams, {seen[0]} plan runs compared")

    print(f"[fuzz] OK: {args.rounds} generated streams, {seen[0]} chunk-plan "
          f"runs, all reports identical to whole-file reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
