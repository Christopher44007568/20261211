#!/usr/bin/env python3
"""Build synthetic ELF files, run elfnote-dump, compare with reference."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from elfutil import PT_NOTE, SHT_NOTE, build_elf, note_entry, reference_dump

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "elfnote-dump")


def parse_records(text):
    """Collapse chunked name/desc lines into whole records."""
    records = []
    cur = None
    for line in text.splitlines():
        if line.startswith("note "):
            cur = {"hdr": line, "name": "", "desc": ""}
            records.append(cur)
        elif line.startswith("name "):
            cur["name"] += line[5:]
        elif line.startswith("desc "):
            cur["desc"] += line[5:]
        elif line == "end":
            cur = None
    return records


def make_cases():
    cases = []

    n1 = note_entry(b"GNU\0", 1, b"\x01\x02\x03", le=True)
    n2 = note_entry(b"COREXY", 2, b"abcdef", le=True)  # 6-byte name, 6-byte desc
    n3 = note_entry(b"", 0, b"", le=True)              # empty note
    region = n1 + n2 + n3
    blob_off = 0x200
    cases.append(("le64_basic", build_elf(
        True, True,
        phdrs=[(PT_NOTE, blob_off, len(region))],
        shdrs=[(SHT_NOTE, blob_off, len(region))],
        blobs=[(blob_off, region)]), []))

    be_region = note_entry(b"BE\0\0", 7, b"\xde\xad\xbe\xef", le=False)
    cases.append(("be32", build_elf(
        False, False,
        phdrs=[],
        shdrs=[(SHT_NOTE, blob_off, len(be_region))],
        blobs=[(blob_off, be_region)]), []))

    long_desc = bytes(range(256)) * 5000  # 1.28 MB descriptor
    dup = (note_entry(b"GNU\0", 1, b"aaaa", le=False)
           + note_entry(b"GNU\0", 2, b"bbbb", le=False)
           + note_entry(b"GNU\0", 1, b"cccc", le=False)
           + note_entry(b"LONG", 9, long_desc, le=False))
    cases.append(("be64_dupnames_longdesc", build_elf(
        True, False,
        phdrs=[(PT_NOTE, blob_off, len(dup))],
        shdrs=[],
        blobs=[(blob_off, dup)]), []))

    # Misaligned sizes with garbage padding bytes.
    mis = note_entry(b"NAMES", 5, b"D" * 7, le=True, pad_byte=b"\xAA")
    mis += note_entry(b"X", 6, b"Y", le=True, pad_byte=b"\xBB")
    cases.append(("le32_misaligned_padding", build_elf(
        False, True,
        phdrs=[],
        shdrs=[(SHT_NOTE, blob_off, len(mis))],
        blobs=[(blob_off, mis)]), []))

    # Truncated section table: shnum claims 3, file ends mid second entry.
    region5 = note_entry(b"T\0\0\0", 3, b"data", le=True)
    img = build_elf(True, True, phdrs=[],
                    shdrs=[(SHT_NOTE, blob_off, len(region5)),
                           (0, 0, 0), (0, 0, 0)],
                    blobs=[(blob_off, region5)], shoff_override=0x300)
    img = img[:0x300 + 64 + 10]
    cases.append(("truncated_shtable", img, ["section header table truncated"]))

    # Section size runs past EOF: parser must clamp, not ignore.
    region6 = note_entry(b"CLAMP", 4, b"12345678", le=True)
    cases.append(("size_conflict", build_elf(
        True, True, phdrs=[],
        shdrs=[(SHT_NOTE, blob_off, len(region6) + 0x1000)],
        blobs=[(blob_off, region6)]),
        ["SHT_NOTE section extends past end of file"]))

    # Last note's descriptor runs past the section end: drop it, keep rest.
    good = note_entry(b"OK\0", 1, b"fine", le=True)
    bad = bytearray(good)
    bad += (20).to_bytes(4, "little")  # namesz
    bad += (0x1000).to_bytes(4, "little")  # descsz far beyond region
    bad += (1).to_bytes(4, "little")   # type
    bad += b"N" * 20
    cases.append(("truncated_note", build_elf(
        True, True, phdrs=[],
        shdrs=[(SHT_NOTE, blob_off, len(bad))],
        blobs=[(blob_off, bytes(bad))]),
        ["note descriptor extends past end of note region"]))

    # Core-like: PT_NOTE only, no section table at all.
    core = note_entry(b"CORE", 0x464C457F, b"\x00" * 32, le=True)
    cases.append(("phdr_only_core", build_elf(
        True, True,
        phdrs=[(PT_NOTE, blob_off, len(core))],
        shdrs=[],
        blobs=[(blob_off, core)]), []))

    return cases


def main():
    failures = 0
    tmpdir = tempfile.mkdtemp(prefix="elfnote-tests-")
    for name, image, want_warns in make_cases():
        path = os.path.join(tmpdir, name + ".elf")
        with open(path, "wb") as f:
            f.write(image)

        proc = subprocess.run([BIN, path], capture_output=True, text=True)
        ref_text, ref_warns = reference_dump(path)

        got_recs = parse_records(proc.stdout)
        want_recs = parse_records(ref_text)
        ok = proc.returncode == 0 and got_recs == want_recs
        for w in want_warns:
            if w not in proc.stderr:
                ok = False
        for w in ref_warns:
            if w not in proc.stderr:
                ok = False

        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print("%s %s (%d notes)" % (status, name, len(want_recs)))
        if not ok:
            print("  rc=%d" % proc.returncode)
            print("  got %d records, want %d" % (len(got_recs), len(want_recs)))
            print("  stderr: %s" % proc.stderr.strip())
            print("  want warns: %s" % (ref_warns or want_warns))
            for i, (g, w) in enumerate(zip(got_recs, want_recs)):
                if g != w:
                    print("  first diff at record %d" % i)
                    print("    got:  %r" % g)
                    print("    want: %r" % w)
                    break

    print("-" * 40)
    print("FAILURES: %d" % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
