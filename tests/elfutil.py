"""Helpers to assemble synthetic ELF files and a full-read reference parser."""

import struct

PT_NOTE = 4
SHT_NOTE = 7


def note_entry(name, ntype, desc, le=True, pad_byte=b"\0"):
    """Serialize one note with 4-byte alignment relative to the region."""
    e = "<" if le else ">"
    out = struct.pack(e + "III", len(name), len(desc), ntype)
    out += name
    out += pad_byte * ((4 - len(out) % 4) % 4)
    out += desc
    out += pad_byte * ((4 - len(out) % 4) % 4)
    return out


def build_elf(is64, le, phdrs, shdrs, blobs, shnum_override=None,
              phnum_override=None, shoff_override=None):
    """Assemble an ELF file.

    phdrs: list of (type, offset, filesz)
    shdrs: list of (type, offset, size)
    blobs: list of (offset, bytes) placed into the file image
    """
    e = "<" if le else ">"
    ehsize = 64 if is64 else 52
    phentsize = 56 if is64 else 32
    shentsize = 64 if is64 else 40

    phoff = ehsize if phdrs else 0
    cursor = ehsize + phentsize * len(phdrs)
    shoff = cursor if shoff_override is None else shoff_override
    cursor = max(cursor, shoff + shentsize * len(shdrs))

    shnum = len(shdrs) if shnum_override is None else shnum_override
    phnum = len(phdrs) if phnum_override is None else phnum_override

    size = cursor
    for off, data in blobs:
        size = max(size, off + len(data))
    image = bytearray(size)

    ident = bytearray(16)
    ident[0:4] = b"\x7fELF"
    ident[4] = 2 if is64 else 1
    ident[5] = 1 if le else 2
    ident[6] = 1

    if is64:
        eh = struct.pack(
            e + "16sHHIQQQIHHHHHH", bytes(ident), 2, 62, 1, 0, phoff,
            shoff, 0, ehsize, phentsize, phnum, shentsize, shnum, 0)
        for i, (ptype, off, filesz) in enumerate(phdrs):
            ph = struct.pack(e + "IIQQQQQQ", ptype, 0, off, 0, 0, filesz,
                             filesz, 4)
            image[phoff + i * phentsize:phoff + (i + 1) * phentsize] = ph
        for i, (stype, off, sz) in enumerate(shdrs):
            sh = struct.pack(e + "IIQQQQIIQQ", 0, stype, 0, 0, off, sz, 0,
                             0, 4, 0)
            image[shoff + i * shentsize:shoff + (i + 1) * shentsize] = sh
    else:
        eh = struct.pack(
            e + "16sHHIIIIIHHHHHH", bytes(ident), 2, 3, 1, 0, phoff,
            shoff, 0, ehsize, phentsize, phnum, shentsize, shnum, 0)
        for i, (ptype, off, filesz) in enumerate(phdrs):
            ph = struct.pack(e + "IIIIIIII", ptype, off, 0, 0, filesz,
                             filesz, 0, 4)
            image[phoff + i * phentsize:phoff + (i + 1) * phentsize] = ph
        for i, (stype, off, sz) in enumerate(shdrs):
            sh = struct.pack(e + "IIIIIIIIII", 0, stype, 0, 0, off, sz, 0,
                             0, 4, 0)
            image[shoff + i * shentsize:shoff + (i + 1) * shentsize] = sh

    image[0:len(eh)] = eh
    for off, data in blobs:
        image[off:off + len(data)] = data
    return bytes(image)


def reference_dump(path):
    """Full-read reference parser.

    Loads the entire file (test files are small) and emits the same text
    format as `elfnote-dump`: (stdout_text, stderr_warnings).
    """
    with open(path, "rb") as f:
        data = f.read()

    out = []
    warns = []
    if len(data) < 52 or data[:4] != b"\x7fELF":
        return "", ["not an ELF file"]
    is64 = data[4] == 2
    le = data[5] == 1
    e = "<" if le else ">"

    def u16(b):
        return struct.unpack(e + "H", b)[0]

    def u32(b):
        return struct.unpack(e + "I", b)[0]

    def u64(b):
        return struct.unpack(e + "Q", b)[0]

    if is64:
        phoff, shoff = u64(data[32:40]), u64(data[40:48])
        phentsize, phnum = u16(data[54:56]), u16(data[56:58])
        shentsize, shnum = u16(data[58:60]), u16(data[60:62])
    else:
        phoff, shoff = u32(data[28:32]), u32(data[32:36])
        phentsize, phnum = u16(data[42:44]), u16(data[44:46])
        shentsize, shnum = u16(data[46:48]), u16(data[48:50])

    def parse_region(start, size):
        pos = 0
        while pos + 12 <= size:
            namesz, descsz, ntype = struct.unpack(
                e + "III", data[start + pos:start + pos + 12])
            name_rel = pos + 12
            desc_rel = (name_rel + namesz + 3) & ~3
            if namesz > size - name_rel or desc_rel > size:
                warns.append("note name extends past end of note region")
                return
            if descsz > size - desc_rel:
                warns.append(
                    "note descriptor extends past end of note region")
                return
            out.append("note offset=%d type=%d namesz=%d descsz=%d"
                       % (start + pos, ntype, namesz, descsz))
            out.append("name " + data[start + name_rel:
                                      start + name_rel + namesz].hex())
            out.append("desc " + data[start + desc_rel:
                                      start + desc_rel + descsz].hex())
            out.append("end")
            pos = (desc_rel + descsz + 3) & ~3

    def clamp(off, size, what):
        if off >= len(data):
            if size:
                warns.append(what)
            return None
        if size > len(data) - off:
            warns.append(what)
            size = len(data) - off
        return size

    for i in range(phnum):
        addr = phoff + i * phentsize
        if addr + phentsize > len(data):
            warns.append("program header table truncated")
            break
        ph = data[addr:addr + phentsize]
        if is64:
            ptype, off, filesz = u32(ph[0:4]), u64(ph[8:16]), u64(ph[32:40])
        else:
            ptype, off, filesz = u32(ph[0:4]), u32(ph[4:8]), u32(ph[16:20])
        if ptype != PT_NOTE or filesz == 0:
            continue
        size = clamp(off, filesz, "PT_NOTE segment extends past end of file")
        if size is not None:
            parse_region(off, size)

    if shoff:
        for i in range(shnum):
            addr = shoff + i * shentsize
            if addr + shentsize > len(data):
                warns.append("section header table truncated")
                break
            sh = data[addr:addr + shentsize]
            if is64:
                stype, off, sz = u32(sh[4:8]), u64(sh[24:32]), u64(sh[32:40])
            else:
                stype, off, sz = u32(sh[4:8]), u32(sh[16:20]), u32(sh[20:24])
            if stype != SHT_NOTE or sz == 0:
                continue
            size = clamp(off, sz, "SHT_NOTE section extends past end of file")
            if size is not None:
                parse_region(off, size)

    text = "\n".join(out) + ("\n" if out else "")
    return text, warns
