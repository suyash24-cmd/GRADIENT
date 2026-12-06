"""Bounded, uncompressed NPZ I/O for the v1 checkpoint schema."""

from contextlib import contextmanager
from io import BytesIO
import json
from math import prod
import os
from pathlib import Path
import re
import struct
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_STORED, ZipFile

import numpy as np

MAX_BYTES = 256 * 1024**2
MAX_MEMBERS = 4096
MAX_MANIFEST = 1024**2
MAX_HEADER = 4096
_END = struct.Struct("<4s4H2IH")


def encode(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def decode(raw):
    def invalid(token):
        raise ValueError(f"invalid JSON number {token}")

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=invalid)
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc


@contextmanager
def open_archive(path):
    # Check the bounded central directory before ZipFile allocates its member list.
    with open(path, "rb") as file:
        size = os.fstat(file.fileno()).st_size
        if not _END.size <= size <= MAX_BYTES:
            raise ValueError("checkpoint file size outside format limits")
        file.seek(-_END.size, os.SEEK_END)
        sig, disk, start, local, count, directory, offset, comment = _END.unpack(file.read())
        if (sig != b"PK\x05\x06" or disk or start or comment or local != count
                or not 1 <= count <= MAX_MEMBERS or directory > 1024**2
                or offset + directory != size - _END.size):
            raise ValueError("invalid or oversized checkpoint directory")
        try:
            with ZipFile(file) as archive:
                members = archive.infolist()
                if len(members) != count or len(set(archive.namelist())) != count:
                    raise ValueError("invalid or duplicate checkpoint member")
                if sum(m.file_size for m in members) > MAX_BYTES:
                    raise ValueError("oversized checkpoint payload")
                for m in members:
                    if (not re.fullmatch(r"(?:manifest|p[0-9]+(?:_[a-z_]+)?)\.npy", m.orig_filename)
                            or m.compress_type != ZIP_STORED or m.flag_bits & 1
                            or m.compress_size != m.file_size):
                        raise ValueError("unsupported checkpoint member")
                yield archive
        except (BadZipFile, EOFError) as exc:
            raise ValueError("damaged checkpoint archive") from exc


def array(archive, name, dtype, shape=None):
    """Check header, dtype, shape and byte count before NumPy allocates the array."""
    member = name + ".npy"
    if member not in archive.NameToInfo:
        raise ValueError(f"missing array {name}")
    with archive.open(member) as stream:
        version = np.lib.format.read_magic(stream)
        if version not in ((1, 0), (2, 0)):
            raise ValueError("unsupported NPY version")
        length_bytes = 2 if version == (1, 0) else 4
        length = stream.read(length_bytes)
        n = int.from_bytes(length, "little")
        if len(length) != length_bytes or not 0 < n <= MAX_HEADER:
            raise ValueError("invalid NPY header size")
        reader = (np.lib.format.read_array_header_1_0 if length_bytes == 2
                  else np.lib.format.read_array_header_2_0)
        dims, _, actual = reader(BytesIO(length + stream.read(n)), max_header_size=MAX_HEADER)
        if shape is None:
            if len(dims) != 1 or not 0 < dims[0] <= MAX_MANIFEST:
                raise ValueError("invalid manifest size")
        elif dims != shape:
            raise ValueError(f"invalid shape for {name}")
        expected_size = 8 + length_bytes + n + prod(dims) * dtype.itemsize
        if actual != dtype or expected_size != archive.getinfo(member).file_size:
            raise ValueError(f"invalid dtype or length for {name}")
        stream.seek(0)
        result = np.load(stream, allow_pickle=False, max_header_size=MAX_HEADER)
        result.flags.writeable = False
        return result


def atomic_write(path, manifest, arrays):
    raw = encode(manifest)
    if len(raw) > MAX_MANIFEST or len(arrays) + 1 > MAX_MEMBERS:
        raise ValueError("checkpoint metadata exceeds format limits")
    if sum(a.nbytes for a in arrays.values()) + len(raw) > MAX_BYTES:
        raise ValueError("oversized checkpoint payload")
    dest = Path(path)
    temp_path = None
    try:
        with NamedTemporaryFile(dir=dest.parent, prefix=".gradient-", delete=False) as file:
            temp_path = file.name
            np.savez(file, allow_pickle=False, manifest=np.frombuffer(raw, np.uint8), **arrays)
            if file.tell() > MAX_BYTES:
                raise ValueError("checkpoint exceeds file size limit")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, dest)
    finally:
        if temp_path is not None:
            Path(temp_path).unlink(missing_ok=True)
