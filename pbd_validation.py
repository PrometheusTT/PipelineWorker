"""Validate the encoded voxel count and every PBD packet without allocating an image."""
import math
import os
from functools import lru_cache
import struct


def packet_layout(code, width):
    if width == 1:
        if code <= 32:
            return code + 1, code + 1, False
        if code < 128:
            count = code - 32
            return count, (count + 3) // 4, True
        return code - 127, 1, False
    if code < 32:
        return code + 1, (code + 1) * 2, False
    if code >= 223:
        return code - 222, 2, False
    if code < 80:
        count, bits = code - 31, 3
    elif code < 183:
        count, bits = code - 79, 4
    else:
        count, bits = code - 182, 5
    return count, (count * bits + 7) // 8, True


PACKETS = {width: [packet_layout(code, width) for code in range(256)] for width in (1, 2)}


def _version(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def complete_pbd(path):
    try:
        version = _version(os.stat(path))
        return _check_version(os.fspath(path), version) and version == _version(os.stat(path))
    except OSError:
        return False


@lru_cache(maxsize=4096)
def _check_version(path, version):
    with open(path, "rb") as stream:
        if _version(os.fstat(stream.fileno())) != version:
            return False
        header = stream.read(43)
        if len(header) != 43 or header[:24] != b"v3d_volume_pkbitdf_encod":
            return False
        endian = {ord("L"): "<", ord("B"): ">"}.get(header[24])
        if endian is None:
            return False
        width, *dims = struct.unpack(endian + "h4I", header[25:])
        if width not in PACKETS or not all(dims):
            return False
        expected = math.prod(dims)
        packets = PACKETS[width]
        decoded = 0
        skip = 0
        while block := stream.read(65536):
            pos = skip
            while pos < len(block):
                count, size, delta = packets[block[pos]]
                if delta and decoded == 0:
                    return False
                decoded += count
                if decoded > expected:
                    return False
                pos += 1 + size
            skip = pos - len(block)
        return skip == 0 and decoded == expected and _version(os.fstat(stream.fileno())) == version
