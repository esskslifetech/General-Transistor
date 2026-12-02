"""General-Transistor - compact frame trace format.

A trace is a header plus one record per frame. Each record keeps the clock
duty of every sector as one byte and the temperature as a deci-kelvin int16,
so 600 frames of a 512 sector fabric cost about 900 kB.
"""

from __future__ import annotations

import struct
from typing import Any, Iterable

MAGIC = b"GTT1"
HEADER = struct.Struct("<4sHHH i")  # magic, cols, rows, reserved, frames


def encode(cols: int, rows: int, frames: Iterable[tuple[list[float], list[float]]]) -> bytes:
    """frames: (duty 0..1, temperature C) per frame, row-major sectors."""
    records = []
    n = 0
    for duty, temp in frames:
        if len(duty) != cols * rows or len(temp) != cols * rows:
            raise ValueError("trace frame does not match the fabric geometry")
        d = bytes(min(255, max(0, int(round(v * 255.0)))) for v in duty)
        t = b"".join(struct.pack("<h", max(-32000, min(32000, int(round(v * 10.0)))))
                     for v in temp)
        records.append(d + t)
        n += 1
    out = bytearray(HEADER.pack(MAGIC, cols, rows, 0, n))
    for r in records:
        out += r
    return bytes(out)


def decode(blob: bytes) -> dict[str, Any]:
    """Return {cols, rows, frames: [{duty: [...], temp: [...]}]}."""
    if len(blob) < HEADER.size:
        raise ValueError("trace too short")
    magic, cols, rows, _res, n = HEADER.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError("not a General-Transistor trace")
    per = cols * rows
    stride = per * 3  # 1 byte duty + 2 bytes temperature per sector
    frames = []
    off = HEADER.size
    for _ in range(n):
        if off + stride > len(blob):
            break
        duty = [b / 255.0 for b in blob[off:off + per]]
        temp = [v / 10.0 for v in struct.unpack_from(f"<{per}h", blob, off + per)]
        frames.append({"duty": duty, "temp": temp})
        off += stride
    return {"cols": cols, "rows": rows, "frames": frames}
