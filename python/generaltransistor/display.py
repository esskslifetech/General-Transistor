"""General-Transistor - virtual display: terminal, PNG and pixel primitives."""

from __future__ import annotations

import struct
import zlib
from typing import Any

# ---------------------------------------------------------------------------
# 5x7 bitmap font (uppercase only, glyphs are column-major rows of bits)
# ---------------------------------------------------------------------------
FONT: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "01100", "01100", "00100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "<": ("00010", "00100", "01000", "10000", "01000", "00100", "00010"),
    ">": ("01000", "00100", "00010", "00001", "00010", "00100", "01000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "?": ("01110", "10001", "00001", "00010", "00100", "00000", "00100"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "*": ("00000", "10101", "01110", "11111", "01110", "10101", "00000"),
    "^": ("00100", "01010", "10001", "00000", "00000", "00000", "00000"),
    "@": ("01110", "10001", "10111", "10101", "10111", "10000", "01110"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "°": ("01100", "10010", "01100", "00000", "00000", "00000", "00000"),
}

GLYPH_W, GLYPH_H, TRACKING = 5, 7, 1


def text_width(text: str, scale: int = 1) -> int:
    return len(text) * (GLYPH_W + TRACKING) * scale


def fit_text(text: str, max_px: int, scale: int = 1) -> str:
    """Trim a caption so it never runs off the framebuffer edge."""
    limit = max(1, max_px // ((GLYPH_W + TRACKING) * scale))
    if len(text) <= limit:
        return text
    if limit <= 3:
        return text[:limit]
    return text[: limit - 3] + "..."


def draw_text(canvas: bytearray, cw: int, ch: int, x: int, y: int, text: str,
              color: tuple[int, int, int], scale: int = 1) -> None:
    """Blit uppercase text into an RGB bytearray."""
    cx = x
    for ch_ in text.upper():
        glyph = FONT.get(ch_, FONT["?"])
        for row, bits in enumerate(glyph):
            for col, bit in enumerate(bits):
                if bit != "1":
                    continue
                for sy in range(scale):
                    py = y + row * scale + sy
                    if py < 0 or py >= ch:
                        continue
                    for sx in range(scale):
                        px = cx + col * scale + sx
                        if px < 0 or px >= cw:
                            continue
                        i = (py * cw + px) * 3
                        canvas[i:i + 3] = bytes(color)
        cx += (GLYPH_W + TRACKING) * scale


# ---------------------------------------------------------------------------
# PNG encoding (no third party dependencies)
# ---------------------------------------------------------------------------
def _chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data +
            struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def encode_png(rgb: bytes | bytearray, width: int, height: int) -> bytes:
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        raw += rgb[y * stride:(y + 1) * stride]
    return (b"\x89PNG\r\n\x1a\n" +
            _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) +
            _chunk(b"IEND", b""))


def scale_rgb(rgb: bytes | bytearray, width: int, height: int,
              factor: int) -> tuple[bytearray, int, int]:
    if factor <= 1:
        return bytearray(rgb), width, height
    w2, h2 = width * factor, height * factor
    out = bytearray(w2 * h2 * 3)
    for y in range(height):
        row = rgb[y * width * 3:(y + 1) * width * 3]
        expanded = bytearray()
        for x in range(width):
            px = row[x * 3:x * 3 + 3]
            expanded += px * factor
        for sy in range(factor):
            o = (y * factor + sy) * w2 * 3
            out[o:o + w2 * 3] = expanded
    return out, w2, h2


# ---------------------------------------------------------------------------
# line charts (sweeps, scenario comparisons)
# ---------------------------------------------------------------------------
PLOT_W, PLOT_H = 400, 240


def _line(canvas: bytearray, cw: int, ch: int, x0: int, y0: int, x1: int, y1: int,
          color: tuple[int, int, int]) -> None:
    """Bresenham line into an RGB canvas."""
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    c = bytes(color)
    while True:
        if 0 <= x0 < cw and 0 <= y0 < ch:
            i = (y0 * cw + x0) * 3
            canvas[i:i + 3] = c
        if x0 == x1 and y0 == y1:
            return
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def plot_png(title: str, x_label: str, xs: list[float],
             series: list[tuple[str, list[float], tuple[int, int, int]]],
             scale: int = 2) -> bytes:
    """Render a multi-series response chart.

    Each series is normalised into the plot box independently, so series with
    different units can share one picture; the legend prints the range that the
    normalisation used, so the chart stays quantitative.
    """
    w, h = PLOT_W, PLOT_H
    canvas = bytearray(bytes((10, 11, 18)) * (w * h))
    left, right = 8, w - 9
    top, bottom = 34, h - 30
    n = len(xs)
    x_label = x_label.upper()
    draw_text(canvas, w, h, 6, 5, fit_text(title.upper(), w - 12), (150, 215, 255))
    draw_text(canvas, w, h, 6, 16, fit_text(f"{x_label} RESPONSE", w - 12),
              (96, 132, 176))

    _fill(canvas, w, h, left, top, right - left, 1, (44, 62, 96))
    _fill(canvas, w, h, left, bottom, right - left, 1, (44, 62, 96))
    _fill(canvas, w, h, left, top, 1, bottom - top + 1, (44, 62, 96))
    _fill(canvas, w, h, right, top, 1, bottom - top + 1, (44, 62, 96))
    for k in range(1, 4):
        gy = top + (bottom - top) * k // 4
        _fill(canvas, w, h, left + 1, gy, right - left - 1, 1, (26, 34, 48))
        gx = left + (right - left) * k // 4
        _fill(canvas, w, h, gx, top + 1, 1, bottom - top - 1, (26, 34, 48))

    if n and series:
        span = (xs[-1] - xs[0]) or 1.0
        for si, (name, values, color) in enumerate(series):
            if len(values) != n or n == 0:
                continue
            lo, hi = min(values), max(values)
            rng = (hi - lo) if hi > lo else 1.0
            pts = []
            for i, v in enumerate(values):
                px = left + int(round((xs[i] - xs[0]) / span * (right - left)))
                py = bottom - int(round((v - lo) / rng * (bottom - top)))
                pts.append((px, max(top, min(bottom, py))))
            for a, b in zip(pts, pts[1:]):
                _line(canvas, w, h, a[0], a[1], b[0], b[1], color)
            for px, py in pts:
                _fill(canvas, w, h, max(left, px - 1), max(top, py - 1), 3, 3, color)
            sw = 6 + si * 7
            legend = f"{name.upper()} {lo:.4g}..{hi:.4g}"
            ly = top + 4 + si * 9
            _fill(canvas, w, h, sw, ly + 2, 5, 5, color)
            draw_text(canvas, w, h, sw + 8, ly, fit_text(legend, right - sw - 12),
                      (206, 214, 228))

    if n:
        ticks = [(left, xs[0]), ((left + right) // 2 - text_width(f"{xs[n // 2]:.4g}") // 2,
                                 xs[n // 2]), (right, xs[-1])]
        for tx, tv in ticks:
            label = f"{tv:.4g}"
            tx = max(left, min(right - text_width(label), tx))
            draw_text(canvas, w, h, tx, bottom + 6, label, (120, 148, 186))
    big, bw, bh = scale_rgb(canvas, w, h, scale)
    return encode_png(big, bw, bh)


# ---------------------------------------------------------------------------
# terminal rendering (true colour half blocks)
# ---------------------------------------------------------------------------
def render_ansi(rgba: bytes, width: int, height: int, cols: int = 80,
                rows: int = 30) -> str:
    """Render the framebuffer with two vertical pixels per character cell."""
    step_x = width / cols
    step_y = height / rows
    lines: list[str] = []
    for cy in range(rows):
        y0 = int(cy * step_y)
        y1 = max(y0 + 1, int((cy + 1) * step_y))
        ym = (y0 + y1) // 2
        parts: list[str] = []
        last = None
        for cx in range(cols):
            x0 = int(cx * step_x)
            x1 = max(x0 + 1, int((cx + 1) * step_x))
            tr = tg = tb = n = 0
            br = bg = bb = 0
            m = 0
            for y in range(y0, ym):
                base = y * width * 4
                for x in range(x0, x1):
                    i = base + x * 4
                    tr += rgba[i]
                    tg += rgba[i + 1]
                    tb += rgba[i + 2]
                    n += 1
            for y in range(ym, max(ym + 1, y1)):
                base = y * width * 4
                for x in range(x0, x1):
                    i = base + x * 4
                    br += rgba[i]
                    bg += rgba[i + 1]
                    bb += rgba[i + 2]
                    m += 1
            n = max(1, n)
            m = max(1, m)
            top = (tr // n, tg // n, tb // n)
            bot = (br // m, bg // m, bb // m)
            key = (top, bot)
            if key != last:
                parts.append(f"\x1b[38;2;{top[0]};{top[1]};{top[2]}m"
                             f"\x1b[48;2;{bot[0]};{bot[1]};{bot[2]}m")
                last = key
            parts.append("▀")
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# rich snapshot (image + caption, used for PNG export and the web display)
# ---------------------------------------------------------------------------
HEADER_H = 13
LEGEND_H = 20
FOOTER_LINES = 6
PAD = 4


def _fmt(v: float, unit: str = "") -> str:
    a = abs(v)
    for div, suffix in ((1e24, "Y"), (1e21, "Z"), (1e18, "E"), (1e15, "P"),
                        (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{v / div:.3f}{suffix}{unit}"
    return f"{v:.3f}{unit}"


def _fill(canvas: bytearray, cw: int, ch: int, x: int, y: int, w: int, h: int,
          color: tuple[int, int, int]) -> None:
    row = bytes(color) * max(0, w)
    for yy in range(max(0, y), min(ch, y + h)):
        o = (yy * cw + max(0, x)) * 3
        canvas[o:o + len(row)] = row


def wl_text(m: dict[str, Any]) -> str:
    """Workload label, or MULTI when the fabric is shared."""
    return "MULTI" if m.get("multi_tenant") else (m.get("workload") or "ai").upper()


def _workload_line(wl: str, wd: dict[str, Any]) -> str:
    """One caption line of the numbers the running workload actually produces."""
    g = wd.get
    if wl == "ROBOT":
        return (f"ARM RMS {g('rms_error_deg', 0):.1f} DEG  TRQ {g('peak_torque_nm', 0):.2f} NM  "
                f"Q1 {g('q1_deg', 0):.1f} DEG")
    if wl == "SUPER":
        return (f"FIELD MAX {g('field_max', 0):.1f} MEAN {g('field_mean', 0):.1f}  "
                f"RES {g('residual', 0):.3f}  ITER {g('iterations_total', 0)}")
    return (f"AI PRED {g('prediction', '-')} GT {g('ground_truth', '-')}  "
            f"ACC {g('accuracy_pct', 0):.1f}%  CONF {g('confidence', 0):.2f}")


def _tenant_line(name: str, t: dict[str, Any]) -> str:
    """One footer line of the service a tenant is actually getting."""
    return (f"{name:<6}{t.get('sectors', 0):>4} SEC  SAT {t.get('satisfaction', 0) * 100:3.0f}%  "
            f"{_fmt(t.get('mac_s', 0), ' MAC/S')}  {t.get('power_w', 0) / 1e6:.2f} MW")


def compose_snapshot(rgba: bytes, width: int, height: int, m: dict[str, Any]) -> tuple[bytearray, int, int]:
    """Build the captioned display frame at 1x (caller scales it)."""
    fab = m.get("fabric", {})
    pw = m.get("power", {})
    th = m.get("thermal", {})
    ck = m.get("clock", {})
    pf = m.get("perf", {})
    wd = m.get("workload_data", {})
    al = m.get("alignment", {})
    rl = m.get("reliability", {})
    multi = bool(m.get("multi_tenant"))

    line1 = (f"{wl_text(m)} FABRIC {_fmt(fab.get('total_transistors', 0))} TRS  "
             f"{fab.get('active_fraction', 0) * 100:.3f}% ACTIVE  "
             f"{_fmt(fab.get('switches_per_frame', 0))} SW/F")
    line2 = (f"PWR {_fmt(pw.get('total_w', 0), ' W')}  DYN {_fmt(pw.get('dynamic_w', 0))} "
             f"+ LEAK {_fmt(pw.get('leakage_w', 0))}  {th.get('max_c', 0):.1f}C MAX")
    line3 = (f"CLK {ck.get('ghz', 0):.2f} GHZ @ {ck.get('vdd_v', 0):.3f}V  "
             f"THROTTLE {ck.get('throttle', 0) * 100:.0f}%  {th.get('avg_c', 0):.1f}C AVG")
    line4 = (f"CAP {_fmt(pw.get('power_cap_w', 0), ' W')}  "
             f"THRUPUT {_fmt(pf.get('mac_s', 0), ' MAC/S')}  "
             f"{_fmt(pf.get('flops', 0), ' FLOPS')}")
    if text_width(line4) > width - 2 * PAD:
        # FLOPS is exactly two MAC/s, so it is the first thing to drop
        line4 = (f"CAP {_fmt(pw.get('power_cap_w', 0), ' W')}  "
                 f"THRUPUT {_fmt(pf.get('mac_s', 0), ' MAC/S')}")
    lat_bits = max(0, int(fab.get("total_transistors", 0)).bit_length() - 1)
    line6 = (f"LATTICE 2^{lat_bits}  STRIDE {_fmt(fab.get('sector_stride', 0))}  "
             f"SER {_fmt(rl.get('ser_per_s', 0))}/S  DROOP {ck.get('vdd_droop_v', 0) * 1e3:.0f}MV")
    if text_width(line6) > width - 2 * PAD:
        line6 = (f"L2^{lat_bits}  STR {_fmt(fab.get('sector_stride', 0))}  "
                 f"SER {_fmt(rl.get('ser_per_s', 0))}/S  DRP {ck.get('vdd_droop_v', 0) * 1e3:.0f}MV")
    lines = [line1, line2, line3, line4]
    if multi:
        names = {"ai": "AI", "robot": "ROBOT", "super": "SUPER"}
        for t in m.get("tenants", [])[:3]:
            lines.append(_tenant_line(names.get(str(t.get("name", "")),
                                              str(t.get("name", "")).upper()), t))
        sc = m.get("scheduler", {})
        lines.append(f"SCHED OVERLOAD {sc.get('overload', 0):.2f}  "
                     f"SPARE {int(fab.get('spare_sectors', 0))}  "
                     f"DEAD {int(fab.get('dead_sectors', 0))}  "
                     f"WIRE {pw.get('wire_w', 0) / 1e6:.2f} MW")
    else:
        lines.append(_workload_line(wl_text(m), wd))
    lines.append(line6)

    cw = width
    ch = HEADER_H + height + 3 + LEGEND_H + len(lines) * 10 + PAD
    canvas = bytearray(bytes((10, 11, 18)) * (cw * ch))
    right_px = cw - PAD

    # ---- header: title, live controller state, company ---------------------
    wl = (m.get("workload") or "ai").upper()
    ver = f"V{m.get('version', '1.0.0')}"
    left = "GENERAL-TRANSISTOR"
    right = "ESS KS LIFE TECH"
    throttle = ck.get("throttle", 1.0)
    if fab.get("retention"):
        state, state_col = "RETENTION", (255, 96, 96)
    elif throttle < 0.90:
        state, state_col = "HOT", (255, 110, 90)
    elif throttle < 0.995:
        state, state_col = "THROTTLE", (250, 190, 90)
    else:
        state, state_col = "NOMINAL", (130, 230, 160)
    draw_text(canvas, cw, ch, PAD, 3, left, (150, 215, 255))
    draw_text(canvas, cw, ch, PAD + text_width(left) + 6, 3, ver, (96, 132, 176))
    draw_text(canvas, cw, ch, right_px - text_width(right), 3, right, (108, 148, 198))
    gap0 = PAD + text_width(left) + 6 + text_width(ver)
    gap1 = right_px - text_width(right)
    mid = state
    mid_x = (gap0 + gap1) // 2 - text_width(mid) // 2
    if mid_x > gap0 + 4 and mid_x + text_width(mid) < gap1 - 4:
        draw_text(canvas, cw, ch, mid_x, 3, mid, state_col)
    _fill(canvas, cw, ch, 0, HEADER_H - 2, cw, 1, (38, 58, 92))

    # ---- framebuffer -------------------------------------------------------
    for y in range(height):
        src = y * width * 4
        dst = ((HEADER_H + y) * cw) * 3
        for x in range(width):
            i = src + x * 4
            o = dst + x * 3
            canvas[o] = rgba[i]
            canvas[o + 1] = rgba[i + 1]
            canvas[o + 2] = rgba[i + 2]

    # ---- panel key ---------------------------------------------------------
    key_y = HEADER_H + height + 3
    cols = int(fab.get("sector_cols", 32))
    rows = int(fab.get("sector_rows", 16))
    _fill(canvas, cw, ch, 0, key_y - 2, cw, 1, (38, 58, 92))
    draw_text(canvas, cw, ch, PAD, key_y,
              f"DIE MAP {cols}X{rows} = {fab.get('sectors', 512)} SECTORS  (THERMAL COLOUR KEY)",
              (120, 200, 255))
    draw_text(canvas, cw, ch, PAD, key_y + 10,
              "WAVES: POWER TEMP CLOCK UTIL", (120, 200, 255))
    right_key = f"FRAME {str(al.get('state_hash', '0x0'))[-8:]}"
    draw_text(canvas, cw, ch, right_px - text_width(right_key), key_y + 10, right_key,
              (96, 132, 176))

    y = key_y + LEGEND_H + 1
    for i, line in enumerate(lines):
        draw_text(canvas, cw, ch, PAD, y + i * 10, fit_text(line, right_px - PAD),
                  (206, 214, 228))
    return canvas, cw, ch


def snapshot_png(rgba: bytes, width: int, height: int, m: dict[str, Any],
                 scale: int = 2) -> bytes:
    canvas, cw, ch = compose_snapshot(rgba, width, height, m)
    big, bw, bh = scale_rgb(canvas, cw, ch, scale)
    return encode_png(big, bw, bh)


# ---------------------------------------------------------------------------
# telemetry panel for the terminal UI
# ---------------------------------------------------------------------------
def summary_lines(m: dict[str, Any]) -> list[str]:
    fab = m.get("fabric", {})
    dev = m.get("device", {})
    pw = m.get("power", {})
    th = m.get("thermal", {})
    ck = m.get("clock", {})
    pf = m.get("perf", {})
    rl = m.get("reliability", {})
    al = m.get("alignment", {})
    wd = m.get("workload_data", {})
    lines = [
        f"frame {m.get('frame', 0):>5}  t={m.get('sim_time_s', 0) * 1e3:8.2f} ms  "
        f"workload={m.get('workload', '?'):<5}  hash={al.get('state_hash', '')}",
        f"fabric   {_fmt(fab.get('total_transistors', 0))} transistors  "
        f"({al.get('lattice_bits', 0):.0f}-bit lattice, {fab.get('sectors', 0)} sectors, "
        f"stride {_fmt(fab.get('sector_stride', 0))})",
        f"active   {_fmt(fab.get('active_transistors', 0))} trs "
        f"({fab.get('active_fraction', 0) * 100:6.3f}%)   "
        f"switch {_fmt(fab.get('switches_per_frame', 0))}/frame",
        f"device   {_fmt(dev.get('evaluations', 0))} evaluations  "
        f"Ion {dev.get('mean_ion_ua', 0):.1f} uA  Ioff {dev.get('mean_ioff_na', 0):.2f} nA  "
        f"delay {dev.get('mean_delay_ps', 0):.1f} ps",
        f"power    {pw.get('total_w', 0) / 1e6:7.3f} MW / {pw.get('budget_w', 0) / 1e6:.1f} MW  "
        f"(dyn {pw.get('dynamic_w', 0) / 1e6:.2f} + leak {pw.get('leakage_w', 0) / 1e6:.2f})",
        f"thermal  {th.get('max_c', 0):5.1f} C max  {th.get('avg_c', 0):5.1f} C avg  "
        f"clock {ck.get('ghz', 0):.2f} GHz  vdd {ck.get('vdd_v', 0):.3f} V  "
        f"throttle {ck.get('throttle', 0) * 100:.0f}%",
        f"perf     {_fmt(pf.get('mac_s', 0), ' MAC/s')}  ({_fmt(pf.get('flops', 0), ' FLOPS')})  "
        f"{_fmt(pf.get('mac_per_j', 0), ' MAC/J')}",
        f"reliab   aging {rl.get('aging_mv', 0):.2f} mV   "
        f"ser {rl.get('ser_per_s', 0):.3f}/s   chiplet yield {rl.get('chiplet_yield_pct', 0):.1f}%",
    ]
    if fab.get("retention"):
        lines.append(
            "state    RETENTION: leakage alone exceeds the power cap, fabric "
            "gated until the junction cools")
    if m.get("multi_tenant"):
        for name, t in zip(("ai", "robot", "super"), m.get("tenants", [])):
            lines.append(
                f"tenant   {name:<6} {int(t.get('sectors', 0)):>3} sectors  "
                f"sat {t.get('satisfaction', 0) * 100:3.0f}%  "
                f"{_fmt(t.get('mac_s', 0), ' MAC/s')}  "
                f"{t.get('power_w', 0) / 1e6:.2f} MW  "
                f"slo misses {int(t.get('slo_misses', 0))}")
        sc = m.get("scheduler", {})
        lines.append(
            f"schedule overload {sc.get('overload', 0):.2f}  "
            f"capacity {_fmt(sc.get('capacity_mac_s', 0), ' MAC/s')}  "
            f"spare {int(fab.get('spare_sectors', 0))}  "
            f"dead {int(fab.get('dead_sectors', 0))}  "
            f"wire {pw.get('wire_w', 0) / 1e6:.2f} MW")

    bits = []
    for key, val in wd.items():
        if isinstance(val, float):
            bits.append(f"{key}={val:.4g}")
    lines.append("workload " + "  ".join(bits[:7]))
    return lines


def format_report(m: dict[str, Any]) -> str:
    """Human readable multimodal report."""
    return "\n".join(summary_lines(m))
