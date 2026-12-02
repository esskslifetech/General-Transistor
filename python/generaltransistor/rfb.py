"""Minimal RFB (VNC) client used by the General-Transistor live VM window.

The client deliberately implements only what the local QEMU VNC server needs:
protocol 3.8, the ``None`` security type, a fixed 32-bit true-colour pixel
format, Raw rectangles and the DesktopSize pseudo-encoding.  That is enough to
display and control a real guest desktop at a few frames per second over
localhost without pulling in a GUI toolkit or a third-party VNC library.

Everything here is standard library only.  Frames are decoded into a
``PIL.Image`` on demand (PIL is already a dependency of the native GT window).
"""

from __future__ import annotations

import select
import socket
import struct
import threading
from typing import Callable

# Pixel format requested from the server: 32 bpp, little endian, 8 bits per
# channel.  In memory each pixel is therefore B, G, R, X - PIL's "BGRA" raw
# mode reads that directly.
_PIXEL_FORMAT = struct.pack(
    ">BBBBHHHBBB3x",
    32,   # bits-per-pixel
    24,   # depth
    0,    # big-endian flag
    1,    # true-colour flag
    255,  # red max
    255,  # green max
    255,  # blue max
    16,   # red shift
    8,    # green shift
    0,    # blue shift
)

_ENC_RAW = 0
_ENC_DESKTOP_SIZE = -223
_ENC_EXTENDED_DESKTOP_SIZE = -308


class RFBError(RuntimeError):
    pass


class RFBClient:
    """A tiny RFB client with a background frame reader.

    ``frame()`` returns the newest ``PIL.Image`` (or ``None`` until the first
    complete update).  ``frame_id`` increments for every applied update so the
    UI only redraws when something actually changed.
    """

    def __init__(self, host: str, port: int, timeout: float = 10.0):
        self.host = host
        self.port = int(port)
        self._sock = socket.create_connection((host, self.port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._width = 0
        self._height = 0
        self._fb = bytearray()
        self._frame = None
        self._frame_id = 0
        self._error: str | None = None
        self._name = ""
        try:
            self._handshake()
        except Exception:
            try:
                self._sock.close()
            except OSError:
                pass
            raise
        self._sock.settimeout(0.5)

    # -- handshake ----------------------------------------------------------
    def _recv_exact(self, n: int) -> bytes:
        data = bytearray()
        while len(data) < n:
            chunk = self._sock.recv(n - len(data))
            if not chunk:
                raise RFBError("VNC server closed the connection")
            data += chunk
        return bytes(data)

    def _send(self, data: bytes) -> None:
        with self._send_lock:
            self._sock.sendall(data)

    def _handshake(self) -> None:
        version = self._recv_exact(12)
        if not version.startswith(b"RFB "):
            raise RFBError(f"not an RFB server (got {version!r})")
        # We speak 3.8; a server that offers an older version will negotiate
        # down but QEMU always offers 3.8.
        self._send(b"RFB 003.008\n")

        count = self._recv_exact(1)[0]
        if count == 0:
            reason_len = struct.unpack(">I", self._recv_exact(4))[0]
            reason = self._recv_exact(reason_len).decode("utf-8", "replace")
            raise RFBError(f"VNC server refused the connection: {reason}")
        types = self._recv_exact(count)
        if 1 not in types:
            raise RFBError(
                "VNC server does not offer the 'None' security type "
                f"(offered: {sorted(types)})")
        self._send(b"\x01")  # None
        result = struct.unpack(">I", self._recv_exact(4))[0]
        if result != 0:
            raise RFBError(f"VNC security handshake failed (status {result})")

        self._send(b"\x01")  # ClientInit: shared desktop

        head = self._recv_exact(24)
        width, height = struct.unpack(">HH", head[0:4])
        name_len = struct.unpack(">I", head[20:24])[0]
        self._name = self._recv_exact(name_len).decode("utf-8", "replace")
        self._width, self._height = int(width), int(height)
        self._fb = bytearray(self._width * self._height * 4)

        # Ask for our fixed pixel format and only the encodings we implement.
        self._send(b"\x00\x00\x00\x00" + _PIXEL_FORMAT)
        self._send(struct.pack(">BxHii", 2, 2, _ENC_RAW, _ENC_DESKTOP_SIZE))
        self._request(full=True)

    # -- public state -------------------------------------------------------
    @property
    def name(self) -> str:
        return self._name

    @property
    def size(self) -> tuple[int, int]:
        with self._state_lock:
            return self._width, self._height

    @property
    def error(self) -> str | None:
        with self._state_lock:
            return self._error

    @property
    def frame_id(self) -> int:
        with self._state_lock:
            return self._frame_id

    def frame(self):
        """Newest complete frame as a PIL image, or None."""
        with self._state_lock:
            if self._frame is None and self._fb:
                self._rebuild_frame_locked()
            return self._frame

    def _rebuild_frame_locked(self) -> None:
        try:
            from PIL import Image
        except Exception as exc:  # pragma: no cover - PIL is a GUI dependency
            raise RFBError(f"Pillow is required to display the guest: {exc}")
        self._frame = Image.frombytes(
            "RGB", (self._width, self._height), bytes(self._fb), "raw", "BGRX")

    # -- update loop --------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._reader, name="gt-rfb",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _reader(self) -> None:
        try:
            while self._running:
                ready, _, _ = select.select([self._sock], [], [], 0.5)
                if not ready:
                    continue
                kind = self._recv_exact(1)[0]
                if kind == 0:
                    self._read_update()
                elif kind == 1:
                    self._skip_colour_map()
                elif kind == 2:
                    pass  # Bell
                elif kind == 3:
                    self._skip_cut_text()
                else:
                    raise RFBError(f"unknown RFB server message {kind}")
        except (OSError, ValueError, RFBError, struct.error) as exc:
            if self._running:
                with self._state_lock:
                    self._error = str(exc) or type(exc).__name__
        finally:
            self._running = False

    def _skip_colour_map(self) -> None:
        head = self._recv_exact(5)  # padding + first colour + count
        count = struct.unpack(">H", head[3:5])[0]
        self._recv_exact(count * 6)

    def _skip_cut_text(self) -> None:
        head = self._recv_exact(7)  # padding(3) + length(4)
        length = struct.unpack(">I", head[3:7])[0]
        if length:
            self._recv_exact(length)

    def _read_update(self) -> None:
        head = self._recv_exact(3)  # padding + number-of-rectangles
        nrect = struct.unpack(">H", head[1:3])[0]
        resized = False
        changed = False
        for _ in range(nrect):
            rect = self._recv_exact(12)
            x, y, w, h = struct.unpack(">HHHH", rect[0:8])
            enc = struct.unpack(">i", rect[8:12])[0]
            if enc == _ENC_RAW:
                self._apply_raw(x, y, w, h)
                changed = True
            elif enc == _ENC_DESKTOP_SIZE:
                self._resize(w, h)
                resized = True
                changed = True
            elif enc == _ENC_EXTENDED_DESKTOP_SIZE:
                extra = self._recv_exact(4)
                screens = extra[0]
                if screens:
                    self._recv_exact(screens * 16)
                if w and h:
                    self._resize(w, h)
                    resized = True
                    changed = True
            else:
                raise RFBError(f"unsupported RFB encoding {enc}")
        if changed:
            with self._state_lock:
                self._frame_id += 1
                self._frame = None
                if not self._fb or len(self._fb) != self._width * self._height * 4:
                    self._fb = bytearray(self._width * self._height * 4)
        # Re-request after each update.  A request issued while the server is
        # busy is simply queued; we never have more than one in flight.
        self._request(full=resized)

    def _resize(self, width: int, height: int) -> None:
        width, height = int(width), int(height)
        if width <= 0 or height <= 0:
            return
        with self._state_lock:
            self._width, self._height = width, height
            self._fb = bytearray(width * height * 4)
            self._frame = None

    def _apply_raw(self, x: int, y: int, w: int, h: int) -> None:
        if w <= 0 or h <= 0:
            return
        payload = self._recv_exact(w * h * 4)
        with self._state_lock:
            fw, fh = self._width, self._height
            if x + w > fw or y + h > fh:
                # A resize may race a raw rectangle.  Clamp rather than fail.
                w = max(0, min(w, fw - x))
                h = max(0, min(h, fh - y))
                if w <= 0 or h <= 0:
                    return
            stride = fw * 4
            for row in range(h):
                src = row * (w * 4)
                dst = (y + row) * stride + x * 4
                self._fb[dst:dst + w * 4] = payload[src:src + w * 4]

    def _request(self, full: bool = False) -> None:
        with self._state_lock:
            w, h = self._width, self._height
        if w <= 0 or h <= 0:
            return
        msg = struct.pack(">BBHHHH", 3, 0 if full else 1, 0, 0, w, h)
        try:
            self._send(msg)
        except OSError:
            self._running = False

    # -- input --------------------------------------------------------------
    def key(self, keysym: int, down: bool) -> None:
        try:
            self._send(struct.pack(">BBxxI", 4, 1 if down else 0, keysym & 0xFFFFFFFF))
        except OSError:
            self._running = False

    def pointer(self, x: int, y: int, mask: int) -> None:
        with self._state_lock:
            w, h = self._width, self._height
        if w and h:
            x = max(0, min(int(x), w - 1))
            y = max(0, min(int(y), h - 1))
        try:
            self._send(struct.pack(">BBHH", 5, mask & 0xFF, x & 0xFFFF, y & 0xFFFF))
        except OSError:
            self._running = False


# X11 keysyms for Tk's symbolic names.  Printable characters use their Unicode
# code point, which is the same X11 keysym for Latin-1.
_KEYSYMS: dict[str, int] = {
    "BackSpace": 0xFF08, "Tab": 0xFF09, "Return": 0xFF0D, "Escape": 0xFF1B,
    "Delete": 0xFFFF, "Insert": 0xFF63, "Home": 0xFF50, "End": 0xFF57,
    "Prior": 0xFF55, "Next": 0xFF56, "Page_Up": 0xFF55, "Page_Down": 0xFF56,
    "Shift_L": 0xFFE1, "Shift_R": 0xFFE2, "Control_L": 0xFFE3,
    "Control_R": 0xFFE4, "Alt_L": 0xFFE9, "Alt_R": 0xFFEA,
    "Super_L": 0xFFEB, "Super_R": 0xFFEC, "Meta_L": 0xFFE7, "Meta_R": 0xFFE8,
    "Caps_Lock": 0xFFE5, "Num_Lock": 0xFF7F, "Scroll_Lock": 0xFF14,
    "Pause": 0xFF13, "Print": 0xFF61, "Menu": 0xFF67, "Help": 0xFF6A,
    "Left": 0xFF51, "Up": 0xFF52, "Right": 0xFF53, "Down": 0xFF54,
    "space": 0x20, "comma": 0x2C, "period": 0x2E, "slash": 0x2F,
    "semicolon": 0x3B, "apostrophe": 0x27, "bracketleft": 0x5B,
    "bracketright": 0x5D, "backslash": 0x5C, "grave": 0x60,
    "minus": 0x2D, "equal": 0x3D, "exclam": 0x21, "at": 0x40,
    "numbersign": 0x23, "dollar": 0x24, "percent": 0x25,
    "asciicircum": 0x5E, "ampersand": 0x26, "asterisk": 0x2A,
    "parenleft": 0x28, "parenright": 0x29, "underscore": 0x5F,
    "plus": 0x2B, "braceleft": 0x7B, "braceright": 0x7D,
    "bar": 0x7C, "colon": 0x3A, "quotedbl": 0x22, "less": 0x3C,
    "greater": 0x3E, "question": 0x3F, "asciitilde": 0x7E,
}
for _i in range(1, 13):
    _KEYSYMS[f"F{_i}"] = 0xFFBE + (_i - 1)
for _i in range(10):
    _KEYSYMS[f"KP_{_i}"] = 0xFFB0 + _i
_KEYSYMS.update({
    "KP_Add": 0xFFAB, "KP_Subtract": 0xFFAD, "KP_Multiply": 0xFFAA,
    "KP_Divide": 0xFFAF, "KP_Decimal": 0xFFAE, "KP_Enter": 0xFF8D,
})


def keysym_for(keysym_name: str, char: str = "") -> int | None:
    """Map a Tk keysym name / printable character to an X11 keysym."""
    if keysym_name in _KEYSYMS:
        return _KEYSYMS[keysym_name]
    if char:
        code = ord(char)
        if 0x20 <= code <= 0x7E or code >= 0xA0:
            return code
    if len(keysym_name) == 1:
        return ord(keysym_name)
    # Tk reports some characters as e.g. "F1" already handled above.  For
    # control characters prefer their ASCII keysym.
    if len(char) == 1:
        return ord(char)
    return None
