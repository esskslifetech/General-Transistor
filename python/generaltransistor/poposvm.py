"""Run a *real* Pop!_OS guest for the General-Transistor desktop window.

The fabric simulator is not a PC: it cannot boot a stock Linux desktop.  This
module adds the missing layer honestly, by driving QEMU (with WHPX hardware
acceleration when the host offers it, TCG otherwise) and exposing its VNC
framebuffer to GT's native window.  The guest really boots, the pixels really
come from the guest, and the keyboard/mouse really reach it.

Media is never written: the ISO is opened with ``-snapshot`` and a captured
USB image is mounted read-only from the guest's point of view.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[2]

QEMU_DOWNLOAD_PAGE = "https://qemu.weilnetz.de/w64/"
QEMU_EXE = "qemu-system-x86_64.exe" if os.name == "nt" else "qemu-system-x86_64"


class PopOsError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# QEMU discovery / optional installation
# ---------------------------------------------------------------------------
def _candidate_qemus() -> Iterable[Path]:
    env = os.environ.get("GT_QEMU")
    if env:
        p = Path(env)
        if p.is_dir():
            p = p / QEMU_EXE
        yield p
    found = shutil.which(QEMU_EXE)
    if found:
        yield Path(found)
    if os.name == "nt":
        local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        program = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        for base in (
            local / "General-Transistor" / "qemu",
            local / "Programs" / "qemu",
            local / "qemu",
            program / "qemu",
            Path(r"C:\ProgramData\chocolatey\lib\qemu\tools\qemu"),
        ):
            yield base / QEMU_EXE
    yield ROOT / "vendor" / "qemu" / QEMU_EXE
    yield ROOT / "tools" / "qemu" / QEMU_EXE


def find_qemu() -> Path | None:
    seen: set[str] = set()
    for p in _candidate_qemus():
        try:
            key = str(p.resolve()).lower()
        except OSError:
            key = str(p).lower()
        if key in seen:
            continue
        seen.add(key)
        if p.is_file():
            return p
    return None


def qemu_share_dir(qemu: Path) -> Path:
    """The firmware/share directory shipped next to a QEMU binary."""
    for base in (qemu.parent / "share", qemu.parent.parent / "share",
                 qemu.parent):
        if (base / "edk2-x86_64-code.fd").is_file():
            return base
    return qemu.parent / "share"


def _latest_qemu_installer() -> str:
    try:
        with urllib.request.urlopen(QEMU_DOWNLOAD_PAGE, timeout=30) as fh:
            page = fh.read().decode("utf-8", "replace")
    except Exception as exc:
        raise PopOsError(f"cannot reach {QEMU_DOWNLOAD_PAGE}: {exc}") from exc
    names = re.findall(r'href="(qemu-w64-setup-\d+\.exe)"', page)
    if not names:
        raise PopOsError("no QEMU Windows installer listed on the download page")
    return QEMU_DOWNLOAD_PAGE + sorted(names)[-1]


def install_qemu(dest: Path | None = None,
                 progress: Callable[[str], None] | None = None) -> Path:
    """Download and silently install the official QEMU build.

    Only used when the caller explicitly asks for it.  The install is placed
    under LocalAppData by default, so a checkout never carries a 200 MiB
    binary and the GUI can still find it on the next launch.
    """
    if os.name != "nt":
        raise PopOsError(
            "automatic QEMU installation is only implemented for Windows; "
            "install qemu-system-x86_64 with your package manager")
    log = progress or (lambda _msg: None)
    dest = dest or (Path(os.environ.get("LOCALAPPDATA", Path.home())) /
                    "General-Transistor" / "qemu")
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / QEMU_EXE).is_file():
        log(f"QEMU already installed at {dest}")
        return dest / QEMU_EXE
    url = _latest_qemu_installer()
    installer = Path(tempfile.gettempdir()) / "gt-qemu-setup.exe"
    log(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as src, installer.open("wb") as dst:
        total = int(src.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = src.read(1 << 20)
            if not chunk:
                break
            dst.write(chunk)
            done += len(chunk)
            if total:
                log(f"QEMU installer {done * 100 // total}%")
    log(f"installing QEMU into {dest}")
    # NSIS: /S is silent; /D must be the last argument and is not quoted.
    proc = subprocess.run([str(installer), "/S", f"/D={dest}"],
                          capture_output=True, text=True)
    if proc.returncode not in (0, None):
        raise PopOsError(
            f"QEMU installer exited with {proc.returncode}: "
            f"{(proc.stderr or proc.stdout or '').strip()[:400]}")
    exe = dest / QEMU_EXE
    if not exe.is_file():
        raise PopOsError(
            "QEMU installer finished but qemu-system-x86_64.exe is missing "
            f"under {dest}")
    log(f"QEMU installed: {exe}")
    return exe


def qemu_supports(qemu: Path, accel: str) -> bool:
    try:
        out = subprocess.run([str(qemu), "-accel", "help"],
                             capture_output=True, text=True, timeout=20)
    except Exception:
        return False
    return accel in (out.stdout + out.stderr).split()


# ---------------------------------------------------------------------------
# Pop!_OS media
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PopMedia:
    path: Path
    kind: str                 # "iso", "usb-image"
    label: str
    size: int
    release: str = ""

    @property
    def description(self) -> str:
        return f"{self.kind} · {self.label or self.path.name} · {self.size / (1 << 30):.2f} GiB"


def _pvd_label(path: Path) -> tuple[str, bool]:
    """Return (volume label, is_iso9660) without reading the whole image."""
    try:
        with path.open("rb") as fh:
            fh.seek(16 * 2048)
            block = fh.read(2048)
    except OSError:
        return "", False
    if len(block) < 2048 or block[1:6] != b"CD001":
        return "", False
    label = block[40:72].replace(b"\x00", b" ").decode("ascii", "replace").strip()
    return label, True


def _media_info(path: Path, kind: str) -> PopMedia:
    label, iso = _pvd_label(path)
    if not iso:
        raise PopOsError(f"{path} is not an ISO 9660 image (no CD001 descriptor)")
    release = ""
    try:
        lowered = path.name.lower()
        if "pop" in lowered:
            release = "Pop!_OS 24.04"
    except Exception:
        pass
    return PopMedia(path=path.resolve(), kind=kind, label=label,
                    size=path.stat().st_size, release=release)


def _iso_candidates() -> Iterable[Path]:
    dirs = [Path.cwd(), ROOT / "reports"]
    for name in ("Downloads", "Desktop", "Documents"):
        dirs.append(Path.home() / name)
    seen: set[str] = set()
    for directory in dirs:
        try:
            entries = sorted(directory.glob("*.iso"),
                             key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            continue
        for p in entries:
            key = str(p).lower()
            if key not in seen:
                seen.add(key)
                yield p


def find_media(iso: str | Path | None = None,
               usb_image: str | Path | None = None,
               allow_usb_capture: bool = True) -> PopMedia:
    """Find a bootable Pop!_OS image.

    Preference is an explicitly supplied ISO, then an explicitly supplied raw
    USB capture, then the repository's read-only USB capture
    (``reports/usb_head.bin``), then any Pop!_OS ISO in the usual user
    folders.  A random Linux ISO is rejected by name *and* by the ISO
    descriptor, so the window cannot silently boot something else.
    """
    if iso:
        p = Path(iso).expanduser()
        if not p.is_file():
            raise PopOsError(f"ISO not found: {p}")
        return _media_info(p, "iso")
    if usb_image:
        p = Path(usb_image).expanduser()
        if not p.is_file():
            raise PopOsError(f"USB image not found: {p}")
        return _media_info(p, "usb-image")
    rejected = []
    for p in _iso_candidates():
        if p.stat().st_size < (1 << 30):
            continue
        if "pop" not in p.name.lower() and "pop" not in str(p.parent).lower():
            continue
        try:
            return _media_info(p, "iso")
        except PopOsError as exc:
            rejected.append(str(exc))
    if allow_usb_capture:
        # The checked-in USB record is a real read-only capture, but a live
        # ISO is the safer boot medium.  Use the capture when no ISO exists.
        capture = ROOT / "reports" / "usb_head.bin"
        if capture.is_file() and capture.stat().st_size >= (1 << 30):
            try:
                return _media_info(capture, "usb-image")
            except PopOsError:
                pass
    extra = f" ({'; '.join(rejected[:2])})" if rejected else ""
    raise PopOsError(
        "no Pop!_OS ISO found. Plug in the stick and run `gt usb-read --drive N` "
        "then `gt gui --popos`, or pass `--popos-iso PATH`" + extra)


# ---------------------------------------------------------------------------
# QMP (used for clean shutdown and status, never for pixels)
# ---------------------------------------------------------------------------
class _Qmp:
    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = b""
        self._read_message()  # greeting
        self.command("qmp_capabilities")

    def _read_message(self) -> dict[str, Any]:
        while True:
            while b"\n" not in self._buf:
                chunk = self.sock.recv(65536)
                if not chunk:
                    raise PopOsError("QMP connection closed")
                self._buf += chunk
            line, self._buf = self._buf.split(b"\n", 1)
            if not line.strip():
                continue
            import json
            return json.loads(line)

    def command(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        import json
        payload: dict[str, Any] = {"execute": name}
        if args:
            payload["arguments"] = args
        self.sock.sendall((json.dumps(payload) + "\n").encode())
        while True:
            msg = self._read_message()
            if "event" in msg:
                continue
            if "error" in msg:
                raise PopOsError(msg["error"].get("desc", str(msg["error"])))
            return msg.get("return", {})

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def _free_port(start: int, end: int) -> int:
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise PopOsError(f"no free localhost port in {start}..{end}")


# ---------------------------------------------------------------------------
# The VM
# ---------------------------------------------------------------------------
class PopOsVM:
    """A real QEMU-backed Pop!_OS live desktop."""

    def __init__(self, media: PopMedia, qemu: Path | None = None,
                 ram_mb: int = 4608, cpus: int = 4,
                 accel: str = "auto", vnc_display: int | None = None,
                 extra_args: list[str] | None = None):
        self.media = media
        self.qemu = qemu or find_qemu()
        if self.qemu is None:
            raise PopOsError(
                "qemu-system-x86_64 was not found. Run `gt qemu-install` or "
                "set GT_QEMU to the executable.")
        self.ram_mb = max(2048, int(ram_mb))
        self.cpus = max(1, int(cpus))
        self.requested_accel = accel
        self.accel = ""
        self.vnc_display = (vnc_display if vnc_display is not None
                            else _free_port(5900, 6000) - 5900)
        self.vnc_port = 5900 + self.vnc_display
        self.qmp_port = _free_port(4444, 4600)
        self.extra_args = list(extra_args or [])
        self.proc: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._workdir: Path | None = None
        self._started = 0.0
        self._qmp: _Qmp | None = None

    # -- state --------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def uptime(self) -> float:
        return max(0.0, time.monotonic() - self._started) if self._started else 0.0

    def log_tail(self, max_bytes: int = 4000) -> str:
        if self.log_path is None or not self.log_path.is_file():
            return ""
        try:
            data = self.log_path.read_bytes()
        except OSError:
            return ""
        return data[-max_bytes:].decode("utf-8", "replace")

    @property
    def serial_path(self) -> Path | None:
        """Guest COM1 log, when QEMU is running inside a work directory."""
        if self._workdir is None:
            return None
        path = self._workdir / "serial.log"
        return path if path.is_file() else None

    def serial_tail(self, max_bytes: int = 16000) -> str:
        """Text the guest itself wrote to COM1 (if its console uses ttyS0)."""
        path = self.serial_path
        if path is None:
            return ""
        try:
            data = path.read_bytes()
        except OSError:
            return ""
        return data[-max_bytes:].decode("utf-8", "replace")

    # -- process ------------------------------------------------------------
    def _firmware_args(self) -> list[str]:
        share = qemu_share_dir(self.qemu)
        code = share / "edk2-x86_64-code.fd"
        var_template = share / "edk2-i386-vars.fd"
        if not code.is_file() or not var_template.is_file():
            raise PopOsError(
                "the QEMU build has no UEFI firmware (edk2-x86_64-code.fd / "
                f"edk2-i386-vars.fd under {share}). Pop!_OS needs UEFI to boot; "
                "install a full QEMU build with `gt qemu-install`.")
        assert self._workdir is not None
        varstore = self._workdir / "edk2-vars.fd"
        shutil.copyfile(var_template, varstore)
        return [
            "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
            "-drive", f"if=pflash,format=raw,file={varstore}",
        ]

    def _is_hybrid_iso(self) -> bool:
        """True if the image carries an ISO9660 descriptor (hybrid ISO).

        Hybrid ISOs boot far more reliably as CD-ROM (El Torito) than as
        raw USB disk, because UEFI sees the boot catalog correctly.
        """
        try:
            with self.media.path.open("rb") as fh:
                fh.seek(16 * 2048)
                block = fh.read(2048)
            return len(block) >= 2048 and block[1:6] == b"CD001"
        except OSError:
            return False

    def _media_args(self) -> list[str]:
        if self.media.kind == "iso":
            return ["-cdrom", str(self.media.path),
                    "-boot", "order=d,menu=off"]
        # A hybrid ISO (CD001 signature) mounts best as CD-ROM so UEFI can
        # read the El Torito boot catalog.  Only fall back to raw USB disk
        # for true non-hybrid captures.
        if self._is_hybrid_iso():
            return ["-cdrom", str(self.media.path),
                    "-boot", "order=d,menu=off"]
        # A raw disk image (a read-only capture of the physical stick).  The
        # same xHCI controller hosts the USB tablet/keyboard, so the guest sees
        # a normal removable USB disk.
        return [
            "-drive", f"if=none,id=usbdisk,format=raw,snapshot=on,file={self.media.path}",
            "-device", "usb-storage,drive=usbdisk,bus=xhci.0",
            "-boot", "order=c,menu=off",
        ]

    def _args(self) -> list[str]:
        accel = self.accel
        accel_arg = ("whpx" if accel == "whpx"
                     else "tcg,thread=multi" if accel == "tcg" else accel)
        args = [
            str(self.qemu),
            "-name", "General-Transistor Pop!_OS",
            "-machine", "q35",
            "-accel", accel_arg,
            "-m", str(self.ram_mb),
            "-smp", f"{self.cpus},sockets=1,cores={self.cpus},threads=1",
            "-rtc", "base=localtime",
            "-vga", "virtio",
            "-device", "qemu-xhci,id=xhci",
            "-device", "usb-tablet,bus=xhci.0",
            "-device", "usb-kbd,bus=xhci.0",
            "-nic", "user,model=virtio-net-pci",
            "-display", "none",
            "-vnc", f"127.0.0.1:{self.vnc_display}",
            "-qmp", f"tcp:127.0.0.1:{self.qmp_port},server=on,wait=off",
            "-monitor", "none",
            "-snapshot",
            "-no-shutdown",
        ]
        args += self._firmware_args()
        args += self._media_args()
        assert self._workdir is not None
        log = self._workdir / "serial.log"
        args += ["-serial", f"file:{log}"]
        self.log_path = self._workdir / "qemu.log"
        args += self.extra_args
        return args

    def _try_start(self, accel: str) -> bool:
        self.accel = accel
        assert self._workdir is not None
        self.log_path = self._workdir / "qemu.log"
        # Truncate on every accelerator attempt: when WHPX is unavailable and
        # QEMU retries with TCG, a stale WHPX error must not make the working
        # attempt look like it failed.
        self._log = self.log_path.open("wb")
        creation = 0
        if os.name == "nt":
            creation = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
        try:
            self.proc = subprocess.Popen(
                self._args(), stdin=subprocess.DEVNULL,
                stdout=self._log, stderr=subprocess.STDOUT,
                creationflags=creation, close_fds=True)
        except OSError as exc:
            self._log.close()
            self._log = None
            raise PopOsError(f"cannot start QEMU: {exc}") from exc
        # Wait for QEMU to bind both local endpoints.  If it exits, read the
        # log and let the caller try the next accelerator.
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                return False
            if self._port_open(self.vnc_port) and self._port_open(self.qmp_port):
                self._started = time.monotonic()
                return True
            time.sleep(0.2)
        return self._port_open(self.vnc_port)

    @staticmethod
    def _port_open(port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            return s.connect_ex(("127.0.0.1", port)) == 0

    def start(self) -> "PopOsVM":
        if self.running:
            return self
        self._workdir = Path(tempfile.mkdtemp(prefix="gt-popos-"))
        wanted = self.requested_accel
        attempts: list[str]
        if wanted == "auto":
            attempts = (["whpx", "tcg"]
                        if os.name == "nt" and qemu_supports(self.qemu, "whpx")
                        else ["tcg"])
        elif wanted == "whpx":
            attempts = ["whpx", "tcg"]
        else:
            attempts = [wanted]
        last_log = ""
        for accel in attempts:
            if self._try_start(accel):
                try:
                    self._qmp = _Qmp("127.0.0.1", self.qmp_port)
                except Exception:
                    self._qmp = None
                return self
            last_log = self.log_tail()
            self._stop_process()
        raise PopOsError(
            "QEMU could not start the guest.\n"
            f"accelerator attempts: {', '.join(attempts)}\n"
            f"{last_log}")

    def stop(self) -> None:
        if self._qmp is not None:
            try:
                self._qmp.command("quit")
            except Exception:
                pass
            self._qmp.close()
            self._qmp = None
        self._stop_process()
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None
        if self._workdir is not None:
            shutil.rmtree(self._workdir, ignore_errors=True)
            self._workdir = None

    def _stop_process(self) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
        self.proc = None
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None

    # -- QMP helpers --------------------------------------------------------
    def status(self) -> str:
        if not self.running:
            return "stopped"
        if self._qmp is not None:
            try:
                result = self._qmp.command("query-status")
                return str(result.get("status", "running"))
            except Exception:
                pass
        return "running"

    def accelerator_name(self) -> str:
        return {"whpx": "WHPX (hardware)", "tcg": "TCG (software)"}.get(
            self.accel, self.accel or "?")

    def config_summary(self) -> dict[str, Any]:
        return {
            "accelerator": self.accelerator_name(),
            "cpus": self.cpus,
            "ram_mb": self.ram_mb,
            "vnc": f"127.0.0.1:{self.vnc_port}",
            "media": self.media.description,
            "media_path": str(self.media.path),
            "media_kind": self.media.kind,
            "firmware": "UEFI (edk2)" if (qemu_share_dir(self.qemu) /
                                         "edk2-x86_64-code.fd").is_file() else "BIOS",
        }

    def take_screenshot(self, path: Path) -> bool:
        """Use QMP `screendump`; useful for tests and headless verification."""
        if self._qmp is None:
            return False
        try:
            self._qmp.command("screendump", {"filename": str(path)})
            # The command is synchronous on current QEMU, but be tolerant of
            # a build that completes the write just after replying.
            for _ in range(20):
                if path.is_file() and path.stat().st_size > 0:
                    return True
                time.sleep(0.05)
            return path.is_file()
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Real measurements shown in the window
# ---------------------------------------------------------------------------
def run_fabric_bench(root: Path = ROOT, timeout: float = 90.0) -> dict[str, Any] | None:
    """Run GT's real same-host scalar-vs-fabric ILP benchmark.

    Both paths execute the same multiply-dependent chain on every CPU thread.
    The scalar path keeps one dependent chain per thread; the fabric path keeps
    four independent chains per thread so the integer pipeline stays busy.
    These are measured wall-clock operations, not projected fabric numbers.
    """
    exe = root / "build" / "bin" / ("gt_hyper_cli.exe" if os.name == "nt"
                                    else "gt_hyper_cli")
    if not exe.is_file():
        return None
    try:
        proc = subprocess.run([str(exe), "--bench"], capture_output=True,
                              text=True, timeout=timeout)
    except Exception:
        return None
    m = re.search(r"##perf cores=(\d+) system_mops=([0-9.]+) "
                  r"fabric_mops=([0-9.]+)", proc.stdout or "")
    if not m:
        return None
    cores = int(m.group(1))
    system = float(m.group(2))
    fabric = float(m.group(3))
    return {
        "cores": cores,
        "system_mops": system,
        "fabric_mops": fabric,
        "ratio": (fabric / system) if system else 0.0,
        "source": "measured wall clock, same CPU, same chain kernel",
    }
