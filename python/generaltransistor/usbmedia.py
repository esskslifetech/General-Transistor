"""General-Transistor - read the real Pop!_OS install media from a USB stick.

This ingests *physical* bytes from a raw disk (``\\\\.\\PhysicalDriveN``) and
parses the ISO 9660 / El Torito layout of a hybrid ISO image, so the volume
label, ``.disk/info`` and kernel name come from the actual stick rather than a
hard-coded string.  Raw physical-drive access on Windows requires elevation.
The ``gt usb-read`` command requests a one-time UAC grant when needed; the GUI
can then run as a normal user.

Nothing here boots the OS.  It only reads media bytes.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import struct
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

_SECTOR = 512
_IOCTL_DISK_GET_LENGTH_INFO = 0x0007405C  # CTL_CODE(7,0x17,BUFFERED,READ_ACCESS)
_IOCTL_DISK_GET_DRIVE_GEOMETRY = 0x00070000
_DISK_LENGTH_INFO_SIZE = 8

_GENERIC_READ = 0x80000000
_FILE_SHARE_READ_WRITE = 0x00000003
_OPEN_EXISTING = 3


class _DiskGeometry(ctypes.Structure):
    _fields_ = [
        ("Cylinders", ctypes.c_int64),
        ("MediaType", ctypes.c_int32),      # enumMediaType - must not be omitted
        ("TracksPerCylinder", wintypes.DWORD),
        ("SectorsPerTrack", wintypes.DWORD),
        ("BytesPerSector", wintypes.DWORD),
    ]


_K32: Any = None


def _k32() -> Any:
    """Return a configured kernel32 WinDLL (64-bit-safe prototypes).

    Raw physical-drive access needs correct HANDLE sizing; without explicit
    argtypes/restype a 64-bit handle would be truncated to 32 bits.
    """
    global _K32
    if _K32 is None:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.argtypes = [
            ctypes.c_wchar_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
        k.CreateFileW.restype = ctypes.c_void_p
        k.DeviceIoControl.argtypes = [
            ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
            ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
            ctypes.c_void_p]
        k.DeviceIoControl.restype = wintypes.BOOL
        k.SetFilePointerEx.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64),
            wintypes.DWORD]
        k.SetFilePointerEx.restype = wintypes.BOOL
        k.ReadFile.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        k.ReadFile.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        k.CloseHandle.restype = wintypes.BOOL
        _K32 = k
    return _K32


def is_elevated() -> bool:
    """True when the current process has admin (needed for raw drive reads)."""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def run_cli_elevated(argv: Sequence[str]) -> Optional[int]:
    """Relaunch the CLI through the Windows UAC consent prompt.

    Returns the elevated process exit code, or ``None`` when the user cancels
    the prompt.  The caller limits this path to the read-only USB reader.
    """
    if sys.platform != "win32":
        raise OSError("Windows UAC elevation is only available on Windows")

    class _ShellExecuteInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("fMask", wintypes.DWORD),
            ("hwnd", wintypes.HWND),
            ("lpVerb", wintypes.LPCWSTR),
            ("lpFile", wintypes.LPCWSTR),
            ("lpParameters", wintypes.LPCWSTR),
            ("lpDirectory", wintypes.LPCWSTR),
            ("nShow", ctypes.c_int),
            ("hInstApp", ctypes.c_void_p),
            ("lpIDList", ctypes.c_void_p),
            ("lpClass", wintypes.LPCWSTR),
            ("hkeyClass", ctypes.c_void_p),
            ("dwHotKey", wintypes.DWORD),
            ("hIconOrMonitor", ctypes.c_void_p),
            ("hProcess", ctypes.c_void_p),
        ]

    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(_ShellExecuteInfo)]
    shell32.ShellExecuteExW.restype = wintypes.BOOL
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.GetExitCodeProcess.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = wintypes.BOOL

    info = _ShellExecuteInfo()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = 0x00000040  # SEE_MASK_NOCLOSEPROCESS
    info.lpVerb = "runas"
    info.lpFile = sys.executable
    package_root = str(Path(__file__).resolve().parent.parent)
    bootstrap = (
        "import sys; "
        f"sys.path.insert(0, {package_root!r}); "
        "from generaltransistor.cli import main; "
        "raise SystemExit(main(sys.argv[1:]))"
    )
    info.lpParameters = subprocess.list2cmdline(
        ["-c", bootstrap, *argv])
    info.lpDirectory = str(Path.cwd())  # keep relative CLI paths anchored
    info.nShow = 1  # SW_SHOWNORMAL; keep the elevated console visible

    # The checkout launcher adds this directory to sys.path in gt.py.  The
    # elevated child starts with ``-m``, so pass that import path through the
    # inherited environment as well (also harmless for installed packages).
    old_pythonpath = os.environ.get("PYTHONPATH")
    paths = old_pythonpath.split(os.pathsep) if old_pythonpath else []
    normalized = {os.path.normcase(os.path.abspath(p)) for p in paths if p}
    if os.path.normcase(os.path.abspath(package_root)) not in normalized:
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [package_root] + ([old_pythonpath] if old_pythonpath else []))
    try:
        ctypes.set_last_error(0)
        if not shell32.ShellExecuteExW(ctypes.byref(info)):
            error = ctypes.get_last_error()
            if error == 1223:  # ERROR_CANCELLED
                return None
            raise ctypes.WinError(error)
        if not info.hProcess:
            raise OSError("Windows did not return the elevated process handle")

        try:
            wait_result = kernel32.WaitForSingleObject(info.hProcess, 0xFFFFFFFF)
            if wait_result == 0xFFFFFFFF:  # WAIT_FAILED
                raise ctypes.WinError(ctypes.get_last_error())
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code)):
                raise ctypes.WinError(ctypes.get_last_error())
            return int(code.value)
        finally:
            kernel32.CloseHandle(info.hProcess)
    finally:
        if old_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_pythonpath


class DriveAccessError(RuntimeError):
    def __init__(self, message: str, winerror: Optional[int] = None):
        super().__init__(message)
        self.winerror = winerror


def _open_drive(index: int) -> Any:
    path = "\\\\.\\PhysicalDrive{0}".format(index)
    invalid = ctypes.c_void_p(-1).value
    handle = _k32().CreateFileW(
        path, _GENERIC_READ, _FILE_SHARE_READ_WRITE, None,
        _OPEN_EXISTING, 0, None)
    if handle is None or handle == invalid:
        err = ctypes.get_last_error()
        if err == 5:  # ERROR_ACCESS_DENIED
            raise DriveAccessError(
                "access denied opening " + path + " - raw physical-drive reads "
                "require Administrator.", winerror=err)
        raise DriveAccessError("cannot open " + path + " (winerror " + str(err) + ")")
    return handle


def _drive_length(handle: Any) -> int:
    out = ctypes.c_int64(0)
    got = wintypes.DWORD(0)
    ok = _k32().DeviceIoControl(
        handle, _IOCTL_DISK_GET_LENGTH_INFO, None, 0,
        ctypes.byref(out), _DISK_LENGTH_INFO_SIZE, ctypes.byref(got), None)
    if not ok:
        raise DriveAccessError("IOCTL_DISK_GET_LENGTH_INFO failed")
    return int(out.value)


def _drive_sector_size(handle: Any) -> int:
    geo = _DiskGeometry()
    got = wintypes.DWORD(0)
    ok = _k32().DeviceIoControl(
        handle, _IOCTL_DISK_GET_DRIVE_GEOMETRY, None, 0,
        ctypes.byref(geo), ctypes.sizeof(geo), ctypes.byref(got), None)
    if ok and geo.BytesPerSector:
        return int(geo.BytesPerSector)
    return _SECTOR


def _read_at(handle: Any, offset: int, length: int) -> bytes:
    """Read an arbitrary byte range from the drive (sector-aligned internally)."""
    if length <= 0:
        return b""
    aligned_off = (offset // _SECTOR) * _SECTOR
    lead = offset - aligned_off
    total = length + lead
    total = ((total + _SECTOR - 1) // _SECTOR) * _SECTOR
    # ReadFile takes a DWORD byte count, so a single 4 GiB request wraps to
    # zero. Read in bounded sector-aligned chunks and reject short reads.
    chunk_limit = 1 << 20
    out = bytearray(total)
    done = 0
    while done < total:
        count = min(chunk_limit, total - done)
        count -= count % _SECTOR
        if count == 0:
            count = min(_SECTOR, total - done)
        buf = ctypes.create_string_buffer(count)
        if not _k32().SetFilePointerEx(handle, aligned_off + done, None, 0):
            raise DriveAccessError("SetFilePointerEx failed")
        got = wintypes.DWORD(0)
        if not _k32().ReadFile(handle, buf, count, ctypes.byref(got), None):
            raise DriveAccessError("ReadFile failed on the physical drive")
        if got.value == 0 or got.value > count or got.value % _SECTOR:
            raise DriveAccessError(
                "invalid short read from the physical drive (wanted " + str(count) +
                " bytes, received " + str(got.value) + ")")
        out[done:done + got.value] = buf.raw[:got.value]
        done += got.value
    return bytes(out[lead:lead + length])


def copy_drive_prefix(drive_index: int, output_path: Path, max_bytes: int) -> int:
    """Stream a raw-drive prefix to disk without holding the image in RAM."""
    handle = _open_drive(drive_index)
    partial = output_path.with_name(output_path.name + ".partial")
    try:
        length = min(max(0, int(max_bytes)), _drive_length(handle))
        chunk_size = 8 << 20
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with partial.open("wb") as dst:
            offset = 0
            next_report = 256 << 20
            while offset < length:
                count = min(chunk_size, length - offset)
                data = _read_at(handle, offset, count)
                if len(data) != count:
                    raise DriveAccessError("short capture while streaming the USB")
                dst.write(data)
                offset += count
                if offset >= next_report or offset == length:
                    print("[gt] USB capture: "
                          f"{offset / (1 << 30):.2f}/"
                          f"{length / (1 << 30):.2f} GiB",
                          file=sys.stderr, flush=True)
                    next_report += 256 << 20
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(partial, output_path)
        return length
    except Exception:
        try:
            partial.unlink()
        except OSError:
            pass
        raise
    finally:
        _k32().CloseHandle(handle)


# ---------------------------------------------------------------------------
# ISO 9660 helpers
# ---------------------------------------------------------------------------
def _ascii(data: bytes) -> str:
    return data.replace(b"\x00", b" ").decode("ascii", "replace").strip()


def _find_pvd(read: Callable[[int, int], bytes], span: int) -> tuple[int, bytes] | None:
    """Locate the Primary Volume Descriptor ('CD001') within ``span`` bytes."""
    step = 2048
    offset = 0
    while offset < span:
        block = read(offset, step)
        if len(block) < 7:
            break
        if block[0] == 1 and block[1:6] == b"CD001":
            return offset, block
        offset += step
    return None


def _le32(b: bytes, i: int) -> int:
    return struct.unpack("<I", b[i:i + 4])[0]


def _iter_dir_records(buf: bytes, base_read: Callable[[int, int], bytes]):
    """Yield (name, is_dir, extent_lba, size) for a directory extent."""
    pos = 0
    n = len(buf)
    while pos < n:
        ln = buf[pos]
        if ln == 0:
            # a zero length byte means the rest of this sector is padding;
            # advance to the next 2048-byte boundary and keep going
            nxt = ((pos // 2048) + 1) * 2048
            if nxt <= pos or nxt > n:
                break
            pos = nxt
            continue
        if pos + 33 > n:
            break
        extent = _le32(buf, pos + 2)
        size = _le32(buf, pos + 10)
        flags = buf[pos + 25]
        name_len = buf[pos + 32] if pos + 32 < n else 0
        raw = buf[pos + 33:pos + 33 + name_len]
        name = raw.decode("ascii", "replace")
        name = name.split(";")[0].rstrip(".")
        yield name, bool(flags & 0x02), extent, size
        pos += ln


def read_media(drive_index: int, inject_bytes: int = 8 << 20) -> dict[str, Any]:
    """Open the physical drive and parse the real Pop!_OS media layout."""
    handle = _open_drive(drive_index)
    try:
        length = _drive_length(handle)
        sector = _drive_sector_size(handle)
        read = lambda off, ln: _read_at(handle, off, min(ln, max(0, length - off)))

        scan_span = min(max(inject_bytes, 32 << 20), length)
        pvd = _find_pvd(read, scan_span)
        media: dict[str, Any] = {
            "drive_index": drive_index,
            "drive_path": "\\\\.\\PhysicalDrive{0}".format(drive_index),
            "total_bytes": length,
            "sector_size": sector,
            "ok": bool(pvd),
            "iso9660": False,
            "volume_label": None,
            "volume_space_bytes": None,
            "iso_block0": None,
            "pvd_disk_offset": None,
            "pvd_disk_lba": None,
            "root_files": [],
            "dotdisk_info": None,
            "boot_files": [],
            "kernel": None,
            "error": None if pvd else "no CD001 Primary Volume Descriptor found",
        }
        if not pvd:
            return media

        pvd_off, pvd_block = pvd
        # PVD is ISO logical block 16 (2048-byte blocks); recover the block-0 base
        iso_block0 = pvd_off - 16 * 2048
        media["iso9660"] = True
        media["iso_block0"] = iso_block0
        media["pvd_disk_offset"] = pvd_off
        media["pvd_disk_lba"] = pvd_off // sector
        media["volume_label"] = _ascii(pvd_block[40:72]) or None
        media["volume_space_bytes"] = _le32(pvd_block, 80) * 2048

        root_extent = _le32(pvd_block, 158)   # root dir record extent LBA (in PVD)
        root_size = _le32(pvd_block, 166)
        root_buf = read(iso_block0 + root_extent * 2048, min(root_size, 64 * 2048))

        root_entries = []
        subdirs: dict[str, tuple[int, int]] = {}
        for name, is_dir, extent, size in _iter_dir_records(root_buf, read):
            # ISO root dir records for "."/".." use single name bytes 0x00/0x01
            if name in (".", "..", "") or (len(name) == 1 and ord(name) < 2):
                continue
            root_entries.append({"name": name, "dir": is_dir, "size": size})
            if is_dir:
                subdirs[name.upper()] = (extent, size)

        media["root_files"] = root_entries[:48]

        def read_dir(ext: int, sz: int):
            buf = read(iso_block0 + ext * 2048, min(sz, 64 * 2048))
            return list(_iter_dir_records(buf, read))

        # .DISK/INFO -> the authentic Pop!_OS release identity string.
        # Without Rock Ridge the ".disk" dir is mangled to the 8.3 name "_DISK".
        for key in (".DISK", "_DISK"):
            if key in subdirs:
                ext, sz = subdirs[key]
                for fname, fdir, fext, fsz in read_dir(ext, sz):
                    if fname.upper() == "INFO" and not fdir:
                        raw = read(iso_block0 + fext * 2048, min(fsz, 4096))
                        media["dotdisk_info"] = _ascii(raw) or raw.decode(
                            "utf-8", "replace").strip()
                        break
                break

        # Find the real kernel image (vmlinuz*).  Pop!_OS ships it under
        # /boot, /casper (mangled CASPER*), /EFI or /isolinux depending on release.
        for key in ("BOOT", "CASPER", "CASPER_P.04_", "EFI", "ISOLINUX"):
            if key not in subdirs:
                continue
            ext, sz = subdirs[key]
            names = [n for n, d, _e, _s in read_dir(ext, sz)
                     if not (len(n) == 1 and ord(n) < 2)][:40]
            media["boot_files"].extend(names)
            for n in names:
                if "VMLINUZ" in n.upper():
                    media["kernel"] = n
                    break
            if media["kernel"]:
                break

        return media
    finally:
        _k32().CloseHandle(handle)


# ---------------------------------------------------------------------------
# PE/COFF EFI application discovery
# ---------------------------------------------------------------------------
def find_efi_apps(data: bytes) -> list[dict[str, Any]]:
    """Locate every real PE32+/AMD64 EFI application inside ``data``.

    A hybrid Pop!_OS ISO stores its ``BOOTX64.EFI`` (shim) and ``grubx64.efi``
    as ordinary PE/COFF images embedded on the media.  This scans for ``MZ``
    headers whose ``e_lfanew`` lands on a real ``PE\\0\\0`` signature with the
    AMD64 machine (0x8664) and PE32+ magic (0x020B), then reconstructs each
    image's full on-disk byte span from its section table so the caller gets
    the complete, relocatable binary -- the genuine bytes the firmware would
    load, not a stand-in.
    """
    n = len(data)

    def u16(o: int) -> int:
        return struct.unpack_from("<H", data, o)[0]

    def u32(o: int) -> int:
        return struct.unpack_from("<I", data, o)[0]

    apps: list[dict[str, Any]] = []
    i = 0
    while i < n - 0x40:
        if data[i] != 0x4D or data[i + 1] != 0x5A:  # "MZ"
            i += 1
            continue
        lfanew = u32(i + 0x3C)
        if not (0 < lfanew < 0x400) or i + lfanew + 24 > n:
            i += 1
            continue
        if u32(i + lfanew) != 0x00004550:  # "PE\\0\\0"
            i += 1
            continue
        machine = u16(i + lfanew + 4)
        nsec = u16(i + lfanew + 6)
        optsz = u16(i + lfanew + 20)
        opt = i + lfanew + 24
        if machine != 0x8664 or opt + 2 > n or u16(opt) != 0x020B:
            i += 1
            continue
        entry_rva = u32(opt + 16)
        image_base = struct.unpack_from("<Q", data, opt + 24)[0]
        size_of_image = u32(opt + 56)
        # Reconstruct the on-disk size: headers + the furthest section raw span.
        sec = opt + optsz
        max_end = 0
        sections = []
        for s in range(nsec):
            e = sec + s * 40
            if e + 40 > n:
                break
            name = data[e:e + 8].rstrip(b"\x00").decode("latin1")
            vsize = u32(e + 8)
            vaddr = u32(e + 12)
            rsize = u32(e + 16)
            rptr = u32(e + 20)
            max_end = max(max_end, rptr + rsize)
            sections.append({"name": name, "vaddr": vaddr, "vsize": vsize,
                             "raddr": rptr, "rsize": rsize})
        file_bytes = data[i:i + max_end]
        apps.append({
            "file_offset": i,
            "file_bytes": len(file_bytes),
            "bytes": file_bytes,
            "sections": len(sections),
            "section_table": sections,
            "entry_rva": entry_rva,
            "image_base": image_base,
            "size_of_image": size_of_image,
            "reloc_rva": u32(opt + 112 + 5 * 8),
            "reloc_size": u32(opt + 112 + 5 * 8 + 4),
        })
        i += max(1, max_end)
    return apps
