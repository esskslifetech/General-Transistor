"""General-Transistor - native desktop window (tkinter) presentation.

This opens a real operating-system window (no browser).  Like the web console
it is deliberately honest: the guest is a small RV64IM test program running on
the General-Transistor emulator, *not* a hosted operating system such as
Pop!_OS.  The two genuinely-real outputs shown are the guest's serial console
and the fabric's live thermal die map.
"""

from __future__ import annotations

import base64
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .display import snapshot_png

LIVE_NOTICE = (
    "A real Pop!_OS 24.04 live desktop. The pixels below are decoded from the "
    "guest's VNC framebuffer, and keyboard/mouse events are sent to the guest. "
    "The ISO or captured stick is mounted read-only and never modified. "
    "The first boot takes a few minutes and needs about 4 GiB of guest RAM. "
    "The benchmark is real work measured on this host; it is not a fabricated "
    "fabric score."
)

# Shown when the window is not executing the USB's EFI image.
DISCLAIMER = (
    "Fabric console. Pass --usb to execute the Pop!_OS stick's real "
    "BOOTX64.EFI on the General-Transistor x86-64 firmware and to measure "
    "the fabric lanes against this PC."
)

USB_BANNER = (
    "Executing the Pop!_OS 24.04 USB's real BOOTX64.EFI on the "
    "General-Transistor firmware. The text below is that image's ConOut. "
    "The die map is the live fabric. The lane counter is measured work, "
    "not a scripted score."
)


class _ConsoleApp:
    """Owns the tk window; a worker thread advances the engine off the UI thread."""

    def __init__(self, engine, kind: str, fps: float = 6.0,
                 usb: dict[str, Any] | None = None,
                 boot: "_UsbBoot | None" = None):
        import tkinter as tk  # imported here so import errors surface clearly

        self.engine = engine
        self.kind = kind
        self.fps = max(1.0, float(fps))
        self.usb = usb  # parsed real USB media info + GT block-device proof, or None
        self.boot = boot

        self._lock = threading.Lock()          # serialises engine access
        self._store = threading.Lock()          # guards _latest handoff
        self._latest: tuple[bytes, dict, str] | None = None
        self._running = True
        self._img = None                        # keep PhotoImage alive

        self.tk = tk
        self.root = tk.Tk()
        self.root.title("General-Transistor \u2014 Pop!_OS USB" if boot
                        else "General-Transistor \u2014 Emulator Console")
        self.root.configure(bg="#0c0e13")
        self.root.geometry("980x600")
        self._build()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.root.after(120, self._refresh)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---- UI construction --------------------------------------------------
    def _build(self) -> None:
        tk = self.tk
        fg, dim, edge = "#d5dbe8", "#8a91a3", "#262a36"

        head = tk.Frame(self.root, bg="#0c0e13")
        head.pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(head, text="General-Transistor \u2014 Emulator Console",
                 bg="#0c0e13", fg="#6ea8fe", font=("Segoe UI", 14, "bold")
                 ).pack(side="left")
        self.engine_lbl = tk.Label(head, text=f"engine: {self.kind}",
                                   bg="#0c0e13", fg=dim, font=("Segoe UI", 10))
        self.engine_lbl.pack(side="right")

        notice = tk.Label(self.root, text=USB_BANNER if self.boot else DISCLAIMER,
                          bg="#171320", fg="#e5c07b",
                          font=("Segoe UI", 9), wraplength=940, justify="left",
                          bd=1, relief="solid", highlightbackground=edge)
        notice.pack(fill="x", padx=14, pady=(0, 10))

        body = tk.Frame(self.root, bg="#0c0e13")
        body.pack(fill="both", expand=True, padx=14, pady=(0, 6))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        if self.usb is not None:
            body.columnconfigure(2, weight=3)
        body.rowconfigure(0, weight=1)

        # left: the live guest console (monospace text)
        left = tk.LabelFrame(body, text=" guest program stdout ", bg="#14171f",
                             fg=dim, font=("Segoe UI", 9), bd=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.console = tk.Text(left, bg="#101216", fg="#c6d0c9", bd=0,
                               font=("Consolas", 10), wrap="word", relief="flat",
                               insertbackground="#c6d0c9")
        self.console.pack(fill="both", expand=True, padx=6, pady=6)
        self.console.insert("end", "Connecting to the emulator console\u2026")
        self.console.configure(state="disabled")

        # right: fabric die map + a small metrics strip
        right = tk.Frame(body, bg="#0c0e13")
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        self.die = tk.Canvas(right, bg="#0a0c11", bd=1, highlightthickness=1,
                             highlightbackground=edge)
        self.die.grid(row=0, column=0, sticky="nsew")
        self.stats = tk.Label(right, text="", bg="#14171f", fg=fg, anchor="w",
                              font=("Consolas", 9), justify="left", bd=1,
                              relief="flat")
        self.stats.grid(row=1, column=0, sticky="ew", pady=(6, 0))

        if self.usb is not None:
            self._build_usb_panel(body, fg, dim, edge)

        tk.Label(self.root, text="General-Transistor \u00b7 Pop!_OS USB firmware "
                 "and fabric lanes" if self.boot else
                 "General-Transistor emulator window",
                 bg="#0c0e13", fg="#4c5361",
                 font=("Segoe UI", 8)).pack(fill="x", padx=14, pady=(0, 8))

    # ---- USB media panel (static; built once from real read media) --------
    def _build_usb_panel(self, body, fg, dim, edge) -> None:
        tk = self.tk
        u = self.usb or {}
        panel = tk.LabelFrame(body, text=" USB media \u2014 read from the physical stick ",
                              bg="#14171f", fg="#6ea8fe", font=("Segoe UI", 9), bd=1)
        panel.grid(row=0, column=2, sticky="nsew", padx=(8, 0))
        txt = tk.Text(panel, bg="#101216", fg=fg, bd=0, font=("Consolas", 9),
                      wrap="word", relief="flat")
        txt.pack(fill="both", expand=True, padx=6, pady=6)

        def gb(n):
            return f"{n / (1 << 30):.2f} GiB" if n else "?"

        proof = u.get("gt_block") or {}
        files = u.get("root_files") or []
        names = ", ".join(f["name"] + ("/" if f.get("dir") else "")
                          for f in files[:18]) or "(none parsed)"
        lines = [
            ("source device", u.get("drive_path", "?")),
            ("capacity", gb(u.get("total_bytes", 0))),
            ("ISO 9660 found", "yes" if u.get("iso9660") else "no"),
            ("volume label", u.get("volume_label") or "?"),
            (".disk/info", u.get("dotdisk_info") or "(not found)"),
            ("kernel (real)", u.get("kernel") or "(not found)"),
            ("root entries", names),
            ("---- fed through GT block device ----", ""),
            ("GT sectors", str(proof.get("sectors", 0)) +
             " x " + str(proof.get("sector_size", 0)) + " B"),
            ("real bytes loaded", str(proof.get("loaded_bytes", 0))),
            ("PVD readback via emulator",
             ("OK: '" + proof.get("pvd_sig", "") + "' @ LBA " +
              str(proof.get("pvd_lba", "?"))) if proof.get("pvd_ok")
             else "FAILED"),
        ]
        if u.get("error"):
            lines.append(("error", u["error"]))
        body_txt = "\n".join(f"{k:26s} {v}" for k, v in lines)
        body_txt += ("\n\nThese fields were read from the physical USB stick. "
                     "With a live boot, BOOTX64.EFI from that stick is the "
                     "program writing the console.")
        txt.insert("end", body_txt)
        txt.configure(state="disabled")

    # ---- worker thread (the only thread that touches the engine) ----------
    def _loop(self) -> None:
        period = 1.0 / self.fps
        while self._running:
            t0 = time.time()
            try:
                with self._lock:
                    self.engine.step()
                    metrics = self.engine.metrics()
                    png = snapshot_png(self.engine.frame(), self.engine.width,
                                       self.engine.height, metrics, scale=1)
                    getter = getattr(self.engine, "console", None)
                    console = getter() if callable(getter) else ""
                with self._store:
                    self._latest = (png, metrics, console)
            except Exception as exc:  # keep the window alive on a bad frame
                print(f"[gt] gui worker error: {exc}")
                self._running = False
            time.sleep(max(0.0, period - (time.time() - t0)))

    # ---- UI refresh (main thread) -----------------------------------------
    @staticmethod
    def _fmt(v: float) -> str:
        v = round(v or 0)
        for d, u in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "K")):
            if abs(v) >= d:
                return f"{v / d:.2f}{u}"
        return str(v)

    def _refresh(self) -> None:
        with self._store:
            latest = self._latest
        if latest is not None:
            png, m, console = latest
            try:
                photo = self.tk.PhotoImage(
                    data=base64.b64encode(png).decode("ascii"))
                self._img = photo  # hold a reference
                self.die.delete("all")
                self.die.create_image(0, 0, anchor="nw", image=photo)
                self.die.configure(scrollregion=(0, 0, photo.width(), photo.height()))
            except Exception:
                pass  # transient decode failure; keep last image

            fab = m.get("fabric", {})
            ck = m.get("clock", {})
            th = m.get("thermal", {})
            wd = m.get("workload_data", {})
            self.stats.configure(text=(
                f"workload: {m.get('workload', '?')}    frame: {m.get('frame', 0)}\n"
                f"guest instr: {self._fmt(wd.get('guest_instructions', 0))}"
                f"    transistors: {self._fmt(fab.get('total_transistors', 0))}\n"
                f"clock: {ck.get('ghz', 0):.2f} GHz    junction: {th.get('max_c', 0):.1f} \u00b0C"))

            self.console.configure(state="normal")
            self.console.delete("1.0", "end")
            self.console.insert("end", console.rstrip() or "(no guest output)")
            if self.boot is None:
                self.console.insert("end", "\n\n[ fabric guest \u2014 USB boot is off ]")
            self.console.configure(state="disabled")

        if self.boot is not None:
            text = self.boot.console() or "(firmware is starting BOOTX64.EFI\u2026)"
            self.console.configure(state="normal")
            self.console.delete("1.0", "end")
            self.console.insert("end", text.rstrip())
            self.console.configure(state="disabled")
            status = self.boot.status()
            if status and latest is not None:
                current = self.stats.cget("text")
                if status not in current:
                    self.stats.configure(text=current + "\n" + status)
            elif status and latest is None:
                self.stats.configure(text=status)
            # Render GOP framebuffer if available
            fb = self.boot.framebuffer()
            if fb and len(fb) == 800 * 600 * 4:
                try:
                    from PIL import Image, ImageTk
                    img = Image.frombytes("RGB", (800, 600), fb, "raw", "BGRX")
                    photo = ImageTk.PhotoImage(img)
                    self._fb_img = photo
                    self.die.delete("all")
                    self.die.create_image(0, 0, anchor="nw", image=photo)
                except Exception:
                    pass

        if self._running:
            self.root.after(200, self._refresh)

    # ---- lifecycle --------------------------------------------------------
    def _on_close(self) -> None:
        self._running = False
        if self.boot is not None:
            self.boot.stop()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        try:
            with self._lock:
                self.engine.close()
        except Exception:
            pass
        self.root.destroy()

    def mainloop(self) -> int:
        self.root.mainloop()
        return 0


def _load_usb(engine, args: Any) -> dict[str, Any] | None:
    """Read the previously ingested USB media and back the block device with it.

    Returns the panel data (real media metadata + a proof that the emulator's
    block device now serves those same bytes), or None when --usb is off.
    """
    if not getattr(args, "usb", False):
        return None
    import json
    from pathlib import Path

    reports = Path(__file__).resolve().parents[2] / "reports"
    meta_arg = getattr(args, "usb_meta", None)
    head_arg = getattr(args, "usb_head", None)
    meta_path = Path(meta_arg) if meta_arg else reports / "usb_media.json"
    head_path = Path(head_arg) if head_arg else reports / "usb_head.bin"
    if not meta_path.is_file():
        raise RuntimeError(
            f"no USB media at {meta_path}. Run `gt usb-read --drive N` first "
            "(it requests UAC elevation on Windows when needed).")
    media = json.loads(meta_path.read_text(encoding="utf-8"))

    proof: dict[str, Any] = {"sectors": engine.block_sectors(),
                             "sector_size": engine.block_sector_size(),
                             "loaded_bytes": 0, "pvd_ok": False, "pvd_sig": "",
                             "pvd_lba": media.get("pvd_disk_lba")}
    if head_path.is_file():
        # The hypervisior maps the multi-gigabyte image itself. Only the ISO
        # descriptor has to be copied into the fabric block device.
        with head_path.open("rb") as fh:
            head = fh.read(65536)
        proof["loaded_bytes"] = engine.block_load(head)
        proof["image_bytes"] = head_path.stat().st_size
        pvd_lba = media.get("pvd_disk_lba")
        if pvd_lba is not None:
            # read the PVD sector back through the emulator (whole sectors)
            ss = proof["sector_size"] or 512
            start_lba = (media.get("pvd_disk_offset", 0) // ss) if ss else pvd_lba
            nsectors = max(1, (2048 + ss - 1) // ss)
            data = engine.block_read(start_lba, nsectors)
            sig = data[1:6]
            proof["pvd_sig"] = sig.decode("ascii", "replace") if sig else ""
            proof["pvd_ok"] = sig == b"CD001"
            proof["pvd_lba"] = start_lba
    media["gt_block"] = proof
    return media


class _UsbBoot:
    """Runs gt_hyper_cli against the captured Pop!_OS stick."""

    def __init__(self, proc: subprocess.Popen, console_path: Path, status_path: Path,
                 framebuffer_path: Path | None = None):
        self.proc = proc
        self.console_path = console_path
        self.status_path = status_path
        self.framebuffer_path = framebuffer_path
        self._err = ""
        self._err_thread = threading.Thread(target=self._drain, daemon=True)
        self._err_thread.start()

    def framebuffer(self) -> bytes | None:
        if self.framebuffer_path is None:
            return None
        try:
            return self.framebuffer_path.read_bytes()
        except OSError:
            return None

    def _drain(self) -> None:
        if self.proc.stderr is None:
            return
        data = self.proc.stderr.read()
        self._err = data.decode("utf-8", "replace")

    def console(self) -> str:
        try:
            text = self.console_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        if self.proc.poll() is not None and self._err and "error" in self._err.lower():
            text += "\n" + self._err[-2000:]
        return text

    def status(self) -> str:
        try:
            line = self.status_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            line = ""
        fields = {}
        for part in line.split():
            if "=" in part:
                k, v = part.split("=", 1)
                fields[k] = v
        if not fields:
            alive = self.proc.poll() is None
            return "USB EFI boot is " + ("running" if alive else "stopped")
        system = float(fields.get("system_mops") or 0)
        fabric = float(fields.get("fabric_mops") or 0)
        ratio = (fabric / system) if system else 0
        return (f"EFI {float(fields.get('ips') or 0) / 1e6:.2f} M inst/s"
                f"   pc {fields.get('pc', '?')}   trap {fields.get('trap', '?')}\n"
                f"fabric lanes {fabric:.0f} Mop/s vs this PC's scalar path "
                f"{system:.0f} Mop/s   ({ratio:.2f}x, {fields.get('cores', '?')} cores)")

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def _start_usb_boot(root: Path) -> _UsbBoot:
    exe = root / "build" / "bin" / "gt_hyper_cli.exe"
    efi = root / "reports" / "efi_iso_bootx64.efi"
    disk = root / "reports" / "usb_head.bin"
    # Local temp, not the OneDrive checkout. Opening these files for every
    # firmware chunk from a synced folder blocks the boot.
    live_dir = Path(tempfile.gettempdir())
    console = live_dir / "gt_efi_live_console.txt"
    status = live_dir / "gt_efi_live_status.txt"
    framebuffer = live_dir / "gt_efi_live_fb.bin"
    missing = [str(p) for p in (exe, efi, disk) if not p.is_file()]
    if missing:
        raise RuntimeError("USB boot is missing: " + ", ".join(missing))
    console.write_text("", encoding="utf-8")
    status.write_text("", encoding="utf-8")
    try:
        framebuffer.unlink()
    except FileNotFoundError:
        pass
    proc = subprocess.Popen(
        [str(exe), str(efi), "--efi", "--disk", str(disk),
         "--steps", "5000000000", "--live",
         "--live-console", str(console), "--live-status", str(status),
         "--live-framebuffer", str(framebuffer)],
        cwd=str(root), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return _UsbBoot(proc, console, status, framebuffer)


class _LiveApp:
    """Native window that presents and controls the *real* QEMU guest."""

    def __init__(self, vm, rfb, args: Any, bench: dict[str, Any] | None = None):
        import tkinter as tk

        self.vm = vm
        self.rfb = rfb
        self.args = args
        self.tk = tk
        self._running = True
        self._frame_id = -1
        self._photo = None
        self._image = None
        self._geometry = (1.0, 0, 0, 1, 1)
        self._buttons = 0
        self._last_frame_t = time.monotonic()
        self._last_frame_id = 0
        self._fps = 0.0
        self._bench: dict[str, Any] | None = bench
        self._bench_running = False

        self.root = tk.Tk()
        self.root.title("General-Transistor \u2014 Pop!_OS live guest")
        self.root.configure(bg="#0c0e13")
        self.root.geometry("1360x860")
        self.root.minsize(900, 560)
        self._build()

        self.root.after(30, self._pump)
        self.root.after(250, self._status_tick)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        if bench is not None:
            self._show_bench(bench, contended=False)
        else:
            self._start_bench()

    # ---- construction ------------------------------------------------------
    def _build(self) -> None:
        tk = self.tk
        fg, dim, edge = "#d5dbe8", "#8a91a3", "#262a36"

        head = tk.Frame(self.root, bg="#0c0e13")
        head.pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(head, text="General-Transistor \u2014 Pop!_OS live guest",
                 bg="#0c0e13", fg="#6ea8fe",
                 font=("Segoe UI", 14, "bold")).pack(side="left")
        self.engine_lbl = tk.Label(
            head, text=f"{self.vm.accelerator_name()} \u00b7 "
                       f"{self.vm.cpus} vCPU \u00b7 {self.vm.ram_mb} MiB",
            bg="#0c0e13", fg=dim, font=("Segoe UI", 10))
        self.engine_lbl.pack(side="right")

        notice = tk.Label(self.root, text=LIVE_NOTICE, bg="#171320",
                          fg="#e5c07b", font=("Segoe UI", 9), wraplength=1320,
                          justify="left", bd=1, relief="solid",
                          highlightbackground=edge)
        notice.pack(fill="x", padx=14, pady=(0, 10))

        body = tk.Frame(self.root, bg="#0c0e13")
        body.pack(fill="both", expand=True, padx=14, pady=(0, 6))
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=0, minsize=340)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg="#0c0e13", bd=1, relief="solid",
                        highlightbackground=edge)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.canvas = tk.Canvas(left, bg="#000000", bd=0, highlightthickness=0,
                                takefocus=1)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<KeyPress>", self._key_down)
        self.canvas.bind("<KeyRelease>", self._key_up)
        self.canvas.bind("<Motion>", self._motion)
        self.canvas.bind("<ButtonPress-1>", lambda e: self._button(e, 1, True))
        self.canvas.bind("<ButtonRelease-1>", lambda e: self._button(e, 1, False))
        self.canvas.bind("<ButtonPress-2>", lambda e: self._button(e, 2, True))
        self.canvas.bind("<ButtonRelease-2>", lambda e: self._button(e, 2, False))
        self.canvas.bind("<ButtonPress-3>", lambda e: self._button(e, 3, True))
        self.canvas.bind("<ButtonRelease-3>", lambda e: self._button(e, 3, False))
        self.canvas.bind("<Button-4>", lambda e: self._wheel(e, 8))
        self.canvas.bind("<Button-5>", lambda e: self._wheel(e, 16))
        self.canvas.bind("<MouseWheel>", self._mousewheel)
        self.canvas.bind("<Enter>", lambda _e: self.canvas.focus_set())

        right = tk.Frame(body, bg="#0c0e13")
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        def box(title: str, row: int, height: int = 8) -> tk.Text:
            frame = tk.LabelFrame(right, text=title, bg="#14171f", fg=dim,
                                  font=("Segoe UI", 9), bd=1)
            frame.grid(row=row, column=0, sticky="ew", pady=(0, 8))
            text = tk.Text(frame, bg="#101216", fg=fg, bd=0, height=height,
                           font=("Consolas", 9), wrap="word", relief="flat")
            text.pack(fill="both", expand=True, padx=6, pady=6)
            text.configure(state="disabled")
            return text

        live = tk.LabelFrame(right, text=" live guest ", bg="#14171f", fg=dim,
                             font=("Segoe UI", 9), bd=1)
        live.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.var_state = tk.StringVar(value="starting\u2026")
        self.var_res = tk.StringVar(value="\u2014")
        self.var_fps = tk.StringVar(value="\u2014")
        self.var_uptime = tk.StringVar(value="\u2014")
        for label, var in (("state", self.var_state),
                           ("display", self.var_res),
                           ("frames", self.var_fps),
                           ("uptime", self.var_uptime)):
            row = tk.Frame(live, bg="#14171f")
            row.pack(fill="x", padx=8, pady=1)
            tk.Label(row, text=f"{label:8s}", bg="#14171f", fg=dim,
                     font=("Consolas", 9), width=9, anchor="w").pack(side="left")
            tk.Label(row, textvariable=var, bg="#14171f", fg=fg,
                     font=("Consolas", 9), anchor="w").pack(side="left")

        self.media_text = box(" media (read-only) ", 1, height=10)
        self.perf_text = box(" measured host performance ", 2, height=7)

        controls = tk.Frame(right, bg="#0c0e13")
        controls.grid(row=3, column=0, sticky="ew")
        tk.Button(controls, text="Re-run benchmark", command=self._start_bench,
                  bg="#1d2433", fg=fg, activebackground="#2b3448",
                  activeforeground=fg, bd=1, relief="flat").pack(
                      side="left", padx=(0, 6))
        tk.Button(controls, text="Reset guest", command=self._reset,
                  bg="#1d2433", fg=fg, activebackground="#2b3448",
                  activeforeground=fg, bd=1, relief="flat").pack(
                      side="left", padx=(0, 6))
        tk.Button(controls, text="Screenshot", command=self._screenshot,
                  bg="#1d2433", fg=fg, activebackground="#2b3448",
                  activeforeground=fg, bd=1, relief="flat").pack(
                      side="left", padx=(0, 6))
        tk.Button(controls, text="Fullscreen (F11)", command=self._toggle_full,
                  bg="#1d2433", fg=fg, activebackground="#2b3448",
                  activeforeground=fg, bd=1, relief="flat").pack(side="left")

        self.root.bind("<F11>", lambda _e: self._toggle_full())

        tk.Label(self.root,
                 text="Click the guest to give it the keyboard. F11 fullscreen. "
                      "Close the window to power the guest off.",
                 bg="#0c0e13", fg="#4c5361",
                 font=("Segoe UI", 8)).pack(fill="x", padx=14, pady=(0, 8))

        self._fill_media()
        self.canvas.focus_set()

    def _fill_media(self) -> None:
        media = self.vm.media
        lines = [
            f"kind       : {media.kind}",
            f"label      : {media.label or '?'}",
            f"release    : {media.release or 'Pop!_OS'}",
            f"size       : {media.size / (1 << 30):.2f} GiB",
            f"guest ram  : {self.vm.ram_mb} MiB"
            + (" (below the 4096 MiB the live initrd needs)"
               if self.vm.ram_mb < 4096 else ""),
            f"path       : {media.path}",
            f"firmware   : {'UEFI (edk2)' if 'UEFI' in self.vm.config_summary()['firmware'] else 'BIOS'}",
            f"accelerator: {self.vm.accelerator_name()}",
            "",
        ]
        try:
            import json
            from pathlib import Path as _P
            meta_path = _P(__file__).resolve().parents[2] / "reports" / "usb_media.json"
            if getattr(self.args, "usb", False) and meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                lines += [
                    "physical USB record:",
                    f"  drive    : {meta.get('drive_path', '?')}",
                    f"  capacity : {meta.get('total_bytes', 0) / (1 << 30):.2f} GiB",
                    f"  label    : {meta.get('volume_label') or '?'}",
                    f"  .disk    : {meta.get('dotdisk_info') or '?'}",
                    f"  kernel   : {meta.get('kernel') or '?'}",
                    "",
                    "The guest writes only to a temporary overlay; the ISO or",
                    "stick bytes are never modified.",
                ]
        except Exception as exc:
            lines.append(f"USB record unavailable: {exc}")
        self._set_text(self.media_text, "\n".join(lines))

    @staticmethod
    def _set_text(widget, text: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("end", text)
        widget.configure(state="disabled")

    # ---- frame pump --------------------------------------------------------
    def _pump(self) -> None:
        if not self._running:
            return
        try:
            frame_id = self.rfb.frame_id
            if frame_id != self._frame_id:
                image = self.rfb.frame()
                if image is not None:
                    self._image = image
                    self._draw()
                    self._frame_id = frame_id
                    now = time.monotonic()
                    if now - self._last_frame_t >= 1.0:
                        dt = now - self._last_frame_t
                        self._fps = (frame_id - self._last_frame_id) / dt
                        self._last_frame_t = now
                        self._last_frame_id = frame_id
            err = self.rfb.error
            if err:
                self.var_state.set(f"VNC error: {err}")
        except Exception as exc:
            self.var_state.set(f"display error: {exc}")
        self.root.after(33, self._pump)

    def _draw(self) -> None:
        from PIL import Image, ImageTk
        image = self._image
        if image is None:
            return
        cw = max(2, self.canvas.winfo_width())
        ch = max(2, self.canvas.winfo_height())
        iw, ih = image.size
        scale = min(cw / iw, ch / ih)
        dw = max(1, int(iw * scale))
        dh = max(1, int(ih * scale))
        dx = (cw - dw) // 2
        dy = (ch - dh) // 2
        self._geometry = (scale, dx, dy, dw, dh)
        shown = image if (dw, dh) == (iw, ih) else image.resize(
            (dw, dh), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(shown)
        self._photo = photo
        self.canvas.delete("all")
        self.canvas.create_image(dx, dy, anchor="nw", image=photo)

    # ---- input -------------------------------------------------------------
    def _to_guest(self, x: int, y: int) -> tuple[int, int]:
        scale, dx, dy, dw, dh = self._geometry
        if scale <= 0:
            return 0, 0
        gx = int((x - dx) / scale)
        gy = int((y - dy) / scale)
        iw, ih = self.rfb.size
        return max(0, min(gx, iw - 1)), max(0, min(gy, ih - 1))

    def _motion(self, event) -> None:
        try:
            gx, gy = self._to_guest(event.x, event.y)
            self.rfb.pointer(gx, gy, self._buttons)
        except Exception:
            pass

    def _button(self, event, button: int, down: bool) -> str:
        bit = {1: 1, 2: 2, 3: 4}.get(button, 0)
        if down:
            self._buttons |= bit
        else:
            self._buttons &= ~bit
        try:
            gx, gy = self._to_guest(event.x, event.y)
            self.rfb.pointer(gx, gy, self._buttons)
        except Exception:
            pass
        self.canvas.focus_set()
        return "break"

    def _wheel(self, event, bit: int) -> str:
        try:
            gx, gy = self._to_guest(event.x, event.y)
            self.rfb.pointer(gx, gy, self._buttons | bit)
            self.rfb.pointer(gx, gy, self._buttons)
        except Exception:
            pass
        return "break"

    def _mousewheel(self, event) -> str:
        notches = int(event.delta / 120) if event.delta else 0
        if notches == 0:
            notches = 1 if event.delta > 0 else -1
        for _ in range(min(4, abs(notches))):
            self._wheel(event, 8 if notches > 0 else 16)
        return "break"

    def _key_down(self, event) -> str:
        if event.keysym == "F11":
            self._toggle_full()
            return "break"
        from .rfb import keysym_for
        sym = keysym_for(event.keysym, event.char or "")
        if sym is not None:
            try:
                self.rfb.key(sym, True)
            except Exception:
                pass
        return "break"

    def _key_up(self, event) -> str:
        from .rfb import keysym_for
        sym = keysym_for(event.keysym, event.char or "")
        if sym is not None:
            try:
                self.rfb.key(sym, False)
            except Exception:
                pass
        return "break"

    def _toggle_full(self) -> None:
        self.root.attributes("-fullscreen",
                             not bool(self.root.attributes("-fullscreen")))

    # ---- status / benchmark ------------------------------------------------
    def _status_tick(self) -> None:
        if not self._running:
            return
        try:
            state = self.vm.status()
            self.var_state.set(f"{state} \u00b7 {self.vm.accelerator_name()}")
            w, h = self.rfb.size
            self.var_res.set(f"{w} \u00d7 {h}")
            self.var_fps.set(f"{self._fps:.1f} fps")
            up = self.vm.uptime
            self.var_uptime.set(f"{int(up // 60):02d}:{int(up % 60):02d}")
        except Exception:
            pass
        self.root.after(500, self._status_tick)

    def _start_bench(self) -> None:
        if self._bench_running:
            return
        self._bench_running = True
        self._set_text(self.perf_text,
                       "running the same-host scalar vs fabric ILP benchmark\u2026")
        threading.Thread(target=self._bench_worker, daemon=True).start()

    def _bench_worker(self) -> None:
        result = None
        error = ""
        try:
            from .poposvm import run_fabric_bench
            result = run_fabric_bench()
        except Exception as exc:
            error = str(exc)
        self._bench = result

        def apply() -> None:
            self._bench_running = False
            if result is None:
                self._set_text(
                    self.perf_text,
                    "benchmark unavailable (build gt_hyper_cli or run "
                    "`python gt.py build`)." + (f"\n{error}" if error else ""))
                return
            self._set_text(self.perf_text, (
                f"GT fabric path   : {result['fabric_mops']:9.1f} Mop/s\n"
                f"dependent scalar : {result['system_mops']:9.1f} Mop/s\n"
                f"measured speedup : {result['ratio']:9.2f}x\n"
                f"CPU threads      : {result['cores']}\n\n"
                "Same chain kernel, same host, wall-clock measurement.\n"
                "The fabric path runs four independent chains per thread;\n"
                "the scalar path runs one. This measures real instruction-\n"
                "level parallelism, not the simulated 2^52 device count."))
        self.root.after(0, apply)

    # ---- actions -----------------------------------------------------------
    def _reset(self) -> None:
        try:
            if self.vm._qmp is not None:
                self.vm._qmp.command("system_reset")
        except Exception as exc:
            self.var_state.set(f"reset failed: {exc}")

    def _screenshot(self) -> None:
        try:
            from PIL import Image
            import tempfile
            stamp = time.strftime("%Y%m%d-%H%M%S")
            out = Path(__file__).resolve().parents[2] / "reports" / f"popos_live_{stamp}.png"
            tmp = Path(tempfile.gettempdir()) / f"gt-shot-{stamp}.ppm"
            if self.vm.take_screenshot(tmp) and tmp.is_file():
                Image.open(tmp).save(out)
                tmp.unlink(missing_ok=True)
                self.var_state.set(f"screenshot: {out.name}")
        except Exception as exc:
            self.var_state.set(f"screenshot failed: {exc}")

    def _on_close(self) -> None:
        self._running = False
        try:
            self.rfb.stop()
        except Exception:
            pass
        try:
            self.vm.stop()
        except Exception:
            pass
        self.root.destroy()

    def mainloop(self) -> int:
        self.root.mainloop()
        return 0


def run_live_gui(args: Any) -> int:
    """Boot a genuine Pop!_OS guest and present it in the GT native window."""
    from .poposvm import (PopOsVM, PopOsError, find_media, find_qemu, install_qemu)
    from .rfb import RFBClient

    qemu = Path(args.qemu) if getattr(args, "qemu", None) else find_qemu()
    if qemu is None and getattr(args, "install_qemu", False):
        qemu = install_qemu(progress=print)
    if qemu is None:
        raise PopOsError(
            "qemu-system-x86_64 was not found. Run `gt qemu-install` once "
            "(or set GT_QEMU), then re-run `gt gui --popos`.")
    media = find_media(getattr(args, "popos_iso", None),
                       getattr(args, "popos_usb_image", None))
    vm = PopOsVM(
        media, qemu=qemu,
        ram_mb=getattr(args, "popos_ram", None) or 4608,
        cpus=getattr(args, "popos_cpus", None) or 4,
        accel=getattr(args, "popos_accel", None) or "auto",
    )
    print(f"[gt] Pop!_OS media : {media.description}")
    print(f"[gt] guest          : {vm.cpus} vCPU, {vm.ram_mb} MiB, "
          f"UEFI, acceleration={vm.requested_accel}")
    vm.start()
    print(f"[gt] guest running  : {vm.accelerator_name()}, VNC "
          f"127.0.0.1:{vm.vnc_port}")
    rfb = None
    try:
        last_error = ""
        for _ in range(30):
            try:
                rfb = RFBClient("127.0.0.1", vm.vnc_port)
                break
            except Exception as exc:
                last_error = str(exc)
                time.sleep(0.5)
        if rfb is None:
            raise PopOsError(f"could not connect to the guest display: {last_error}")
        rfb.start()
        print(f"[gt] guest display  : {rfb.size[0]}x{rfb.size[1]} ({rfb.name})")
        app = _LiveApp(vm, rfb, args)
        print("[gt] native window opened; the live guest is interactive.")
        return app.mainloop()
    except Exception:
        if rfb is not None:
            rfb.stop()
        vm.stop()
        raise


def run_gui(args: Any, engine_pair=None) -> int:
    if getattr(args, "popos", False) or (
            getattr(args, "usb", False)
            and not getattr(args, "emulator_demo", False)):
        return run_live_gui(args)
    if engine_pair is None:
        raise RuntimeError("the fabric window needs an engine")
    engine, kind = engine_pair
    wl = str(engine.metrics().get("workload") or "")
    usb = _load_usb(engine, args)
    boot = None
    if usb is not None:
        print(f"[gt] USB media ingested: volume label={usb.get('volume_label')!r} "
              f"kernel={usb.get('kernel')!r} "
              f"block-loaded={usb.get('gt_block', {}).get('loaded_bytes', 0)} bytes "
              f"(PVD readback {usb.get('gt_block', {}).get('pvd_ok')})")
        root = Path(__file__).resolve().parents[2]
        boot = _start_usb_boot(root)
        print("[gt] Pop!_OS USB EFI image is executing under gt_hyper_cli.")
    try:
        app = _ConsoleApp(engine, kind, fps=getattr(args, "fps", 6.0), usb=usb,
                          boot=boot)
    except Exception as exc:  # tkinter missing / no display
        if boot is not None:
            boot.stop()
        engine.close()
        raise RuntimeError(
            f"could not open the tkinter window ({exc}). "
            "Use `gt serve --workload "
            f"{wl or 'pop-os'}` for the browser console instead."
        ) from exc
    print("[gt] native window opened (General-Transistor emulator console).")
    if boot is not None:
        print("[gt] NOTE: the console is ConOut from the USB BOOTX64.EFI image.")
    else:
        print("[gt] NOTE: USB boot is off; the console is the fabric guest.")
    return app.mainloop()
