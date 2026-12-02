"""General-Transistor - command line interface."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .capi import (AUTO_MODES, DEFAULT_PARAMS, VM_ABIS, VM_ISAS, WORKLOADS,
                   Engine, apply_auto_specs, auto_specs, build, find_library,
                   probe_system)
from .display import plot_png, render_ansi, snapshot_png, summary_lines
from .trace import encode as encode_trace

BANNER = r"""
  ____                      _    _____                    _
 / ___| ___ _ __   ___ _ __| |  |_   _| __ __ _ _ __  ___(_)___  ___
| |  _ / _ \ '_ \ / _ \ '__| |    | || '__/ _` | '_ \/ __| / __|/ _ \
| |_| |  __/ | | |  __/ |  | |    | || | | (_| | | | \__ \ \__ \  __/
 \____|\___|_| |_|\___|_|  |_|    |_||_|  \__,_|_| |_|___/_|___/\___|
        quadrillions of transistors, one fabric - ESS KS Life Tech
"""


# physical packages: the same die under different operating conditions
SCENARIOS: dict[str, dict[str, Any]] = {
    "wafer": {},
    "datacenter": {"temp_ambient_c": 15.0, "cooling_w_cm2": 220.0,
                   "power_budget_w": 32.0e6, "clock_ghz": 5.6, "workload": "super"},
    "robot": {"temp_ambient_c": 46.0, "cooling_w_cm2": 70.0,
              "power_budget_w": 6.0e6, "clock_ghz": 2.4, "workload": "robot"},
    "space": {"temp_ambient_c": -20.0, "cooling_w_cm2": 25.0,
              "power_budget_w": 2.0e6, "clock_ghz": 2.0,
              "neutron_flux_cm2_h": 1500.0, "workload": "super"},
    # a fanless box cannot feed a wafer, so the edge part is a 2^36 slice of
    # the same lattice: 68.7G transistors on 2.15 cm2 under a small cold plate
    "edge": {"temp_ambient_c": 35.0, "cooling_w_cm2": 150.0,
             "power_budget_w": 140.0, "clock_ghz": 1.8, "workload": "ai",
             "total_transistors": 1 << 36},
}

PATTERN_KINDS = ("wave", "diffusion", "graph", "tensor", "cellular", "fft")

SWEEP_PARAMS = {
    "cooling": "cooling_w_cm2",
    "power": "power_budget_w",
    "clock": "clock_ghz",
    "ambient": "temp_ambient_c",
    "utilization": "utilization",
    "wire": "wire_energy_frac",
    "droop": "pdn_droop_frac",
    "flux": "neutron_flux_cm2_h",
    "demand": "demand",
    "turbo": "turbo_frac",
}


def _parse_shares(text: str) -> tuple[float, float, float]:
    parts = [float(v) for v in str(text).replace(" ", "").split(",")]
    if len(parts) != 3:
        raise ValueError("--shares needs three values, e.g. 0.5,0.25,0.25")
    return parts[0], parts[1], parts[2]


# ---------------------------------------------------------------------------
_NUMBER_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*(?:\^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?))?"
    r"\s*(.*?)\s*$"
)

_UNIT_SCALE = {
    "": 1.0, "tr": 1.0, "trs": 1.0, "transistor": 1.0, "transistors": 1.0,
    "k": 1e3, "thousand": 1e3,
    "m": 1e6, "million": 1e6,
    "b": 1e9, "billion": 1e9,
    "g": 1e9,
    "t": 1e12, "trillion": 1e12,
    "p": 1e15, "quadrillion": 1e15,
    "e": 1e18, "quintillion": 1e18,
    "w": 1.0, "watt": 1.0, "watts": 1.0,
    "kw": 1e3, "mw": 1e6, "gw": 1e9, "tw": 1e12,
    "w/cm2": 1.0, "wcm2": 1.0, "w/cm^2": 1.0,
    "hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "thz": 1e12,
    "s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12,
    "v": 1.0, "mv": 1e-3, "kv": 1e3,
    "c": 1.0, "degc": 1.0,
    "/cm2": 1.0, "/cm2/h": 1.0, "/cm2/s": 1.0,
}


def _parse_number(text: str) -> tuple[float, str]:
    t = str(text).strip().replace("_", "").replace(" ", "")
    t = t.replace("²", "2").replace("μ", "u").replace("µ", "u")
    match = _NUMBER_RE.match(t)
    if not match:
        raise ValueError(f"cannot parse number: {text!r}")
    value = float(match.group(1))
    if match.group(2) is not None:
        value = value ** float(match.group(2))
    unit = (match.group(3) or "").lower().replace("^", "")
    return value, unit


def num(text: str) -> float:
    """Parse '4.5e15', '2^52', '12MW', '120W/cm2', '4.2GHz' style numbers.

    Unit-bearing values are converted to SI base units (watts, hertz, seconds),
    so callers that use a display unit must convert explicitly.  The clock
    option does this through :func:`_num_clock`.
    """
    value, unit = _parse_number(text)
    if unit not in _UNIT_SCALE:
        raise ValueError(f"unknown unit {unit!r} in {text!r}")
    return value * _UNIT_SCALE[unit]


def _num_clock(text: str) -> float:
    """Parse a clock value, accepting either GHz or an explicit frequency unit."""
    value, unit = _parse_number(text)
    if unit == "":
        return value  # the CLI's clock field is already in GHz
    if unit == "ghz":
        return value
    if unit.endswith("hz") or unit in ("k", "m", "g", "t"):
        return num(text) / 1e9
    raise ValueError(f"unknown clock unit {unit!r} in {text!r}")


def _engine_params(args: argparse.Namespace) -> dict[str, Any]:
    p: dict[str, Any] = {}
    scenario = getattr(args, "scenario", None)
    if scenario and scenario in SCENARIOS:
        p.update(SCENARIOS[scenario])
    # Host-derived settings are the default.  Only the fields the host actually
    # bounds are touched, and every explicit flag below overrides them.
    auto_mode = getattr(args, "auto_spec", "auto")
    if auto_mode and auto_mode != "off":
        apply_auto_specs(p, auto_mode)
    if getattr(args, "multi", False):
        p["multi_tenant"] = 1
    if getattr(args, "shares", None):
        a, b, c = _parse_shares(args.shares)
        p["share_ai"], p["share_robot"], p["share_super"] = a, b, c
    if getattr(args, "slo", None):
        a, b, c = _parse_shares(args.slo)
        p["slo_ai"], p["slo_robot"], p["slo_super"] = a, b, c
    if getattr(args, "turbo", None) is not None:
        p["turbo_frac"] = float(args.turbo)
    if getattr(args, "flux", None) is not None:
        p["neutron_flux_cm2_h"] = num(args.flux)
    if getattr(args, "droop", None) is not None:
        p["pdn_droop_frac"] = float(args.droop)
    if getattr(args, "wire", None) is not None:
        p["wire_energy_frac"] = float(args.wire)
    if getattr(args, "workload", None):
        p["workload"] = args.workload
    if getattr(args, "pattern", None):
        p["pattern"] = PATTERN_KINDS.index(args.pattern)
    if getattr(args, "pattern_size", None) is not None:
        p["pattern_size"] = int(args.pattern_size)
    if getattr(args, "cores", None) is not None:
        p["cores"] = int(args.cores)
    if getattr(args, "mem_bw", None) is not None:
        p["mem_bw_gbs"] = float(args.mem_bw)
    if getattr(args, "noc_bw", None) is not None:
        p["noc_bw_gbs"] = float(args.noc_bw)
    if getattr(args, "latency", None) is not None:
        p["mem_latency_ns"] = float(args.latency)
    if getattr(args, "ipc", None) is not None:
        p["ipc"] = float(args.ipc)
    if getattr(args, "transistors", None):
        p["total_transistors"] = int(num(args.transistors))
    if getattr(args, "power", None):
        p["power_budget_w"] = num(args.power)
    if getattr(args, "cooling", None):
        p["cooling_w_cm2"] = num(args.cooling)
    if getattr(args, "clock", None):
        p["clock_ghz"] = _num_clock(args.clock)
    if getattr(args, "ambient", None):
        p["temp_ambient_c"] = num(args.ambient)
    if getattr(args, "tiles", None):
        p["exact_tiles"] = int(args.tiles)
    if getattr(args, "seed", None) is not None:
        p["seed"] = int(args.seed)
    if getattr(args, "demand", None):
        p["demand"] = float(args.demand)
    vm_isa = getattr(args, "vm_isa", None)
    if vm_isa:
        p["vm_isa"] = VM_ISAS[vm_isa]
    vm_abi = getattr(args, "vm_abi", None)
    if vm_abi:
        p["vm_abi"] = VM_ABIS[vm_abi]
    if getattr(args, "vm_ram", None) is not None:
        p["vm_ram_bytes"] = int(args.vm_ram) << 20
    if getattr(args, "vm_ipc", None) is not None:
        p["vm_ipc"] = float(args.vm_ipc)
    if getattr(args, "vm_max_inst", None) is not None:
        p["vm_max_inst"] = int(args.vm_max_inst)
    vm_console = getattr(args, "vm_console", None)
    if vm_console is not None:
        p["vm_console"] = int(bool(vm_console))
    return p


def _make(args: argparse.Namespace):
    params = _engine_params(args)
    mode = getattr(args, "engine", "auto")
    if mode in ("reference", "python"):
        from .reference import ReferenceEngine

        return ReferenceEngine(**params), "reference"
    try:
        return Engine(**params), "native"
    except ValueError:
        raise  # invalid parameters should be reported, not silently replaced
    except Exception as exc:
        if mode == "native":
            raise
        print(f"[gt] native core unavailable ({exc})", file=sys.stderr)
        print("[gt] falling back to the reduced fidelity reference engine",
              file=sys.stderr)
        from .reference import ReferenceEngine

        return ReferenceEngine(**params), "reference"


# ---------------------------------------------------------------------------
def _draw(engine, metrics: dict[str, Any], term_cols: int, term_rows: int) -> str:
    cols = max(40, min(term_cols - 1, 100))
    rows = max(12, min(term_rows - 13, 34))
    art = render_ansi(engine.frame(), engine.width, engine.height, cols, rows)
    panel = summary_lines(metrics)
    return art + "\n" + "\x1b[0m" + "\n".join(panel[:10])


def cmd_run(args: argparse.Namespace) -> int:
    engine, kind = _make(args)
    term = shutil.get_terminal_size((100, 42))
    interactive = args.display == "tui" and sys.stdout.isatty()
    interval = 0.0 if args.fps <= 0 else 1.0 / args.fps
    record_dir = Path(args.record) if args.record else None
    if record_dir:
        record_dir.mkdir(parents=True, exist_ok=True)
    faults: dict[int, list[int]] = {}
    for spec in getattr(args, "fault", None) or []:
        sector, _, frame = str(spec).partition(":")
        faults.setdefault(int(frame or 0), []).append(int(sector))
    history: list[tuple[list[float], list[float]]] = []
    jsonl = open(args.json, "w", encoding="utf-8") if args.json else None
    if interactive:
        sys.stdout.write("\x1b[2J\x1b[?25l")

    frames = args.frames if args.frames > 0 else 10**9
    metrics: dict[str, Any] = {}
    started = time.time()
    last_png = None
    try:
        for i in range(frames):
            for sector in faults.get(i, ()):
                engine.kill_sector(sector, True)
                print(f"[gt] frame {i}: sector {sector} hard faulted")
            engine.step()
            if getattr(args, "trace", None):
                st = engine.state()
                history.append((st["duty"], st["temp"]))
            if i % max(1, args.sample) == 0 or i == frames - 1:
                metrics = engine.metrics()
                if jsonl:
                    jsonl.write(json.dumps(metrics) + "\n")
                    jsonl.flush()
            if interactive:
                sys.stdout.write("\x1b[H" + _draw(engine, metrics, term.columns,
                                                  term.lines) + "\x1b[J")
                sys.stdout.flush()
            elif args.display == "plain" and i % max(1, args.sample) == 0:
                print(f"frame {metrics.get('frame'):5d}  "
                      f"power {metrics.get('power', {}).get('total_w', 0) / 1e6:7.3f} MW  "
                      f"temp {metrics.get('thermal', {}).get('max_c', 0):5.1f} C  "
                      f"clock {metrics.get('clock', {}).get('ghz', 0):.2f} GHz")
            if record_dir and i % max(1, args.record_every) == 0:
                (record_dir / f"frame_{i:05d}.png").write_bytes(
                    snapshot_png(engine.frame(), engine.width, engine.height, metrics))
            if interval:
                time.sleep(max(0.0, interval - ((time.time() - started) % interval)))
    except KeyboardInterrupt:
        print("\n[gt] interrupted")
    finally:
        if interactive:
            sys.stdout.write("\x1b[0m\x1b[?25h\n")
        if jsonl:
            jsonl.close()

    if args.png and metrics:
        Path(args.png).write_bytes(
            snapshot_png(engine.frame(), engine.width, engine.height, metrics))
        print(f"[gt] snapshot written to {args.png}")
    if getattr(args, "trace", None) and history:
        blob = encode_trace(int(engine.params["sector_cols"]),
                            int(engine.params["sector_rows"]), history)
        Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
        Path(args.trace).write_bytes(blob)
        print(f"[gt] trace written to {args.trace} ({len(blob) / 1e6:.2f} MB, "
              f"{len(history)} frames)")
    elapsed = time.time() - started
    m = metrics or engine.metrics()
    print()
    print(f"engine      : {kind}")
    for line in summary_lines(m):
        print(line)
    print(f"wall clock  : {elapsed:.2f} s ({m.get('frame', 0) / max(1e-9, elapsed):.2f} frames/s)")
    console = getattr(engine, "console", None)
    if callable(console):
        guest = console()
        if guest.strip():
            print("\nguest console:")
            print(guest.rstrip())
    engine.close()
    return 0


# ---------------------------------------------------------------------------
def cmd_align(args: argparse.Namespace) -> int:
    """Prove the alignment contract: integer lattice, zero skew, bit exactness."""
    params = _engine_params(args)
    frames = args.frames
    runs = []
    for _ in range(args.runs):
        engine, kind = _make(args)
        for _ in range(frames):
            engine.step()
        runs.append((engine.state_hash(), engine.metrics()))
        engine.close()

    hashes = [h for h, _ in runs]
    same = len(set(hashes)) == 1
    m = runs[0][1]
    total = m["fabric"]["total_transistors"]
    sectors = m["fabric"]["sectors"]
    stride = m["fabric"]["sector_stride"]
    rem = m["fabric"]["lattice_remainder"]

    print(f"engine            : {kind}")
    print(f"fabric            : {total:,} transistors")
    print(f"lattice           : 2^{round(math.log2(total))} "
          f"({'power of two' if total & (total - 1) == 0 else 'NOT a power of two'})")
    print(f"sector stride     : {stride:,} transistors per sector")
    print(f"sector remainder  : {rem} {'(exact)' if rem == 0 else '(MISALIGNED)'}")
    tiles_per_sector = stride // 1024
    print(f"tile divisibility : {stride:,} / 1024 = {tiles_per_sector:,} "
          f"({'exact' if stride % 1024 == 0 else 'remainder ' + str(stride % 1024)})")
    print(f"clock skew        : {m['alignment']['skew_cycles']} cycles (ideal)")
    print(f"timing failures   : {m['device']['timing_failures']} of "
          f"{m['device']['evaluations']:,} device evaluations")
    print(f"runs              : {len(hashes)} x {frames} frames")
    for i, h in enumerate(hashes):
        print(f"  run {i} state hash : 0x{h:016x}")
    ok = same and rem == 0 and total & (total - 1) == 0
    print()
    if ok:
        print("PERFECT ALIGNMENT: every run is bit exact and the fabric tiles "
              "the 2^n lattice with zero remainder.")
        return 0
    print("ALIGNMENT VIOLATION: see the values above.")
    return 1


# ---------------------------------------------------------------------------
def cmd_serve(args: argparse.Namespace) -> int:
    from .server import run_server

    return run_server(args, _make(args))


# ---------------------------------------------------------------------------
def cmd_boot(args: argparse.Namespace) -> int:
    from .autoboot import run_boot

    return run_boot(args)


# ---------------------------------------------------------------------------
def cmd_gui(args: argparse.Namespace) -> int:
    from .gui import run_gui

    if getattr(args, "popos", False) or (
            getattr(args, "usb", False)
            and not getattr(args, "emulator_demo", False)):
        # Real guest: no fabric engine is created here.  QEMU owns the guest
        # CPU/RAM; the window decodes its live framebuffer.
        return run_gui(args)
    if getattr(args, "usb", False) and getattr(args, "workload", None) == "ai":
        args.workload = "pop-os"
    return run_gui(args, _make(args))


# ---------------------------------------------------------------------------
def cmd_qemu_install(args: argparse.Namespace) -> int:
    from .poposvm import install_qemu

    dest = Path(args.dest).expanduser() if args.dest else None
    exe = install_qemu(dest, progress=lambda msg: print(f"[gt] {msg}", flush=True))
    print(f"[gt] QEMU ready: {exe}")
    return 0


# ---------------------------------------------------------------------------
def cmd_usb_read(args: argparse.Namespace) -> int:
    """Raw-read a physical USB stick and parse its real ISO 9660 media.

    Raw PhysicalDrive reads need Administrator access. On Windows, request UAC
    elevation for this command only when the initial read is denied. It writes
    reports/usb_media.json and reports/usb_head.bin for `gt gui --usb`.
    """
    from . import usbmedia

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    error_path = out / "usb_read_error.txt"
    try:
        error_path.unlink()
    except FileNotFoundError:
        pass
    try:
        media = usbmedia.read_media(args.drive)
        head_path = out / "usb_head.bin"
        print("[gt] Streaming a read-only USB capture to " + str(head_path),
              flush=True)
        captured_bytes = usbmedia.copy_drive_prefix(
            args.drive, head_path, int(args.head_mb) << 20)
    except usbmedia.DriveAccessError as exc:
        if args._elevated_run:
            error_path.write_text(str(exc), encoding="utf-8")
        if (exc.winerror == 5 and not args._elevated_run and
                not usbmedia.is_elevated()):
            print("[gt] Requesting Administrator access for this read-only USB scan.",
                  file=sys.stderr, flush=True)
            elevated_args = [
                "usb-read", "--drive", str(args.drive),
                "--head-mb", str(args.head_mb), "--out", str(out),
                "--_elevated-run",
            ]
            error_path.write_text(
                "Elevated process started but did not reach the USB scan handler.",
                encoding="utf-8")
            try:
                exit_code = usbmedia.run_cli_elevated(elevated_args)
            except OSError as elevation_error:
                print(f"[gt] could not request UAC elevation: {elevation_error}",
                      file=sys.stderr)
                return 1
            if exit_code is None:
                print("[gt] Administrator access was not granted; USB scan cancelled.",
                      file=sys.stderr)
                return 1
            if exit_code != 0 and error_path.is_file():
                print("[gt] elevated scan failed: " +
                      error_path.read_text(encoding="utf-8"), file=sys.stderr)
            return exit_code
        print(f"[gt] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
        error_path.write_text(detail, encoding="utf-8")
        print(f"[gt] USB capture failed: {detail}", file=sys.stderr)
        return 1
    media["captured_bytes"] = captured_bytes
    (out / "usb_media.json").write_text(json.dumps(media, indent=2),
                                        encoding="utf-8")

    print(f"engine      : usb-read drive {args.drive}")
    print(f"device      : {media.get('drive_path')}")
    print(f"capacity    : {media.get('total_bytes', 0) / (1 << 30):.2f} GiB")
    print(f"iso9660     : {media.get('iso9660')}")
    print(f"vol label   : {media.get('volume_label')}")
    print(f".disk/info  : {media.get('dotdisk_info')}")
    print(f"kernel      : {media.get('kernel')}")
    print(f"root files  : "
          f"{', '.join(f['name'] for f in (media.get('root_files') or [])[:12])}")
    print(f"head written: {captured_bytes} bytes to {head_path}")
    print(f"media json  : {out / 'usb_media.json'}")
    if not media.get("iso9660"):
        print("[gt] warning: no CD001 Primary Volume Descriptor found on this disk")
    return 0


# ---------------------------------------------------------------------------
def cmd_report(args: argparse.Namespace) -> int:
    engine, kind = _make(args)
    for _ in range(args.frames):
        engine.step()
    m = engine.metrics()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    png = out.with_suffix(".png")
    png.write_bytes(snapshot_png(engine.frame(), engine.width, engine.height, m))
    lines = [
        f"# General-Transistor report - {m['workload']} workload",
        "",
        f"* engine: `{kind}`",
        f"* frames: {m['frame']} ({m['sim_time_s'] * 1e3:.2f} ms simulated)",
        f"* state hash: `{m['alignment']['state_hash']}`",
        "",
        "## Fabric",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| transistors | {m['fabric']['total_transistors']:,} |",
        f"| active transistors | {m['fabric']['active_transistors']:,} "
        f"({m['fabric']['active_fraction'] * 100:.4f}%) |",
        f"| sector stride | {m['fabric']['sector_stride']:,} |",
        f"| lattice remainder | {m['fabric']['lattice_remainder']} |",
        f"| silicon area | {m['fabric']['area_cm2']:,.0f} cm2 |",
        f"| switches / frame | {m['fabric']['switches_per_frame']:.4g} |",
        "",
        "## Power, thermal, clock",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| power | {m['power']['total_w'] / 1e6:.3f} MW "
        f"({m['power']['dynamic_w'] / 1e6:.3f} dyn + {m['power']['leakage_w'] / 1e6:.3f} leak) |",
        f"| power density | {m['power']['density_w_cm2']:.2f} W/cm2 |",
        f"| temperature | {m['thermal']['max_c']:.1f} C max / {m['thermal']['avg_c']:.1f} C avg |",
        f"| clock | {m['clock']['ghz']:.3f} GHz @ {m['clock']['vdd_v']:.3f} V |",
        f"| throttle | {m['clock']['throttle'] * 100:.1f}% of nominal |",
        "",
        "## Device slice",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| devices modelled | {m['device']['exact_devices']:,} |",
        f"| evaluations / frame | {m['device']['evaluations']:,} |",
        f"| Ion | {m['device']['mean_ion_ua']:.2f} uA |",
        f"| Ioff | {m['device']['mean_ioff_na']:.3f} nA |",
        f"| gate delay | {m['device']['mean_delay_ps']:.2f} ps |",
        f"| switching energy | {m['device']['e_switch_aj']:.1f} aJ |",
        "",
        "## Throughput",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| MAC/s | {m['perf']['mac_s']:.4g} |",
        f"| FLOPS | {m['perf']['flops']:.4g} |",
        f"| MAC/J | {m['perf']['mac_per_j']:.4g} |",
        f"| executed MACs / frame | {m['perf']['executed_macs']:.0f} |",
        "",
    ]
    if m.get("multi_tenant"):
        lines += [
            "## Tenants",
            "",
            "| tenant | sectors | share | satisfaction | MAC/s | power | SLO misses | executed MACs |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for t in m.get("tenants", []):
            lines.append(
                f"| {t['name']} | {t['sectors']} | {t['share'] * 100:.1f}% | "
                f"{t['satisfaction'] * 100:.1f}% | {t['mac_s']:.4g} | "
                f"{t['power_w'] / 1e6:.3f} MW | {t['slo_misses']} | "
                f"{t['executed_macs']:.0f} |")
        sc = m.get("scheduler", {})
        lines += [
            "",
            f"Scheduler overload {sc.get('overload', 0):.3f}, demand "
            f"{sc.get('demand_sum_mac_s', 0):.4g} MAC/s, capacity "
            f"{sc.get('capacity_mac_s', 0):.4g} MAC/s, spare "
            f"{int(m['fabric'].get('spare_sectors', 0))} sectors.",
            "",
            "## Tenant workloads",
            "",
        ]
        for t, wd in zip(m.get("tenants", []), m.get("tenant_workload", [])):
            lines += [f"### {t['name']}", "", "| metric | value |", "| --- | --- |"]
            for key, val in wd.items():
                lines.append(f"| {key} | {val:.6g} |")
            lines.append("")
    else:
        lines += [
            "## Workload",
            "",
            "| metric | value |",
            "| --- | --- |",
        ]
        for key, val in m["workload_data"].items():
            lines.append(f"| {key} | {val:.6g} |")
        lines.append("")
    if getattr(args, "workload", None) in ("vm", "pop-os"):
        console = getattr(engine, "console", None)
        guest = console() if callable(console) else ""
        lines += [
            "## Guest console",
            "",
            "```",
            guest.rstrip() or "(no guest output)",
            "```",
            "",
        ]
    lines += [f"![snapshot]({png.name})", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[gt] report written to {out} and {png}")
    engine.close()
    return 0


# ---------------------------------------------------------------------------
def cmd_validate(args: argparse.Namespace) -> int:
    """Check the physical invariants the model claims to maintain."""
    engine, kind = _make(args)
    for _ in range(args.frames):
        engine.step()
    rep = engine.validate()
    m = engine.metrics()
    print(f"engine     : {kind}")
    print(f"frames     : {args.frames}  workload={m.get('workload')}  "
          f"power={m['power']['total_w'] / 1e6:.3f} MW  "
          f"temp={m['thermal']['max_c']:.1f} C")
    print()
    print(f"{'result':<6} {'check':<24} {'value':>12}  detail")
    for c in rep["checks"]:
        print(f"{('PASS' if c['pass'] else 'FAIL'):<6} {c['name']:<24} "
              f"{c['value']:>12.4g}  {c['detail']}")
    print()
    total = rep["passed"] + rep["failed"]
    print(f"{rep['passed']}/{total} physical invariants hold")
    engine.close()
    return 0 if rep["failed"] == 0 else 1


# ---------------------------------------------------------------------------
def _sweep_row(engine, m: dict[str, Any], x: float) -> dict[str, float]:
    return {
        "x": x,
        "power_mw": m["power"]["total_w"] / 1e6,
        "temp_c": m["thermal"]["max_c"],
        "clock_ghz": m["clock"]["ghz"],
        "mac_e": m["perf"]["mac_s"] / 1e18,
        "mac_j_t": m["perf"]["mac_per_j"] / 1e12,
        "ser": m["reliability"]["ser_per_s"],
        "droop_mv": m["clock"]["vdd_droop_v"] * 1e3,
        "fails": float(m["device"]["timing_failures"]),
        "yield_pct": m["reliability"]["chiplet_yield_pct"],
    }


def cmd_sweep(args: argparse.Namespace) -> int:
    """Run one parameter across a range and plot the response."""
    key = SWEEP_PARAMS[args.param]
    parse = _num_clock if key == "clock_ghz" else num
    lo, hi = parse(args.start), parse(args.stop)
    steps = max(2, args.steps)
    xs = [lo + (hi - lo) * i / (steps - 1) for i in range(steps)]
    rows: list[dict[str, float]] = []
    print(f"[gt] sweeping {args.param} over {lo:g}..{hi:g} ({steps} points x "
          f"{args.frames} frames)")
    for x in xs:
        params = _engine_params(args)
        params[key] = x
        try:
            engine = Engine(**params)
        except Exception as exc:
            print(f"[gt] native core unavailable ({exc})", file=sys.stderr)
            return 1
        for _ in range(args.frames):
            engine.step()
        rows.append(_sweep_row(engine, engine.metrics(), x))
        engine.close()
        r = rows[-1]
        print(f"  {args.param}={x:<10.4g} {r['mac_e']:7.2f}E MAC/s  "
              f"{r['temp_c']:5.1f} C  {r['clock_ghz']:.2f} GHz  "
              f"{r['power_mw']:6.2f} MW")

    out = Path(args.out) if args.out else Path("reports") / f"sweep_{args.param}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    png = out.with_suffix(".png")
    png.write_bytes(plot_png(
        f"{args.param} sweep", args.param,
        [r["x"] for r in rows],
        [("MAC/s (E)", [r["mac_e"] for r in rows], (90, 210, 250)),
         ("max temp (C)", [r["temp_c"] for r in rows], (240, 110, 80))]))

    head = "| " + args.param + " | power MW | max C | clock GHz | E MAC/s | T MAC/J "
    head += "| SER /s | droop mV | timing fails | yield % |"
    lines = [f"# Sweep: {args.param}", "",
             f"{steps} points, {args.frames} frames each, workload "
             f"`{args.workload}`{', multi-tenant' if getattr(args, 'multi', False) else ''}.",
             "", head, "| " + " | ".join(["---"] * 10) + " |"]
    for r in rows:
        lines.append(
            f"| {r['x']:.4g} | {r['power_mw']:.3f} | {r['temp_c']:.1f} | "
            f"{r['clock_ghz']:.3f} | {r['mac_e']:.3f} | {r['mac_j_t']:.3f} | "
            f"{r['ser']:.3f} | {r['droop_mv']:.1f} | {r['fails']:.0f} | "
            f"{r['yield_pct']:.2f} |")
    lines += ["", f"![sweep]({png.name})", ""]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[gt] sweep written to {out} and {png}")
    return 0


# ---------------------------------------------------------------------------
def cmd_build(args: argparse.Namespace) -> int:
    lib = build(Path(args.root) if args.root else None)
    print(f"[gt] native core built: {lib}")
    return 0


def _size_gib(value: float) -> str:
    return f"{value / (1 << 30):.2f} GiB"


def _size_bytes(value: float) -> str:
    if value >= 1 << 30:
        return f"{value / (1 << 30):.2f} GiB"
    if value >= 1 << 20:
        return f"{value / (1 << 20):.1f} MiB"
    if value >= 1 << 10:
        return f"{value / (1 << 10):.0f} KiB"
    return f"{value:.0f} B"


def cmd_specs(args: argparse.Namespace) -> int:
    """Probe the host and show the settings the engine would pick."""
    specs = probe_system()
    policies = {name: auto_specs(name) for name in ("safe", "auto", "max")}
    if getattr(args, "json", False):
        print(json.dumps({"system": specs, "policies": policies}, indent=2))
        return 0

    print("host system")
    print(f"  cpu       : {specs.get('cpu', 'unknown')}")
    print(f"  os / arch : {specs.get('os', '?')} / {specs.get('arch', '?')}")
    print(f"  cores     : {specs.get('physical_cores', 0)} physical, "
          f"{specs.get('logical_cores', 0)} logical")
    print(f"  memory    : {_size_gib(specs.get('total_ram_bytes', 0))} total, "
          f"{_size_gib(specs.get('available_ram_bytes', 0))} available")
    print(f"  cache     : L1 {_size_bytes(specs.get('l1_cache_bytes', 0))}, "
          f"L2 {_size_bytes(specs.get('l2_cache_bytes', 0))}, "
          f"L3 {_size_bytes(specs.get('l3_cache_bytes', 0))}")
    print(f"  page size : {specs.get('page_size', 0)} bytes")
    print()
    print(f"{'mode':<6} {'cores':>7} {'tiles':>6} {'pattern':>8} "
          f"{'guest RAM':>10} {'vm ipc':>7} {'inst/frame':>12}")
    for name in ("safe", "auto", "max"):
        a = policies[name]
        print(f"{name:<6} {a['cores']:>7} {a['exact_tiles']:>6} "
              f"{a['pattern_size']:>8} {_size_bytes(a['vm_ram_bytes']):>10} "
              f"{a['vm_ipc']:>7.1f} {a['vm_max_inst']:>12,}")
    print()
    print("Host-derived values are applied by default; --cores, --tiles,")
    print("--pattern-size, --vm-ram, --vm-ipc and --vm-max-inst override them.")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    print(BANNER)
    lib = find_library()
    print(f"package   : generaltransistor {__version__}")
    print(f"python    : {sys.version.split()[0]}")
    print(f"native    : {lib if lib else 'not built (run: gt build)'}")
    if lib:
        from . import capi

        print(f"core ver  : {capi._Lib.version()}")
    print(f"workloads : {', '.join(WORKLOADS)}")
    print(f"patterns  : {', '.join(PATTERN_KINDS)}")
    print(f"fabric    : {DEFAULT_PARAMS['total_transistors']:,} transistors "
          f"(2^{int(math.log2(DEFAULT_PARAMS['total_transistors']))})")
    return 0


# ---------------------------------------------------------------------------
def _add_common(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--workload", choices=WORKLOADS, default="ai")
    sp.add_argument("--pattern", choices=PATTERN_KINDS, default=None,
                    help="full-system kernel: wave, diffusion, graph, tensor, cellular, fft")
    sp.add_argument("--pattern-size", type=int, default=None,
                    help="pattern domain edge 8..256 (default 64)")
    sp.add_argument("--cores", type=int, default=None,
                    help="scheduling / latency parallelism (default 256)")
    sp.add_argument("--mem-bw", default=None,
                    help="aggregate memory bandwidth in GB/s (default 1e9)")
    sp.add_argument("--noc-bw", default=None,
                    help="aggregate mesh network bandwidth in GB/s (default 5e8)")
    sp.add_argument("--latency", default=None,
                    help="memory latency in ns (default 80)")
    sp.add_argument("--ipc", default=None,
                    help="MACs retired per core-cycle (default 4)")
    sp.add_argument("--transistors", default=None, help="fabric size (2^52, 4.5e15)")
    sp.add_argument("--power", default=None, help="power budget (12MW)")
    sp.add_argument("--cooling", default=None, help="cooling capacity (120 W/cm2)")
    sp.add_argument("--clock", default=None, help="clock in GHz")
    sp.add_argument("--ambient", default=None, help="ambient temperature in C")
    sp.add_argument("--tiles", default=None, help="exact device tiles per frame")
    sp.add_argument("--auto-spec", choices=("auto", "safe", "max", "off"),
                    default="auto",
                    help="host-derived settings (default auto, off = fixed defaults)")
    sp.add_argument("--vm-isa", choices=tuple(VM_ISAS), default=None,
                    help="guest ISA: x86-64, aarch64 or riscv64 (default riscv64)")
    sp.add_argument("--vm-abi", choices=tuple(VM_ABIS), default=None,
                    help="guest syscall ABI: linux or nt (default linux)")
    sp.add_argument("--vm-ram", type=int, default=None,
                    help="guest RAM in MiB (default from auto-spec)")
    sp.add_argument("--vm-ipc", type=float, default=None,
                    help="guest instructions per fabric cycle, scaled (default auto)")
    sp.add_argument("--vm-max-inst", type=int, default=None,
                    help="hard guest instruction cap per frame")
    sp.add_argument("--vm-console", dest="vm_console", action="store_true",
                    default=None, help="show the guest serial console")
    sp.add_argument("--no-vm-console", dest="vm_console", action="store_false",
                    help="hide the guest serial console")
    sp.add_argument("--seed", type=int, default=None)
    sp.add_argument("--demand", default=None, help="override workload demand 0..1")
    sp.add_argument("--scenario", choices=tuple(SCENARIOS), default="wafer",
                    help="operating package preset")
    sp.add_argument("--multi", action="store_true", help="run all three workloads at once")
    sp.add_argument("--shares", default=None, help="sector shares ai,robot,super")
    sp.add_argument("--slo", default=None, help="service targets ai,robot,super")
    sp.add_argument("--turbo", default=None, help="transient budget headroom 0..0.6")
    sp.add_argument("--flux", default=None, help="neutron flux per cm2 per hour")
    sp.add_argument("--droop", default=None, help="Vdd droop per W/cm2")
    sp.add_argument("--wire", default=None, help="wire energy share of each switch")
    sp.add_argument("--engine", choices=("auto", "native", "reference", "python"),
                    default="auto")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="gt", description=__doc__)
    ap.add_argument("--version", action="version", version=f"generaltransistor {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    run = sub.add_parser("run", help="simulate and show the virtual display")
    _add_common(run)
    run.add_argument("--frames", type=int, default=240, help="-1 for endless")
    run.add_argument("--fps", type=float, default=10.0, help="0 = uncapped")
    run.add_argument("--display", choices=("tui", "plain", "none"), default="tui")
    run.add_argument("--sample", type=int, default=1, help="metrics sampling stride")
    run.add_argument("--png", default=None, help="write a snapshot when finished")
    run.add_argument("--record", default=None, help="directory for PNG frame dumps")
    run.add_argument("--record-every", type=int, default=20)
    run.add_argument("--json", default=None, help="write metrics JSONL")
    run.add_argument("--trace", default=None, help="write a scrubbable frame trace")
    run.add_argument("--fault", action="append", default=None,
                     help="hard fault a sector at a frame, SECTOR:FRAME")
    run.set_defaults(func=cmd_run)

    srv = sub.add_parser("serve", help="serve the virtual display in a browser")
    _add_common(srv)
    srv.add_argument("--port", type=int, default=8765)
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--fps", type=float, default=8.0)
    srv.set_defaults(func=cmd_serve)

    gui = sub.add_parser("gui", help="open a native tkinter window (no browser)")
    _add_common(gui)
    gui.add_argument("--fps", type=float, default=6.0,
                     help="engine refresh rate for the window (default 6)")
    gui.add_argument("--popos", action="store_true",
                     help="boot a REAL Pop!_OS guest in QEMU and show it in the "
                     "native window (requires QEMU; use `gt qemu-install` once)")
    gui.add_argument("--popos-iso", default=None,
                     help="Pop!_OS ISO to boot (default: auto-detect a Pop!_OS ISO)")
    gui.add_argument("--popos-usb-image", default=None,
                     help="read-only raw USB capture to boot (e.g. reports/usb_head.bin)")
    gui.add_argument("--popos-ram", type=int, default=4608,
                     help="guest RAM in MiB (default 4608; the Pop!_OS live "
                     "initrd needs ~4 GiB to unpack)")
    gui.add_argument("--popos-cpus", type=int, default=4,
                     help="guest vCPUs (default 4)")
    gui.add_argument("--popos-accel", choices=("auto", "whpx", "tcg"), default="auto",
                     help="QEMU accelerator (default auto: WHPX, then TCG)")
    gui.add_argument("--qemu", default=None,
                     help="path to qemu-system-x86_64 (default: auto-detect)")
    gui.add_argument("--install-qemu", action="store_true",
                     help="download the official QEMU build if it is missing")
    gui.add_argument("--usb", action="store_true",
                     help="boot the Pop!_OS USB media in the live VM (implies "
                     "--popos) and show the media record from `gt usb-read`")
    gui.add_argument("--emulator-demo", action="store_true",
                     help="show the fabric/emulator console demo instead of the "
                     "real guest (the window labels it as a test program)")
    gui.add_argument("--usb-meta", default=None,
                     help="path to usb_media.json (default reports/usb_media.json)")
    gui.add_argument("--usb-head", default=None,
                     help="path to usb_head.bin (default reports/usb_head.bin)")
    gui.set_defaults(func=cmd_gui)

    b = sub.add_parser(
        "boot",
        help="headless boot of the Pop!_OS USB capture with a learned "
             "configuration search and recorded evidence")
    b.add_argument("--media", default=None,
                   help="ISO or raw USB capture path (default: the verified "
                        "reports/usb_head.bin capture, then a Pop!_OS ISO)")
    b.add_argument("--usb-image", default=None,
                   help="raw read-only USB capture to boot")
    b.add_argument("--iso", default=None, help="Pop!_OS ISO to boot")
    b.add_argument("--trials", type=int, default=1,
                   help="maximum configurations to try (stops at first success)")
    b.add_argument("--timeout", type=float, default=420.0,
                   help="seconds allowed per boot attempt (default 420)")
    b.add_argument("--accel", choices=("auto", "whpx", "tcg"), default="auto")
    b.add_argument("--cpus", default=None,
                   help="comma-separated vCPU candidates (default: host-derived)")
    b.add_argument("--rams", default=None,
                   help="comma-separated guest RAM candidates in MiB")
    b.add_argument("--seed", type=int, default=20261124,
                   help="deterministic policy seed")
    b.add_argument("--state", default=None,
                   help="policy state JSON (default reports/boot_autotune.json)")
    b.add_argument("--logs", default=None,
                   help="directory for per-trial guest/QEMU logs")
    b.add_argument("--screenshots", default=None,
                   help="directory for framebuffer evidence")
    b.add_argument("--report", default=None,
                   help="JSON report path (default reports/boot_report.json)")
    b.add_argument("--qemu", default=None,
                   help="path to qemu-system-x86_64 (default: auto-detect)")
    b.add_argument("--install-qemu", action="store_true",
                   help="download the official QEMU build if it is missing")
    b.add_argument("--dry-run", action="store_true",
                   help="print media detection and the ranked candidates only")
    b.add_argument("--keep-going", action="store_true",
                   help="run all trials even after a successful boot")
    b.add_argument("--no-screenshot", action="store_true",
                   help="disable VNC framebuffer evidence (logs only)")
    b.add_argument("--reset", action="store_true",
                   help="discard the learned policy state before this run")
    b.set_defaults(func=cmd_boot)

    qi = sub.add_parser(
        "qemu-install",
        help="install the official QEMU build used by `gt gui --popos`")
    qi.add_argument("--dest", default=None,
                    help="install directory (default LocalAppData/General-Transistor/qemu)")
    qi.set_defaults(func=cmd_qemu_install)

    ur = sub.add_parser("usb-read",
                        help="raw-read a USB stick and parse its real ISO 9660 media "
                        "(requests UAC elevation on Windows when needed)")
    ur.add_argument("--drive", type=int, required=True,
                    help="physical drive index N in \\\\.\\PhysicalDriveN (e.g. 2)")
    ur.add_argument("--head-mb", type=int, default=8,
                    help="MiB of real head sectors to capture (default 8)")
    ur.add_argument("--out", default="reports",
                    help="output directory for usb_media.json and usb_head.bin")
    ur.add_argument("--_elevated-run", action="store_true",
                    help=argparse.SUPPRESS)
    ur.set_defaults(func=cmd_usb_read)

    al = sub.add_parser("align", help="verify the perfect alignment contract")
    _add_common(al)
    al.add_argument("--frames", type=int, default=60)
    al.add_argument("--runs", type=int, default=3)
    al.set_defaults(func=cmd_align)

    rep = sub.add_parser("report", help="run a batch and write a markdown report")
    _add_common(rep)
    rep.add_argument("--frames", type=int, default=240)
    rep.add_argument("--out", default="reports/report.md")
    rep.set_defaults(func=cmd_report)

    val = sub.add_parser("validate", help="check the physical invariants")
    _add_common(val)
    val.add_argument("--frames", type=int, default=180)
    val.set_defaults(func=cmd_validate)

    sw = sub.add_parser("sweep", help="sweep one parameter and plot the response")
    _add_common(sw)
    sw.add_argument("--param", choices=sorted(SWEEP_PARAMS), default="cooling")
    sw.add_argument("--from", dest="start", default="40")
    sw.add_argument("--to", dest="stop", default="240")
    sw.add_argument("--steps", type=int, default=6)
    sw.add_argument("--frames", type=int, default=120)
    sw.add_argument("--out", default=None)
    sw.set_defaults(func=cmd_sweep)

    b = sub.add_parser("build", help="compile the native core")
    b.add_argument("--root", default=None)
    b.set_defaults(func=cmd_build)

    i = sub.add_parser("info", help="show build and version information")
    i.set_defaults(func=cmd_info)

    sp = sub.add_parser("specs", help="probe the host and show automatic settings")
    sp.add_argument("--json", action="store_true", help="machine readable output")
    sp.set_defaults(func=cmd_specs)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "cmd", None):
        print(BANNER)
        ap.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"[gt] error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
