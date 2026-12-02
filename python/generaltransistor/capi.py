"""General-Transistor - ctypes bindings for the native simulation core."""

from __future__ import annotations

import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from ctypes import (POINTER, c_char_p, c_double, c_int32, c_int64, c_uint32,
                    c_uint64, c_void_p)
from pathlib import Path
from typing import Any

__all__ = ["GtParams", "GtMetrics", "GtSystemSpecs", "GtAutoSpecs", "Engine",
           "find_library", "build", "probe_system", "auto_specs",
           "apply_auto_specs", "WORKLOADS"]

WORKLOADS = ("ai", "robot", "super", "pattern", "vm", "pop-os")
WORKLOAD_IDS = {"ai": 0, "robot": 1, "super": 2, "pattern": 4, "vm": 5,
                "pop-os": 6}
AUTO_MODES = {"safe": 0, "auto": 1, "max": 2}
VM_ISAS = {"x86-64": 0, "aarch64": 1, "riscv64": 2}
VM_ABIS = {"linux": 0, "nt": 1}

_REPO_ROOT = Path(__file__).resolve().parents[2]

_PARAM_FIELDS = [
    ("total_transistors", c_uint64),
    ("sector_cols", c_int64),
    ("sector_rows", c_int64),
    ("exact_tiles", c_int64),
    ("tile_log2", c_int64),
    ("workload", c_int64),
    ("seed", c_uint64),
    ("node_nm", c_double),
    ("vdd", c_double),
    ("clock_ghz", c_double),
    ("temp_ambient_c", c_double),
    ("t_junction_max_c", c_double),
    ("t_throttle_c", c_double),
    ("density_mtr_mm2", c_double),
    ("c_eff_ff", c_double),
    ("i_off_na", c_double),
    ("vth0_mv", c_double),
    ("alpha", c_double),
    ("ss_mv_dec", c_double),
    ("tc_vt_mv_k", c_double),
    ("power_budget_w", c_double),
    ("cooling_w_cm2", c_double),
    ("cool_delta_k", c_double),
    ("gated_leak_ratio", c_double),
    ("utilization", c_double),
    ("demand", c_double),
    ("dt_sim_s", c_double),
    ("multi_tenant", c_int64),
    ("share_ai", c_double),
    ("share_robot", c_double),
    ("share_super", c_double),
    ("slo_ai", c_double),
    ("slo_robot", c_double),
    ("slo_super", c_double),
    ("wire_energy_frac", c_double),
    ("wire_delay_frac", c_double),
    ("pdn_droop_frac", c_double),
    ("turbo_frac", c_double),
    ("qcrit_fc", c_double),
    ("neutron_flux_cm2_h", c_double),
    ("ser_sensitive_frac", c_double),
    ("defect_d0_cm2", c_double),
    ("chiplet_area_cm2", c_double),
    ("chiplet_cols", c_int64),
    ("chiplet_rows", c_int64),
    ("remote_link_penalty", c_double),
    ("pattern", c_int64),
    ("pattern_size", c_int64),
    ("cores", c_int64),
    ("mem_bw_gbs", c_double),
    ("noc_bw_gbs", c_double),
    ("mem_latency_ns", c_double),
    ("ipc", c_double),
    ("vm_isa", c_int64),
    ("vm_abi", c_int64),
    ("vm_ram_bytes", c_uint64),
    ("vm_ipc", c_double),
    ("vm_max_inst", c_uint64),
    ("vm_console", c_int64),
]

_SYSTEM_FIELDS = [
    ("logical_cores", c_int64),
    ("physical_cores", c_int64),
    ("total_ram_bytes", c_uint64),
    ("available_ram_bytes", c_uint64),
    ("page_size", c_uint64),
    ("l1_cache_bytes", c_uint64),
    ("l2_cache_bytes", c_uint64),
    ("l3_cache_bytes", c_uint64),
]

_AUTO_FIELDS = [
    ("mode", c_int64),
    ("cores", c_int64),
    ("exact_tiles", c_int64),
    ("pattern_size", c_int64),
    ("vm_ram_bytes", c_uint64),
    ("vm_ipc", c_double),
    ("vm_max_inst", c_uint64),
]

_METRIC_FIELDS = [
    ("frame", c_int64),
    ("sim_time_s", c_double),
    ("total_transistors", c_uint64),
    ("active_transistors", c_uint64),
    ("sector_stride", c_uint64),
    ("exact_devices", c_uint64),
    ("evaluations", c_uint64),
    ("switches_per_frame", c_uint64),
    ("state_hash", c_uint64),
    ("lattice_aligned", c_int64),
    ("lattice_remainder", c_int64),
    ("sectors_total", c_int64),
    ("sectors_powered", c_int64),
    ("timing_failures", c_int64),
    ("workload", c_int64),
    ("active_fraction", c_double),
    ("area_cm2", c_double),
    ("power_w", c_double),
    ("dynamic_w", c_double),
    ("leakage_w", c_double),
    ("budget_w", c_double),
    ("temp_max_c", c_double),
    ("temp_avg_c", c_double),
    ("temp_min_c", c_double),
    ("clock_ghz", c_double),
    ("vdd_v", c_double),
    ("throttle", c_double),
    ("mac_s", c_double),
    ("executed_macs", c_double),
    ("mac_per_j", c_double),
    ("mean_ion_ua", c_double),
    ("mean_ioff_na", c_double),
    ("mean_delay_ps", c_double),
    ("aging_mv", c_double),
    ("chiplet_yield_pct", c_double),
    ("wl_values", c_double * 16),
    ("wl_count", c_int64),
    ("spare_sectors", c_int64),
    ("dead_sectors", c_int64),
    ("tenant_count", c_int64),
    ("wire_w", c_double),
    ("ir_drop_v", c_double),
    ("ser_per_s", c_double),
    ("turbo_credit_j", c_double),
    ("overload", c_double),
    ("tenant_share", c_double * 3),
    ("tenant_satisfaction", c_double * 3),
    ("tenant_mac_s", c_double * 3),
    ("tenant_power_w", c_double * 3),
    ("tenant_sectors", c_int64 * 3),
    ("tenant_slo_misses", c_int64 * 3),
    ("tenant_wl_values", c_double * 24),
    ("tenant_wl_count", c_int64 * 3),
]


class GtParams(ctypes.Structure):
    _fields_ = _PARAM_FIELDS


class GtMetrics(ctypes.Structure):
    _fields_ = _METRIC_FIELDS


class GtSystemSpecs(ctypes.Structure):
    _fields_ = _SYSTEM_FIELDS


class GtAutoSpecs(ctypes.Structure):
    _fields_ = _AUTO_FIELDS


def _candidates() -> list[Path]:
    env = os.environ.get("GT_LIBRARY")
    names = ["gt_core.dll", "libgt_core.so", "libgt_core.dylib", "gt_core.so",
             "gt_core.dylib"]
    dirs = [
        Path(env).parent if env else None,
        _REPO_ROOT / "build" / "bin",
        _REPO_ROOT / "build",
        Path.cwd() / "build" / "bin",
        Path(__file__).resolve().parent,
        _REPO_ROOT / "lib",
    ]
    out: list[Path] = []
    if env:
        out.append(Path(env))
    for d in dirs:
        if d is None:
            continue
        for n in names:
            out.append(d / n)
    return out


def find_library() -> Path | None:
    """Locate the compiled simulation core."""
    for c in _candidates():
        if c and c.is_file():
            return c
    return None


def _generators() -> list[list[str]]:
    gens: list[list[str]] = []
    if shutil.which("cl"):
        gens.append([])
    if shutil.which("mingw32-make"):
        gens.append(["-G", "MinGW Makefiles"])
    if platform.system() == "Windows":
        gens.append(["-G", "MinGW Makefiles"])
    gens.append([])
    return gens


def build(root: Path | str | None = None, build_dir: str = "build") -> Path:
    """Configure and compile the native core with CMake."""
    root = Path(root) if root else _REPO_ROOT
    cmake = shutil.which("cmake")
    if not cmake:
        raise RuntimeError("cmake was not found on PATH")
    bd = root / build_dir
    errors = []
    for gen in _generators():
        cmd = [cmake, "-S", str(root), "-B", str(bd), "-DCMAKE_BUILD_TYPE=Release", *gen]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            break
        errors.append(proc.stderr.strip()[-2000:])
    else:
        raise RuntimeError("cmake configure failed:\n" + "\n".join(errors))

    proc = subprocess.run([cmake, "--build", str(bd), "-j", "8"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("build failed:\n" + (proc.stderr or proc.stdout)[-3000:])
    lib = find_library()
    if not lib:
        raise RuntimeError("build finished but no gt_core library was found")
    return lib


class _Lib:
    _instance: ctypes.CDLL | None = None

    @classmethod
    def load(cls) -> ctypes.CDLL:
        if cls._instance is not None:
            return cls._instance
        path = find_library()
        if path is None:
            raise RuntimeError(
                "native core not found - run 'gt build' (or: cmake -S . -B build "
                "-G \"MinGW Makefiles\" && cmake --build build -j)")
        lib = ctypes.CDLL(str(path))
        lib.gt_create.restype = c_void_p
        lib.gt_create.argtypes = [POINTER(GtParams)]
        lib.gt_params_default.argtypes = [POINTER(GtParams)]
        lib.gt_params_default.restype = None
        lib.gt_destroy.argtypes = [c_void_p]
        lib.gt_step.argtypes = [c_void_p]
        lib.gt_step.restype = c_int32
        lib.gt_render.argtypes = [c_void_p, ctypes.c_char_p]
        lib.gt_render.restype = c_int32
        lib.gt_metrics.argtypes = [c_void_p, POINTER(GtMetrics)]
        lib.gt_metrics.restype = c_int32
        lib.gt_metrics_json.argtypes = [c_void_p, c_char_p, c_int32]
        lib.gt_metrics_json.restype = c_int32
        lib.gt_state_json.argtypes = [c_void_p, c_char_p, c_int32]
        lib.gt_state_json.restype = c_int32
        lib.gt_state_hash.argtypes = [c_void_p]
        lib.gt_state_hash.restype = c_uint64
        lib.gt_display_size.argtypes = [POINTER(c_int32), POINTER(c_int32)]
        lib.gt_version.argtypes = [c_char_p, c_int32]
        lib.gt_set_control.argtypes = [c_void_p, c_char_p, c_double]
        lib.gt_set_control.restype = c_int32
        lib.gt_control_json.argtypes = [c_void_p, c_char_p, c_int32]
        lib.gt_control_json.restype = c_int32
        lib.gt_kill_sector.argtypes = [c_void_p, c_int32, c_int32]
        lib.gt_kill_sector.restype = c_int32
        lib.gt_sector_json.argtypes = [c_void_p, c_int32, c_char_p, c_int32]
        lib.gt_sector_json.restype = c_int32
        lib.gt_validate_json.argtypes = [c_void_p, c_char_p, c_int32]
        lib.gt_validate_json.restype = c_int32
        lib.gt_probe_system.argtypes = [POINTER(GtSystemSpecs)]
        lib.gt_probe_system.restype = c_int32
        lib.gt_system_json.argtypes = [c_char_p, c_int32]
        lib.gt_system_json.restype = c_int32
        lib.gt_auto_specs.argtypes = [c_int32, POINTER(GtAutoSpecs)]
        lib.gt_auto_specs.restype = c_int32
        lib.gt_auto_specs_json.argtypes = [c_int32, c_char_p, c_int32]
        lib.gt_auto_specs_json.restype = c_int32
        lib.gt_params_auto.argtypes = [POINTER(GtParams), c_int32]
        lib.gt_params_auto.restype = c_int32
        lib.gt_workload_console.argtypes = [c_void_p, c_char_p, c_int32]
        lib.gt_workload_console.restype = c_int32
        lib.gt_block_load.argtypes = [c_void_p, ctypes.c_char_p, c_int64]
        lib.gt_block_load.restype = c_int64
        lib.gt_block_read.argtypes = [c_void_p, c_int64, ctypes.c_char_p, c_int64]
        lib.gt_block_read.restype = c_int64
        lib.gt_block_sectors.argtypes = [c_void_p]
        lib.gt_block_sectors.restype = c_int64
        lib.gt_block_sector_size.argtypes = [c_void_p]
        lib.gt_block_sector_size.restype = c_int32
        cls._instance = lib
        return lib

    @classmethod
    def version(cls) -> str:
        lib = cls.load()
        buf = ctypes.create_string_buffer(32)
        lib.gt_version(buf, 32)
        return buf.value.decode()


def _read_global(fn, cap: int, *extra: Any) -> str:
    for _ in range(5):
        buf = ctypes.create_string_buffer(cap)
        n = int(fn(*extra, buf, cap))
        if 0 <= n < cap:
            return buf.value.decode()
        if n < 0:
            raise RuntimeError("native payload request failed")
        cap = max(n + 1, cap * 2)
    raise RuntimeError("payload too large")


def _auto_mode_id(mode: str | int) -> int:
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key not in AUTO_MODES:
            raise ValueError(f"unknown auto mode {mode!r}")
        return AUTO_MODES[key]
    value = int(mode)
    if value < 0 or value > 2:
        raise ValueError("auto mode must be 0 (safe), 1 (auto) or 2 (max)")
    return value


def _python_probe_system() -> dict[str, Any]:
    """Host probe used when the native library has not been built yet."""
    import mmap
    import platform

    logical = max(1, os.cpu_count() or 1)
    physical = max(1, logical // 2)
    total = available = 0
    page = int(getattr(mmap, "PAGESIZE", 4096) or 4096)

    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", c_uint32),
                ("dwMemoryLoad", c_uint32),
                ("ullTotalPhys", c_uint64),
                ("ullAvailPhys", c_uint64),
                ("ullTotalPageFile", c_uint64),
                ("ullAvailPageFile", c_uint64),
                ("ullTotalVirtual", c_uint64),
                ("ullAvailVirtual", c_uint64),
                ("ullAvailExtendedVirtual", c_uint64),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                total = int(status.ullTotalPhys)
                available = int(status.ullAvailPhys)
        except Exception:
            pass
    else:
        try:
            total = int(os.sysconf("SC_PHYS_PAGES")) * page
            available = int(os.sysconf("SC_AVPHYS_PAGES")) * page
        except (ValueError, OSError, AttributeError):
            pass

    return {
        "cpu": platform.processor() or platform.machine() or "unknown",
        "os": platform.system().lower() or "unknown",
        "arch": platform.machine() or "unknown",
        "logical_cores": logical,
        "physical_cores": physical,
        "total_ram_bytes": total,
        "available_ram_bytes": available or total,
        "page_size": page,
        "l1_cache_bytes": 0,
        "l2_cache_bytes": 0,
        "l3_cache_bytes": 0,
    }


def _python_auto_specs(specs: dict[str, Any], mode_id: int) -> dict[str, Any]:
    """Pure-Python mirror of ``gt::auto_specs(probe_system(), mode)``."""
    logical = max(1, int(specs.get("logical_cores", 1)))
    physical = max(1, min(int(specs.get("physical_cores", logical)), logical))

    def clamp(value: int, lo: int, hi: int) -> int:
        return max(lo, min(hi, value))

    if mode_id == 0:  # safe
        cores = clamp(physical * 16, 64, 4096)
        tiles, pattern = 64, 64
        ram_cap, vm_ipc, base_cap = 64 << 20, 1.0, 150_000
    elif mode_id == 2:  # max
        cores = clamp(physical * 256, 1024, 65536)
        tiles = clamp(physical * 128, 128, 1024)
        pattern = 128
        ram_cap, vm_ipc, base_cap = 512 << 20, 4.0, 1_200_000
    else:  # auto
        cores = clamp(physical * 64, 256, 16384)
        tiles = clamp(physical * 64, 64, 512)
        pattern = 64
        ram_cap, vm_ipc, base_cap = 256 << 20, 2.0, 400_000

    avail = int(specs.get("available_ram_bytes") or
                specs.get("total_ram_bytes") or 0)
    ram = ram_cap
    if avail > 0:
        ram = min(ram, max(32 << 20, avail // 2))
    ram = max(16 << 20, min(512 << 20, ram))

    scale = max(0.5, min(4.0, logical / 4.0))
    cap = base_cap * scale
    vm_max_inst = int(max(base_cap * 0.5, min(base_cap * 4.0, cap)))

    return {
        "mode": ("safe", "auto", "max")[mode_id],
        "cores": cores,
        "exact_tiles": tiles,
        "pattern_size": pattern,
        "vm_ram_bytes": ram,
        "vm_ipc": vm_ipc,
        "vm_max_inst": vm_max_inst,
    }


def probe_system() -> dict[str, Any]:
    """Probe the host CPU/memory topology without touching the simulation."""
    try:
        return json.loads(_read_global(_Lib.load().gt_system_json, 1 << 14))
    except (RuntimeError, OSError):
        return _python_probe_system()


def auto_specs(mode: str | int = "auto") -> dict[str, Any]:
    """Return the host-derived simulation and guest-VM budget."""
    mode_id = _auto_mode_id(mode)
    try:
        return json.loads(_read_global(_Lib.load().gt_auto_specs_json, 1 << 12,
                                       mode_id))
    except (RuntimeError, OSError):
        return _python_auto_specs(probe_system(), mode_id)


_AUTO_FIELDS_APPLIED = ("cores", "exact_tiles", "pattern_size",
                        "vm_ram_bytes", "vm_ipc", "vm_max_inst")


def apply_auto_specs(params: dict[str, Any], mode: str | int = "auto") -> dict[str, Any]:
    """Apply only the auto-tuned fields to an existing parameter dictionary."""
    selected = auto_specs(mode)
    for key in _AUTO_FIELDS_APPLIED:
        params[key] = selected[key]
    return params


DEFAULT_PARAMS: dict[str, Any] = {
    "total_transistors": 1 << 52,
    "sector_cols": 32,
    "sector_rows": 16,
    "exact_tiles": 64,
    "tile_log2": 10,
    "workload": 0,
    "seed": 0x6C1F7EE,
    "node_nm": 2.0,
    "vdd": 0.70,
    "clock_ghz": 5.0,
    "temp_ambient_c": 20.0,
    "t_junction_max_c": 95.0,
    "t_throttle_c": 78.0,
    "density_mtr_mm2": 320.0,
    "c_eff_ff": 0.50,
    "i_off_na": 0.18,
    "vth0_mv": 220.0,
    "alpha": 1.30,
    "ss_mv_dec": 72.0,
    "tc_vt_mv_k": -0.90,
    "power_budget_w": 24.0e6,
    "cooling_w_cm2": 160.0,
    "cool_delta_k": 45.0,
    "gated_leak_ratio": 0.02,
    "utilization": 0.85,
    "demand": 0.0,
    "dt_sim_s": 2.5e-4,
    "multi_tenant": 0,
    "share_ai": 0.50,
    "share_robot": 0.25,
    "share_super": 0.25,
    "slo_ai": 0.90,
    "slo_robot": 0.90,
    "slo_super": 0.85,
    "wire_energy_frac": 0.35,
    "wire_delay_frac": 0.30,
    "pdn_droop_frac": 0.0003,
    "turbo_frac": 0.25,
    "qcrit_fc": 0.30,
    "neutron_flux_cm2_h": 13.0,
    "ser_sensitive_frac": 0.010,
    "defect_d0_cm2": 0.25,
    "chiplet_area_cm2": 8.0,
    "chiplet_cols": 4,
    "chiplet_rows": 2,
    "remote_link_penalty": 0.02,
    "pattern": 0,
    "pattern_size": 64,
    "cores": 1024,
    "mem_bw_gbs": 4.0e9,
    "noc_bw_gbs": 2.0e9,
    "mem_latency_ns": 40.0,
    "ipc": 8.0,
    "vm_isa": 2,
    "vm_abi": 0,
    "vm_ram_bytes": 16 << 20,
    "vm_ipc": 1.0,
    "vm_max_inst": 250_000,
    "vm_console": 1,
}

_INT_RANGES = {
    "total_transistors": (1, (1 << 64) - 1),
    "sector_cols": (1, 1024),
    "sector_rows": (1, 1024),
    "exact_tiles": (0, 1_000_000),
    "tile_log2": (0, 40),
    "workload": (0, 6),
    "seed": (0, (1 << 64) - 1),
    "multi_tenant": (0, 1),
    "chiplet_cols": (1, 64),
    "chiplet_rows": (1, 64),
    "pattern": (0, 5),
    "pattern_size": (8, 256),
    "cores": (1, 1_000_000),
    "vm_isa": (0, 2),
    "vm_abi": (0, 1),
    "vm_ram_bytes": (1 << 20, 1 << 30),
    "vm_max_inst": (1, 100_000_000),
    "vm_console": (0, 1),
}

_NUMERIC_RANGES = {
    "node_nm": (0.0, None, False),
    "vdd": (0.0, None, False),
    "clock_ghz": (0.0, None, False),
    "temp_ambient_c": (-273.15, None, False),
    "t_junction_max_c": (None, None, True),
    "t_throttle_c": (None, None, True),
    "density_mtr_mm2": (0.0, None, False),
    "c_eff_ff": (0.0, None, False),
    "i_off_na": (0.0, None, True),
    "vth0_mv": (None, None, True),
    "alpha": (0.0, None, False),
    "ss_mv_dec": (0.0, None, False),
    "tc_vt_mv_k": (None, None, True),
    "power_budget_w": (0.0, None, False),
    "cooling_w_cm2": (0.0, None, False),
    "cool_delta_k": (0.0, None, True),
    "gated_leak_ratio": (0.0, 1.0, True),
    "utilization": (0.0, 1.0, False),
    "demand": (0.0, 1.0, True),
    "wire_energy_frac": (0.0, None, True),
    "wire_delay_frac": (0.0, 0.95, True),
    "pdn_droop_frac": (0.0, 0.01, True),
    "turbo_frac": (0.0, 0.60, True),
    "qcrit_fc": (0.0, None, False),
    "neutron_flux_cm2_h": (0.0, None, True),
    "ser_sensitive_frac": (0.0, 1.0, True),
    "defect_d0_cm2": (0.0, None, True),
    "chiplet_area_cm2": (0.0, None, False),
    "remote_link_penalty": (0.0, 1.0, True),
    "dt_sim_s": (0.0, None, False),
    "mem_bw_gbs": (0.0, None, False),
    "noc_bw_gbs": (0.0, None, False),
    "mem_latency_ns": (0.0, None, True),
    "ipc": (0.0, None, False),
    "vm_ipc": (0.0, 64.0, False),
}


def validate_params(params: dict[str, Any]) -> None:
    """Reject invalid parameters before they reach the C ABI.

    The native core repeats these checks, but doing them here turns a wrapped
    ``uint64`` or a NaN into a clear Python error instead of a crash or hang.
    """
    for name, (lo, hi) in _INT_RANGES.items():
        raw = params[name]
        if isinstance(raw, bool):
            value = int(raw)
        elif isinstance(raw, int):
            value = raw
        elif isinstance(raw, float) and raw.is_integer():
            value = int(raw)
        else:
            raise ValueError(f"{name} must be an integer")
        if value < lo or value > hi:
            raise ValueError(f"{name} must be between {lo} and {hi}")
    if params["sector_cols"] * params["sector_rows"] > (1 << 20):
        raise ValueError("sector geometry is out of range")

    for name, (lo, hi, inclusive_lo) in _NUMERIC_RANGES.items():
        value = float(params[name])
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if lo is not None and (value < lo if inclusive_lo else value <= lo):
            op = ">=" if inclusive_lo else ">"
            raise ValueError(f"{name} must be {op} {lo}")
        if hi is not None and value > hi:
            raise ValueError(f"{name} must be <= {hi}")

    for name in ("share_ai", "share_robot", "share_super",
                 "slo_ai", "slo_robot", "slo_super"):
        value = float(params[name])
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ValueError(f"{name} must be between 0 and 1")

    workload = int(params["workload"])
    multi = int(params["multi_tenant"])
    if workload == 3 and not multi:
        raise ValueError("workload 3 (multi) requires multi_tenant")
    if multi and workload in (4, 5, 6):
        raise ValueError(
            "pattern, vm and pop-os workloads cannot be combined with multi_tenant")


class Engine:
    """Python handle on one native fabric simulation."""

    def __init__(self, **overrides: Any):
        self._lib = _Lib.load()
        params = dict(DEFAULT_PARAMS)
        params.update({k: v for k, v in overrides.items() if k in params})
        if isinstance(params["workload"], str):
            params["workload"] = WORKLOAD_IDS[params["workload"]]
        validate_params(params)
        self.params = params
        cp = GtParams(**params)
        self._handle = self._lib.gt_create(ctypes.byref(cp))
        if not self._handle:
            raise RuntimeError("gt_create rejected the parameters")
        w = c_int32()
        h = c_int32()
        self._lib.gt_display_size(ctypes.byref(w), ctypes.byref(h))
        self.width, self.height = int(w.value), int(h.value)
        self._buf = ctypes.create_string_buffer(self.width * self.height * 4)
        self.closed = False

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        if not self.closed:
            self._lib.gt_destroy(self._handle)
            self.closed = True
            self._handle = None

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass

    # -- simulation --------------------------------------------------------
    def step(self, n: int = 1) -> int:
        frame = 0
        for _ in range(max(1, int(n))):
            frame = int(self._lib.gt_step(self._handle))
        return frame

    def frame(self) -> bytes:
        if self._lib.gt_render(self._handle, self._buf) != 0:
            raise RuntimeError("gt_render failed")
        return self._buf.raw

    def metrics(self) -> dict[str, Any]:
        cap = 8192
        for _ in range(4):
            buf = ctypes.create_string_buffer(cap)
            n = int(self._lib.gt_metrics_json(self._handle, buf, cap))
            if 0 <= n < cap:
                return json.loads(buf.value.decode())
            cap *= 8
        raise RuntimeError("metrics payload too large")

    def state(self) -> dict[str, Any]:
        cap = 1 << 16
        for _ in range(5):
            buf = ctypes.create_string_buffer(cap)
            n = int(self._lib.gt_state_json(self._handle, buf, cap))
            if 0 <= n < cap:
                return json.loads(buf.value.decode())
            cap *= 4
        raise RuntimeError("state payload too large")

    def state_hash(self) -> int:
        return int(self._lib.gt_state_hash(self._handle))

    # -- live controls -----------------------------------------------------
    def set_control(self, key: str, value: float) -> bool:
        """Change a physical control while the simulation is running."""
        return int(self._lib.gt_set_control(self._handle, key.encode(), float(value))) == 0

    def controls(self) -> dict[str, Any]:
        return json.loads(self._read(self._lib.gt_control_json, 1 << 14))

    def kill_sector(self, index: int, dead: bool = True) -> None:
        self._lib.gt_kill_sector(self._handle, int(index), 1 if dead else 0)

    def sector(self, index: int) -> dict[str, Any]:
        return json.loads(self._read(self._lib.gt_sector_json, 1 << 14, int(index)))

    def validate(self) -> dict[str, Any]:
        return json.loads(self._read(self._lib.gt_validate_json, 1 << 14))

    def console(self) -> str:
        """Serial console of the active guest workload ('' for other kinds)."""
        return self._read(self._lib.gt_workload_console, 1 << 16)

    # -- guest block device (real USB / ISO media backing) ------------------
    def block_load(self, data: bytes) -> int:
        """Copy real 512-byte sectors into the guest block device; bytes stored."""
        n = len(data)
        if not n:
            return 0
        return max(0, int(self._lib.gt_block_load(self._handle, bytes(data), n)))

    def block_read(self, lba: int, nsectors: int) -> bytes:
        """Read ``nsectors`` whole sectors starting at ``lba`` back through the emulator."""
        if nsectors <= 0:
            return b""
        ss = self.block_sector_size() or 512
        size = nsectors * ss
        buf = ctypes.create_string_buffer(size)
        r = int(self._lib.gt_block_read(self._handle, int(lba), buf, nsectors))
        return buf.raw[:size] if r == nsectors else b""

    def block_sectors(self) -> int:
        return int(self._lib.gt_block_sectors(self._handle))

    def block_sector_size(self) -> int:
        return int(self._lib.gt_block_sector_size(self._handle))

    def _read(self, fn, cap: int, *extra: Any) -> str:
        for _ in range(4):
            buf = ctypes.create_string_buffer(cap)
            n = int(fn(self._handle, *extra, buf, cap))
            if 0 <= n < cap:
                return buf.value.decode()
            cap *= 4
        raise RuntimeError("payload too large")

    def struct_metrics(self) -> dict[str, Any]:
        """Raw C struct view - used by the test suite to validate the ABI."""
        m = GtMetrics()
        if self._lib.gt_metrics(self._handle, ctypes.byref(m)) != 0:
            raise RuntimeError("gt_metrics failed")
        out = {name: getattr(m, name) for name, _ in _METRIC_FIELDS}
        for key, val in list(out.items()):
            if isinstance(val, ctypes.Array):
                out[key] = list(val)
        return out


def create_engine(prefer_native: bool = True, **params: Any):
    """Return a native engine, or the reduced fidelity reference engine."""
    if prefer_native:
        try:
            return Engine(**params)
        except ValueError:
            raise  # invalid parameters should not silently change engine
        except Exception as exc:  # pragma: no cover - depends on toolchain
            print(f"[gt] native core unavailable ({exc}); using reference engine",
                  file=sys.stderr)
    from .reference import ReferenceEngine

    return ReferenceEngine(**params)
