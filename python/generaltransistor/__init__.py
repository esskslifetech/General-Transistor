"""General-Transistor - a fabric simulator for quadrillions of transistors.

ESS KS Life Tech.  The native core (C++17, ``build/bin/gt_core``) models the
fabric, the device physics, the thermal/power controller and the display
controller; this package drives it, renders the virtual display and reports.
"""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "Kanishk Soni (K-S)"
__company__ = "ESS KS Life Tech"

from .capi import (AUTO_MODES, DEFAULT_PARAMS, VM_ABIS, VM_ISAS, WORKLOADS,
                   Engine, apply_auto_specs, auto_specs, build, create_engine,
                   find_library, probe_system)
from .display import plot_png, render_ansi, snapshot_png, summary_lines
from .trace import decode as decode_trace
from .trace import encode as encode_trace

__all__ = [
    "__version__",
    "Engine",
    "create_engine",
    "build",
    "find_library",
    "DEFAULT_PARAMS",
    "WORKLOADS",
    "AUTO_MODES",
    "VM_ISAS",
    "VM_ABIS",
    "probe_system",
    "auto_specs",
    "apply_auto_specs",
    "render_ansi",
    "snapshot_png",
    "summary_lines",
    "plot_png",
    "encode_trace",
    "decode_trace",
]
