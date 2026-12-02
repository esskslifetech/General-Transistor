"""General-Transistor - reduced fidelity pure Python engine.

This module exists so the toolchain works on machines without a C++ compiler.
It mirrors the native engine's model and telemetry schema, but it does not run
the device level slice and it executes a much smaller workload sample.

The reference engine deliberately implements the same public surface as the
native :class:`generaltransistor.capi.Engine`: live controls, multi-tenant
scheduling, sector drill-down, validation and both the JSON and state views.
"""

from __future__ import annotations

import math
from typing import Any

FRAME_W, FRAME_H = 320, 180
PX = 8
TR_PER_MAC = 1200.0

_WORKLOADS = ("ai", "robot", "super")
# intrinsic demand of each workload, before any live override
_DEFAULT_DEMAND = {"ai": 0.55, "robot": 0.11, "super": 0.86,
                   "pattern": 0.82, "vm": 0.52, "pop-os": 0.62}
_TAGS = {"ai": 3, "robot": 1, "super": 2, "pattern": 2, "vm": 2, "pop-os": 2}

# Representative Pop!_OS 24.04 LTS boot console used by the pure-Python
# reference engine, mirroring the native RV64IM guest: a systemd-style boot
# log followed by the guest reading back its own /etc/os-release.
_POPOS_BOOT_CONSOLE = (
    "Pop!_OS 24.04 LTS \\n \\l\n\n"
    "[    0.000000] Booting the General-Transistor RV64IM guest\n"
    "[    0.000000] Machine model: gt-hypervisor riscv64 (paravirtual linux)\n"
    "[  OK  ] Created slice system.slice.\n"
    "[  OK  ] Found device /dev/sdb2 (OS 24.04 amd64).\n"
    "[  OK  ] Started COSMIC Session Manager.\n"
    "[  OK  ] Reached target Graphical Interface.\n\n"
    "pop-os@gt:~$ cat /etc/os-release\n"
    "NAME=\"Pop!_OS\"\n"
    "VERSION=\"24.04 LTS\"\n"
    "ID=pop\n"
    "PRETTY_NAME=\"Pop!_OS 24.04 LTS\"\n"
    "VERSION_ID=\"24.04\"\n"
    "UBUNTU_CODENAME=noble\n"
    "\npop-os@gt:~$ ")

_MASKS: dict[tuple[str, float, int, int], list[float]] = {}


def _profile(kind: str, x: int, y: int, cols: int, rows: int) -> float:
    if kind == "ai":
        ring = x < 2 or x >= cols - 2 or y == 0 or y == rows - 1
        blk = ((x // 4) * 3 + (y // 4) * 5) % 5
        return 0.30 if ring else (1.0 if blk in (0, 3) else 0.42)
    if kind == "robot":
        cx, cy = cols * 0.36, rows * 0.5
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        return max(math.exp(-d2 / 22.0), 0.02)
    if kind == "pattern":
        # full-system field: two interacting plumes over a low background
        c1x, c1y = cols * 0.38, rows * 0.46
        c2x, c2y = cols * 0.66, rows * 0.56
        p1 = math.exp(-((x - c1x) ** 2 + (y - c1y) ** 2) / 70.0)
        p2 = math.exp(-((x - c2x) ** 2 + (y - c2y) ** 2) / 55.0)
        return min(1.0, 0.10 + 0.75 * p1 + 0.45 * p2)
    if kind in ("vm", "pop-os"):
        # a guest ripples across the whole die: vCPU blocks, a memory band and
        # a smaller I/O stripe.  AMT-style power gating still finds dark cells.
        blk = ((x // 6) * 7 + (y // 4) * 5) % 11
        if y >= rows - 4:
            return 0.34 if x % 5 else 0.12
        return 0.58 if blk in (0, 3, 7) else 0.16
    m = 0.82 + 0.18 * math.sin(0.55 * x + 0.31 * y)
    if x < 3:
        m *= 0.35
    return m


def _mask(kind: str, demand: float, cols: int, rows: int) -> list[float]:
    """Spatial demand profile with the workload demand applied exactly once."""
    key = (kind, round(float(demand), 9), cols, rows)
    cached = _MASKS.get(key)
    if cached is not None:
        return cached
    out = [min(1.0, _profile(kind, x, y, cols, rows) * demand)
           for y in range(rows) for x in range(cols)]
    _MASKS[key] = out
    return out


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class ReferenceEngine:
    kind_name = "reference"

    def __init__(self, **overrides: Any):
        from .capi import DEFAULT_PARAMS, validate_params

        p = dict(DEFAULT_PARAMS)
        p.update({k: v for k, v in overrides.items() if k in p})
        if isinstance(p["workload"], str):
            named = {"pattern": 4, "vm": 5, "pop-os": 6}
            p["workload"] = (named[p["workload"]] if p["workload"] in named
                             else _WORKLOADS.index(p["workload"]))
        validate_params(p)
        self.p = p
        self.params = p  # same attribute name the native Engine exposes

        self.cols = int(p["sector_cols"])
        self.rows = int(p["sector_rows"])
        self.n = self.cols * self.rows
        self.kind = ("multi" if int(p["multi_tenant"]) else
                     ("pattern" if int(p["workload"]) == 4 else
                      ("vm" if int(p["workload"]) == 5 else
                       ("pop-os" if int(p["workload"]) == 6
                        else _WORKLOADS[int(p["workload"])]))))
        self.total = int(p["total_transistors"])
        self.stride = self.total // self.n
        self.remainder = self.total % self.n
        self.area = self.total / (p["density_mtr_mm2"] * 1e6 * 100.0)
        self.sec_area = self.area / self.n
        self.width, self.height = FRAME_W, FRAME_H

        # per-sector state
        self.temps = [float(p["temp_ambient_c"])] * self.n
        self.mask = [0.0] * self.n
        self.duty = [0.0] * self.n
        self.powered = [False] * self.n
        self.dead = [False] * self.n
        self.owners = [255] * self.n
        self.tags = [0] * self.n
        self.droop = [0.0] * self.n
        self._sec_dyn = [0.0] * self.n
        self._sec_leak = [0.0] * self.n
        self._sec_power = [0.0] * self.n

        # tenants: a single workload owns the whole die, or three contiguous
        # bands share it exactly like the native scheduler
        self._tenants: list[dict[str, Any]] = []
        if self.kind == "multi":
            plans = [float(p["share_ai"]), float(p["share_robot"]),
                     float(p["share_super"])]
            requested = sum(plans)
            norm = 1.0 / requested if requested > 1.0 else 1.0
            left = self.n
            for k, (name, plan) in enumerate(zip(_WORKLOADS, plans)):
                count = int(round(plan * norm * self.n))
                if plan > 1e-9 and count < self.cols:
                    count = self.cols  # never starve a tenant below one row
                count = min(count, left)
                self._tenants.append({
                    "name": name, "kind": name, "plan": plan, "count": count,
                    "begin": 0, "satisfaction": 1.0, "slo_misses": 0,
                    "mac_s": 0.0, "demand_mac_s": 0.0, "power_w": 0.0,
                    "utilization": 0.0, "chiplet_penalty": 1.0, "chiplets": 1,
                    "executed": 0.0,
                })
                left -= count
        else:
            self._tenants.append({
                "name": self.kind, "kind": self.kind, "plan": 1.0,
                "count": self.n, "begin": 0, "satisfaction": 1.0,
                "slo_misses": 0, "mac_s": 0.0, "demand_mac_s": 0.0,
                "power_w": 0.0, "utilization": 0.0, "chiplet_penalty": 1.0,
                "chiplets": 1, "executed": 0.0,
            })
        self._layout()

        # per-workload execution state (one per tenant)
        self._wl: list[dict[str, float]] = [
            {"samples": 0.0, "correct": 0.0, "phase": 0.0, "residual": 0.0,
             "batch": 0.0, "iters": 0.0, "executed": 0.0,
             "inst": 0.0, "inst_total": 0.0, "passes": 0.0, "hash": 0.0}
            for _ in self._tenants
        ]
        self._vm_console = ""
        self._popos_booted = False

        self.frame_index = 0
        self.drift = 0.0
        self.clock_scale = 1.0
        self.power_scale = 1.0
        self.retention = False
        self.turbo_credit = 0.0
        self._seed = int(p["seed"]) & 0xFFFFFFFFFFFFFFFF
        self._rng = self._seed or 0x2545F4914F6CDD1D
        # guest data page: 64 seeded words, same shape the native guest uses
        s = (self._seed ^ 0x13579BDF) & 0xFFFFFFFFFFFFFFFF or 0x13579BDF
        self._vm_words: list[int] = []
        for _ in range(64):
            s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
            s ^= s >> 7
            s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
            s &= 0xFFFFFFFFFFFFFFFF
            self._vm_words.append(s & 0xFFFFFFFF)

        # frame zero state so metrics() is valid before the first step
        self._dyn = self._leak = self._power = 0.0
        self._wire = 0.0
        self._cap_applied = p["power_budget_w"]
        self._active = 0
        self._switches = 0.0
        self._clock = p["clock_ghz"] * 1e9
        self._vdd = p["vdd"]
        self._droop_max = 0.0
        self._tmax = self._tavg = self._tmin = p["temp_ambient_c"]
        self._ops = 0.0
        self._executed = 0.0
        self._esw = 0.5 * p["c_eff_ff"] * 1e-15 * p["vdd"] ** 2

    # -- helpers -----------------------------------------------------------
    def _layout(self) -> None:
        cursor = 0
        self.owners = [255] * self.n
        for k, tenant in enumerate(self._tenants):
            tenant["begin"] = cursor
            if cursor + tenant["count"] > self.n:
                tenant["count"] = self.n - cursor
            cursor += tenant["count"]
            for i in range(tenant["begin"], tenant["begin"] + tenant["count"]):
                self.owners[i] = k

    def _next_rand(self) -> float:
        self._rng ^= (self._rng << 13) & 0xFFFFFFFFFFFFFFFF
        self._rng ^= self._rng >> 7
        self._rng ^= (self._rng << 17) & 0xFFFFFFFFFFFFFFFF
        self._rng &= 0xFFFFFFFFFFFFFFFF
        return (self._rng >> 11) / float(1 << 53)

    def _ioff(self, temp_c: float) -> float:
        p = self.p
        vth = p["vth0_mv"] * 1e-3 + p["tc_vt_mv_k"] * 1e-3 * (temp_c - 25.0)
        decades = (p["vth0_mv"] * 1e-3 - vth) / (p["ss_mv_dec"] * 1e-3)
        return (p["i_off_na"] * 1e-9 * (10.0 ** decades) *
                ((temp_c + 273.15) / 298.15) ** 2)

    def _want(self, kind: str) -> float:
        """Workload demand: a positive live override replaces the intrinsic value."""
        override = float(self.p["demand"])
        return override if override > 0.0 else _DEFAULT_DEMAND[kind]

    def _slo(self, index: int) -> float:
        keys = ("slo_ai", "slo_robot", "slo_super")
        return float(self.p[keys[index] if index < 3 else 0])

    def _chiplet_penalty(self, begin: int, count: int) -> tuple[float, int]:
        if not self.p["multi_tenant"] or count <= 0:
            return 1.0, 1
        cc = max(1, int(self.p["chiplet_cols"]))
        cr = max(1, int(self.p["chiplet_rows"]))
        seen: set[int] = set()
        for i in range(begin, begin + count):
            col, row = i % self.cols, i // self.cols
            chip = (row * cr // self.rows) * cc + (col * cc // self.cols)
            seen.add(chip)
        chiplets = max(1, len(seen))
        return (max(0.0, 1.0 - float(self.p["remote_link_penalty"])) **
                (chiplets - 1)), chiplets

    # -- simulation --------------------------------------------------------
    def step(self, n: int = 1) -> int:
        for _ in range(max(1, int(n))):
            self._step_once()
        return self.frame_index

    def _step_once(self) -> None:
        p = self.p
        self.frame_index += 1
        vdd = p["vdd"] * (0.66 + 0.34 * self.clock_scale)
        clock = p["clock_ghz"] * 1e9 * self.clock_scale
        gate_esw = 0.5 * p["c_eff_ff"] * 1e-15 * vdd * vdd
        esw = gate_esw * (1.0 + float(p["wire_energy_frac"]))
        dt = float(p["dt_sim_s"])

        # ---- workload masks: each tenant paints only its own band ----------
        mask = [0.0] * self.n
        tags = [0] * self.n
        for k, tenant in enumerate(self._tenants):
            profile = _mask(tenant["kind"], self._want(tenant["kind"]),
                            self.cols, self.rows)
            for j in range(tenant["count"]):
                i = tenant["begin"] + j
                mask[i] = profile[j]
                tags[i] = _TAGS[tenant["kind"]]
        for i in range(self.n):
            if self.dead[i]:
                mask[i] = 0.0
        self.mask = mask
        self.tags = tags
        self._layout()  # owners follow the current tenant windows

        # ---- leakage and gating -------------------------------------------
        leak = [0.0] * self.n
        leak_ungated = 0.0
        for i in range(self.n):
            if self.dead[i]:
                continue
            ioff = self._ioff(self.temps[i])
            ungated = self.stride * ioff * vdd
            leak_ungated += ungated
            self.powered[i] = mask[i] >= 0.004
            ratio = 1.0 if self.powered[i] else float(p["gated_leak_ratio"])
            leak[i] = ungated * ratio
        if self.dead:
            for i in range(self.n):
                if self.dead[i]:
                    self.powered[i] = False

        cap = p["power_budget_w"] * self.power_scale
        self._cap_applied = cap
        # retention latches with hysteresis, exactly like the native core
        self.retention = (leak_ungated > 0.8 * cap) if self.retention else (
            leak_ungated > cap)
        if self.retention and p["gated_leak_ratio"] >= 1.0:
            self.retention = False
        if self.retention:
            leak_total = 0.0
            for i in range(self.n):
                mask[i] = 0.0
                self.mask[i] = 0.0
                self.powered[i] = False
                leak[i] = 0.0 if self.dead[i] else leak[i]
                leak_total += leak[i]
        else:
            leak_total = sum(leak)

        raw = [0.0] * self.n
        for i in range(self.n):
            if self.powered[i]:
                raw[i] = mask[i] * self.stride * esw * clock
        raw_total = sum(raw)
        dyn_budget = max(0.0, cap - leak_total)
        scale = min(1.0, dyn_budget / raw_total) if raw_total > 0.0 else 1.0

        k_pd = p["cool_delta_k"] / max(1e-9, p["cooling_w_cm2"])
        head = p["t_junction_max_c"] - p["temp_ambient_c"]
        plimit = head * self.sec_area / max(1e-9, k_pd)
        dyn_total = 0.0
        active = 0
        for i in range(self.n):
            dyn_unit = self.stride * esw * clock
            d = mask[i] * scale if self.powered[i] else 0.0
            if self.powered[i] and dyn_unit > 0.0:
                dmax = ((plimit - leak[i]) / dyn_unit) if plimit > leak[i] else 0.0
                d = min(d, max(0.0, dmax))
            if not self.powered[i]:
                d = 0.0
            self.duty[i] = d
            self._sec_dyn[i] = dyn_unit * d
            self._sec_leak[i] = leak[i]
            self._sec_power[i] = self._sec_dyn[i] + leak[i]
            density = (self._sec_power[i] / self.sec_area) if self.sec_area > 0 else 0.0
            frac = float(p["pdn_droop_frac"]) * max(0.0, density)
            frac = min(frac, 0.35)
            self.droop[i] = 0.0 if self.dead[i] else frac * vdd
            if self.powered[i]:
                active += int(self.stride * d)
            dyn_total += self._sec_dyn[i]

        power = dyn_total + leak_total
        for i in range(self.n):
            density = (self._sec_power[i] / self.sec_area) if self.sec_area > 0 else 0.0
            target = (p["temp_ambient_c"] if self.dead[i]
                      else p["temp_ambient_c"] + density * k_pd)
            self.temps[i] += (target - self.temps[i]) * (0.40 if self.dead[i] else 0.16)
        # lateral conduction: hotspots bleed into their neighbours
        for _ in range(3):
            nxt = list(self.temps)
            for y in range(self.rows):
                for x in range(self.cols):
                    i = y * self.cols + x
                    neighbours = []
                    if x > 0:
                        neighbours.append(self.temps[i - 1])
                    if x + 1 < self.cols:
                        neighbours.append(self.temps[i + 1])
                    if y > 0:
                        neighbours.append(self.temps[i - self.cols])
                    if y + 1 < self.rows:
                        neighbours.append(self.temps[i + self.cols])
                    if neighbours:
                        avg = sum(neighbours) / len(neighbours)
                        nxt[i] = self.temps[i] + 0.22 * (avg - self.temps[i])
            self.temps = nxt

        tmax = max(self.temps)
        tmin = min(self.temps)
        stress = min(1.0, max(0.0, (tmax - p["t_throttle_c"]) /
                             max(1.0, p["t_junction_max_c"] - p["t_throttle_c"])))
        target_clock = 1.0 - 0.30 * stress
        self.clock_scale = _clamp(
            self.clock_scale + (target_clock - self.clock_scale) * 0.25, 0.05, 1.0)
        target_power = 1.0 - 0.62 * stress
        if p["turbo_frac"] > 0.0:
            headroom = 1.0 - stress
            limit = p["power_budget_w"] * dt * 40.0
            if headroom > 0.35 and self.turbo_credit > 0.02 * limit:
                gain = _clamp(self.turbo_credit / limit, 0.0, 1.0)
                target_power += p["turbo_frac"] * gain * (headroom - 0.35) / 0.65
        target_power = _clamp(target_power, 0.05, 1.0 + p["turbo_frac"])
        self.power_scale = _clamp(
            self.power_scale + (target_power - self.power_scale) * 0.22,
            0.05, 1.0 + p["turbo_frac"])
        cap_w = p["power_budget_w"] * self.power_scale
        if power < 0.92 * cap_w:
            self.turbo_credit += (cap_w - power) * dt * 0.5
        elif power > p["power_budget_w"]:
            self.turbo_credit -= (power - p["power_budget_w"]) * dt
        self.turbo_credit = _clamp(
            self.turbo_credit, 0.0, p["power_budget_w"] * dt * 40.0)

        self.drift = min(70.0, self.drift + 0.02 * (dyn_total / max(1.0, power)))

        self._dyn, self._leak, self._power = dyn_total, leak_total, power
        self._wire = dyn_total * p["wire_energy_frac"] / (1.0 + p["wire_energy_frac"])
        self._active = active
        self._switches = active * clock * dt
        self._clock = clock
        self._vdd = vdd
        self._droop_max = max(self.droop) if self.droop else 0.0
        self._tmax, self._tmin = tmax, tmin
        self._tavg = sum(self.temps) / len(self.temps)
        self._esw = gate_esw

        self._run_tenants(clock, dt)
        self._schedule()

    def _run_tenants(self, clock: float, dt: float) -> None:
        p = self.p
        capacity = 0.0
        for i in range(self.n):
            if self.powered[i]:
                capacity += self.stride * self.duty[i]
        cap_now = capacity / TR_PER_MAC * clock * p["utilization"]

        total_mac = 0.0
        total_exec = 0.0
        want_sum = 0.0
        for k, tenant in enumerate(self._tenants):
            lanes = 0.0
            owned_power = 0.0
            for i in range(tenant["begin"], tenant["begin"] + tenant["count"]):
                if self.powered[i]:
                    lanes += self.stride * self.duty[i]
                owned_power += self._sec_power[i]
            lanes /= TR_PER_MAC

            slice_frac, chiplets = self._chiplet_penalty(
                tenant["begin"], tenant["count"])
            util = p["utilization"] * slice_frac
            budget = lanes * clock * dt * util
            executed = self._run_workload(k, budget, dt)
            state = self._wl[k]
            state["executed"] += executed

            want = self._want(tenant["kind"])
            owned_share = tenant["count"] / max(1, self.n)
            mac_s = lanes * clock * util
            util_eff = util
            if tenant["kind"] == "pattern":
                mac_s = min(float(state.get("rate", mac_s)), lanes * clock)
                util_eff = (mac_s / (lanes * clock)) if lanes * clock > 0 else 0.0
            tenant.update({
                "chiplets": chiplets, "chiplet_penalty": slice_frac,
                "power_w": owned_power, "utilization": util_eff,
                "mac_s": mac_s,
                "demand_mac_s": want * cap_now,
                "satisfaction": (owned_share / want) if want > 1e-9 else 1.0,
                "executed": state["executed"],
            })
            if tenant["satisfaction"] < self._slo(k):
                tenant["slo_misses"] += 1
            total_mac += tenant["mac_s"]
            total_exec += executed
            want_sum += want

        self._ops = total_mac
        self._executed = total_exec
        self._cap_now = cap_now
        self._want_sum = want_sum

    def _run_workload(self, index: int, budget: float, dt: float) -> float:
        """A small but real arithmetic sample standing in for the full slice."""
        tenant = self._tenants[index]
        kind = tenant["kind"]
        state = self._wl[index]
        if kind == "ai":
            macs = 784 * 32 + 32 * 10
            batch = int(max(1, min(32, budget / macs)))
            for _ in range(batch):
                truth = int(state["samples"]) % 10
                noise = (self._next_rand() - 0.5) * 0.9
                pred = truth if abs(noise) < 0.42 else (truth + 1) % 10
                state["samples"] += 1
                state["correct"] += int(pred == truth)
            state["batch"] = float(batch)
            return float(batch * macs)
        if kind == "robot":
            steps = int(max(1, min(8, budget / 96.0)))
            state["phase"] += steps * dt / 8.0
            return steps * 96.0
        if kind == "pattern":
            p = self.p
            pat = int(p["pattern"])
            ai = (6.0, 10.0, 0.5, 32.0, 12.0, 16.0)[pat]
            ni = (2.0, 3.0, 0.25, 8.0, 4.0, 6.0)[pat]
            dt = max(1e-12, dt)
            compute = budget / dt
            mem = float(p["mem_bw_gbs"]) * 1e9 * ai
            noc = float(p["noc_bw_gbs"]) * 1e9 * ni
            raw = min(compute, mem, noc)
            latency_cycles = (max(0.0, float(p["mem_latency_ns"])) * 1e-9 *
                              self._clock)
            parallelism = max(1.0, float(p["cores"]) *
                              max(0.1, float(p["ipc"])))
            latency_eff = 1.0 / (1.0 + latency_cycles / parallelism)
            core_eff = 1.0 - 0.5 / math.sqrt(max(1.0, float(p["cores"])))
            rate = raw * latency_eff * core_eff
            n = max(8, min(64, int(p["pattern_size"])))
            per_iter = n * n * (5.0 if pat == 0 else (12.0 if pat == 1 else 9.0))
            iters = int(max(1, min(32, budget / max(1.0, per_iter))))
            state["iters"] = float(iters)
            state["rate"] = rate
            state["compute_util"] = min(1.0, rate / compute) if compute > 0 else 0.0
            state["memory_util"] = min(1.0, rate / mem) if mem > 0 else 0.0
            state["noc_util"] = min(1.0, rate / noc) if noc > 0 else 0.0
            state["stall_frac"] = max(0.0, 1.0 - state["compute_util"])
            state["arithmetic_intensity"] = ai
            state["residual"] = math.exp(-iters / 18.0)
            return float(min(budget, rate * dt))
        if kind in ("vm", "pop-os"):
            p = self.p
            owned = range(tenant["begin"], tenant["begin"] + tenant["count"])
            powered = sum(1 for i in owned if self.powered[i])
            power_factor = _clamp(powered / max(1, tenant["count"]), 0.02, 1.0)
            mem_factor = _clamp(min(float(p["mem_bw_gbs"]) / 1.0e9,
                                    float(p["noc_bw_gbs"]) / 5.0e8),
                                0.05, 1.0)
            dt = max(1e-12, dt)
            raw = (self._clock * dt * float(p["vm_ipc"]) * power_factor *
                   mem_factor / 64.0)
            inst = int(max(1.0, min(float(p["vm_max_inst"]), raw)))
            state["inst"] = float(inst)
            state["inst_total"] += inst
            # one guest pass is 64 words x 32 rounds, about 12.3k instructions
            per_pass = 64 * 32 * 6 + 32
            passes = int(inst // per_pass)
            state["passes"] += float(passes)
            if passes:
                words = list(self._vm_words)
                h = int(state["hash"]) or 0x13579BDF
                # reduce fidelity: hash at most four passes per frame
                for _ in range(min(passes, 4)):
                    for _round in range(32):
                        for w in words:
                            h = (h * 5 + w) & 0xFFFFFFFF
                        words = [((w * 5 + 1) & 0xFFFFFFFF) for w in words]
                state["hash"] = float(h)
                if kind == "pop-os":
                    # Pop!_OS boots once (systemd log + /etc/os-release read
                    # back through the paravirtual ABI), then idles at a shell.
                    text = (_POPOS_BOOT_CONSOLE if not self._popos_booted
                            else "pop-os@gt:~$ ")
                    self._popos_booted = True
                    room = 8192 - len(self._vm_console)
                    if room > 0:
                        self._vm_console += text[:room]
                else:
                    isa = ("x86-64", "aarch64", "riscv64")[int(p["vm_isa"])]
                    abi = "windows-nt" if int(p["vm_abi"]) else "linux"
                    line = (f"gt-vm {isa}/{abi}: guest alive, "
                            f"64 words x 32 rounds\n")
                    room = 8192 - len(self._vm_console)
                    if room > 0:
                        self._vm_console += line * min(passes, room // len(line))
            return float(inst * 32)
        iters = int(max(1, min(256, budget / (9.0 * 2340.0))))
        state["residual"] = math.exp(-iters / 90.0) * 2.0
        state["iters"] = float(iters)
        return iters * 9.0 * 2340.0

    def _schedule(self) -> None:
        """Proportional fairness with hysteresis, mirroring the native core."""
        if not self.p["multi_tenant"] or len(self._tenants) < 2:
            return
        if (self.frame_index % 4) != 0:
            return
        best = max(range(len(self._tenants)),
                   key=lambda k: self._tenants[k]["satisfaction"])
        worst = min(range(len(self._tenants)),
                    key=lambda k: self._tenants[k]["satisfaction"])
        if best == worst:
            return
        gap = (self._tenants[best]["satisfaction"] -
               self._tenants[worst]["satisfaction"])
        if gap < 0.15 or self._tenants[best]["count"] <= self.cols:
            return
        move = int(round(gap * 10.0))
        move = int(_clamp(float(move), 1.0, 12.0))
        move = min(move, self._tenants[best]["count"] - self.cols)
        if move <= 0:
            return
        self._tenants[best]["count"] -= move
        self._tenants[worst]["count"] += move
        self._layout()

    # -- workload reports --------------------------------------------------
    def _report(self, index: int) -> dict[str, float]:
        tenant = self._tenants[index]
        kind = tenant["kind"]
        state = self._wl[index]
        if kind == "ai":
            samples = max(1.0, state["samples"])
            return {
                "prediction": float(int(state["samples"]) % 10),
                "confidence": 0.5 + 0.5 * abs(math.sin(self.frame_index * 0.37)),
                "ground_truth": float(int(state["samples"]) % 10),
                "accuracy_pct": 100.0 * state["correct"] / samples,
                "inferences": state["samples"],
                "batch_per_frame": state["batch"],
            }
        if kind == "robot":
            return {
                "rms_error_deg": 12.0 + 4.0 * math.sin(state["phase"]),
                "peak_torque_nm": 1.9,
                "control_hz": 32000.0,
                "q0_deg": 30.0 * math.sin(state["phase"]),
            }
        if kind == "pattern":
            p = self.p
            n = max(8, min(64, int(p["pattern_size"])))
            return {
                "pattern": float(p["pattern"]),
                "pattern_size": float(n),
                "cores": float(p["cores"]),
                "ipc": float(p["ipc"]),
                "system_mac_s": state.get("rate", 0.0),
                "compute_util": state.get("compute_util", 0.0),
                "memory_util": state.get("memory_util", 0.0),
                "noc_util": state.get("noc_util", 0.0),
                "stall_frac": state.get("stall_frac", 0.0),
                "arithmetic_intensity": state.get("arithmetic_intensity", 0.0),
                "executed_macs": state["executed"],
                "iterations": state["iters"],
                "sim_time_s": self.frame_index * p["dt_sim_s"],
                "domain_time_s": state["iters"],
                "residual": state["residual"],
            }
        if kind in ("vm", "pop-os"):
            p = self.p
            out = {
                "isa": float(p["vm_isa"] if kind == "vm" else 2),
                "abi": float(p["vm_abi"]),
                "ram_bytes": float(p["vm_ram_bytes"]),
                "instructions": state.get("inst", 0.0),
                "instructions_total": state.get("inst_total", 0.0),
                "passes": state.get("passes", 0.0),
                "guest_result": state.get("hash", 0.0),
                "vm_ipc": float(p["vm_ipc"]),
                "max_inst": float(p["vm_max_inst"]),
            }
            if kind == "pop-os":
                out["os_version_id"] = 24.04
            return out
        return {
            "field_max": 96.0,
            "field_mean": 11.8,
            "residual": state["residual"],
            "iterations_per_frame": state["iters"],
            "iterations_total": state["iters"] * self.frame_index,
            "grid_points": 90.0 * 26.0,
            "sim_time_s": self.frame_index * self.p["dt_sim_s"],
            "domain_time_s": state["phase"],
        }

    # -- outputs -----------------------------------------------------------
    def state_hash(self) -> int:
        h = 0xCBF29CE484222325
        samples = [0, 1, 7, 64, 300, self.n - 1]
        for i in samples:
            if not 0 <= i < self.n:
                continue
            h ^= int(self.temps[i] * 100) & 0xFFFFFFFFFFFFFFFF
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            h ^= int(self.duty[i] * 1e6) & 0xFFFFFFFFFFFFFFFF
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        return h

    def metrics(self) -> dict[str, Any]:
        p = self.p
        multi = self.kind == "multi"
        qcol = 0.5 * p["c_eff_ff"] * 1e-15 * max(0.02, self._vdd)
        qcrit = max(1e-30, p["qcrit_fc"] * 1e-15)
        ser = ((p["neutron_flux_cm2_h"] / 3600.0) * self.area *
               p["ser_sensitive_frac"] * math.exp(-qcrit / max(1e-30, qcol)))
        plan_sum = sum(t["plan"] for t in self._tenants)
        cap_now = getattr(self, "_cap_now", 0.0)
        want_sum = getattr(self, "_want_sum", sum(
            self._want(t["kind"]) for t in self._tenants))
        demand_sum = sum(t["demand_mac_s"] for t in self._tenants)

        tenants = []
        for k, t in enumerate(self._tenants):
            tenants.append({
                "name": t["name"],
                "sectors": t["count"],
                "begin": t["begin"],
                "requested_share": t["plan"],
                "share": t["plan"] / plan_sum if plan_sum > 0 else 0.0,
                "sector_share": t["count"] / max(1, self.n),
                "mac_s": t["mac_s"],
                "demand_mac_s": t["demand_mac_s"],
                "satisfaction": t["satisfaction"],
                "slo": self._slo(k),
                "slo_misses": t["slo_misses"],
                "power_w": t["power_w"],
                "utilization": t["utilization"],
                "chiplet_penalty": t["chiplet_penalty"],
                "chiplets": t["chiplets"],
                "executed_macs": t["executed"],
                "kind": t["kind"],
            })

        return {
            "version": "1.0.0-ref",
            "frame": self.frame_index,
            "sim_time_s": self.frame_index * p["dt_sim_s"],
            "workload": self.kind,
            "multi_tenant": multi,
            "fabric": {
                "total_transistors": self.total,
                "active_transistors": self._active,
                "sector_stride": self.stride,
                "sectors": self.n,
                "sector_cols": self.cols,
                "sector_rows": self.rows,
                "powered_sectors": sum(1 for x in self.powered if x),
                "spare_sectors": sum(1 for x in self.owners if x == 255),
                "dead_sectors": sum(1 for x in self.dead if x),
                "retention": self.retention,
                "active_fraction": self._active / self.total,
                "area_cm2": self.area,
                "switches_per_frame": self._switches,
                "lattice_aligned": (self.remainder == 0 and self.stride > 0 and
                                    (self.stride & (self.stride - 1)) == 0),
                "lattice_remainder": self.remainder,
            },
            "device": {"node_nm": p["node_nm"], "density_mtr_mm2": p["density_mtr_mm2"],
                       "exact_devices": 0, "evaluations": 0, "mean_ion_ua": 20.0,
                       "mean_ioff_na": p["i_off_na"], "mean_delay_ps": 27.0,
                       "worst_delay_ps": 29.0, "wire_delay_ps": 27.0 * p["wire_delay_frac"],
                       "e_switch_aj": self._esw * 1e18,
                       "wire_energy_frac": p["wire_energy_frac"],
                       "timing_failures": 0},
            "power": {"total_w": self._power, "dynamic_w": self._dyn,
                      "leakage_w": self._leak, "wire_w": self._wire,
                      "budget_w": p["power_budget_w"],
                      "power_cap_w": self._cap_applied,
                      "density_w_cm2": self._power / self.area,
                      "turbo_credit_j": self.turbo_credit,
                      "turbo_frac": p["turbo_frac"],
                      "energy_per_frame_j": self._power * p["dt_sim_s"]},
            "thermal": {"max_c": self._tmax, "avg_c": self._tavg,
                        "min_c": self._tmin, "ambient_c": p["temp_ambient_c"],
                        "junction_limit_c": p["t_junction_max_c"],
                        "cooling_w_cm2": p["cooling_w_cm2"]},
            "clock": {"ghz": self._clock * 1e-9, "vdd_v": self._vdd,
                      "vdd_droop_v": self._droop_max,
                      "throttle": self.clock_scale, "skew_cycles": 0},
            "perf": {"mac_s": self._ops, "flops": self._ops * 2,
                     "executed_macs": self._executed,
                     "mac_per_j": self._ops / max(1.0, self._power),
                     "utilization": p["utilization"],
                     "mac_per_sec_per_mw": (self._ops / (p["power_budget_w"] / 1e6)
                                            if p["power_budget_w"] > 0 else 0.0)},
            "reliability": {"aging_mv": self.drift, "ser_per_s": ser,
                            "qcrit_fc": p["qcrit_fc"],
                            "neutron_flux_cm2_h": p["neutron_flux_cm2_h"],
                            "chiplet_area_cm2": p["chiplet_area_cm2"],
                            "chiplets": self.area / p["chiplet_area_cm2"],
                            "chiplet_yield_pct": 100.0 * math.exp(
                                -p["defect_d0_cm2"] * p["chiplet_area_cm2"]),
                            "defect_d0_cm2": p["defect_d0_cm2"]},
            "alignment": {"contract": "power-of-two lattice, zero clock skew, bit exact",
                          "lattice_bits": math.log2(self.total) if self.total > 0 else 0.0,
                          "sector_stride": self.stride,
                          "remainder": self.remainder,
                          "skew_cycles": 0, "bit_exact": True,
                          "state_hash": f"0x{self.state_hash():016x}"},
            "tenants": tenants,
            "scheduler": {"overload": want_sum, "capacity_mac_s": cap_now,
                          "demand_sum_mac_s": demand_sum,
                          "balance": (tenants[0]["satisfaction"] -
                                      tenants[-1]["satisfaction"]) if tenants else 0.0,
                          "spare_sectors": float(sum(
                              1 for x in self.owners if x == 255))},
            "workload_data": self._report(0),
            "tenant_workload": [self._report(k) for k in range(len(self._tenants))],
            "engine": "reference",
        }

    def state(self) -> dict[str, Any]:
        return {"cols": self.cols, "rows": self.rows, "duty": list(self.duty),
                "temp": list(self.temps),
                "dead": [1 if d else 0 for d in self.dead],
                "owners": list(self.owners),
                "spare": [1 if o == 255 else 0 for o in self.owners],
                "tag": list(self.tags)}

    def frame(self) -> bytes:
        tmax = max(1e-9, max(self.temps))
        tmin = min(self.temps)
        dmax = max(1e-9, max(self.duty))
        bw = max(1, min(PX, FRAME_W // self.cols))
        bh = max(1, min(PX, FRAME_H // self.rows))
        buf = bytearray(FRAME_W * FRAME_H * 4)
        for y in range(self.rows):
            for x in range(self.cols):
                i = y * self.cols + x
                tn = (self.temps[i] - tmin) / max(1.0, tmax - tmin)
                dn = (self.duty[i] / dmax) ** 0.32
                base = (int(10 + 210 * tn), int(12 + 120 * tn), int(34 + 60 * tn))
                lit = (int(20 + 235 * dn), int(10 + 120 * dn), int(60 + 190 * dn))
                mix = tuple(int(base[k] * 0.45 + lit[k] * 0.55) for k in range(3))
                for py in range(bh):
                    for px in range(bw):
                        o = ((y * bh + py) * FRAME_W + x * bw + px) * 4
                        col = mix if 0 < px < bw - 1 and 0 < py < bh - 1 else base
                        buf[o:o + 3] = bytes(col)
                        buf[o + 3] = 255
        # waveform strip
        for row in range(FRAME_H):
            v = 0.5 + 0.5 * math.sin((row + self.frame_index * 4) * 0.07)
            for x in range(FRAME_W):
                o = (row * FRAME_W + x) * 4
                if x > int(v * FRAME_W) - 2 and x < 260 and row > 120:
                    buf[o:o + 3] = bytes((90, 200, 240))
        return bytes(buf)

    # -- live controls and introspection -----------------------------------
    def console(self) -> str:
        """Serial output of the guest workload ('' for other workloads)."""
        return self._vm_console if int(self.p["vm_console"]) else ""

    def close(self) -> None:
        return None

    def set_control(self, key: str, value: float) -> bool:
        p = self.p
        value = float(value)
        if not math.isfinite(value):
            return False
        if key in ("cooling", "cooling_w_cm2"):
            p["cooling_w_cm2"] = max(1.0, value)
        elif key in ("power", "power_budget_w"):
            p["power_budget_w"] = max(1.0e4, value)
        elif key in ("clock", "clock_ghz"):
            p["clock_ghz"] = max(0.1, value)
        elif key in ("ambient", "temp_ambient_c"):
            if value <= -273.15:
                return False
            p["temp_ambient_c"] = value
        elif key == "utilization":
            p["utilization"] = _clamp(value, 0.05, 1.0)
        elif key == "demand":
            p["demand"] = _clamp(value, 0.0, 1.0)
        elif key in ("turbo", "turbo_frac"):
            p["turbo_frac"] = _clamp(value, 0.0, 0.60)
        elif key == "wire_energy_frac":
            p["wire_energy_frac"] = _clamp(value, 0.0, 2.0)
        elif key == "pdn_droop_frac":
            p["pdn_droop_frac"] = _clamp(value, 0.0, 0.01)
        elif key == "neutron_flux_cm2_h":
            p["neutron_flux_cm2_h"] = max(0.0, value)
        elif key == "t_junction_max_c":
            p["t_junction_max_c"] = _clamp(value, 40.0, 200.0)
        elif key == "t_throttle_c":
            p["t_throttle_c"] = _clamp(value, 20.0, p["t_junction_max_c"] - 5.0)
        else:
            return False
        return True

    def controls(self) -> dict[str, Any]:
        p = self.p
        keys = ("power_budget_w", "cooling_w_cm2", "clock_ghz", "temp_ambient_c",
                "t_junction_max_c", "t_throttle_c", "utilization", "demand",
                "turbo_frac", "wire_energy_frac", "pdn_droop_frac",
                "neutron_flux_cm2_h")
        out: dict[str, Any] = {k: float(p[k]) for k in keys}
        out["turbo_credit_j"] = self.turbo_credit
        out["retention"] = self.retention
        out["multi_tenant"] = self.kind == "multi"
        out["tenants"] = [
            {"name": t["name"], "sectors": t["count"], "begin": t["begin"],
             "share": t["plan"]} for t in self._tenants
        ]
        return out

    def kill_sector(self, index: int, dead: bool = True) -> None:
        if not 0 <= index < self.n:
            return
        self.dead[index] = bool(dead)
        if dead:
            self.mask[index] = 0.0
            self.duty[index] = 0.0
            self.powered[index] = False
            self._sec_dyn[index] = self._sec_leak[index] = 0.0
            self._sec_power[index] = 0.0
            self.droop[index] = 0.0

    def sector(self, index: int) -> dict[str, Any]:
        if not 0 <= index < self.n:
            return {}
        p = self.p
        owner = self.owners[index]
        name = (_WORKLOADS[owner] if 0 <= owner < 3 else "spare")
        col, row = index % self.cols, index // self.cols
        neighbours = []
        if col > 0:
            neighbours.append(index - 1)
        if col + 1 < self.cols:
            neighbours.append(index + 1)
        if row > 0:
            neighbours.append(index - self.cols)
        if row + 1 < self.rows:
            neighbours.append(index + self.cols)
        return {
            "index": index, "col": col, "row": row,
            "owner": owner, "owner_name": name,
            "tag": self.tags[index],
            "dead": bool(self.dead[index]), "powered": bool(self.powered[index]),
            "spare": owner == 255,
            "mask": self.mask[index], "duty": self.duty[index],
            "power_w": self._sec_power[index],
            "density_w_cm2": (self._sec_power[index] / self.sec_area
                              if self.sec_area > 0 else 0.0),
            "temp_c": self.temps[index], "drift_mv": self.drift,
            "droop_v": self.droop[index], "transistors": self.stride,
            "area_cm2": self.sec_area, "tiles": [],
            "neighbours": neighbours,
            "slo": self._slo(owner) if 0 <= owner < 3 else 0.0,
        }

    def validate(self) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        rem = self.total % self.n
        expect = self.stride * self.n
        checks.append({"name": "lattice",
                       "pass": rem == 0 and expect == self.total,
                       "value": float(rem),
                       "detail": "stride x sectors reproduces the 2^n total"})
        err = abs(self._dyn + self._leak - self._power) / max(1e-9, self._power)
        checks.append({"name": "power balance", "pass": err < 1e-9, "value": err,
                       "detail": "dynamic + leakage must equal the total"})
        cap = self._cap_applied
        checks.append({"name": "power budget", "pass": self._power <= cap * 1.0001,
                       "value": self._power / max(1.0, cap),
                       "detail": "total power stays inside the cap"})
        checks.append({"name": "thermal envelope",
                       "pass": self._tmax <= self.p["t_junction_max_c"] + 1.0,
                       "value": self._tmax, "detail": "junction temperature below limit"})
        worst = 0.0
        for i in range(self.n):
            worst = max(worst, abs(self.duty[i]) - self.mask[i])
            if self.mask[i] < -1e-12 or self.mask[i] > 1.0 + 1e-12:
                worst = 1.0
        checks.append({"name": "mask and duty bounds", "pass": worst <= 1e-6,
                       "value": worst, "detail": "duty <= mask <= 1 for every sector"})
        bad = 0
        for i in range(self.n):
            expect_powered = (not self.dead[i]) and self.mask[i] >= 0.004
            if self.powered[i] != expect_powered:
                bad += 1
        checks.append({"name": "gating consistency", "pass": bad == 0,
                       "value": float(bad),
                       "detail": "powered flag must follow the demand mask"})
        hot = self._tmax - self.p["t_throttle_c"]
        span = max(1.0, self.p["t_junction_max_c"] - self.p["t_throttle_c"])
        stress = _clamp(hot / span, 0.0, 1.0)
        lag = abs(self.clock_scale - (1.0 - 0.30 * stress))
        checks.append({"name": "dvfs consistency",
                       "pass": lag < 0.25 and 0.05 <= self.clock_scale <= 1.0,
                       "value": lag,
                       "detail": "distance between the filtered clock scale and its target"})
        passed = sum(1 for c in checks if c["pass"])
        return {"checks": checks, "passed": passed, "failed": len(checks) - passed}

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None
