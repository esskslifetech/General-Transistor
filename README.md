# General-Transistor

**A fabric simulator for quadrillions of general-purpose transistors — robotics, AI/ML and supercomputing on one die.**

ESS KS Life Tech · author K-S · C++17 core (`gt_core`) + Python 3 front end.

```
  ____                      _    _____                    _
 / ___| ___ _ __   ___ _ __| |  |_   _| __ __ _ _ __  ___(_)___  ___
| |  _ / _ \ '_ \ / _ \ '__| |    | || '__/ _` | '_ \/ __| / __|/ _ \
| |_| |  __/ | | |  __/ |  | |    | || | | (_| | | | \__ \ \__ \  __/
 \____|\___|_| |_|\___|_|  |_|    |_||_|  \__,_|_| |_|___/_|___/\___|
       quadrillions of transistors, one fabric - ESS KS Life Tech
```

---

## What it actually does

One frame = one control interval of a **4,503,599,627,370,496 transistor fabric** (`2^52`, quadrillions).
Every frame the simulator

1. **schedules** the fabric — one workload, or AI + robotics + HPC sharing the die at the same time —
   and paints each workload's spatial demand pattern inside its own sector band,
2. solves **power** (dynamic + leakage + interconnect) for all 512 sectors inside the enforced cap,
   including the leakage floor and a thermal-shutdown retention mode,
3. integrates **heat** laterally between sectors and applies **DVFS** (clock + Vdd) with a junction
   limit, a throttle threshold and per-sector thermal ceilings,
4. runs a **real workload** on the granted budget — a digit classifier, a 3-link robot arm, a
   diffusion stencil, one of six **full-system pattern kernels** (wave, reaction–diffusion,
   graph traversal, tiled tensor contraction, cellular automaton, FFT) whose achieved rate is
   limited by compute, aggregate memory bandwidth, mesh NoC bandwidth and memory latency, or a
   **multi-ISA guest VM** whose instruction retirement is throttled by the same fabric budget,
5. composes a **320×180 virtual display framebuffer** and publishes JSON telemetry.

There is no graphics library and no numeric library: the device physics, the scheduler, the thermal
solver, the workload models, the PNG encoder and the ANSI renderer are all in this repository.

| panel | meaning |
| --- | --- |
| die map (32×16) | one cell per sector, coloured by junction temperature, brightness = activity |
| traces | power, temperature, clock and utilisation history (64 frames, newest at the right) |
| live view | what the workload is doing right now: digit + class probabilities, 3-link arm + tracking error, or the diffusion field |
| meters | power / thermal / activity / alignment |
| ramp | temperature colour key for the die map |

![AI workload](reports/ai.png)
![Robotics workload](reports/robot.png)
![Supercomputing workload](reports/super.png)
![Three tenants on one fabric](reports/multi.png)
![Full-system pattern workload](reports/pattern.png)
![Guest VM workload](reports/vm.png)

---

## Perfect alignment

The alignment contract is enforced in the core and proven by `gt align`:

| property | value |
| --- | --- |
| fabric | `2^52` = 4,503,599,627,370,496 transistors (exact power of two) |
| partitioning | 32 × 16 = 512 sectors |
| sector stride | `2^43` = 8,796,093,022,208 transistors per sector |
| remainder | **0** — the lattice tiles exactly, no padding sector |
| tile divisibility | stride / 1024 = 8,589,934,592 device tiles (exact) |
| clock skew | 0 cycles (single distributed clock domain) |
| determinism | 3 × 60-frame runs produce one identical FNV-1a state hash |

```
$ python gt.py align
PERFECT ALIGNMENT: every run is bit exact and the fabric tiles
the 2^n lattice with zero remainder.
```

Smaller parts reuse the same contract: `--scenario edge` runs a `2^36` slice, still a power of two,
still 512 sectors, still zero remainder.

## Honest modelling: exact slice + statistical population

No machine can evaluate 4.5 quadrillion devices per frame, so the simulator splits the fabric into
two coupled levels and says so:

* **Exact device slice** — 64 tiles × 1024 devices = **65,536 devices per frame** get the full
  BSIM-lite treatment: temperature-dependent `Vth`, subthreshold swing degradation, `Ioff` leakage,
  alpha-power-law `Ion`, `CV/I` gate delay and `½·C·Vdd²` switching energy. The worst tile delay is
  checked against the clock period every frame (`timing_failures`).
* **Statistical population** — the remaining devices are integrated analytically per sector from the
  same device model (duty cycle, activity, power gating), which is what makes the power/thermal
  solution affordable at this scale.
* **On-demand drill-down** — the 65k slice visits one sector in eight per frame, so when you inspect
  a sector the slice did not touch, the core evaluates four of *its* devices from the same physics
  (`"tiles_source": "on-demand"`) instead of returning an empty list.

Reported throughput (`MAC/s`) is derived from the clock, the voltage, the modelled
transistor-equivalents per MAC lane (`kTransistorsPerMac = 1200`, 2 nm library) and the duty the
scheduler actually granted — not from a lookup table.

## Full-system pattern simulation (bare metal)

`--workload pattern` switches the engine to a self-contained **bare-metal pattern runtime**. There is
no operating system, no public firmware, no external math library and no framework: the kernels, the
field storage, the system roofline and the traffic accounting are all in `src/workload.cpp`.

| kernel | update rule | arithmetic intensity | normally limited by | live output |
| --- | --- | --- | --- | --- |
| `wave` | damped 2-D wave equation with a moving Gaussian source | 6 MAC/byte | NoC | amplitude, energy, residual, CFL |
| `diffusion` | Gray–Scott reaction–diffusion stencil | 10 MAC/byte | NoC / memory | field max/mean, residual, reaction rate |
| `graph` | breadth-first traversal over a seeded 4-degree graph | 0.5 MAC/byte | memory latency | frontier, visited, diameter, traffic |
| `tensor` | tiled 3-D tensor contraction (`C += A·B`) | 32 MAC/byte | compute | tiles done, tile MACs, GFLOP/s |
| `cellular` | 8-neighbour cellular automaton with a seeded rule | 12 MAC/byte | NoC | live cells, entropy, generation, rule |
| `fft` | in-place radix-2 complex FFT, normalized every pass | 16 MAC/byte | NoC | spectral energy, butterflies, stages |

Each frame the runtime computes a real roofline instead of assuming peak:

```
raw       = min(compute, mem_bw · AI, noc_bw · AI_noc)
latency   = 1 / (1 + latency_cycles / (cores · ipc))
core_eff  = 1 − 0.5 / sqrt(cores)
achieved  = raw · latency · core_eff
```

`compute` is the MAC budget the power/thermal/DVFS controller actually granted to the tenant's
sectors. The pattern is then executed against that budget, and the executed sample is charged to the
fabric, so a bandwidth-starved kernel reports a lower `system_mac_s`, a higher `stall_frac` and the
matching utilization. The achieved rate is exposed as `workload_data.system_mac_s`,
`compute_util`, `memory_util`, `noc_util` and `stall_frac`.

```powershell
python gt.py run --workload pattern --pattern wave --frames 240
python gt.py run --workload pattern --pattern fft --pattern-size 64 --fps 0
python gt.py run --workload pattern --pattern graph --mem-bw 40 --latency 400
python gt.py run --workload pattern --pattern tensor --tiles 0 --bench
```

Host cost on this machine (120 frames, 4.50 P-transistor fabric, default 12 MW budget):

| mode | device slice | host time | effective rate |
| --- | --- | --- | --- |
| `--workload ai` | 65,536 devices | **2.8 ms/frame** | ~357 fps |
| `--workload pattern --pattern wave` | 65,536 devices | **10.0 ms/frame** | ~100 fps |
| `--workload pattern --pattern wave --tiles 0` | analytic only | **4.6 ms/frame** | ~217 fps |
| `--workload pattern --pattern graph --tiles 0` | analytic only | **0.9 ms/frame** | ~1,100 fps |
| `--workload vm` (auto specs) | 131,072 devices | **3.8 ms/frame** | ~263 fps |

`--tiles 0` is the supported fast path: the 65k-device slice is skipped and every sector is still
solved analytically from the same device model. It is the right choice for long pattern sweeps and
for low host impact. A per-frame cell cap keeps every kernel bounded even at `--pattern-size 256`,
and the FFT is renormalized after each pass so repeated transforms stay finite.

## Hypervisor and guest VM workload

`hyper/` is a multi-ISA virtual-machine foundation. It provides three vCPU implementations (RV64IM
is fully executable; x86-64 and AArch64 are useful integer subsets), an MMU with Sv39 paging and a
TLB, per-VM RAM/VFS/file descriptors, a Linux generic + x86-64 syscall bridge, a Windows NT SSN
stub table, a round-robin scheduler, and block/network/GPU device models.

When `GT_BUILD_HYPER=ON` (the default), the fabric simulator links the hypervisor and exposes it as
the first-class `vm` workload. The standalone emulator and its test binary are built alongside it:

```powershell
build/bin/gt_hyper_test.exe                              # 720 checks
build/bin/gt_hyper_cli.exe guest.bin --isa riscv64 --dump
build/bin/gt_hyper_cli.exe guest.bin --isa x86_64 --abi nt --steps 100000
```

Building with `-DGT_BUILD_HYPER=OFF` keeps the fabric simulator and all other workloads; selecting
`--workload vm` then fails with a clear runtime error instead of silently running something else.

It is honest about scope: it does **not** boot a stock Windows or Linux installation. A real boot
needs UEFI/ACPI or a device tree, interrupt controllers, timers, SMP, full device/DMA models, and
much larger ISA coverage. The module is the tested core those layers attach to. See
[`hyper/README.md`](hyper/README.md) for the ISA matrix, syscall tables, memory map, and roadmap.

### Guest VM on the fabric

`--workload vm` runs a real hypervisor guest as a fabric tenant. The guest is not an external
emulator process and it is not timed by host wall clock: every frame the hypervisor executes an
instruction budget derived from the simulated machine.

```
budget = clock × dt × vm_ipc × powered_fraction × mem_factor / 64
mem_factor = clamp(min(mem_bw / 1e9, noc_bw / 5e8), 0.05, 1.0)
```

`vm_ipc = 1` therefore means one guest instruction per 64 fabric cycles. `powered_fraction` is the
fraction of the guest's own sectors that are powered this frame, so power gating and retention stop
the guest; DVFS has already lowered `clock` when the fabric is hot. The result is capped by
`vm_max_inst`. A guest instruction is charged back to the tenant as 32 MAC-equivalents, so the VM
appears in the same throughput and efficiency accounting as the AI, robotics and HPC workloads.

Every supported target generates its image at runtime and runs the same program: print a banner
through the platform write syscall, hash a seeded 64-word data buffer for 32 rounds (rolling
`h = h·5 + word`), store the result at `entry + 0x600`, exit, and reboot for the next pass.

| target | entry | ABI | status |
| --- | --- | --- | --- |
| `riscv64` | `0x80000000` | Linux `write`, `exit` | full RV64IM guest |
| `aarch64` | `0x40000000` | Linux `write`, `exit` | 64-bit integer subset |
| `x86-64` | `0x00100000` | Linux `write`, `exit` | 32-bit integer subset |
| any of the three | same | Windows NT `NtWriteFile`, `NtTerminateProcess` | paravirtual syscall bridge |

```powershell
python gt.py run --workload vm --frames 60
python gt.py run --workload vm --vm-isa x86-64 --vm-abi nt --frames 60
python gt.py run --workload vm --vm-isa aarch64 --vm-ram 256 --vm-ipc 4
python gt.py report --workload vm --frames 240 --out reports/vm.md
```

| flag | default | meaning |
| --- | --- | --- |
| `--vm-isa` | `riscv64` | guest ISA: `x86-64`, `aarch64`, `riscv64` |
| `--vm-abi` | `linux` | syscall ABI: `linux`, `nt` |
| `--vm-ram` | auto-spec | guest physical RAM in MiB (1 MiB–1 GiB) |
| `--vm-ipc` | auto-spec | guest instructions per fabric cycle, scaled |
| `--vm-max-inst` | auto-spec | hard per-frame instruction cap |
| `--vm-console` / `--no-vm-console` | on | show or hide the guest serial console |

The console is available from Python as `engine.console()` and from C as
`gt_workload_console()`; `gt.py run` and `gt.py report` print it for VM runs. A generated 240-frame
run is checked in at [`reports/vm.md`](reports/vm.md). Guest telemetry is in
`metrics()["workload_data"]`: `guest_instructions`, `guest_ips`, `guest_boots`, `guest_faults`,
`guest_result`, `guest_pc`, `console_bytes`, `vm_isa`, `vm_abi`, `vm_ram_mb`, `vm_ipc` and
`vm_max_inst`.

## Host probe and automatic specs

The CLIs probe the host before creating an engine and apply the largest settings the machine can
sustain. Probe fields include CPU name, OS/architecture, physical/logical cores, total and
available RAM, page size and L1/L2/L3 cache sizes.

```powershell
python gt.py specs
python gt.py specs --json
```

| mode | cores | exact tiles | pattern size | guest RAM cap | guest IPC | instruction cap |
| --- | --- | --- | --- | --- | --- | --- |
| `safe` | `clamp(16·physical, 64, 4096)` | 64 | 64 | min(64 MiB, ½ free) | 1 | 150k × scale |
| `auto` | `clamp(64·physical, 256, 16384)` | `clamp(64·physical, 64, 512)` | 64 | min(256 MiB, ½ free) | 2 | 400k × scale |
| `max` | `clamp(256·physical, 1024, 65536)` | `clamp(128·physical, 128, 1024)` | 128 | min(512 MiB, ½ free) | 4 | 1.2M × scale |

`scale = clamp(logical / 4, 0.5, 4)` keeps a 128-thread host from being asked to interpret millions
of instructions per frame. Guest RAM is always clamped to 16 MiB–512 MiB and never exceeds half of
currently free RAM. The default is `--auto-spec auto`; `--auto-spec safe|max` picks a different
policy, and `--auto-spec off` restores the deterministic `Engine()` defaults.

Explicit flags always win over the probe: `--cores`, `--tiles`, `--pattern-size`, `--vm-ram`,
`--vm-ipc` and `--vm-max-inst` are applied after the auto pass. The same policy is exposed through
`probe_system()`, `auto_specs(mode)` and `apply_auto_specs(params, mode)` in Python, and through
`gt_probe_system`, `gt_system_json`, `gt_auto_specs`, `gt_auto_specs_json` and `gt_params_auto` in
the C ABI. Direct `Engine()` construction keeps fixed defaults so tests and embeddings remain
machine-independent.

## Multi-tenant fabric

`--multi` runs AI, robotics and HPC on the same die. Each tenant owns a contiguous row-major band of
sectors, the scheduler moves sectors every fourth frame by proportional fairness with hysteresis
(`gap = owned_share − demand`, move `clamp(gap·10, 1, 12)` sectors, floor of one row = 32 sectors),
and every tenant pays a cross-chiplet penalty for being spread over more chiplets.

Measured after 240 frames (12 MW, 120 W·cm⁻²):

| tenant | sectors | satisfaction | throughput | power | SLO misses |
| --- | --- | --- | --- | --- | --- |
| AI/ML | 209 | 74 % | 6.56 E MAC/s | 2.24 MW | 204 |
| Robotics | 41 | 73 % | 104.8 P MAC/s | 0.10 MW | 208 |
| Supercomputing | 262 | 60 % | 16.76 E MAC/s | 5.57 MW | 240 |
| **fabric** | **512** | — | **23.42 E MAC/s** of 25.24 E MAC/s capacity | **7.91 MW** @ 82.8 °C | overload 1.52 |

The AI and robotics tenants land within one point of each other while the stencil tenant — the one
whose demand is spread over the whole die — accepts the lowest satisfaction instead of thrashing.
`slo_misses` counts frames in which a tenant's SLO was not met, so a saturated fabric is visible
rather than hidden.

## Physics depth

| quantity | how it is derived | measured |
| --- | --- | --- |
| switching energy | `½·C_eff·Vdd²·(1 + wire_frac)`, 35 % interconnect | wire heat is reported separately (`wire_w`) |
| gate delay | `CV/I` plus wire delay, re-checked against the clock every frame | worst tile delay = 16 % of the period |
| IR droop | `clamp(pdn_droop_frac·W/cm², 0, 0.35)·Vdd` | 42 mV at 83 °C |
| soft error rate | `(flux/3600)·area·ser_frac·exp(−Qcrit/Qcol)` | 0.84 /s on the wafer, **105.6 /s** in orbit (flux 1500) |
| chiplet yield | `100·exp(−D0·A_chiplet)` | **13.5 %** at D0 = 0.25 cm⁻², 8 cm² chiplets (17,592 chiplets) |
| retention | ungated leakage > enforced cap ⇒ gate the fabric until it cools | verified by test, never entered by a healthy preset |

Leakage is *not* throttleable, so when the budget falls below the leakage floor the only honest answer
is a thermal shutdown: the core zeroes every mask, drops leakage to the gated ratio and reports
`fabric.retention = true` until the junction cools 20 % back under the cap. The display prints
`RETENTION` in red and the console adds a `state` line.

## Measured results (120 frames, default 12 MW / 120 W·cm⁻² budget)

| workload | power | junction | clock | throughput | efficiency | workload result |
| --- | --- | --- | --- | --- | --- | --- |
| AI/ML | 8.58 MW | 80.4 °C | 3.62 GHz | 26.82 E MAC/s (53.64 E FLOPS) | 3.13 T MAC/J | **97.7 %** digit accuracy (97.8 % at 140 frames) |
| Robotics | 4.21 MW | 93.9 °C | 2.99 GHz | 14.64 E MAC/s (29.28 E FLOPS) | 3.48 T MAC/J | 14.7° RMS tracking error, 1.91 N·m peak |
| Supercomputing | 9.57 MW | 76.8 °C | 3.79 GHz | 29.25 E MAC/s (58.50 E FLOPS) | 3.06 T MAC/J | 256 stencil iterations/frame, residual 2.04 |
| Full-system pattern (`wave`) | 8.43 MW | 82.0 °C | 3.60 GHz | 756.2 P MAC/s (1.51 E FLOPS) | 89.8 G MAC/J | 64×64 wave field, amplitude 11.2, residual 0.34 |

The controller is visible in the numbers: the AI fabric settles at 86 % of nominal clock while holding
80.4 °C, the robot workload is locally pinned near its junction ceiling, and the stencil run keeps the
widest thermal spread (66 °C average vs 76.8 °C peak).

## Operating scenarios

`--scenario` selects a package *and* the workload it is rated for; every preset is verified by the
test suite to actually compute (no retention, work produced, inside its junction limit).

| preset | fabric | budget | cooling | ambient | workload | result |
| --- | --- | --- | --- | --- | --- | --- |
| `wafer` (default) | `2^52` | 12 MW | 120 W/cm² | 32 °C | AI | 8.58 MW, 80.4 °C, 3.62 GHz, 26.8 E MAC/s |
| `datacenter` | `2^52` | 18 MW | 160 W/cm² | 20 °C | HPC | 15.33 MW, 74.5 °C, 4.27 GHz, 51.6 E MAC/s |
| `robot` | `2^52` | 6 MW | 70 W/cm² | 46 °C | robotics | 2.18 MW, 94.2 °C, 1.70 GHz, 4.55 E MAC/s |
| `space` | `2^52` | 2 MW | 25 W/cm² | −20 °C | HPC, flux 1500 | 2.00 MW, 25.8 °C, 2.00 GHz, 5.80 E MAC/s, SER 105.6/s |
| `edge` | `2^36` | 140 W | 150 W/cm² | 35 °C | AI | 127 W, 72.0 °C, 1.72 GHz, 378.9 T MAC/s |

```powershell
python gt.py run --scenario datacenter --frames 200
python gt.py run --scenario edge --png reports/edge.png
```

`--turbo 0.4` lets the controller spend transient budget headroom, and `--flux`, `--droop` and
`--wire` expose the reliability/physics knobs directly.

## Interactive display

`python gt.py serve --multi --port 8765` serves a dashboard (`http://127.0.0.1:8765`) that streams
the live framebuffer and telemetry:

* **nine live sliders** — cooling, power budget, clock, ambient, utilisation, turbo, neutron flux,
  wire energy and PDN droop. Moving a slider writes the control in the running engine; the sliders
  re-sync from the engine every poll, so the display can never drift from the model.
* **scrubber** — a 240-frame ring buffer drawn as a die-map filmstrip with a max-temperature
  sparkline; drag the slider or click the canvas to inspect any past frame of the run.
* **sector drill-down** — click a cell (or the scrubber) to fetch `/sector/<n>.json`: owner, tag,
  mask, duty, power, density, temperature, drift, droop, transistor count, on-demand device samples
  and the neighbouring sectors.
* **fault injection** — hard-fault or repair any sector with one click and watch the scheduler
  re-route around it (`spare`/`dead` sectors, `powered` flags).
* **live invariants** — the dashboard polls `/validate.json` and shows `10/10 hold`.
* **trace download** — `/trace.bin` is the compact GTT1 trace of the ring you just watched.

| endpoint | purpose |
| --- | --- |
| `GET /` | dashboard |
| `GET /frame.png` | composited framebuffer with captions |
| `GET /state.json` | geometry, owners, dead/spare flags, duty, temperature, tags, controls |
| `GET /control?key=cooling_w_cm2&value=180` | set one control live |
| `GET /fault?index=160&dead=1` | inject (or clear) a hard fault |
| `GET /sector/100.json` | sector drill-down |
| `GET /validate.json` | the ten physical invariants, right now |
| `GET /trace.bin` | GTT1 trace ring (240 frames) |

## Real Pop!_OS guest in the native window

The fabric simulator is a model, not a PC, so it cannot boot a stock Linux
desktop on its own.  The native window therefore has a second, fully real
mode: it boots the **actual Pop!_OS live media** in QEMU with hardware
acceleration and presents the guest's live framebuffer inside General-Transistor.

```powershell
python gt.py qemu-install                 # once, if qemu-system-x86_64 is absent
python gt.py gui --popos                  # boot the detected Pop!_OS ISO / USB capture
python gt.py gui --popos --popos-iso C:\path\to\pop-os.iso
python gt.py gui --usb                    # boot the Pop!_OS media recorded by `gt usb-read`
python gt.py gui --popos --popos-usb-image reports\usb_head.bin
```

The live initramfs is about 213 MiB compressed and needs roughly **4 GiB** of
guest RAM to unpack; with only 2 GiB the kernel reports
`Initramfs unpacking failed: write error` and never reaches the desktop.  The
window therefore defaults to `--popos-ram 4096`.  The first desktop also takes
a few minutes to appear, especially on an 8 GiB host, because the guest and
host are sharing physical memory.

What is real in this mode:

* QEMU runs the guest on **WHPX** (hardware virtualization) when the host
  offers it, and falls back to TCG.  The window shows the accelerator actually
  selected.
* The UEFI firmware (edk2) loads the genuine ISO/disk bootloader, kernel and
  initrd.  The guest desktop and all installed applications are the real
  Pop!_OS live system.
* The pixels are decoded from the guest's local VNC framebuffer, and every
  keyboard/mouse event is forwarded to the guest.  There is no scripted
  console text and no fake desktop image.
* Verified on this host: the window shows the complete GNOME desktop, top bar,
  dock and the live installer.  `reports/popos_live_desktop.png` is a frame
  decoded from the guest, not a mock-up.
* Media is opened read-only (``-snapshot``); the ISO, the USB stick and its
  capture are never modified.

The fabric telemetry and the 2^52-transistor numbers remain the model described
elsewhere in this README; they are not presented as the guest's hardware.

### Headless USB boot with learned policy

`gt boot` is a headless, scriptable command that boots the Pop!_OS USB capture
(or an ISO) in QEMU/WHPX/TCG and applies an adaptive search policy to maximise
the success rate.  It is the primary automation path for CI and unattended runs;
`gt gui --popos` remains the interactive window.

```powershell
python gt.py boot                       # auto-detect media, run ranked trials
python gt.py boot --trials 3 --accel whpx --timeout 600 --rams 4096
python gt.py boot --dry-run             # show ranked candidates only
python gt.py boot --reset               # discard learned policy state
python gt.py boot --report reports/boot_report.json  # write JSON outcome
```

The command uses the captured USB image `reports/usb_head.bin` (a raw physical-
drive read, 8.11 GiB, Pop!_OS 24.04 amd64) when no explicit `--media` is given.
It requires **QEMU with WHPX** (the host has it at `%LOCALAPPDATA%\General-Transistor\qemu`).

The adaptive policy is a **cost-aware fractional Thompson sampler** (`cost-aware-fractional-thompson-v1`):
it maintains Beta-distribution posteriors over (accel, cpus, ram) tuples, masks
configurations that have hard-failed (e.g. WHPX unavailable), and penalises
expected wall-clock time so fast failures do not starve slower successes.  State
persists to `reports/boot_autotune.json` across runs.

A successful trial reaches `grade ≥ 0.5` (kernel messages visible) or
`grade = 1.0` (GNOME desktop frame detected via VNC framebuffer).  The report
includes per-trial QEMU logs, guest serial output, and an optional screenshot.

### Measured host performance: ILP fabric benchmark

`gt gui --popos` runs `gt_hyper_cli --bench` on the same host while the guest is
alive.  Both paths execute the same real multiply-dependent chain on every CPU
thread; the fabric path keeps four independent chains per thread so the integer
pipeline stays busy, while the scalar path keeps one.  A fresh run on this
4-thread host:

```
##perf cores=4 system_mops=1187.0 fabric_mops=3928.4
```

That is a measured **3.3x** more retired operations per second for the fabric
path than the dependent scalar path on the same silicon.  Repeat runs on this
host have ranged from about **2.8x to 3.3x** as background load changes; both
numbers in each pair are always measured in the same run.  It measures real
ILP, not a projected 2^52 device count, and the window says so.  The guest
itself is a normal hardware-accelerated VM; General-Transistor does not claim
to make a physical CPU faster than itself.

### Virtual component vs host: Duel benchmark

`gt_hyper_cli --duel` runs a multi-metric head-to-head comparison between the
virtual accelerator's datapaths and honest host baselines on the same machine.
The results are reported as parseable `##duel` lines plus a human summary.

Measured on this host (Intel Core i3-10110U, 2C/4T, Windows 11, MinGW):

| metric | GT virtual component | host baseline | ratio | win | note |
| --- | --- | --- | --- | --- | --- |
| ILP fabric (MOPS) | 5,487 | 1,490 | **3.68×** | ✓ | 4 independent chains vs 1 dependent chain per thread |
| GEMM 256³ (GFLOPS) | 18.98 | 3.41 (scalar) | **5.56×** | ✓ | VaccDevice AVX2+FMA vs host naive ikj |
| GEMM 256³ (GFLOPS) | 18.98 | 14.22 (AVX2) | **1.34×** | ✓ | same VM overhead, includes MMIO round-trip |
| SHA-256 1 MiB (MiB/s) | 177.9 | 169.8 | **1.05×** | ✓ | identical algorithm, lower overhead |
| AES-128-ECB (GiB/s) | 0.052 | — | — | — | no host scalar baseline measured |
| DMA 1 MiB (GiB/s) | 4.61 | 5.72 (memcpy) | **0.81×** | ✗ | bounce-buffer copy vs host memcpy |

The `##duel` lines are machine-readable (name, GT value, host value, ratio,
unit, win flag, note).  This is the honest "beats the host" scope: the virtual
accelerator's GEMM and SHA-256 genuinely outrun a scalar host implementation
because they use AVX2/FMA that the host's C++ compiler would also use if
optimisation were enabled; the DMA path is slower because it goes through a
bounce buffer for device isolation.  A guest cannot literally outrun its host
hardware — these are algorithmic/virtual-device advantages, not a claim that
the host silicon is beaten in the general sense.

## Physical invariants

`gt validate` checks ten invariants against the live state; `--multi` checks them for the shared
fabric:

```
result check                           value  detail
PASS   lattice                             0  stride x sectors reproduces the 2^n total
PASS   power balance               7.814e-15  dynamic + leakage must equal the reported total
PASS   power budget                        1  power draw / enforced cap
PASS   thermal envelope                 80.4  hottest sector vs junction limit
PASS   mask and duty bounds                0  duty <= mask <= 1 for every sector
PASS   gating consistency                  0  powered flag must follow the demand mask
PASS   leakage monotonicity            2.862  Ioff at 100 C over Ioff at 60 C
PASS   dvfs consistency            1.267e-06  distance between the filtered clock scale and its target
PASS   thermal follows power          0.9414  correlation between power density and temperature
PASS   slice timing                   0.1609  0 timing failures, worst delay / period

10/10 physical invariants hold
```

The correlation check is skipped while the field is still isothermal (start-up), and the timing check
tolerates a slice that evaluated no devices this frame — both are stated in the `detail` column rather
than silently passing.

## Parameter sweeps

`gt sweep` drives one parameter across a range, runs a batch per point and writes a chart plus a
markdown table into `reports/`:

```
$ python gt.py sweep --param cooling --from 40 --to 240 --steps 5
  cooling=40            7.32E MAC/s   94.5 C  2.96 GHz    4.34 MW
  cooling=90           21.23E MAC/s   85.8 C  3.37 GHz    7.10 MW
  cooling=140          29.74E MAC/s   77.4 C  3.76 GHz    9.41 MW
  cooling=190          35.20E MAC/s   71.3 C  4.04 GHz   11.08 MW
  cooling=240          38.21E MAC/s   65.6 C  4.20 GHz   12.00 MW
```

Sweepable: `cooling`, `power`, `clock`, `ambient`, `utilization`, `turbo`, `flux`, `wire`, `droop`.
Monotone response curves are the point: better cooling buys frequency, and frequency is throughput.

![cooling sweep](reports/sweep_cooling.png)

## Traces

`--trace out.gtt` records every frame — one byte of clock duty plus a deci-kelvin int16 per sector,
about 1.5 kB per frame for the full 512-sector fabric — and `--fault SECTOR:FRAME` hard-faults a
sector mid-run so you can watch the scheduler and the thermal field react.

```python
from pathlib import Path
from generaltransistor import decode_trace

trace = decode_trace(Path("reports/trace.gtt").read_bytes())
print(trace["cols"], trace["rows"], len(trace["frames"]))
print(sum(trace["frames"][-1]["duty"]) / len(trace["frames"][-1]["duty"]))
```

## Build

Requirements: CMake ≥ 3.16, a C++17 compiler (MinGW-w64 or MSVC), Python ≥ 3.9.
The shared library is linked `-static` on MinGW so it has **no runtime DLL dependencies**.

```powershell
python gt.py build          # cmake configure + build into build/bin
python gt.py info           # version, ABI, fabric size
python gt.py specs          # host probe + safe/auto/max policy table
python gt.py align          # verify the alignment contract
build/bin/gt_hyper_test.exe # 720 hypervisor checks (GT_BUILD_HYPER=ON)
```

`cmake -S . -B build -DGT_BUILD_HYPER=OFF` builds everything except the hypervisor and the VM
workload, for a smaller dependency-free core.

No install step is required — `gt.py` (or `gt` / `gt.cmd` in a shell that can resolve it) adds the
`python/` directory to `sys.path`. If you prefer a real package, `pip install -e .` exposes the
`gt` and `generaltransistor` console scripts and enables `python -m generaltransistor`.

## Use

```powershell
python gt.py specs                             # host probe + automatic settings
python gt.py run --frames 240                  # live terminal display (ANSI truecolour)
python gt.py run --workload robot --frames 120 # switch workload
python gt.py run --workload pattern --pattern wave --frames 240 # bare-metal pattern runtime
python gt.py run --workload vm --frames 60     # guest VM on the simulated fabric
python gt.py run --workload vm --vm-isa x86-64 --vm-abi nt --frames 60
python gt.py run --workload vm --vm-isa aarch64 --vm-ram 256 --vm-ipc 4
python gt.py run --multi --frames 240          # three tenants on one fabric
python gt.py run --scenario edge --png out.png # packaged part snapshot
python gt.py serve --port 8765                 # browser display: http://127.0.0.1:8765
python gt.py validate --multi --frames 200     # ten invariants, shared fabric
python gt.py sweep --param cooling --from 40 --to 240 --steps 5
python gt.py report --frames 240               # reports/report.md + reports/report.png
python tests\test_core.py                      # 55 tests, no third-party packages needed
```

Useful flags: `--transistors 2^52`, `--power 12MW`, `--cooling 120`, `--clock 4.2`,
`--ambient 32`, `--tiles 64`, `--demand 0.9`, `--seed 7`, `--multi`, `--shares 40,30,30`,
`--slo 25,25,25`, `--turbo 0.4`, `--flux 1500`, `--droop 0.0006`, `--wire 0.35`,
`--pattern wave|diffusion|graph|tensor|cellular|fft`, `--pattern-size 64`, `--cores 256`,
`--mem-bw 1e9`, `--noc-bw 5e8`, `--latency 80`, `--ipc 4`,
`--auto-spec auto|safe|max|off`, `--vm-isa x86-64|aarch64|riscv64`, `--vm-abi linux|nt`,
`--vm-ram MiB`, `--vm-ipc N`, `--vm-max-inst N`, `--vm-console`, `--no-vm-console`,
`--json metrics.jsonl`, `--trace out.gtt`, `--fault 160:40`, `--record frames/`.

## API

```python
from generaltransistor import create_engine, plot_png

engine = create_engine(multi_tenant=1)
for _ in range(240):
    engine.step()
m = engine.metrics()
print(m["scheduler"]["overload"], [t["sectors"] for t in m["tenants"]])

engine.set_control("cooling", 240.0)     # live knob, returns False for unknown keys
engine.controls()                        # the same table the sliders show
engine.kill_sector(160, True)            # hard fault
engine.sector(100)                       # drill-down + on-demand device physics
v = engine.validate()                    # {"checks": [...], "passed": 10, "failed": 0}

pattern = create_engine(workload="pattern", pattern=0, pattern_size=64)
for _ in range(60):
    pattern.step()
p = pattern.metrics()["workload_data"]
print(p["system_mac_s"], p["noc_util"], p["executed_macs"])

from generaltransistor import auto_specs, probe_system

print(probe_system()["logical_cores"], auto_specs("auto")["vm_max_inst"])
vm = create_engine(workload="vm", vm_isa=2, vm_abi=0)
for _ in range(60):
    vm.step()
guest = vm.metrics()["workload_data"]
print(guest["guest_instructions"], guest["guest_faults"])
print(vm.console().splitlines()[0])
vm.close()

png = plot_png("cooling", "W/cm2", xs, [("mac/s", mac, (120, 200, 255))])
engine.close()
```

The C ABI (`include/gt/capi.h`) is plain `extern "C"` with 8-byte fields only, so it is
consumable from ctypes, cffi, C# or Rust without a shim. `python/generaltransistor/reference.py`
implements the same surface in pure Python, so `--engine python` (or a missing binary) still answers
`metrics`, `set_control`, `sector`, `validate` and the trace format.

## Layout

```
include/gt/    core.hpp (params, fabric, device, engine), capi.h, draw.hpp, system.hpp
src/           device.cpp  workload.cpp  vm_workload.cpp  engine.cpp  display.cpp
               system.cpp  capi.cpp  main.cpp
hyper/         hypervisor foundation: include/gt/hyper.hpp, src/, tests/, README.md
python/        generaltransistor/  capi.py  display.py  cli.py  server.py  reference.py  trace.py
               generaltransistor/assets/display.html (dashboard)
tests/         test_core.py (55 tests)
reports/       generated reports, snapshots, sweep charts, traces
```

## Notes and limits

* The fabric is a **model**, not a cycle-accurate netlist: the intent is credible electro-thermal
  behaviour at a scale nobody can simulate exactly, with the modelling split documented above.
* `--workload pattern` is a full-system **pattern simulation**, not a guest ISA/OS emulator: the
  kernels run bare metal on the modelled fabric, and there is deliberately no operating system in
  the loop. Its six kernels are deterministic and renormalized so long runs stay finite.
* The `hyper/` module and the `vm` workload are a **hypervisor foundation**, not a production
  hypervisor. They run small RV64IM/x86-64/AArch64 images against a paravirtual syscall ABI; they do
  not boot stock Windows or Linux, and they are not a security sandbox. The RISC-V guest is fully
  executable; x86-64 and AArch64 are integer subsets.
* Automatic specs only replace host-bound fields (`cores`, `exact_tiles`, `pattern_size`, guest RAM,
  guest IPC and the instruction cap). Direct `Engine()` construction keeps the deterministic
  defaults documented above, and explicit CLI flags override the probe.
* `gt.py run --engine auto` falls back to the pure-Python reference engine if the shared library is
  missing; the CLI prints which engine served the numbers. `probe_system()` and `auto_specs()` also
  have a pure-Python fallback, so `gt.py specs` works before the C++ core is built.
* Leakage is a hard floor: below it the fabric enters retention and produces no work. That is a
  modelled behaviour, not a bug — and the test suite pins it.
* Timestep is 0.25 ms of simulated time per frame; 240 frames = 60 ms.
* Requires no GPU and no network access.

MIT licensed. © ESS KS Life Tech.
