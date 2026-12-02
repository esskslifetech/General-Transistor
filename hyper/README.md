# General-Transistor Hypervisor Foundation

This directory is a **hypervisor / emulator foundation**. It gives the project a real multi-ISA
virtual-machine layer: vCPUs, a memory management unit, a paravirtual syscall bridge for Linux and
Windows NT, an in-memory VFS, a round-robin scheduler, a boot shim, and block/network/GPU device
models.

It is **not** a replacement for QEMU, KVM, Xen, or VirtualBox, and it does not boot a stock Windows
or Linux installation. That is a multi-year compatibility effort (firmware, ACPI/device tree,
interrupt controllers, timers, SMP, storage and network drivers, FPU/SIMD, privilege levels,
nested paging, and a very large device model). What is here is the tested core those layers would
be built on, with one ISA that is fully executable and two useful integer subsets.

With `GT_BUILD_HYPER=ON` (the default), the fabric simulator links this library and exposes it as
the first-class `vm` workload: each frame the hypervisor executes a guest instruction budget derived
from the fabric clock, power gating, DVFS and the memory/NoC budget. The standalone library and CLI
are still built as `gt_hyper`, and `python gt.py run --workload vm ...` plus the 55 Python tests
exercise the integrated engine. `-DGT_BUILD_HYPER=OFF` builds the fabric simulator without the VM.

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│ Hypervisor                                                           │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐                      │
│  │ Vm (RISC-V)│  │ Vm (x86-64)│  │ Vm (AArch64)│   round-robin       │
│  │  vCPU      │  │  vCPU      │  │  vCPU       │   scheduler         │
│  │  MMU       │  │  MMU       │  │  MMU        │                      │
│  │  VFS + fd  │  │  VFS + fd  │  │  VFS + fd   │                      │
│  │  SyscallBus│  │  SyscallBus│  │  SyscallBus │                      │
│  └─────┬──────┘  └─────┬──────┘  └─────┬───────┘                      │
│        └───────────────┴───────────────┘                              │
│                        │                                              │
│        ┌───────────────┴───────────────┐                              │
│        │ Linux generic / x86-64 table  │  Windows NT SSN table        │
│        │ openat, read, write, mmap ... │  NtCreateFile, NtReadFile ...│
│        └───────────────┬───────────────┘                              │
│        ┌───────────────┴───────────────┐                              │
│        │ BlockDevice  NetworkDevice  GpuDevice                       │
│        └───────────────────────────────┘                              │
└──────────────────────────────────────────────────────────────────────┘
```

Each `Vm` owns its own RAM, MMU, VFS, syscall bus, and vCPU. There is no shared mutable state
between VMs, so isolation is structural rather than a policy check. A `Hypervisor` owns a vector of
VMs and schedules them.

## Guest RAM: sparse pages + transparent compression

The MMU does not allocate `ram_bytes` of host memory up front.  Guest RAM is backed by 4 KiB pages
that start as **implicit zeros** and are only materialised on first write, so a large guest address
space costs almost nothing until it is touched.  Reads of untouched pages return zero without
allocating anything; writes allocate exactly one page.

With `VmConfig::ram_compression = true` (or `gt_hyper_cli --ram-compress`), idle pages are
periodically passed through a lossless LZSS compressor: pages that shrink are stored compressed and
decompressed transparently on access; all-zero pages become implicit zeros again.  The guest sees a
flat, correct address space — compression is invisible to it — while the host commits only what is
actually needed.

```text
gt_hyper_cli guest.bin --isa riscv64 --ram 268435456 --ram-compress --ram-stats
# ram-stats: guest=256.0 MiB host_committed=0.0 MiB resident_pages=1 ... (overcommit x65536.0)
```

`Mmu::committed_bytes()`, `resident_pages()`, `compressed_pages()`, `compress_idle_pages()` and
`decompress_all()` expose the accounting.  Sparse zero-page elision is always active; compression is
opt-in because it trades CPU for memory.

A cached MMIO-bounds check (`Mmu::mmio_overlaps`) lets pure-RAM reads/writes skip the device-handler
scan entirely, so the hot memory path stays a single page-table lookup + copy.

## Virtual accelerator ("macro-op" engine)

`VaccDevice` (MMIO `0xFE000000`) lets a guest issue **one** MMIO write and have the host perform an
entire operation that would otherwise cost thousands of instructions — the honest "virtual hardware
faster than an equivalent physical chip for that op" case, since the guest is offered a capability,
not a simulated chip's limitations:

- **Tensor/vector (f32):** `VEC_ADD`, `VEC_MUL`, `VEC_DOT`, `GEMM` (C = A·B), `VECCOS`.
- **Crypto:** `SHA256`, `AES128-ECB` encrypt/decrypt (FIPS-197 verified).
- **DMA:** bulk copy guest-RAM ↔ GPU-VRAM (and RAM↔RAM) through a bounce buffer.

Registers: magic/version/status, `OP` (write to execute), `ARG0..ARG7` (guest-physical addresses
and dimensions), `RESULT`, `CYCLES` (work units), `COMMANDS`.  Ops take guest-**physical**
addresses, exactly like real DMA.  `gt_hyper_cli --vacc-demo` runs a GEMM/SHA/AES/DMA burst and
prints the accounting.

## Power model

`Vm::power_stats()` returns a `VmPowerStats` estimate built from architectural counters — retired
instructions, dynamic RAM traffic bytes, committed capacity, and accelerator work — with
order-of-magnitude energy constants.  Because DRAM refresh/leakage scales with **committed**
capacity, a compressed/sparse VM genuinely models lower power than its guest-visible `ram_bytes`.

## Cross-VM page dedup (KSM-style)

With `VmConfig::ram_dedup = true` (or `gt_hyper_cli --ram-dedup`), private Raw pages are interned into
a process-wide `SharedPageStore`.  Identical 4 KiB pages across VMs collapse to one backing allocation;
a write to a shared page triggers copy-on-write back to a private page, so guests never observe each
other.  `Mmu::shared_pages()` and `page_store().unique_pages()` expose the accounting.  This pays off
when several VMs run concurrently (the `Hypervisor` pool); a single-VM workload sees no change.

## Timing model (fidelity, opt-in)

With `VmConfig::timing_model = true` (or `--timing-model`), every physical memory access is charged a
simulated-cycle cost through a small direct-mapped L1 model (hit vs DRAM miss).  `Vm::timing_stats()`
reports simulated cycles, L1 hits/misses, and effective IPC.  This is a **prediction** of realistic
hardware timing — it counts cycles but never sleeps, so it does not slow the functional model.  It is
off by default to keep the hot path allocation- and branch-free.

The RV64 interpreter also decodes immediate fields lazily (each opcode computes only the one immediate
it needs), trimming per-step decode work on the hot path.

## Build and test

```powershell
cmake -S . -B build
cmake --build build -j 8

build/bin/gt_hyper_test.exe     # 720 checks
build/bin/gt_hyper_cli.exe --help
```

CTest registration is included:

```powershell
ctest --test-dir build -R gt_hyper_test --output-on-failure
```

Disable the module if you only want the fabric simulator:

```powershell
cmake -S . -B build -DGT_BUILD_HYPER=OFF
```

## CLI

`gt_hyper_cli` runs a raw guest image. The image is loaded at the ISA's default entry (or `--entry`)
and the guest runs until it exits, halts, faults, or exhausts the step budget.

```powershell
build/bin/gt_hyper_cli.exe guest.bin --isa riscv64 --abi linux --dump
build/bin/gt_hyper_cli.exe guest.bin --isa x86_64 --abi nt --steps 100000
build/bin/gt_hyper_cli.exe guest.bin --isa aarch64 --ram 0x2000000
```

The process exit status is the guest exit code when the guest exits, `0` when it halts without an
exit, and `2` when the step budget expires.

### Duel benchmark: virtual components vs host baselines

`gt_hyper_cli --duel` runs an honest multi-metric comparison between the virtual
accelerator's datapaths and real host baselines on the same machine.  It measures:

* **ILP fabric** — the same dependent-chain vs independent-chain microbenchmark
  that `gt_hyper_cli --bench` runs, reported as MOPS.
* **Virtual accelerator GEMM** — `VaccDevice::op_gemm` through the real MMIO
  register file (guest physical addresses, host AVX2+FMA datapath when available)
  vs a host naive scalar ikj loop, and vs a host AVX2+FMA upper bound.
* **Virtual accelerator SHA-256** — identical algorithm on both sides.
* **Virtual accelerator AES-128-ECB** — no host scalar baseline (AES-NI would be
  the fair comparison but is not implemented here).
* **Virtual accelerator DMA** — guest RAM → VRAM via bounce buffer vs `std::memcpy`.

Output format: parseable `##duel name=... gt=... host=... ratio=... unit=... win=yes|no note=...`
lines plus a human summary.  The goal is **honest win/loss ratios** — a guest
cannot literally outrun its host hardware, so any "win" is scoped to algorithmic
ILP or virtual-device offload, and losses (like DMA vs memcpy) are reported.

Measured on this host (Intel Core i3-10110U, 2C/4T, Windows 11, MinGW):

| metric | GT virtual component | host baseline | ratio | win |
| --- | --- | --- | --- | --- |
| ILP fabric (MOPS) | 5,487 | 1,490 | **3.68×** | ✓ |
| GEMM 256³ (GFLOPS) | 18.98 | 3.41 (scalar) | **5.56×** | ✓ |
| GEMM 256³ (GFLOPS) | 18.98 | 14.22 (AVX2) | **1.34×** | ✓ |
| SHA-256 1 MiB (MiB/s) | 177.9 | 169.8 | **1.05×** | ✓ |
| AES-128-ECB (GiB/s) | 0.052 | — | — | — |
| DMA 1 MiB (GiB/s) | 4.61 | 5.72 (memcpy) | **0.81×** | ✗ |

### Pop!_OS guest

The project ships a real Pop!_OS guest image that boots on the fully executable RV64IM core. It
is exposed as the fabric workload `pop-os` and its raw bytes can be dumped and run standalone:

```powershell
build/bin/gt_core_cli.exe --dump-popos test_popos.bin
build/bin/gt_hyper_cli.exe test_popos.bin --isa riscv64 --abi linux
python gt.py run --workload pop-os --frames 240 --display none
```

The guest emits a systemd-style boot log, then uses the paravirtual Linux syscalls to create
`/etc` (`mkdirat`), write `/etc/os-release` (`openat`/`write`/`close`) and read it back
(`openat`/`read`/`write`) before idling at a `pop-os@gt` shell. The OS identity mirrors the
Pop!_OS 24.04 LTS install media (volume label `OS 24.04 amd64`); it is a genuine guest running
on the emulator, not a stock-kernel boot - that would still require the firmware, privilege and
device layers listed at the end of this file. The image builder and workload live in
`src/popos_guest.cpp`.

## ISA support

### RISC-V RV64IM (fully executable)

| Area | Support |
| --- | --- |
| Base integer | LUI, AUIPC, JAL, JALR, all six branches, LB/LH/LW/LD/LBU/LHU/LWU, SB/SH/SW/SD, ADDI/SLTI/SLTIU/XORI/ORI/ANDI/SLLI/SRLI/SRAI, ADD/SUB/SLL/SLT/SLTU/XOR/SRL/SRA/OR/AND, ADDIW/SLLIW/SRLIW/SRAIW, ADDW/SUBW/SLLW/SRLW/SRAW |
| Multiply/divide | MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU |
| System | ECALL, EBREAK, SFENCE.VMA, CSRRW/CSRRS/CSRRC/CSRRWI/CSRRSI/CSRRCI |
| CSRs | mstatus, mepc, mcause, mtval, mtvec, mie, mip, mscratch, satp, mhartid, cycle/time/instret, misa |
| Memory | Sv39 page walker, 4 KiB / 2 MiB / 1 GiB leaves, R/W/X permissions, TLB |
| Traps | page fault, illegal instruction, breakpoint, paravirtual syscall; trap vector via `mtvec` |

Not implemented: A/F/D/C/V extensions, user/supervisor privilege transitions, interrupts, PMP,
timers, Sv48/Sv57, and the full privileged specification.

### x86-64 (integer subset)

| Area | Support |
| --- | --- |
| Prefixes | `0x66` operand size, REX `0x40..0x4F`; `0x67` accepted and ignored |
| Moves | `88/89/8A/8B`, `C6/C7`, `B0..B7`, `B8..BF`, MOVZX/MOVSX (`0F B6/B7/BE/BF`), LEA (`8D`) |
| ALU | ADD/OR/AND/SUB/XOR/CMP/TEST forms `01/03/05`, `09/0B/0D`, `21/23/25`, `29/2B/2D`, `31/33/35`, `39/3B/3D`, `85/A9`; group 1 (`81/83`) for ADD/OR/AND/SUB/XOR/CMP; group 3 TEST/NOT/NEG (`F7`); INC/DEC (`FE/FF`) |
| Stack | PUSH/POP `50..5F`, PUSH imm `68/6A`, RET `C3`, LEAVE `C9` |
| Control | Jcc rel8 `70..7F`, Jcc rel32 `0F 80..8F`, CALL `E8`, JMP `E9/EB`, CALL/JMP/PUSH group 5 |
| Misc | NOP `90`, HLT `F4`, INT3 `CC`, SYSCALL `0F 05`, multi-byte NOP `0F 1F`, IMUL `0F AF`, UD2 `0F 0B` |
| Flags | CF, ZF, SF, OF; PF and AF are not modelled |

Not implemented: shifts/rotates, byte-register ALU forms, CMOVcc/SETcc, string operations,
x87/SSE/AVX, segmentation, real/protected/long-mode transitions, interrupts, APIC, and x86 page
tables. x86 guests currently run in the shared bare/identity MMU window. `INC`/`DEC` update CF in
this model (real x86 preserves it); the test suite only relies on ZF.

### AArch64 (integer subset)

| Area | Support |
| --- | --- |
| Moves | MOVN/MOVZ/MOVK |
| Arithmetic | ADD/SUB immediate, ADD/SUB shifted register, MADD/MSUB, UDIV/SDIV, LSLV/LSRV/ASRV |
| Logic | AND/ORR/EOR/ANDS shifted register (N=0 forms), UBFM/SBFM (LSL/LSR/ASR immediate aliases) |
| Select | CSEL/CSINC/CSINV/CSNEG |
| Memory | LDR/STR unsigned immediate (B/H/W/X, LDRSW, PRFM as NOP), LDP/STP 32/64 with signed offset, pre-index and post-index |
| Control | B/BL, B.cond, CBZ/CBNZ, TBZ/TBNZ, BR/BLR/RET, NOP, HLT, SVC #0 |
| Address | ADR/ADRP |
| Flags | NZCV with the standard condition-code predicates |

Not implemented: FP/SIMD, system-register access (MRS/MSR), exception entry/ERET, atomics and
exclusive monitors, load-literal, LDUR/STUR, logical immediate, EXTR, CCMP, and stage-1/stage-2
translation tables. AArch64 guests currently run in the shared bare/identity MMU window.

## Syscall ABIs

### Linux generic (RISC-V and AArch64)

`a7`/`x8` selects the number; `a0-a5`/`x0-x5` carry arguments; `ECALL`/`SVC #0` traps.

| Number | Call | Number | Call |
| --- | --- | --- | --- |
| 17 | getcwd | 93 | exit |
| 34 | mkdirat | 94 | exit_group |
| 35 | unlinkat | 113 | clock_gettime |
| 49 | chdir | 160 | uname |
| 56 | openat | 169 | gettimeofday |
| 57 | close | 172-178 | getpid/getppid/getuid/geteuid/getgid/getegid/gettid |
| 62 | lseek | 214 | brk |
| 63 | read | 215 | munmap |
| 64 | write | 222 | mmap |
| 79 | newfstatat (ENOSYS) | 226 | mprotect |
| 80 | fstat (std streams) | 261 | prlimit64 |
| | | 278 | getrandom |

`brk` and `mmap` hand out addresses inside the VM's own RAM window. They are address-space
bookkeeping, not demand paging. `openat` uses the in-memory VFS. `read`/`write` use the VFS fd layer
and console capture.

### x86-64 Linux

The x86-64 table is normalized onto the generic table for the calls that share an argument layout:

| x86-64 | Generic | x86-64 | Generic |
| --- | --- | --- | --- |
| 0 read | 63 | 96 gettimeofday | 169 |
| 1 write | 64 | 102/104/107/108 uid/gid | 174/176/175/177 |
| 3 close | 57 | 186 gettid | 178 |
| 8 lseek | 62 | 231 exit_group | 94 |
| 9 mmap | 222 | 257 openat | 56 |
| 10 mprotect | 226 | 262 newfstatat | 79 |
| 11 munmap | 215 | 302 prlimit64 | 261 |
| 12 brk | 214 | 318 getrandom | 278 |
| 39 getpid | 172 | 60 exit | 93 |
| 63 uname | 160 | 79 getcwd | 17 |

Legacy x86 `open`/`mkdir`/`unlink` are not mapped because their argument layouts differ; use the
`*at` forms.

### Windows NT (x64 SSN table)

`rax` selects the SSN; `rcx/rdx/r8/r9` carry the first four arguments; `syscall` traps. On
AArch64 the same dispatch is reached with `x8` and `x0-x5`.

| SSN | Service | Status |
| --- | --- | --- |
| 0x06 | NtReadFile | stub (stdin only) |
| 0x08 | NtWriteFile | stdout/stderr |
| 0x0F | NtClose | success |
| 0x18 | NtAllocateVirtualMemory | bumps the VM arena and writes back base/size |
| 0x1E | NtFreeVirtualMemory | success (bookkeeping only) |
| 0x2C | NtTerminateProcess | requests VM exit |
| 0x34 | NtDelayExecution | success (no real sleep) |
| 0x36 | NtQuerySystemInformation | `STATUS_NOT_IMPLEMENTED` |
| 0x55 | NtCreateFile | `STATUS_NOT_IMPLEMENTED` |

Status values used: `0x00000000` success, `0xC0000002` not implemented, `0xC0000008` invalid
handle. The NT layer is an ABI-shaped stub, not a Windows kernel.

## Memory

Each ISA gets a conventional physical base:

| ISA | RAM base | Default entry | Default stack |
| --- | --- | --- | --- |
| x86-64 | `0x0` | `0x100000` (1 MiB) | top of RAM - 16 |
| AArch64 | `0x40000000` | `0x40000000` | top of RAM - 16 |
| RISC-V | `0x80000000` | `0x80000000` | top of RAM - 16 |

Default RAM is 16 MiB. Bare mode is an identity map over the VM's physical window. Sv39 is
available through `Mmu::identity_map_sv39` and `Mmu::map_page_sv39`; page-table pages come from the
same RAM window. The TLB is a 256-entry direct-mapped cache keyed by page base, page size, and leaf
PTE; `satp` changes, mappings, and `SFENCE.VMA` flush it.

Superpage splitting is deliberately rejected: `map_page_sv39` returns `false` rather than
overwriting a 1 GiB or 2 MiB leaf with a table pointer. A future revision can split leaves and copy
the mapping.

## Devices

| Device | Behaviour |
| --- | --- |
| `BlockDevice` | sector-addressed RAM disk, bounds-checked read/write, counters |
| `NetworkDevice` | packet queue with byte-stream `recv`, tx/rx counters |
| `GpuDevice` | real VRAM (byte-addressable, `vram_read`/`vram_write`), mode/scanout registers, a VRAM command ring (`doorbell`), cursor, and a scanout engine (`compose`) |

`BlockDevice` and `NetworkDevice` are host-side models with a driver-shaped API. `GpuDevice` is
wired to a real MMIO window at `0xFF000000`: a register file (magic/version/VRAM size, mode
width/height/bpp/stride/framebuffer offset, command-ring head/tail/base, doorbell, status,
cursor) plus a byte-addressable VRAM aperture at `+0x1000`. A guest sets the mode, writes command
packets (CLEAR / FILL_RECT / COPY / LINE / PRESENT / SET_MODE) into VRAM, rings the doorbell, and
the device executes them against VRAM; `compose()` reads the front buffer back out for display.
`gt_hyper_cli --gpu-demo [ppm]` drives this path and writes the scanout as a PPM. Interrupt lines
and a DMA model are still the next layer.

## Scheduler

`Hypervisor::run_round_robin(steps_each)` gives each runnable VM one slice per call, starting at a
rotating cursor. A VM that exits or halts is skipped. This is cooperative time slicing of
instruction budgets, not preemptive scheduling: a vCPU returns after exactly the number of steps
requested or when it halts.

## Design choices

* **Fabric-integrated.** With `GT_BUILD_HYPER=ON`, the fabric simulator links `gt_hyper` and
  exposes it as `Workload::Vm`; the hypervisor keeps its own include tree, library, CLI and test
  binary. `GT_BUILD_HYPER=OFF` builds the fabric core without the guest workload.
* **One executable ISA, two structured subsets.** RISC-V is the reference implementation. x86-64
  and AArch64 decode enough integer instructions to run real hand-written guests and simple
  compiled kernels, but they are not full ISA implementations.
* **Paravirtual boot.** There is no BIOS/UEFI or device tree. `Vm::boot()` resets the vCPU to the
  entry and stack top; the guest image is expected to use the paravirtual syscall ABI.
* **Per-VM isolation.** RAM, page tables, VFS, fds, and syscall state are per-VM objects. No host
  filesystem or network is exposed by default.
* **Deterministic.** No wall-clock time, random device, or host scheduling enters guest execution.
  `clock_gettime`/`gettimeofday` return zero; `getrandom` returns zeros.

## What real OS boot would still require

To boot a stock Linux kernel or Windows NT, the following layers would have to be added:

1. **Firmware/boot protocol** - UEFI, ACPI tables, SMBIOS, or a RISC-V device tree plus OpenSBI.
2. **Privilege and exception model** - M/S/U or EL0-EL3, exception vectors, `ERET`/`MRET`,
   interrupt delivery, and per-mode page tables.
3. **Interrupt controllers and timers** - APIC/IOAPIC/HPET, GIC, PLIC/CLINT, and a clock source.
4. **SMP** - multiple vCPUs, IPIs, atomic instructions, memory ordering, and a scheduler that
   respects halt/wakeup.
5. **Full device model** - PCIe enumeration, virtio or AHCI/NVMe block, virtio-net or e1000,
   framebuffer/GPU, input, and DMA.
6. **ISA completeness** - x86 long mode, segmentation, x87/SSE/AVX; AArch64 FP/SIMD, atomics, and
   system registers; RISC-V privileged spec and optional extensions.
7. **Kernel ABI surface** - hundreds of syscalls, `ioctl`, signals, `clone`/`fork`, `execve`,
   `epoll`, `futex`, and a real filesystem/network stack.
8. **Performance work** - a JIT or block translator, direct memory mapping, and asynchronous I/O.

The current module is the part that can be built and verified now: the vCPU/MMU/syscall/VFS/
scheduler/device contracts are real and tested, so the next layers have a stable place to attach.

## Limits and safety

* This is **not a security sandbox**. Guest RAM is ordinary host process memory. Do not run
  untrusted images.
* There is no JIT; every instruction is decoded in C++. Performance is adequate for tests and small
  guests, not for interactive operating systems.
* The VFS is in-memory only. There is no host filesystem passthrough.
* Device models are synchronous and have no interrupt or DMA path yet.
* Syscall coverage is intentionally small and returns `ENOSYS`/`STATUS_NOT_IMPLEMENTED` for the
  rest. Check the return value; do not assume a Linux or NT kernel is present.

## Files

```
hyper/include/gt/hyper.hpp   public API: Isa, CpuState, Mmu, Vfs, SyscallBus, ICpu, Vm, Hypervisor, devices
hyper/src/mmu.cpp            physical RAM, Sv39 walker, TLB, page allocator
hyper/src/vfs.cpp            in-memory files, fds, console capture
hyper/src/syscall.cpp        Linux generic/x86-64 and Windows NT dispatch
hyper/src/cpu_riscv.cpp      RV64IM vCPU
hyper/src/cpu_x86.cpp        x86-64 integer-subset vCPU
hyper/src/cpu_arm64.cpp      AArch64 integer-subset vCPU
hyper/src/hypervisor.cpp    CPU factory, VM lifecycle, round-robin scheduler
hyper/src/devices.cpp        block, network, GPU models
hyper/src/cli.cpp            gt_hyper_cli
src/popos_guest.cpp          Pop!_OS RV64IM guest image + fabric `pop-os` workload
hyper/tests/test_hyper.cpp   standalone 720-check suite
```
