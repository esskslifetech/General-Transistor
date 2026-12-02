// General-Transistor hypervisor / emulator foundation.
//
// This module is deliberately separate from the fabric simulator.  It provides
// the architecture a real hypervisor needs: a multi-ISA vCPU abstraction, an
// MMU with Sv39 paging, a paravirtual syscall bridge for Linux and Windows NT,
// an in-memory VFS, a round-robin scheduler, a boot shim and device models.
//
// One ISA (RV64IM) is fully executable.  x86-64 and AArch64 implement a useful
// integer subset.  Running a full Windows or Linux guest requires a real device
// model (ACPI, UEFI, APIC, block/net drivers) and years of compatibility work;
// this module is the tested foundation those layers build on.
#ifndef GT_HYPER_HPP
#define GT_HYPER_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace gt::hyper {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

}  // namespace gt::hyper

#include <functional>

namespace gt::hyper {

// ---------------------------------------------------------------------------
// ISA and ABI identity
// ---------------------------------------------------------------------------
enum class Isa : u8 { X86_64 = 0, Arm64 = 1, RiscV64 = 2 };
const char* isa_name(Isa isa);

enum class SyscallAbi : u8 { Linux = 0, WindowsNt = 1 };
const char* abi_name(SyscallAbi abi);

enum class Access : u8 { Read = 1, Write = 2, Execute = 4 };
inline Access operator|(Access a, Access b) {
  return static_cast<Access>(static_cast<u8>(a) | static_cast<u8>(b));
}
inline bool has_access(Access set, Access want) {
  return (static_cast<u8>(set) & static_cast<u8>(want)) != 0;
}

enum class Trap : u8 {
  None,
  PageFault,
  ProtectionFault,
  IllegalInstruction,
  Syscall,
  Breakpoint,
  Halt,
  Interrupt,
  Firmware  // EFI boot-service call delivered through the vmcall trap
};
const char* trap_name(Trap t);

// x86 page-fault error code bits.
enum PageFaultErr : u64 {
  kPfPresent = 1ull << 0,   // 0 = protection violation, 1 = not-present
  kPfWrite   = 1ull << 1,   // 0 = read, 1 = write
  kPfUser    = 1ull << 2,   // 0 = supervisor, 1 = user
  kPfRsvd    = 1ull << 3,   // reserved bit violation
  kPfFetch   = 1ull << 4,   // instruction fetch
};

// ---------------------------------------------------------------------------
// vCPU state
// ---------------------------------------------------------------------------
struct CpuState {
  Isa isa = Isa::RiscV64;
  u64 pc = 0;
  u64 regs[32] = {};   // x86: RAX..R15; ARM: X0..X30, X31=SP; RISC-V: x0..x31
  u64 csr[8] = {};     // RISC-V CSRs; x86: csr[0]=RFLAGS; ARM: csr[0]=NZCV
  u64 steps = 0;
  u64 instret = 0;
  bool halted = false;
  bool exited = false;
  i64 exit_code = 0;

  // ---- x86-64 long-mode skeleton ------------------------------------------
  u64 cr0 = 0;            // CR0: PE=0, PG=0 => real/unpaged mode
  u64 cr2 = 0;            // CR2: page-fault linear address
  u64 cr3 = 0;            // page-table base (physical)
  u64 cr4 = 0;            // CR4: PAE, PGE, etc.
  u64 cr8 = 0;            // CR8: task priority (APIC TPR)
  u64 efer = 0;           // EFER: LME, LMA, NXE, SVME, etc.
  // ---- x86-64 MSRs for SYSCALL/SYSRET ------------------------------------
  u64 star = 0;           // STAR: kernel/user segment bases
  u64 lstar = 0;          // LSTAR: SYSCALL entry RIP (long mode)
  u64 cstar = 0;          // CSTAR: SYSCALL entry RIP (compat mode)
  u64 sfmask = 0;         // SFMASK: RFLAGS mask on SYSCALL
  u64 kernel_rsp = 0;     // kernel stack pointer (set by OS)
  u64 user_rsp = 0;       // saved user RSP
  int cpl() const { return cs.sel & 3; }  // current privilege level
  u64 rflags() const { return csr[0]; }
  void rflags(u64 v) { csr[0] = v; }

  // ---- x86-64 SSE / SSE2 state --------------------------------------------
  // A real 128-bit register file.  SSE/SSE2 instructions operate on these, so
  // a 64-bit guest that takes an SSE code path (selected via CPUID) genuinely
  // executes vector/scalar floating point and packed integer math.
  struct Xmm { u64 lo = 0; u64 hi = 0; };
  Xmm xmm[16]{};
  u32 mxcsr = 0x1F80;   // reset value: all exceptions masked, round-to-nearest

  // Long-mode helpers: paging is active when CR0.PG (bit 31) is set; 64-bit
  // (IA32e) mode is active when EFER.LMA (bit 8) is also set.
  bool paging_enabled() const { return (cr0 & (1ull << 31)) != 0; }
  bool long_mode() const { return paging_enabled() && (efer & (1ull << 8)) != 0; }
  bool interrupts_enabled() const { return (csr[0] & (1ull << 9)) != 0; }  // IF
  void set_interrupts(bool on) {
    if (on) csr[0] |= (1ull << 9);
    else csr[0] &= ~(1ull << 9);
  }

  // Segment registers: selector + base + limit (flat model by default).
  struct Seg { u16 sel = 0; u64 base = 0; u64 limit = ~0ull; u8 type = 0; };
  Seg cs{0x08, 0, ~0ull, 0x0A};   // execute/read
  Seg ds{0x10, 0, ~0ull, 0x02};   // read/write
  Seg es{0x10, 0, ~0ull, 0x02};
  Seg ss{0x10, 0, ~0ull, 0x02};
  Seg fs{0, 0, ~0ull, 0};
  Seg gs{0, 0, ~0ull, 0};

  // Descriptor table registers.
  struct Dtr { u64 base = 0; u16 limit = 0; };
  Dtr idtr{};
  Dtr gdtr{};

  u64 last_rip = 0;      // RIP before the current instruction (for #NP/#SS)
};

struct StepResult {
  Trap trap = Trap::None;
  u64 fault_addr = 0;
  u64 fault_cause = 0;   // page-fault error code or interrupt vector
  u64 syscall_nr = 0;
  i64 syscall_ret = 0;
  bool handled = false;
  u64 next_rip = 0;      // explicit RIP override (far jumps, sysret, iret)
  bool rip_override = false;
};

// ---------------------------------------------------------------------------
// Process-wide store of canonical 4 KiB page contents.  VMs that enable dedup
// intern their Raw pages here; identical pages across VMs collapse to one
// backing allocation (KSM-style).  Collision-safe: a strong hash buckets
// candidates and full bytes are compared before sharing.
class SharedPageStore {
 public:
  // Return the canonical shared copy of `page` (4096 bytes).  If an identical
  // page was already interned, the existing instance is returned (refcounted).
  std::shared_ptr<const std::vector<u8>> intern(const std::vector<u8>& page);
  // Total bytes currently held by the store (one copy per unique page).
  u64 total_bytes() const;
  u64 unique_pages() const;

 private:
  std::unordered_map<u64, std::vector<std::shared_ptr<const std::vector<u8>>>> by_hash_;
  mutable std::mutex mutex_;
};

// MMU: physical RAM + Sv39 virtual memory
// ---------------------------------------------------------------------------
class Mmu {
 public:
  explicit Mmu(u64 ram_bytes, u64 phys_base = 0);

  u64 ram_size() const { return ram_bytes_; }
  u64 phys_base() const { return base_; }

  // ---- memory overcommit statistics ---------------------------------------
  // Guest RAM is backed by 4 KiB pages that start as implicit zeros and are
  // only materialised on first write.  Pages that compress well can optionally
  // be stored compressed (lossless), so a guest can be given a much larger
  // address space than the host physically commits.  These counters report the
  // real host footprint versus the guest-visible size.
  u64 committed_bytes() const;   // bytes the host actually stores for RAM
  u64 resident_pages() const;    // pages with non-zero state
  u64 compressed_pages() const;
  void compress_idle_pages();    // compress Raw pages that shrink (lossless)
  void decompress_all();         // bring every page back to Raw (for debugging)
  bool compression_enabled() const { return compression_enabled_; }
  void set_compression_enabled(bool v) { compression_enabled_ = v; }
  // Dynamic memory-traffic counters (bytes) for the power model.
  u64 mem_read_bytes() const { return mem_read_bytes_; }
  u64 mem_write_bytes() const { return mem_write_bytes_; }

  // ---- cross-VM page dedup (KSM-style) ------------------------------------
  // When enabled, Raw pages are interned into a process-wide store so identical
  // pages across VMs share one backing allocation (copy-on-write on access).
  bool dedup_enabled() const { return dedup_enabled_; }
  void set_dedup_enabled(bool v) { dedup_enabled_ = v; }
  u64 shared_pages() const;                 // count of COW-shared pages
  bool dedup_idle_pages();                  // fold Raw pages into the store
  static SharedPageStore& page_store();     // the process-wide store

  // ---- opt-in timing model (fidelity, not a slowdown) ---------------------
  // When enabled, every physical memory access is charged a simulated-cycle
  // cost through a tiny direct-mapped L1 model (hit vs DRAM miss).  This is a
  // *prediction* of realistic hardware timing — it counts cycles but does not
  // sleep, so it never makes the functional model slower.  Off by default.
  bool timing_enabled() const { return timing_enabled_; }
  void set_timing_enabled(bool v) { timing_enabled_ = v; }
  u64 sim_cycles() const { return sim_cycles_; }
  u64 l1_hits() const { return l1_hits_; }
  u64 l1_misses() const { return l1_misses_; }

  bool read_phys(u64 pa, void* dst, std::size_t n) const;
  bool write_phys(u64 pa, const void* src, std::size_t n);
  // DMA-class block copy between two guest-physical ranges that both live in
  // RAM.  Copies page by page straight between the backing pages (a single
  // pass instead of read-to-bounce + bounce-to-destination), and refuses any
  // range that intersects an MMIO window.  This is the fast path a bus-master
  // device uses for RAM -> RAM transfers.
  bool copy_phys(u64 dst, u64 src, u64 n);
  bool read_phys_u8(u64 pa, u8& v) const;
  bool read_phys_u16(u64 pa, u16& v) const;
  bool read_phys_u32(u64 pa, u32& v) const;
  bool read_phys_u64(u64 pa, u64& v) const;
  bool write_phys_u8(u64 pa, u8 v);
  bool write_phys_u16(u64 pa, u16 v);
  bool write_phys_u32(u64 pa, u32 v);
  bool write_phys_u64(u64 pa, u64 v);

  void set_satp(u64 v) { satp_ = v; flush_tlb(); }
  u64 satp() const { return satp_; }
  void flush_tlb();

  bool translate(u64 va, Access access, u64& pa) const;

  bool read(u64 va, void* dst, std::size_t n);
  // Bare identity RAM copy. Skips the page walk when paging is off and the
  // range sits entirely in guest RAM, outside any MMIO window.
  bool copy_identity(u64 va, void* dst, std::size_t n) const;
  bool write(u64 va, const void* src, std::size_t n);
  // Write watchpoint: the Mmu records the first virtual address in a store's
  // range that intersects the watched address, so a debugger can stop exactly
  // when the guest writes a given byte.  Disabled by default.
  void set_watch_write(u64 va) { watch_write_va_ = va; watch_write_hit_ = false; }
  void clear_watch_write() { watch_write_va_ = ~0ull; }
  bool watch_write_hit() const { return watch_write_hit_; }
  u64 watch_write_va() const { return watch_write_va_; }
  void set_watch_skip(u64 n) { watch_skip_ = n; }
  u64 watch_write_hits() const { return watch_hits_; }
  bool read_u8(u64 va, u8& v);
  bool read_u16(u64 va, u16& v);
  bool read_u32(u64 va, u32& v);
  bool read_u64(u64 va, u64& v);
  bool write_u8(u64 va, u8 v);
  bool write_u16(u64 va, u16 v);
  bool write_u32(u64 va, u32 v);
  bool write_u64(u64 va, u64 v);

  // Build an Sv39 identity map covering [0, bytes).  Uses 2 MiB leaves, so the
  // covered window is rounded up and limited to 1 GiB.
  void identity_map_sv39(u64 bytes);
  bool map_page_sv39(u64 va, u64 pa, u64 flags);
  u64 alloc_page();
  // Physical address one past the last page handed out by the bump allocator.
  // Everything in [phys_base, alloc_high()) is genuinely in use (page tables,
  // EFI tables, loaded image, firmware pools) and must never be handed to a
  // guest bootloader as free memory.
  u64 alloc_high() const { return base_ + next_page_; }

  // ---- x86-64 paging ------------------------------------------------------
  // Translate using 4-level long-mode paging when CR0.PG=1, EFER.LME=1,
  // CR4.PAE=1.  Returns false on page fault; sets *error_code.
  bool translate_x86(u64 va, Access access, u64& pa, u64& error_code) const;
  u64 page_table_root() const { return cr3_; }
  void set_cr3(u64 v) { cr3_ = v; flush_tlb(); }
  u64 cr3() const { return cr3_; }
  void set_x86_paging(bool v) { x86_paging_ = v; }
  bool x86_paging() const { return x86_paging_; }
  // INVLPG currently clears the small x86 translation cache as a whole.
  void flush_x86_tlb();
  u64 last_fault_code() const { return last_fault_code_; }

  // ---- MMIO ---------------------------------------------------------------
  struct MmioHandler {
    u64 start = 0;     // guest-physical start (inclusive)
    u64 end = 0;       // guest-physical end (exclusive)
    std::function<bool(u64 offset, u64& value, int size, bool is_write)> fn;
  };
  void mmio_register(u64 start, u64 end,
                     std::function<bool(u64 offset, u64& value, int size,
                                        bool is_write)> fn);
  // True when [pa, pa+n) overlaps any registered MMIO window.  Used by the
  // read/write fast path to skip the handler scan for pure-RAM accesses.
  bool mmio_overlaps(u64 pa, u64 n) const;
  bool mmio_read(u64 pa, u64& value, int size) const;
  bool mmio_write(u64 pa, u64 value, int size);

 private:
  static bool check_perm(u64 pte, Access access);

  // One 4 KiB guest-RAM page.  state: 0 = implicit zero (no storage),
  // 1 = raw 4096 bytes (private), 2 = losslessly compressed blob in data,
  // 3 = shared raw page (canonical bytes in `shared`, copy-on-write on access).
  struct RamPage {
    u8 state = 0;
    u8 reserved = 0;
    u16 pad = 0;
    std::vector<u8> data;  // private raw (state 1) or compressed blob (state 2)
    // state 3: canonical 4096-byte content shared across VMs.  Writes trigger
    // copy-on-write back to a private Raw page.
    std::shared_ptr<const std::vector<u8>> shared;
  };
  std::vector<RamPage> ram_pages_;
  u64 ram_bytes_ = 0;
  bool compression_enabled_ = false;
  bool dedup_enabled_ = false;
  bool timing_enabled_ = false;
  mutable u64 sim_cycles_ = 0;
  mutable u64 l1_hits_ = 0;
  mutable u64 l1_misses_ = 0;
  // 64-set direct-mapped L1 model, 64-byte lines.  Stores tag+1 (0 = empty).
  mutable std::array<u64, 64> l1_tags_{};
  mutable u64 mem_read_bytes_ = 0;
  u64 mem_write_bytes_ = 0;
  // Mutable scratch used to decompress a page for a read without promoting it
  // to Raw (keeps the host footprint low while a page stays compressed).
  mutable std::vector<u8> decompress_scratch_;

  // Page helpers.  ensure_raw() materialises a page as 4096 raw bytes
  // (decompressing if needed).  read_page() copies from a page, decompressing
  // into the scratch buffer for compressed pages.
  void ensure_raw(RamPage& pg);
  void read_page(const RamPage& pg, u32 page_off, u8* dst, std::size_t n) const;
  // Pure-RAM page copy (bounds-checked).  Called directly by read_phys/write_phys
  // on the fast path and after MMIO dispatch on the slow path.
  bool ram_read(u64 pa, void* dst, std::size_t n) const;
  bool ram_write(u64 pa, const void* src, std::size_t n);
  // Charge a simulated-cycle cost for one physical access through the L1 model.
  void timing_model_access(u64 pa) const;
  // Lossless LZSS over a 4096-byte page.  Returns compressed bytes, or an empty
  // vector if compression would not shrink the page.
  static std::vector<u8> compress_page(const u8* src, std::size_t n);
  static bool decompress_page(const std::vector<u8>& blob, u8* dst,
                              std::size_t n);

  u64 base_ = 0;
  u64 satp_ = 0;
  u64 cr3_ = 0;                 // x86 page-table root
  bool x86_paging_ = false;     // x86: CR0.PG enabled
  mutable u64 last_fault_code_ = 0;
  u64 watch_write_va_ = ~0ull;  // ~0 = disabled
  mutable bool watch_write_hit_ = false;
  u64 watch_skip_ = 0;
  u64 watch_hits_ = 0;
  u64 next_page_ = 0x1000;
  struct TlbEntry {
    u64 tag = ~0ull;
    u64 pte = 0;
    u64 mask = 0;
  };
  mutable std::array<TlbEntry, 256> tlb_{};
  struct X86TlbEntry {
    u64 tag = ~0ull;
    u64 pte = 0;
    u64 mask = 0;
  };
  mutable std::array<X86TlbEntry, 256> x86_tlb_{};
  std::vector<MmioHandler> mmio_;
  // Cached [min start, max end) of all MMIO windows, for the RAM fast path.
  u64 mmio_lo_ = ~0ull;
  u64 mmio_hi_ = 0;
};

// ---------------------------------------------------------------------------
// Virtual file system
// ---------------------------------------------------------------------------
struct FileStat {
  u64 ino = 0;
  u64 size = 0;
  bool is_dir = false;
};

class Vfs {
 public:
  Vfs();

  bool mkdir(const std::string& path);
  bool create(const std::string& path);
  bool write_file(const std::string& path, const std::string& data);
  bool read_file(const std::string& path, std::string& out) const;
  bool exists(const std::string& path) const;
  bool stat(const std::string& path, FileStat& out) const;
  bool unlink(const std::string& path);

  // File descriptors.  0/1/2 are stdin/stdout/stderr and are not VFS slots.
  int open(const std::string& path, int flags);
  i64 read(int fd, void* dst, std::size_t n);
  i64 write(int fd, const void* src, std::size_t n);
  i64 seek(int fd, i64 offset, int whence);
  bool close(int fd);

  // Host filesystem passthrough: mount a host directory as the guest root.
  // When set, paths not found in the in-memory VFS are resolved against the
  // host filesystem (read-only by default; writes go to in-memory overlay).
  void set_host_root(const std::string& path) { host_root_ = path; }
  const std::string& host_root() const { return host_root_; }
  bool host_enabled() const { return !host_root_.empty(); }

  const std::string& console() const { return console_; }
  void console_write(const std::string& text) { console_ += text; }
  void clear_console() { console_.clear(); }

  static constexpr int kMaxFds = 64;
  static constexpr int kO_RdOnly = 0;
  static constexpr int kO_WrOnly = 1;
  static constexpr int kO_RdWr = 2;
  static constexpr int kO_Creat = 0x40;
  static constexpr int kO_Trunc = 0x200;
  static constexpr int kO_Append = 0x400;

 private:
  struct Entry {
    bool is_dir = false;
    std::string data;
    u64 ino = 0;
  };
  struct OpenFile {
    bool used = false;
    std::string path;
    std::size_t pos = 0;
    int flags = 0;
  };

  static std::string normalize(const std::string& path);
  static std::string parent_of(const std::string& path);
  static std::string base_of(const std::string& path);
  Entry* find(const std::string& path);
  const Entry* find(const std::string& path) const;
  bool parent_is_dir(const std::string& path) const;

  std::map<std::string, Entry> files_;
  std::array<OpenFile, kMaxFds> fds_{};
  std::string console_;
  u64 next_ino_ = 1;
  std::string host_root_;
};

// ---------------------------------------------------------------------------
// Syscall bridge
// ---------------------------------------------------------------------------
struct SyscallResult {
  bool handled = false;
  i64 value = -1;
};

class SyscallBus {
 public:
  SyscallBus(Vfs& vfs, Mmu& mmu, SyscallAbi abi);

  SyscallResult dispatch(Isa isa, u64 nr, const u64 args[6]);

  SyscallAbi abi() const { return abi_; }
  void set_abi(SyscallAbi abi) { abi_ = abi; }

  bool exit_requested() const { return exit_requested_; }
  i64 exit_code() const { return exit_code_; }
  void request_exit(i64 code) {
    exit_requested_ = true;
    exit_code_ = code;
  }
  // Clear the exit latch and restore the brk/mmap arenas for a fresh boot.
  void reset();

 private:
  SyscallResult linux_syscall(Isa isa, u64 nr, const u64 args[6]);
  SyscallResult nt_syscall(Isa isa, u64 nr, const u64 args[6]);

  bool read_cstr(u64 va, std::string& out);
  bool write_guest(u64 va, const void* src, std::size_t n);

  Vfs& vfs_;
  Mmu& mmu_;
  SyscallAbi abi_;
  bool exit_requested_ = false;
  i64 exit_code_ = 0;
  u64 brk_ = 0x20000000ull;
  u64 next_map_ = 0x30000000ull;
};

// ---------------------------------------------------------------------------
// vCPU interface
// ---------------------------------------------------------------------------
class ICpu {
 public:
  virtual ~ICpu() = default;
  virtual Isa isa() const = 0;
  virtual void reset(u64 entry, u64 stack_top) = 0;
  virtual StepResult step(Mmu& mmu, SyscallBus& bus) = 0;
  virtual CpuState& state() = 0;
  virtual const CpuState& state() const = 0;
  // Port I/O bus.  x86 has a separate 64 KiB I/O address space; a real
  // machine routes those cycles to the chipset, not to RAM.  The Vm installs
  // callbacks so IN/OUT reach the 16550 UART, the 8254 PIT, the 8042 and the
  // PCI configuration mechanism instead of being swallowed by the decoder.
  // Other ISAs ignore this (default no-op).
  virtual void set_io_callbacks(std::function<u32(u16, int)> /*in*/,
                                std::function<void(u16, u64, int)> /*out*/) {}
};

std::unique_ptr<ICpu> make_cpu(Isa isa);

// ---------------------------------------------------------------------------
// Interrupt controller skeleton: IDT, exception vectors, timer IRQ.
// ---------------------------------------------------------------------------
class InterruptController {
 public:
  InterruptController();

  // Raise a hardware IRQ (0-15).
  void raise_irq(int irq);
  // Return true if any interrupt is pending.
  bool pending() const { return irq_pending_ != 0 || exc_pending_ != 0; }
  // Pop the highest-priority pending exception/vector; returns -1 if none.
  int pop();

  // IDT: 256 handler addresses (simplified: just offsets, all in kernel ring 0).
  std::array<u64, 256> idt{};

  // Programmable interval timer (PIT-like).  interval in ticks; counter
  // decrements each tick and raises IRQ 0 when it reaches zero.
  void timer_tick();
  void timer_set_interval(u64 ticks);
  void timer_enable(bool on);

 private:
  u64 irq_pending_ = 0;       // bitmask of pending IRQs
  u64 exc_pending_ = 0;       // bitmask of pending exceptions
  u64 timer_counter_ = 0;
  u64 timer_interval_ = 0;
  bool timer_enabled_ = false;
};

// ---------------------------------------------------------------------------
// Local APIC.  A genuine, register-compatible model of an Intel local APIC:
// MMIO at 0xFEE00000, the Spurious Vector Register gates delivery, the IRR /
// ISR / TPR implement priority arbitration, EOI retires the in-service vector,
// and the programmable timer raises its LVT vector when the count expires.
// A vector taken from here is delivered through the *guest's* own IDT, so an
// interrupt genuinely transfers control into guest handler code.
// ---------------------------------------------------------------------------
class LocalApic {
 public:
  enum : u32 {  // standard 32-bit register offsets
    kId = 0x020, kVersion = 0x030, kTpr = 0x080, kPpr = 0x0A0,
    kEoi = 0x0B0, kLdr = 0x0D0, kSvr = 0x0F0,
    kIrr = 0x100,  // 8 x 32-bit registers, 0x10 apart
    kIsr = 0x180,  // 8 x 32-bit registers
    kLvtTimer = 0x320, kTimerInit = 0x380, kTimerCur = 0x390,
    kTimerDiv = 0x3E0, kErr = 0x3F0,
    kIcrLo = 0x300, kIcrHi = 0x310,
  };
  static constexpr u64 mmio_base() { return 0xFEE00000ull; }

  bool enabled() const { return (svr_ & 0x100u) != 0; }

  void submit(u32 vector) {  // raise a vector into the IRR (e.g. from a device)
    if (vector < 256) irr_[vector / 32] |= 1u << (vector % 32);
  }

  // Highest-priority pending vector in the IRR whose priority clears the TPR.
  int ack() {
    if (!enabled()) return -1;
    const int v = highest(irr_);
    if (v < 0) return -1;
    if ((v >> 4) <= (tpr_ >> 4)) return -1;  // masked by task priority
    clear_bit(irr_, v);
    set_bit(isr_, v);
    return v;
  }
  void cancel(int v) {  // put a vector back when no guest handler existed
    if (v < 0) return;
    clear_bit(isr_, v);
    set_bit(irr_, v);
  }
  void eoi() {  // retire the highest in-service vector
    const int v = highest(isr_);
    if (v >= 0) clear_bit(isr_, v);
  }

  void tick() {  // advance the timer by one CPU step
    if (!timer_armed_ || timer_cur_ == 0) return;
    --timer_cur_;
    if (timer_cur_ == 0) {
      if (((lvt_timer_ >> 16) & 1) == 0) submit(lvt_timer_ & 0xFFu);
      if ((lvt_timer_ & (1u << 17)) && timer_init_)   // periodic
        timer_cur_ = timer_init_;
      else
        timer_armed_ = false;
    }
  }

  u32 read(u32 off) const {
    if ((off >= kIrr && off < kIrr + 0x80 && ((off - kIrr) % 0x10) == 0))
      return irr_[(off - kIrr) / 0x10];
    if ((off >= kIsr && off < kIsr + 0x80 && ((off - kIsr) % 0x10) == 0))
      return isr_[(off - kIsr) / 0x10];
    switch (off) {
      case kId: return id_ << 24;
      case kVersion: return version_;
      case kTpr: return tpr_;
      case kPpr: return ppr();
      case kLdr: return ldr_;
      case kSvr: return svr_;
      case kLvtTimer: return lvt_timer_;
      case kTimerInit: return timer_init_;
      case kTimerCur: return timer_cur_;
      case kTimerDiv: return timer_div_;
      case kIcrLo: return icr_lo_;
      case kIcrHi: return icr_hi_;
      default: return 0;
    }
  }
  void write(u32 off, u32 val) {
    if (off >= kIrr && off < kIrr + 0x80 && ((off - kIrr) % 0x10) == 0) {
      irr_[(off - kIrr) / 0x10] |= val;  // IRR is set only via submit/hardware
      return;
    }
    switch (off) {
      case kTpr: tpr_ = val & 0xFFu; break;
      case kEoi: eoi(); break;
      case kSvr: svr_ = val; break;
      case kLdr: ldr_ = val; break;
      case kLvtTimer: lvt_timer_ = val; break;
      case kTimerInit: timer_init_ = val; timer_cur_ = val ? val : 1;
                       timer_armed_ = true; break;
      case kTimerCur: timer_cur_ = val; break;
      case kTimerDiv: timer_div_ = val & 0xFu; break;
      case kIcrHi: icr_hi_ = val; break;
      case kIcrLo: {
        icr_lo_ = val;
        // Parse and queue an IPI.
        Ipi ipi;
        ipi.vector = (u8)(val & 0xFFu);
        ipi.delivery = (u8)((val >> 8) & 0x7u);
        ipi.level = (val & (1u << 14)) != 0;
        ipi.trigger_level = (val & (1u << 15)) != 0;
        ipi.target_apic_id = (icr_hi_ >> 24) & 0xFFu;
        // Destination shorthand (bits 18-19): 0=dest field, 1=self, 2=all incl self, 3=all excl self
        u8 shorthand = (u8)((val >> 18) & 0x3u);
        if (shorthand == 1) ipi.target_apic_id = id_;
        // Queue the IPI for the Vm to process.
        pending_ipis_.push_back(ipi);
        break;
      }
      default: break;
    }
  }

  struct Ipi {
    u32 target_apic_id = 0;
    u8 vector = 0;
    u8 delivery = 0;
    bool level = false;
    bool trigger_level = false;
  };
  u32 id() const { return id_; }
  void set_id(u32 id) { id_ = id; }
  const std::vector<Ipi>& pending_ipis() const { return pending_ipis_; }
  void clear_pending_ipis() { pending_ipis_.clear(); }
  u32 svr() const { return svr_; }
  u32 lvt_timer() const { return lvt_timer_; }
  bool timer_armed() const { return timer_armed_; }
  int in_service() const { return highest(isr_); }

 private:
  static int highest(const u32* r) {
    for (int w = 7; w >= 0; --w) {
      if (!r[w]) continue;
      int b = 31;
      while (b >= 0 && ((r[w] >> b) & 1u) == 0) --b;
      return w * 32 + b;
    }
    return -1;
  }
  static void set_bit(u32* r, int v) { r[v / 32] |= 1u << (v % 32); }
  static void clear_bit(u32* r, int v) { r[v / 32] &= ~(1u << (v % 32)); }
  u32 ppr() const {
    const int v = highest(isr_);
    if (v >= 0) return v & 0xF0;
    return tpr_ & 0xF0;
  }

  u32 id_ = 0;
  u32 version_ = 0x00050014;  // integrated APIC, 4 LVT entries
  u32 tpr_ = 0;
  u32 ldr_ = 0;
  u32 svr_ = 0;               // bit 8 = global enable until the guest sets it
  u32 lvt_timer_ = 0;
  u32 timer_init_ = 0;
  u32 timer_cur_ = 0;
  u32 timer_div_ = 0;
  bool timer_armed_ = false;
  u32 irr_[8] = {};
  u32 isr_[8] = {};
  u32 icr_lo_ = 0;
  u32 icr_hi_ = 0;
  // Pending IPIs generated by ICR writes (INIT/SIPI/fixed).  The Vm
  // drains this queue in step() and applies them to the target vCPU.
  std::vector<Ipi> pending_ipis_;
};

// ---------------------------------------------------------------------------
// IO APIC.  MMIO at 0xFEC00000.  Routes device IRQ lines (0..23) to local
// APIC vectors via the Redirection Table (RTE).  Each RTE entry is 64 bits
// stored as a lo/hi pair at 0x10 + 2*irq: vector (bits 7:0), delivery mode,
// destination mode, delivery status, polarity, trigger mode, mask bit,
// destination.  Edge-triggered lines latch a pulse; level lines track state.
// ---------------------------------------------------------------------------
class IoApic {
 public:
  static constexpr u64 mmio_base() { return 0xFEC00000ull; }

  IoApic();

  u32 read(u32 off) const;
  void write(u32 off, u32 val);

  // Device line state.  pulse_irq() latches an edge; set_irq() drives a level.
  void pulse_irq(int irq);
  void set_irq(int irq, bool level);

  // IOREGSEL selection (MMIO at 0xFEC00000).
  void select(u32 idx) { index_sel_ = idx; }
  u32 selected() const { return index_sel_; }

  // Deliver every pending/level-asserted, unmasked RTE vector into the given
  // local APIC's IRR.  Call once per guest quantum (e.g. from Vm::step).
  void deliver_to(LocalApic& apic);

  int pending_vector() const { return pending_vector_; }

 private:
  u32 index_sel_ = 0;
  u32 id_ = 0;
  u32 version_ = 0x11;   // IOAPIC version 1.1, 24 entries
  u32 arb_id_ = 0;
  u32 irq_base_ = 0;

  u32 rte_lo_[24] = {};  // bits 0..31 of each RTE entry
  u32 rte_hi_[24] = {};  // bits 32..63 (destination)
  bool irq_level_[24] = {};   // current line level (level-triggered)
  bool irq_pending_[24] = {}; // latched edge (edge-triggered)
  int pending_vector_ = -1;
};

// ---------------------------------------------------------------------------
// PCI bus.  A conventional PCI 3.0 bus with the two discovery mechanisms an
// operating system actually uses:
//
//   * configuration mechanism #1 -- OUT 0xCF8 (address) / 0xCFC (data)
//   * ECAM (memory-mapped config) at 0xE0000000, one 4 KiB page per function
//
// Functions carry real 256-byte config space: vendor/device IDs, command and
// status registers, six BARs that return a size mask when written with all
// ones and relocate when programmed, a capability list, and a 64-bit MSI
// capability (cap ID 0x05) whose message address/data are honoured by the
// local APIC.  An unmasked function raises MSI when it finishes work, or falls
// back to its INTx line through the IO APIC when MSI is disabled -- the same
// two interrupt paths a physical PCI device offers.
//
// BAR windows are not hard-wired into the MMU: the bus resolves them on every
// access, so a guest that assigns a BAR at runtime sees the device move, just
// as on real hardware.
// ---------------------------------------------------------------------------
class PciBus;

class PciFunction {
 public:
  virtual ~PciFunction() = default;

  u16 vendor_id = 0x4754;    // "GT"
  u16 device_id = 0;
  u16 subsys_vendor = 0x4754;
  u16 subsys_id = 0;
  u8 revision = 1;
  u8 prog_if = 0;
  u8 subclass = 0;
  u8 class_code = 0;
  u8 header_type = 0;
  u8 irq_pin = 1;            // INTA#
  u8 irq_line = 0xFF;        // programmed through config space
  u16 command = 0;
  u16 status = 0;

  struct Bar {
    u64 size = 0;            // bytes; 0 = BAR not implemented
    u64 base = 0;            // currently programmed address
    u64 def_base = 0;        // firmware-assigned address at reset
    bool io = false;         // I/O space BAR (not used by GT functions)
    bool prefetch = false;
  } bars[6];

  // MSI capability state (cap ID 0x05, 64-bit, one vector).
  bool msi_capable = false;
  u16 msi_ctl = 0;           // bit0 enable, bit4 64-bit, bits 8-10 vectors
  u64 msi_addr = 0;
  u32 msi_data = 0;
  u32 msi_mask = 0;
  u32 msi_pending = 0;
  u8 bar_sizing = 0;         // BAR index written with all ones (size probe)

  bool mem_space() const { return (command & 0x0002u) != 0; }
  bool bus_master() const { return (command & 0x0004u) != 0; }
  bool msi_enabled() const {
    return msi_capable && (msi_ctl & 1u) != 0 && (msi_mask & 1u) == 0;
  }

  void set_bus(PciBus* b) { bus_ = b; }
  // Ask the bus to deliver this function's interrupt.
  void notify();

  // ---- MMIO window dispatch (bar index 0..5, offset inside the BAR) ------
  virtual bool bar_read(int /*bar*/, u64 /*off*/, u64& /*val*/, int /*size*/) {
    return false;
  }
  virtual bool bar_write(int /*bar*/, u64 /*off*/, u64 /*val*/, int /*size*/) {
    return false;
  }
  // Command register changed: devices gate DMA on bus-master enable.
  virtual void command_changed() {}
  virtual void reset() {}

  // BAR index containing pa, or -1.
  int bar_for(u64 pa) const {
    for (int i = 0; i < 6; ++i) {
      const Bar& b = bars[i];
      if (b.size && pa >= b.base && pa - b.base < b.size) return i;
    }
    return -1;
  }

 protected:
  PciBus* bus_ = nullptr;
};

class PciBus {
 public:
  // Configuration and MMIO apertures.  ECAM is one 1 MiB page (bus 0); the
  // 240 MiB MMIO aperture holds every BAR and is where a guest relocates them.
  static constexpr u64 kEcamBase = 0xE0000000ull;
  static constexpr u64 kEcamSize = 0x00100000ull;
  static constexpr u64 kMmioBase = 0xE1000000ull;
  static constexpr u64 kMmioSize = 0x0F000000ull;

  // MSI capability layout (64-bit capable, one vector).
  static constexpr u16 kMsiCap = 0x50;
  static constexpr u16 kMsiCtl = kMsiCap + 0x02;
  static constexpr u16 kMsiAddrLo = kMsiCap + 0x04;
  static constexpr u16 kMsiAddrHi = kMsiCap + 0x08;
  static constexpr u16 kMsiData = kMsiCap + 0x0C;
  static constexpr u16 kMsiMask = kMsiCap + 0x10;
  static constexpr u16 kMsiPending = kMsiCap + 0x14;

  void add(u8 dev, u8 fn, std::unique_ptr<PciFunction> f);
  std::size_t function_count() const { return funcs_.size(); }
  PciFunction* function(u8 dev, u8 fn);
  const PciFunction* function(u8 dev, u8 fn) const;

  // Legacy config mechanism #1.  `addr` is the value written to 0xCF8 with
  // the byte-enable bits in 1:0 preserved by the caller.
  u32 config_read(u32 addr, int size) const;
  void config_write(u32 addr, u32 value, int size);

  // ECAM: pa is an absolute guest-physical address in [kEcamBase, +size).
  bool ecam_read(u64 pa, u64& val, int size) const;
  bool ecam_write(u64 pa, u64 val, int size);

  // BAR aperture: pa is an absolute guest-physical address.
  bool mmio_read(u64 pa, u64& val, int size) const;
  bool mmio_write(u64 pa, u64 val, int size);

  void set_msi_sender(std::function<void(u64 addr, u32 data)> fn) {
    msi_send_ = std::move(fn);
  }
  void set_intx_sender(std::function<void(int line)> fn) {
    intx_send_ = std::move(fn);
  }
  void raise_irq(PciFunction& f);

 private:
  struct Slot {
    u8 dev = 0;
    u8 fn = 0;
    std::unique_ptr<PciFunction> f;
  };
  Slot* slot(u8 dev, u8 fn);
  const Slot* slot(u8 dev, u8 fn) const;
  u32 config_dword(const PciFunction& f, u8 off) const;
  void config_write_dword(PciFunction& f, u8 off, u32 value);

  std::vector<Slot> funcs_;
  std::function<void(u64, u32)> msi_send_;
  std::function<void(int)> intx_send_;
};

// ---------------------------------------------------------------------------
// ACPI tables: RSDP, XSDT, FADT, MADT, DSDT built from the VM's actual
// platform parameters.  Install into guest RAM at boot so an x86-64 kernel
// can enumerate CPUs, the local APIC, the IOAPIC and the power/firmware
// interface instead of probing guesses.
// ---------------------------------------------------------------------------
class AcpiTables {
 public:
  AcpiTables();

  // Build the full table set.  rsdp_addr is where the RSDP lives (x86 firmware
  // scans EBDA/BIOS, typically 0x000E0000).  facs is the FACS page, dsdt is
  // the DSDT page, local_apic_addr is 0xFEE00000 and ioapic_addr is
  // 0xFEC00000.
  void build(u64 rsdp_addr, u64 xsdt_addr, u64 facs_addr, u64 dsdt_addr,
             u64 local_apic_addr, u32 num_cpus, u64 ioapic_addr);

  // Copy every built table into guest RAM through the MMU.  Returns the RSDP
  // address.  The caller should also map the FACS/DSDT pages (they are
  // referenced by physical address inside FADT/XSDT).
  u64 install(Mmu& mmu) const;

  u64 rsdp_addr() const { return rsdp_addr_; }
  const std::vector<u8>& rsdp() const { return rsdp_; }
  const std::vector<u8>& xsdt() const { return xsdt_; }
  const std::vector<u8>& fadt() const { return fadt_; }
  const std::vector<u8>& madt() const { return madt_; }
  const std::vector<u8>& dsdt() const { return dsdt_; }
  const std::vector<u8>& facs() const { return facs_; }

 private:
  static u8 checksum(const u8* data, std::size_t n);
  static void write_header(std::vector<u8>& out, const char sig[8], u32 len,
                           const char oem_id[6], const char oem_table_id[8]);

  u64 rsdp_addr_ = 0;
  u64 xsdt_addr_ = 0;
  u64 facs_addr_ = 0;
  u64 dsdt_addr_ = 0;
  u64 local_apic_addr_ = 0;
  u64 ioapic_addr_ = 0;
  u32 num_cpus_ = 1;

  std::vector<u8> rsdp_, xsdt_, fadt_, madt_, dsdt_, facs_;
};

// ---------------------------------------------------------------------------
// virtio-mmio block device (legacy register interface).  A real virtio 0.9.5
// MMIO transport: the guest negotiates features, programs the split-virtqueue
// ring addresses and notifies the device; the device then walks the descriptor
// chain out of *guest memory*, decodes the virtio_blk request header and
// services it through the backing BlockDevice, finally retiring the chain in
// the used ring.  Nothing here is canned: reads and writes land in the same
// disk bytes a USB BlockDevice would expose.  The request path is defined
// out-of-line below the device models (it needs the complete Mmu/BlockDevice).
// ---------------------------------------------------------------------------
class BlockDevice;

class VirtioMmioBlock {
 public:
  enum : u32 {  // legacy virtio-mmio register offsets (all 32-bit)
    kMagic = 0x00, kVersion = 0x04, kDeviceId = 0x08, kVendorId = 0x0c,
    kDeviceFeatures = 0x10, kGuestFeatures = 0x14, kQueueSel = 0x18,
    kQueueNumMax = 0x1c, kQueueNum = 0x20, kQueueAlign = 0x24,
    kQueuePfn = 0x28, kQueueNotify = 0x30, kInterruptStatus = 0x34,
    kInterruptAck = 0x38, kStatus = 0x3c, kCfg = 0x100,
  };
  enum BlkType : u32 { kIn = 0, kOut = 1, kFlush = 4 };
  enum : u8 { kOk = 0, kIoErr = 1, kUnsupp = 2 };
  enum DescFlag : u32 { kDescNext = 1, kDescWrite = 2 };

  static constexpr u32 magic() { return 0x74726976u; }  // "virt"
  // Keep the transport outside ordinary guest RAM. The old 16 MiB address
  // overlapped Linux EFI images and caused MMU section copies to stop there.
  static constexpr u64 mmio_base() { return 0x70000000ull; }  // 1.75 GiB window

  explicit VirtioMmioBlock(u64 capacity_sectors = 0)
      : sectors_(capacity_sectors) {}

  bool ready() const { return (status_ & 4) != 0 && desc_ && avail_ && used_; }
  u32 interrupt_status() const { return irq_; }
  u32 last_notify() const { return pending_notify_; }
  u64 requests() const { return requests_; }
  // Ring addresses the device derived from the driver's QueuePFN write
  // (legacy layout: avail follows desc, used is align-separated).
  u64 desc_addr() const { return desc_; }
  u64 avail_addr() const { return avail_; }
  u64 used_addr() const { return used_; }

  void read_config(u32 off, u64& val, int size) const;

  void write_reg(u32 off, u32 val) {
    switch (off) {
      case kDeviceFeatures: break;  // read-only from the driver's view
      case kGuestFeatures: guest_features_ = val; break;
      case kQueueSel: queue_sel_ = val; break;
      case kQueueNum: queue_num_ = val; break;
      case kQueueAlign: queue_align_ = val ? val : 4096; break;
      case kQueuePfn: {
        const u64 base = (u64)val * 4096ull;
        desc_ = base;
        avail_ = base + queue_num_ * 16ull;
        used_ = ((avail_ + 6 + queue_num_ * 2ull + queue_align_ - 1)
                 / queue_align_) * queue_align_;
        break;
      }
      case kQueueNotify: pending_notify_ = val; break;
      case kInterruptAck: irq_ &= ~val; break;
      case kStatus: status_ = val; break;
      case kMagic: case kVersion: case kDeviceId: case kVendorId:
      case kQueueNumMax: case kInterruptStatus: break;  // read-only
      default: break;
    }
  }

  void read_reg(u32 off, u32& val) const {
    switch (off) {
      case kMagic: val = magic(); break;
      case kVersion: val = 1; break;  // legacy interface
      case kDeviceId: val = 2; break;  // virtio block
      case kVendorId: val = 0x4f455455u; break;  // "UEO" = QEMU OED reverse
      case kDeviceFeatures: val = 0; break;  // any layout, no features offered
      case kQueueSel: val = queue_sel_; break;
      case kQueueNumMax: val = 256; break;
      case kQueueNum: val = queue_num_; break;
      case kQueueAlign: val = queue_align_; break;
      case kQueuePfn: val = (u32)(desc_ >> 12); break;
      case kInterruptStatus: val = irq_; break;
      case kStatus: val = status_; break;
      default: val = 0; break;
    }
  }

  // Process every chain the driver published since its last notify.  Runs on
  // the *guest's* page tables through the MMU, exactly as a device DMA would.
  bool process(Mmu& mmu, BlockDevice& bd);

 private:
  bool process_chain(Mmu& mmu, BlockDevice& bd, u16 head);
  void retire(Mmu& mmu, u16 head);

  u32 guest_features_ = 0, queue_sel_ = 0, queue_num_ = 0, queue_align_ = 4096;
  u32 status_ = 0, irq_ = 0, pending_notify_ = 0;
  u64 desc_ = 0, avail_ = 0, used_ = 0;
  u64 sectors_ = 0;
  u64 requests_ = 0;
};

// ---------------------------------------------------------------------------
// UEFI firmware.  A genuinely functional PE/COFF loader plus an EFI system
// table handed to the guest in memory, and an EFI boot-service dispatch that
// the guest reaches through a vmcall firmware trap (0F 01 C1).  Nothing here
// is canned: load_image parses real DOS/PE headers, copies every section into
// guest RAM at ImageBase + VirtualAddress, wires an authentic EFI_64_SYSTEM_TABLE
// (signature, revision, BootServices/RuntimeServices pointers) and returns the
// address-point entry; the boot services compute real results (CRC32 over the
// guest's own bytes, a bump allocator out of guest RAM, a memory map drawn
// from the RAX high-bit-free region, ExitBootServices as an observed latch).
// The handoff follows the EFIAPI convention: RCX = ImageHandle, RDX =
// SystemTable, entry called with a 16-byte aligned stack.
// ---------------------------------------------------------------------------
class EfiFirmware {
 public:
  enum Status : u64 {
    kSuccess = 0,
    kLoadError = 0x8000000000000001ull,
    kInvalidParameter = 0x8000000000000002ull,
    kUnsupported = 0x8000000000000003ull,
    kNotReady = 0x8000000000000006ull,
    kOutOfResources = 0x8000000000000009ull,
    kBufferTooSmall = 0x8000000000000005ull,
    kNotFound = 0x800000000000000Eull,
    kWriteProtected = 0x8000000000000008ull,
    kNoMedia = 0x800000000000000Bull,
  };

  // EFI_SYSTEM_TABLE layout, per the UEFI specification on x86-64.  The
  // 16-byte EFI_TABLE_HEADER is followed by VendorName(CHAR16*) at 16,
  // EFI_TABLE_HEADER is 24 bytes (Signature u64 + Revision u32 + HeaderSize
  // u32 + Reserved u64), so every field after it is shifted: a real
  // BootServices pointer lives at ST+0x60 and RuntimeServices at ST+0x58 --
  // exactly where a stock GRUB/BOOTX64 loads them from.
  enum StOff : u32 {
    kStHdrSig = 0, kStHdrRev = 8, kStTableHdrSize = 24,
    kStFwVendor = 24, kStFwRev = 32,
    kStConInHandle = 40, kStConIn = 48,
    kStConOutHandle = 56, kStConOut = 64,
    kStStdErrHandle = 72, kStStdErr = 80,
    kStRs = 88, kStBs = 96,
    kStNumTables = 104, kStTables = 112,
  };
  static constexpr u64 kSystemTableSig = 0x5453595320494249ull;  // "IBI SYST"
  static constexpr u64 kBsSig = 0x56524553544F4F42ull;           // "BOOTSERV"
  static constexpr u64 kRsSig = 0x56524553544E5552ull;           // "RUNTSERV"
  static constexpr u64 kEfiRevision = 0x0002000Aull;             // 2.10

  // Boot-service dispatch indices (the trap's function selector in RAX).
  enum Service : u64 {
    svcSetWatchdogTimer = 0, svcExitBootServices = 1, svcStall = 2,
    svcGetMemoryMap = 3, svcLocateProtocol = 4, svcHandleProtocol = 5,
    svcCrc32 = 6, svcAllocatePool = 7, svcFreePool = 8,
  };

  // ---- real UEFI calling convention -------------------------------------
  // A genuine EFI application does not ring a selector; it dereferences a
  // function pointer out of the BootServices / RuntimeServices / console
  // tables and `call`s it under the Microsoft x64 ABI.  To make those calls
  // land in our firmware we fill every table slot with a tiny stub --
  // `mov rax, <selector>; vmcall; ret` -- where the selector is (class<<12)|
  // index.  The vmcall trap hands RAX back here for dispatch.  Indices follow
  // the exact UEFI struct field order so a real GRUB reaches the right case.
  enum : u64 {
    kClsBs = 0x0000, kClsRs = 0x1000, kClsConOut = 0x2000, kClsConIn = 0x3000,
    kClsBlockIo = 0x4000, kClsSimpleFs = 0x5000, kClsFile = 0x6000,
    kClsDiskIo = 0x7000, kClsGop = 0x8000,
  };
  // EFI_BOOT_SERVICES function-pointer indices (post-header, in struct order).
  enum BsIndex : u64 {
    bsRaiseTPL = 0, bsRestoreTPL = 1, bsAllocatePages = 2, bsFreePages = 3,
    bsGetMemoryMap = 4, bsAllocatePool = 5, bsFreePool = 6, bsCreateEvent = 7,
    bsSetTimer = 8, bsWaitForEvent = 9, bsSignalEvent = 10, bsCloseEvent = 11,
    bsCheckEvent = 12, bsInstallProtocolInterface = 13,
    bsReinstallProtocolInterface = 14, bsUninstallProtocolInterface = 15,
    bsHandleProtocol = 16, bsReserved = 17, bsRegisterProtocolNotify = 18,
    bsLocateHandle = 19, bsLocateDevicePath = 20,
    bsInstallConfigurationTable = 21, bsLoadImage = 22, bsStartImage = 23,
    bsExit = 24, bsUnloadImage = 25, bsExitBootServices = 26,
    bsGetNextMonotonicCount = 27, bsStall = 28, bsSetWatchdogTimer = 29,
    bsConnectController = 30, bsDisconnectController = 31,
    bsOpenProtocol = 32, bsCloseProtocol = 33, bsOpenProtocolInformation = 34,
    bsProtocolsPerHandle = 35, bsLocateHandleBuffer = 36, bsLocateProtocol = 37,
    bsInstallMultipleProtocolInterfaces = 38,
    bsUninstallMultipleProtocolInterfaces = 39, bsCalculateCrc32 = 40,
    bsCopyMem = 41, bsSetMem = 42, bsCreateEventEx = 43,
    kBsCount = 44,
  };
  // EFI_RUNTIME_SERVICES indices.  UEFI 2.10 names through QueryCapsuleCapabilities
  // (index 12); a real GRUB probes a slot further in (byte 0x80 = index 13), so
  // we over-provision stubs to kRsCount.  Any RT slot in this range that reaches
  // service_real falls through to the `default` case and returns EFI_UNSUPPORTED,
  // so a guest never `call`s a null pointer through the runtime table.
  enum RsIndex : u64 {
    rsGetTime = 0, rsSetTime = 1, rsGetWakeupTime = 2, rsSetWakeupTime = 3,
    rsSetVirtualAddressMap = 4, rsConvertPointer = 5, rsGetVariable = 6,
    rsGetNextVariableName = 7, rsSetVariable = 8,
    rsGetNextHighMonotonicCount = 9, rsResetSystem = 10,
    rsUpdateCapsule = 11, rsQueryCapsuleCapabilities = 12,
    rsQueryVariableInfo = 13, kRsCount = 14,
  };
  // SIMPLE_TEXT_OUTPUT_PROTOCOL function indices.
  enum ConOutIndex : u64 {
    coReset = 0, coOutputString = 1, coTestBackSpace = 2, coQueryMode = 3,
    coSetMode = 4, coSetAttribute = 5, coClearScreen = 6, coSetCursorPosition = 7,
    coGetCursorPosition = 8, coEnableCursor = 9, kConOutCount = 10,
  };
  // EFI_BLOCK_IO_PROTOCOL function indices (Revision@0, Media@8, then these).
  enum BlockIoIndex : u64 {
    biReset = 0, biReadBlocks = 1, biWriteBlocks = 2, biFlushBlocks = 3,
    kBlockIoCount = 4,
  };
  enum DiskIoIndex : u64 { diReadDisk = 0, diWriteDisk = 1 };
  enum SimpleFsIndex : u64 { fsOpenVolume = 0, kSimpleFsCount = 1 };
  enum FileIndex : u64 {
    fiOpen = 0, fiClose = 1, fiDelete = 2, fiRead = 3, fiWrite = 4,
    fiGetPosition = 5, fiSetPosition = 6, fiGetInfo = 7, fiSetInfo = 8,
    fiFlush = 9, kFileCount = 10,
  };

  // Protocol GUIDs the firmware claims to have installed, compared low-first.
  struct Guid { u64 lo; u64 hi; };

  // Real protocol GUIDs the device layer publishes, as the two little-endian
  // u64 halves a guest reads out of its `EFI_GUID` static initialisers.  The
  // firmware byte-swaps them into the correct mixed-endian order in guest RAM
  // so a genuine bootloader's 128-bit compare matches.
  static constexpr Guid kGuidBlockIo{0x11d26459964e5b21ull, 0x3b7269c9a000398eull};
  // EFI_DISK_IO_PROTOCOL {CE345171-BA0B-11D2-8E4F-00A0C969723B}
  static constexpr Guid kGuidDiskIo{0x11d2ba0bce345171ull,
                                    0x3b7269c9a0004f8eull};
  // EFI_DEVICE_PATH_PROTOCOL {09576E91-6D3F-11D2-8E39-00A0C969723B}
  static constexpr Guid kGuidDevicePath{0x11d26d3f09576e91ull, 0x3b7269c9a000398eull};
  // EFI_LOADED_IMAGE_PROTOCOL {5B1B31A1-9562-11D2-8E3F-00A0C969723B}
  static constexpr Guid kGuidLoadedImage{0x11d295625b1b31a1ull, 0x3b7269c9a0003f8eull};
  // EFI_LOADED_IMAGE_DEVICE_PATH_PROTOCOL {BC62157E-3E33-4FEC-9920-2D3B36D750DF}
  static constexpr Guid kGuidLoadedImageDevicePath{
      0x4fec3e33bc62157eull, 0xdf50d7363b2d2099ull};
  // EFI_SIMPLE_FILE_SYSTEM_PROTOCOL {964E5B22-6459-11D2-8E39-00A0C969723B}
  static constexpr Guid kGuidSimpleFileSystem{0x11d26459964e5b22ull,
                                               0x3b7269c9a000398eull};
  // EFI_FILE_INFO {09576E92-6D3F-11D2-8E39-00A0C969723B}
  static constexpr Guid kGuidFileInfo{0x11d26d3f09576e92ull,
                                      0x3b7269c9a000398eull};
  // EFI_FILE_SYSTEM_INFO {09576E93-6D3F-11D2-8E39-00A0C969723B}
  static constexpr Guid kGuidFileSystemInfo{0x11d26d3f09576e93ull,
                                            0x3b7269c9a000398eull};
  // EFI_GRAPHICS_OUTPUT_PROTOCOL {9042A9DE-23DC-4A38-96FB-7ADE...}
  static constexpr Guid kGuidGop{0x4a3823dc9042a9deull, 0x96fb7aded080516aull};

  EfiFirmware() {
    // A couple of well-known protocols so LocateProtocol answers genuinely:
    // the Device Path and CPU arch protocols (GUID bytes here are the low and
    // high 64-bit halves of their real values).
    installed_.push_back(Guid{0x09576e9106f35ae4ull, 0x06f37f4e4a3a5bfcull});
    installed_.push_back(Guid{0x26baccdf1f6a4b61ull, 0x87db2f025475433full});
  }

  // ---- PE/COFF loading ----------------------------------------------------
  struct PeInfo {
    u64 image_base = 0;
    u64 entry_rva = 0;   // AddressOfEntryPoint (RVA; loader adds the load base)
    u64 entry = 0;       // image_base + AddressOfEntryPoint
    u64 size_of_image = 0;
    u16 machine = 0;
    u16 nsections = 0;
    u32 size_of_optional_header = 0;
    u32 reloc_rva = 0;    // BASE_RELOCATION_TABLE directory RVA
    u32 reloc_size = 0;   // BASE_RELOCATION_TABLE directory size
    bool is_pe = false;
  };

  // Parse headers only (no copying): validates MZ, PE\0\0, the x86-64 image
  // type and PE32+ magic.  Fills `info`; returns false on any malformed image.
  static bool parse_pe(const std::vector<u8>& file, PeInfo& info) {
    auto rd16 = [&](std::size_t o) -> u32 {
      return o + 1 < file.size()
                 ? (u32)file[o] | ((u32)file[o + 1] << 8) : 0xFFFFFFFFu; };
    auto rd32 = [&](std::size_t o) -> u64 {
      if (o + 3 >= file.size()) return 0xFFFFFFFFu;
      return (u64)file[o] | ((u64)file[o + 1] << 8) | ((u64)file[o + 2] << 16) |
             ((u64)file[o + 3] << 24); };
    auto rd64 = [&](std::size_t o) -> u64 {
      if (o + 7 >= file.size()) return 0;
      u64 v = 0;
      for (int i = 0; i < 8; ++i) v |= (u64)file[o + i] << (8 * i);
      return v; };
    if (file.size() < 0x40 || rd16(0) != 0x5A4D) return false;  // "MZ"
    const u64 lfanew = rd32(0x3C);                              // e_lfanew
    if (lfanew + 24 > file.size() || rd32((std::size_t)lfanew) != 0x00004550)
      return false;  // "PE\0\0"
    const std::size_t coh = (std::size_t)lfanew + 4;            // COFF header
    info.machine = (u16)rd16(coh + 0);                          // Machine
    info.nsections = (u16)rd16(coh + 2);                        // NumberOfSections
    info.size_of_optional_header = (u32)rd16(coh + 16);         // SizeOfOptionalHeader
    const std::size_t opt = coh + 20;                           // optional header
    if (opt + 2 > file.size() || rd16(opt) != 0x020B) return false;  // PE32+
    if (info.machine != 0x8664) return false;                   // IMAGE_FILE_MACHINE_AMD64
    info.image_base = rd64(opt + 24);                           // ImageBase (64-bit)
    info.entry_rva = rd32(opt + 16);                            // AddressOfEntryPoint
    info.entry = info.image_base + info.entry_rva;             // base + RVA
    info.size_of_image = rd32(opt + 56);                        // SizeOfImage
    // RVA-and-Size data directories start at opt+112 (PE32+); index 5 is the
    // base-relocation table.  Only read it if the optional header is wide enough.
    if (info.size_of_optional_header >= 112 + 6 * 8) {
      const std::size_t dd = opt + 112;
      info.reloc_rva = (u32)rd32(dd + 5 * 8);
      info.reloc_size = (u32)rd32(dd + 5 * 8 + 4);
    }
    info.is_pe = true;
    return true;
  }

  // Map the image into `mmu` guest RAM.  A PE with a non-zero preferred
  // ImageBase is loaded exactly there (our synthetic test images); a
  // position-independent image (ImageBase == 0, e.g. shim/grubx64) gets a
  // contiguous page run reserved from the bump allocator and is then fixed up
  // through its base-relocation table.  Section bytes land at load_base +
  // VirtualAddress, the EFI system table is built, and the runtime entry VA is
  // returned (0 on failure).
  u64 load_image(Mmu& mmu, const std::vector<u8>& file) {
    PeInfo info;
    if (!parse_pe(file, info)) return 0;
    const std::size_t lfanew = (std::size_t)info_raw32(file, 0x3C);
    const std::size_t opt = lfanew + 4 + 20;                    // optional hdr
    const std::size_t sooh = info.size_of_optional_header ? info.size_of_optional_header : 112;
    const std::size_t sec = opt + sooh;                         // section table

    // Pick the load address.
    u64 base = info.image_base;
    if (base == 0) {
      const u64 pages = (info.size_of_image + 0xFFF) / 4096;
      base = mmu.alloc_page();
      if (!base) return 0;
      for (u64 i = 1; i < pages; ++i) mmu.alloc_page();  // reserve contiguous
    }
    const u64 delta = base - info.image_base;

    for (int i = 0; i < info.nsections; ++i) {
      const std::size_t e = sec + (std::size_t)i * 40;
      if (e + 40 > file.size()) break;
      const u64 vsize = info_raw32(file, e + 8);                 // VirtualSize
      const u64 vaddr = info_raw32(file, e + 12);                // VirtualAddress
      const u64 rsize = info_raw32(file, e + 16);                // SizeOfRawData
      const u64 rptr = info_raw32(file, e + 20);                 // PointerToRawData
      const u64 dst = base + vaddr;
      const u64 n = rsize < vsize ? rsize : vsize;               // copy what exists
      if (n && rptr + n <= file.size()) mmu.write(dst, file.data() + rptr, (std::size_t)n);
      // Zero the .bss tail (VirtualSize > SizeOfRawData) so globals start clean.
      if (vsize > rsize) {
        std::vector<u8> zeros((std::size_t)(vsize - rsize), 0);
        mmu.write(dst + rsize, zeros.data(), zeros.size());
      }
    }
    if (delta != 0) apply_relocations(mmu, base, delta, info);

    entry_va_ = base + info.entry_rva;
    load_base_ = base;
    image_size_ = info.size_of_image;
    image_handle_ = base;  // the load address doubles as the handle
    build_system_table(mmu);
    if (real_mode_) {
      build_service_tables(mmu);
      publish_devices(mmu);   // BlockIo / LoadedImage / DevicePath handles
    }
    return entry_va_;
  }

  // Walk the BASE_RELOCATION directory and add `delta` to every fix-up site.
  // Supports IMAGE_REL_BASED_HIGH_LOW (5) and DIR64 (10); ABSOLUTE (0) is a
  // no-op padding entry, all other types are skipped (rare in EFI images).
  void apply_relocations(Mmu& mmu, u64 base, u64 delta, const PeInfo& info) {
    if (!info.reloc_rva || !info.reloc_size) return;
    u64 p = base + info.reloc_rva;
    const u64 end = p + info.reloc_size;
    u32 page_rva = 0, block_size = 0;
    while (p + 8 <= end && mmu.read_u32(p, page_rva) &&
           mmu.read_u32(p + 4, block_size) && block_size >= 8) {
      const u64 count = (block_size - 8) / 2;
      for (u64 i = 0; i < count; ++i) {
        u16 entry = 0;
        if (!mmu.read_u16(p + 8 + i * 2, entry)) break;
        const u16 type = entry >> 12;
        const u64 target = base + page_rva + (entry & 0xFFF);
        if (type == 10) {          // DIR64
          u64 v = 0;
          if (mmu.read_u64(target, v)) mmu.write_u64(target, v + delta);
        } else if (type == 5) {    // HIGHLOW
          u32 v = 0;
          if (mmu.read_u32(target, v)) mmu.write_u32(target, v + (u32)delta);
        }
      }
      p += block_size;
    }
  }

  // ---- EFI system table ---------------------------------------------------
  void build_system_table(Mmu& mmu) {
    st_base_ = mmu.alloc_page();
    if (!st_base_) return;
    const u64 bs = mmu.alloc_page();   // BootServices table body
    const u64 rs = mmu.alloc_page();    // RuntimeServices table body
    const u64 sig100 = mmu.alloc_page();  // "GT UEFI Firmware" vendor string
    if (!bs || !rs || !sig100) return;
    bs_base_ = bs;
    rs_base_ = rs;
    // EFI_SYSTEM_TABLE, spec-correct offsets (see StOff).
    write_table_header(mmu, st_base_, kSystemTableSig, 120);
    mmu.write_phys_u64(st_base_ + kStFwVendor, sig100);
    mmu.write_phys_u64(st_base_ + kStFwRev, 0x00010000);
    mmu.write_phys_u64(st_base_ + kStConInHandle, image_handle_);
    mmu.write_phys_u64(st_base_ + kStConOutHandle, image_handle_);
    mmu.write_phys_u64(st_base_ + kStStdErrHandle, image_handle_);
    mmu.write_phys_u64(st_base_ + kStNumTables, 0);
    mmu.write_phys_u64(st_base_ + kStTables, 0);
    mmu.write_phys_u64(st_base_ + kStRs, rs);
    mmu.write_phys_u64(st_base_ + kStBs, bs);
    // Table headers (EFI_TABLE_HEADER shape).
    write_table_header(mmu, bs, kBsSig, kStTableHdrSize + 8 * kBsCount);
    write_table_header(mmu, rs, kRsSig, kStTableHdrSize + 8 * kRsCount);
    // A vendor/serial string for the firmware vendor field.
    const char* vendor = "GT UEFI Firmware";
    for (int i = 0; i < 17; ++i) mmu.write_phys_u8(sig100 + (u64)i, (u8)vendor[i]);
  }

  static u32 table_crc32(Mmu& mmu, u64 base, u32 size) {
    std::vector<u8> bytes(size);
    if (!mmu.read_phys(base, bytes.data(), bytes.size())) return 0;
    // EFI_TABLE_HEADER.CRC32 occupies bytes 16..19 and is zero while the
    // checksum is calculated.
    if (bytes.size() >= 20) std::fill(bytes.begin() + 16, bytes.begin() + 20, 0);
    u32 crc = 0xFFFFFFFFu;
    for (u8 byte : bytes) {
      crc ^= byte;
      for (int bit = 0; bit < 8; ++bit)
        crc = (crc & 1) ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
    }
    return ~crc;
  }

  static void write_table_header(Mmu& mmu, u64 base, u64 signature, u32 size) {
    mmu.write_phys_u64(base + 0, signature);
    mmu.write_phys_u32(base + 8, (u32)kEfiRevision);
    mmu.write_phys_u32(base + 12, size);
    mmu.write_phys_u32(base + 16, 0);
    mmu.write_phys_u32(base + 20, 0);
  }

  static void update_table_crc32(Mmu& mmu, u64 base, u32 size) {
    mmu.write_phys_u32(base + 16, table_crc32(mmu, base, size));
  }

  // ---- real service tables (function-pointer dispatch stubs) --------------
  // Fill every BootServices / RuntimeServices / ConOut slot with a stub whose
  // address the guest can `call`.  Each stub is
  //   48 C7 C0 <sel32>   mov rax, selector
  //   0F 01 C1           vmcall          (raises Trap::Firmware)
  //   C3                 ret             (returns the RAX status to the caller)
  // so a genuine GRUB/BOOTX64 service call runs real CPU instructions, traps
  // into the firmware with its (class<<12)|index selector, and resumes on the
  // stub's ret.  Slots we do not model still get a valid stub that returns
  // EFI_UNSUPPORTED, so nothing ever `call`s a null pointer.
  void build_service_tables(Mmu& mmu) {
    const u64 arena = mmu.alloc_page();
    const u64 con_out = mmu.alloc_page();
    const u64 con_in = mmu.alloc_page();
    if (!arena || !con_out || !con_in) return;
    con_out_base_ = con_out;
    stub_arena_ = arena;   // publish_devices() appends BlockIo stubs here
    stub_off_ = 0;
    u64 off = 0;
    auto stub = [&](u64 sel) -> u64 {
      const u64 at = arena + off;
      u8 b[11];
      b[0] = 0x48; b[1] = 0xC7; b[2] = 0xC0;                 // mov rax, imm32
      b[3] = (u8)(sel & 0xFF); b[4] = (u8)((sel >> 8) & 0xFF);
      b[5] = (u8)((sel >> 16) & 0xFF); b[6] = (u8)((sel >> 24) & 0xFF);
      b[7] = 0x0F; b[8] = 0x01; b[9] = 0xC1;                 // vmcall
      b[10] = 0xC3;                                          // ret
      mmu.write(at, b, sizeof b);
      off += sizeof b;
      return at;
    };
    for (u64 i = 0; i < kBsCount; ++i)
      mmu.write_phys_u64(bs_base_ + kStTableHdrSize + 8 * i, stub(kClsBs + i));
    for (u64 i = 0; i < kRsCount; ++i)
      mmu.write_phys_u64(rs_base_ + kStTableHdrSize + 8 * i, stub(kClsRs + i));
    update_table_crc32(mmu, bs_base_, kStTableHdrSize + 8 * kBsCount);
    update_table_crc32(mmu, rs_base_, kStTableHdrSize + 8 * kRsCount);
    // SIMPLE_TEXT_OUTPUT_PROTOCOL has no table header: slots start at offset 0.
    for (u64 i = 0; i < kConOutCount; ++i)
      mmu.write_phys_u64(con_out + 8 * i, stub(kClsConOut + i));
    // SIMPLE_TEXT_INPUT_PROTOCOL: Reset, ReadKeyStroke, WaitForKey.
    // ConIn was previously a null system-table slot, so GRUB faulted as soon
    // as it tried to read the rescue prompt.
    for (u64 i = 0; i < 3; ++i)
      mmu.write_phys_u64(con_in + 8 * i, stub(kClsConIn + i));
    mmu.write_phys_u64(con_in + 16, con_in + 0x80);  // WaitForKey event
    mmu.write_phys_u64(st_base_ + kStConIn, con_in);
    // Device protocols append their own dispatch stubs to this same arena.
    // Preserve the high-water mark so BlockIo/SimpleFS/File stubs cannot
    // overwrite the BootServices entries they extend.
    stub_off_ = off;
    // ConOut.Mode / ConOut data pointers point at a small attribute/status cell.
    mmu.write_phys_u64(st_base_ + kStConOut, con_out);
    mmu.write_phys_u64(st_base_ + kStStdErr, con_out);
    update_table_crc32(mmu, st_base_, 120);
  }

  // ---- firmware-driven long mode ----------------------------------------
  // A real UEFI application is entered already in IA32e (64-bit paging) mode:
  // firmware set CR4.PAE, EFER.LME/LMA and CR0.PG before the jump, and identity
  // maps RAM so the flat VA == PA the loader used stays valid.  Program the vCPU
  // state and MMU directly -- exactly what the firmware's hand-off does.
  void enter_long_mode(Mmu& mmu, CpuState& st) {
    const u64 pml4 = mmu.alloc_page();
    const u64 pdpt = mmu.alloc_page();
    if (!pml4 || !pdpt) return;
    // PML4[0] -> PDPT (P|RW); PDPT[0..1] -> 1 GiB huge pages (P|RW|PS) so the
    // first 2 GiB is identity-mapped, covering RAM plus any high MMIO window.
    mmu.write_phys_u64(pml4 + 0, pdpt | 0x3);
    mmu.write_phys_u64(pdpt + 0, 0x83ull);
    mmu.write_phys_u64(pdpt + 8, 0x40000083ull);
    st.cr4 |= (1ull << 5);        // CR4.PAE
    st.efer |= (1ull << 8) | (1ull << 10);  // EFER.LME | EFER.LMA
    st.cr3 = pml4;
    st.cr0 |= (1ull << 0) | (1ull << 31);   // CR0.PE | CR0.PG
    mmu.set_cr3(pml4);
    mmu.set_x86_paging(true);
  }

  // ---- real-mode EFI dispatch (function-pointer vmcall trap) --------------
  // The stub left the selector in RAX; args follow the Microsoft x64 ABI
  // (RCX, RDX, R8, R9, then the stack at RSP+8 for the 5th and beyond).  The
  // EFI_STATUS goes back in RAX; every out-parameter is written through its
  // pointer.  Each call is recorded so the run can be reported honestly.
  struct EfiCall { u64 selector; u64 status; u64 a0; u64 a1; u64 a2; u64 a3; u64 glo; u64 ghi; };

  const std::vector<EfiCall>& efi_trace() const { return efi_trace_; }
  bool real_mode() const { return real_mode_; }
  void set_real_mode(bool v) { real_mode_ = v; }
  u64 load_base() const { return load_base_; }

  // ---- EFI device layer: host-file disk + handle/protocol registry --------
  // A real bootloader does not stop at console and memory: it calls
  // HandleProtocol/LocateProtocol for EFI_LOADED_IMAGE / EFI_DEVICE_PATH /
  // EFI_BLOCK_IO and then reads actual sectors.  attach_disk() backs those
  // reads with a slice of a real host file -- the captured Pop!_OS stick
  // (reports/usb_head.bin), whose FAT12 ESP begins at offset 0x3e000 -- so
  // every byte a guest BlockIo read returns is the byte that sits on the media.
  //
  // `path` is the host file; `off` a byte offset into it; `size` the window
  // length (0 = to end of file). Small images are cached in memory; large ones
  // stay file-backed and are read on demand so multi-gigabyte install media do
  // not need an equally large RAM copy. Must be called before load_image so
  // the protocols are published at load. Returns false if the file is unreadable.
  bool attach_disk(const std::string& path, u64 off, u64 size = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streampos end = f.tellg();
    if (end < 0) return false;
    const u64 fileSize = (u64)end;
    if (off > fileSize) return false;
    if (size == 0 || size > fileSize - off) size = fileSize - off;
    if (size == 0) return false;
    disk_file_.close();
    disk_file_.clear();
    disk_.clear();
    release_disk_view();
    disk_path_ = path;
    disk_off_ = off;
    disk_size_ = size;
    disk_attached_ = true;
    constexpr u64 kInlineDiskLimit = 64ull << 20;
    if (size <= kInlineDiskLimit) {
      disk_.resize((std::size_t)size);
      f.seekg((std::streamoff)off, std::ios::beg);
      f.read((char*)disk_.data(), (std::streamsize)size);
      if ((u64)f.gcount() != size) {
        disk_.clear();
        disk_attached_ = false;
        disk_size_ = 0;
        return false;
      }
      disk_file_.close();
    } else if (!map_disk_view(path, off, size)) {
      disk_file_.open(path, std::ios::binary);
      if (!disk_file_) {
        disk_attached_ = false;
        disk_size_ = 0;
        return false;
      }
    }
    return true;
  }
  u64 disk_sectors() const { return disk_size_ / 512; }
  u64 disk_handle() const { return disk_handle_; }
  u64 disk_size_bytes() const { return disk_size_; }
  // Populated only for images small enough to cache; large disks remain lazy.
  const std::vector<u8>& disk_image() const { return disk_; }
  bool devices_published() const { return devices_published_; }
  // Path published in the image's device path (e.g. "EFI\\BOOT\\GRUBX64.EFI").
  void set_image_name(const std::string& name) { image_name_ = name; }
  void set_load_options(const std::string& options) { load_options_ = options; }

  // Install `iface` under `guid` on `handle` (creating the handle record on
  // first use) and mirror the pair into the LocateProtocol registry.
  void install_proto(u64 handle, Guid guid, u64 iface) {
    for (auto& h : handles_) {
      if (h.handle != handle) continue;
      for (auto& p : h.protos)
        if (p.glo == guid.lo && p.ghi == guid.hi) { p.iface = iface; return; }
      h.protos.push_back(ProtoEnt{guid.lo, guid.hi, iface});
      return;
    }
    HandleRec rec;
    rec.handle = handle;
    rec.protos.push_back(ProtoEnt{guid.lo, guid.hi, iface});
    handles_.push_back(std::move(rec));
  }

  // Registry lookup shared by HandleProtocol / OpenProtocol.
  bool find_proto(u64 handle, Guid guid, u64& iface) const {
    for (const auto& h : handles_)
      if (h.handle == handle)
        for (const auto& p : h.protos)
          if (p.glo == guid.lo && p.ghi == guid.hi) { iface = p.iface; return true; }
    return false;
  }

  bool find_protocol(Guid guid, u64& iface) const {
    for (const auto& h : handles_)
      for (const auto& p : h.protos)
        if (p.glo == guid.lo && p.ghi == guid.hi) { iface = p.iface; return true; }
    return false;
  }

 private:
  struct FatEntry {
    std::string name;
    std::string short_name;
    u32 first_cluster = 0;
    u32 size = 0;
    u8 attributes = 0;
  };
  struct EfiOpenFile {
    u64 interface = 0;
    std::string path;
    std::vector<u32> clusters;
    u32 first_cluster = 0;
    u32 size = 0;
    u64 position = 0;
    u8 attributes = 0;
    bool root = false;
    bool iso = false;
    bool closed = false;
    bool directory() const { return root || (attributes & 0x10) != 0; }
  };
  struct LoadedImageRecord { u64 handle = 0; u64 entry = 0; };

  static u16 le16(const u8* p) {
    return (u16)p[0] | ((u16)p[1] << 8);
  }
  static u32 le32(const u8* p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) |
           ((u32)p[3] << 24);
  }
  static std::string upper_ascii(std::string s) {
    for (char& c : s) if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    return s;
  }

  bool read_disk_bytes(u64 offset, u8* out, std::size_t count) const {
    if (!disk_attached_ || offset > disk_size_ ||
        (u64)count > disk_size_ - offset || (!out && count)) return false;
    if (count == 0) return true;
    if (!disk_.empty()) {
      std::memcpy(out, disk_.data() + (std::size_t)offset, count);
      return true;
    }
    if (disk_view_) {
      std::memcpy(out, disk_view_ + offset, count);
      return true;
    }
    if (!disk_file_.is_open()) return false;
    disk_file_.clear();
    disk_file_.seekg((std::streamoff)(disk_off_ + offset), std::ios::beg);
    if (!disk_file_) return false;
    disk_file_.read((char*)out, (std::streamsize)count);
    return (std::size_t)disk_file_.gcount() == count;
  }

  bool fat_mount() {
    fat_valid_ = false;
    u8 boot[512] = {};
    if (disk_size_ < sizeof boot || !read_disk_bytes(0, boot, sizeof boot) ||
        boot[510] != 0x55 || boot[511] != 0xAA) return false;
    fat_bytes_per_sector_ = le16(boot + 11);
    fat_sectors_per_cluster_ = boot[13];
    fat_reserved_sectors_ = le16(boot + 14);
    fat_count_ = boot[16];
    fat_root_entries_ = le16(boot + 17);
    const u32 total16 = le16(boot + 19);
    const u32 fat16 = le16(boot + 22);
    const u32 total32 = le32(boot + 32);
    const u32 fat32 = le32(boot + 36);
    fat_total_sectors_ = total16 ? total16 : total32;
    fat_sectors_per_fat_ = fat16 ? fat16 : fat32;
    if (fat_bytes_per_sector_ != 512 || fat_sectors_per_cluster_ == 0 ||
        (fat_sectors_per_cluster_ & (fat_sectors_per_cluster_ - 1)) != 0 ||
        fat_reserved_sectors_ == 0 || fat_count_ == 0 ||
        fat_sectors_per_fat_ == 0 || fat_total_sectors_ == 0 ||
        fat_total_sectors_ > disk_size_ / fat_bytes_per_sector_) return false;
    fat_root_sectors_ = ((u32)fat_root_entries_ * 32u +
                         fat_bytes_per_sector_ - 1u) / fat_bytes_per_sector_;
    fat_first_root_sector_ = fat_reserved_sectors_ +
                             fat_count_ * fat_sectors_per_fat_;
    fat_first_data_sector_ = fat_first_root_sector_ + fat_root_sectors_;
    if (fat_first_data_sector_ >= fat_total_sectors_) return false;
    fat_cluster_count_ = (fat_total_sectors_ - fat_first_data_sector_) /
                         fat_sectors_per_cluster_;
    if (fat_cluster_count_ < 1) return false;
    if (fat_cluster_count_ < 4085) fat_bits_ = 12;
    else if (fat_cluster_count_ < 65525) fat_bits_ = 16;
    else fat_bits_ = 32;
    fat_root_cluster_ = fat_bits_ == 32 ? (le32(boot + 44) & 0x0FFFFFFFu) : 0;
    const u64 fat_bytes = (u64)fat_sectors_per_fat_ * fat_bytes_per_sector_;
    if ((u64)fat_reserved_sectors_ * fat_bytes_per_sector_ + fat_bytes > disk_size_)
      return false;
    const std::size_t label_off = fat_bits_ == 32 ? 71 : 43;
    fat_volume_label_.clear();
    for (int i = 0; i < 11 && boot[label_off + (std::size_t)i] != ' '; ++i)
      fat_volume_label_.push_back((char)boot[label_off + (std::size_t)i]);
    fat_valid_ = true;
    return true;
  }

  bool iso_mount() {
    iso_valid_ = false;
    iso_joliet_ = false;
    constexpr u32 kIsoBlock = 2048;
    u8 pvd[kIsoBlock] = {}, svd[kIsoBlock] = {};
    bool have_pvd = false, have_joliet = false;
    for (u32 lba = 16; lba < 64; ++lba) {
      u8 descriptor[kIsoBlock] = {};
      if (!read_disk_bytes((u64)lba * kIsoBlock, descriptor, sizeof descriptor))
        return false;
      if (std::memcmp(descriptor + 1, "CD001", 5) != 0 || descriptor[6] != 1)
        continue;
      if (descriptor[0] == 1 && !have_pvd) {
        std::memcpy(pvd, descriptor, sizeof pvd);
        have_pvd = true;
      } else if (descriptor[0] == 2 &&
                 (std::memcmp(descriptor + 88, "%/@", 3) == 0 ||
                  std::memcmp(descriptor + 88, "%/C", 3) == 0 ||
                  std::memcmp(descriptor + 88, "%/E", 3) == 0)) {
        std::memcpy(svd, descriptor, sizeof svd);
        have_joliet = true;
      }
      if (descriptor[0] == 255) break;
    }
    if (!have_pvd || le16(pvd + 128) != kIsoBlock) return false;
    const u8* descriptor = have_joliet ? svd : pvd;
    if (le16(descriptor + 128) != kIsoBlock) return false;
    const u64 volume_bytes = (u64)le32(descriptor + 80) * kIsoBlock;
    const u8* root = descriptor + 156;
    const u8 root_len = root[0];
    if (root_len < 34 || root[32] != 1 || root[33] != 0 || (root[25] & 0x02) == 0)
      return false;
    const u32 root_lba = le32(root + 2);
    const u32 root_size = le32(root + 10);
    const u64 root_off = (u64)root_lba * kIsoBlock;
    if (!volume_bytes || volume_bytes > disk_size_ || root_size == 0 ||
        root_off > volume_bytes || root_size > volume_bytes - root_off) return false;
    iso_volume_bytes_ = volume_bytes;
    iso_root_lba_ = root_lba;
    iso_root_size_ = root_size;
    iso_joliet_ = have_joliet;
    iso_volume_label_.clear();
    if (iso_joliet_) {
      for (int i = 0; i + 1 < 32; i += 2) {
        const u16 c = (u16)((descriptor[40 + i] << 8) | descriptor[41 + i]);
        if (c == 0 || c == ' ') break;
        iso_volume_label_.push_back(c < 0x80 ? (char)c : '?');
      }
    } else {
      for (int i = 0; i < 32 && pvd[40 + i] != ' '; ++i) {
        if (pvd[40 + i] == 0) break;
        iso_volume_label_.push_back((char)pvd[40 + i]);
      }
    }
    iso_valid_ = true;
    return true;
  }

  u32 fat_next_cluster(u32 cluster) const {
    if (!fat_valid_ || cluster < 2 || cluster >= fat_cluster_count_ + 2) return 0;
    const u64 fat_base = (u64)fat_reserved_sectors_ * fat_bytes_per_sector_;
    u64 off = 0;
    if (fat_bits_ == 12) off = cluster + cluster / 2;
    else if (fat_bits_ == 16) off = (u64)cluster * 2;
    else off = (u64)cluster * 4;
    const std::size_t entry_size = fat_bits_ == 32 ? 4u : 2u;
    u8 entry[4] = {};
    if (!read_disk_bytes(fat_base + off, entry, entry_size)) return 0;
    u32 value = 0;
    if (fat_bits_ == 12) {
      const u16 pair = le16(entry);
      value = cluster & 1 ? pair >> 4 : pair & 0x0FFFu;
    } else if (fat_bits_ == 16) {
      value = le16(entry);
    } else {
      value = le32(entry) & 0x0FFFFFFFu;
    }
    const u32 eoc = fat_bits_ == 12 ? 0x0FF8u : (fat_bits_ == 16 ? 0xFFF8u : 0x0FFFFFF8u);
    return value >= eoc || value < 2 || value >= fat_cluster_count_ + 2 ? 0 : value;
  }

  std::vector<u32> fat_chain(u32 first) const {
    std::vector<u32> out;
    if (!first) return out;
    u32 c = first;
    for (u32 n = 0; n < fat_cluster_count_ && c; ++n) {
      out.push_back(c);
      c = fat_next_cluster(c);
    }
    return out;
  }

  std::vector<u8> fat_directory_data(bool root, u32 cluster) const {
    std::vector<u8> out;
    if (!fat_valid_) return out;
    if (root && fat_bits_ != 32) {
      const u64 off = (u64)fat_first_root_sector_ * fat_bytes_per_sector_;
      const u64 size = (u64)fat_root_sectors_ * fat_bytes_per_sector_;
      if (off + size <= disk_size_) {
        out.resize((std::size_t)size);
        if (!read_disk_bytes(off, out.data(), out.size())) out.clear();
      }
      return out;
    }
    if (root) cluster = fat_root_cluster_;
    const u64 cluster_bytes = (u64)fat_bytes_per_sector_ * fat_sectors_per_cluster_;
    for (u32 c : fat_chain(cluster)) {
      const u64 sector = fat_first_data_sector_ + (u64)(c - 2) * fat_sectors_per_cluster_;
      const u64 off = sector * fat_bytes_per_sector_;
      if (off + cluster_bytes > disk_size_ || cluster_bytes > (16u << 20) ||
          out.size() > (16u << 20) - cluster_bytes) break;
      const std::size_t old_size = out.size();
      out.resize(old_size + (std::size_t)cluster_bytes);
      if (!read_disk_bytes(off, out.data() + old_size, (std::size_t)cluster_bytes)) {
        out.resize(old_size);
        break;
      }
    }
    return out;
  }

  std::vector<FatEntry> fat_directory_entries(bool root, u32 cluster) const {
    std::vector<FatEntry> out;
    const std::vector<u8> data = fat_directory_data(root, cluster);
    std::vector<u16> long_name;
    bool long_name_active = false;
    static const int kLfnOffsets[13] = {1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30};
    for (std::size_t p = 0; p + 32 <= data.size(); p += 32) {
      const u8* e = data.data() + p;
      if (e[0] == 0) break;
      if (e[0] == 0xE5) { long_name.clear(); long_name_active = false; continue; }
      if (e[11] == 0x0F) {
        const u8 ordinal = e[0] & 0x1F;
        if ((e[0] & 0x40) != 0) {
          long_name.assign((std::size_t)ordinal * 13u, 0xFFFF);
          long_name_active = ordinal != 0;
        }
        if (long_name_active && ordinal != 0 && (std::size_t)ordinal * 13 <= long_name.size())
          for (int i = 0; i < 13; ++i)
            long_name[(std::size_t)(ordinal - 1) * 13 + (std::size_t)i] = le16(e + kLfnOffsets[i]);
        continue;
      }
      if ((e[11] & 0x08) != 0) { long_name.clear(); long_name_active = false; continue; }
      std::string short_name;
      for (int i = 0; i < 8 && e[i] != ' '; ++i) short_name.push_back((char)e[i]);
      std::string ext;
      for (int i = 8; i < 11 && e[i] != ' '; ++i) ext.push_back((char)e[i]);
      if (!ext.empty()) short_name += "." + ext;
      if (!short_name.empty() && (u8)short_name[0] == 0x05) short_name[0] = (char)0xE5;
      std::string name = short_name;
      if (long_name_active) {
        std::string candidate;
        for (u16 c : long_name) {
          if (c == 0 || c == 0xFFFF) break;
          candidate.push_back(c < 0x80 ? (char)c : '?');
        }
        if (!candidate.empty()) name = candidate;
      }
      long_name.clear(); long_name_active = false;
      if (short_name == "." || short_name == ".." || name.empty()) continue;
      FatEntry item;
      item.name = name;
      item.short_name = short_name;
      item.attributes = e[11];
      item.first_cluster = (u32)le16(e + 26) | ((u32)le16(e + 20) << 16);
      if (fat_bits_ != 32) item.first_cluster &= 0xFFFFu;
      item.size = le32(e + 28);
      out.push_back(std::move(item));
    }
    return out;
  }

  std::vector<FatEntry> iso_directory_entries(u32 extent, u32 size) const {
    std::vector<FatEntry> out;
    constexpr u32 kIsoBlock = 2048;
    if (!iso_valid_ || size == 0 || size > (16u << 20)) return out;
    const u64 off = (u64)extent * kIsoBlock;
    if (off > iso_volume_bytes_ || size > iso_volume_bytes_ - off) return out;
    std::vector<u8> data(size);
    if (!read_disk_bytes(off, data.data(), data.size())) return out;
    for (std::size_t p = 0; p < data.size();) {
      const u8 record_len = data[p];
      if (record_len == 0) {
        p = ((p / kIsoBlock) + 1) * kIsoBlock;
        continue;
      }
      if (record_len < 34 || p + record_len > data.size()) break;
      const u8* r = data.data() + p;
      const u8 name_len = r[32];
      if ((std::size_t)33 + name_len > record_len) { p += record_len; continue; }
      const u8* id = r + 33;
      if (!(name_len == 1 && (id[0] == 0 || id[0] == 1))) {
        FatEntry item;
        if (iso_joliet_) {
          for (u32 i = 0; i + 1 < name_len; i += 2) {
            const u16 c = (u16)((id[i] << 8) | id[i + 1]);
            item.name.push_back(c < 0x80 ? (char)c : '?');
          }
        } else {
          item.name.assign((const char*)id, name_len);
        }
        const std::size_t version = item.name.rfind(';');
        if (version != std::string::npos && version + 1 < item.name.size()) {
          bool numeric = true;
          for (std::size_t i = version + 1; i < item.name.size(); ++i)
            numeric = numeric && item.name[i] >= '0' && item.name[i] <= '9';
          if (numeric) item.name.resize(version);
        }
        item.short_name = item.name;
        item.first_cluster = le32(r + 2);  // ISO extent LBA (shared field)
        item.size = le32(r + 10);
        item.attributes = (r[25] & 0x02) ? 0x10 : 0;
        if (!item.name.empty()) out.push_back(std::move(item));
      }
      p += record_len;
    }
    return out;
  }

  bool iso_find_child(u32 extent, u32 size, const std::string& name,
                      FatEntry& found) const {
    const std::string wanted = upper_ascii(name);
    for (const FatEntry& e : iso_directory_entries(extent, size))
      if (upper_ascii(e.name) == wanted) { found = e; return true; }
    return false;
  }

  bool fat_find_child(bool root, u32 cluster, const std::string& name, FatEntry& found) const {
    const std::string wanted = upper_ascii(name);
    for (const FatEntry& e : fat_directory_entries(root, cluster))
      if (upper_ascii(e.name) == wanted || upper_ascii(e.short_name) == wanted) {
        found = e;
        return true;
      }
    return false;
  }

  EfiOpenFile* find_open_file(u64 iface) {
    for (EfiOpenFile& f : open_files_) if (f.interface == iface && !f.closed) return &f;
    return nullptr;
  }

  u64 make_file_handle(Mmu& mmu, const std::string& path, u32 cluster, u32 size,
                       u8 attributes, bool root, u64 out_ptr = 0, bool iso = false) {
    const u64 iface = mmu.alloc_page();
    if (!iface) return 0;
    mmu.write_u64(iface, 0x00020000ull);  // EFI_FILE_PROTOCOL revision 2.0
    for (u64 i = 0; i < kFileCount; ++i)
      mmu.write_u64(iface + 8 + 8 * i, file_stub(mmu, i));
    EfiOpenFile f;
    f.interface = iface; f.path = path; f.first_cluster = cluster;
    f.size = size; f.attributes = attributes; f.root = root; f.iso = iso;
    if (cluster && !iso) f.clusters = fat_chain(cluster);
    open_files_.push_back(std::move(f));
    if (out_ptr) mmu.write_u64(out_ptr, iface);
    return iface;
  }

  bool resolve_path(EfiOpenFile& parent, const std::string& requested,
                    FatEntry& result, std::string& result_path, bool& root) const {
    std::string path = requested;
    for (char& c : path) if (c == '/') c = '\\';
    // shim may prefix the volume-relative path with the textual hard-drive
    // device-path node (for example HD(1,0,0)\\EFI\\BOOT\\GRUBX64.EFI).
    if (path.rfind("HD(", 0) == 0) {
      const std::size_t close = path.find(')');
      if (close != std::string::npos) path.erase(0, close + 1);
    }
    if (path.rfind("CDROM(", 0) == 0) {
      const std::size_t close = path.find(')');
      if (close != std::string::npos) path.erase(0, close + 1);
    }
    if (path.rfind("File(", 0) == 0) {
      path.erase(0, 5);
      if (!path.empty() && path.back() == ')') path.pop_back();
    }
    const bool absolute = !path.empty() && path[0] == '\\';
    if (!absolute && !parent.directory()) return false;
    std::vector<std::string> parts;
    // Start relative opens at the current directory; leading separators reset
    // to the volume root.  EFI paths are UTF-16 on the wire, ASCII here.
    if (!absolute && !parent.path.empty()) {
      std::string base = parent.path;
      std::size_t p = 0;
      while (p < base.size()) {
        const std::size_t q = base.find('\\', p);
        parts.push_back(base.substr(p, q == std::string::npos ? q : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
      }
    }
    std::size_t p = 0;
    while (p < path.size()) {
      while (p < path.size() && path[p] == '\\') ++p;
      const std::size_t q = path.find('\\', p);
      if (p >= path.size()) break;
      const std::string part = path.substr(p, q == std::string::npos ? q : q - p);
      if (part == ".") {}
      else if (part == "..") { if (!parts.empty()) parts.pop_back(); }
      else parts.push_back(part);
      if (q == std::string::npos) break;
      p = q + 1;
    }
    root = parts.empty();
    if (root) { result = FatEntry{}; result_path.clear(); return true; }
    bool cur_root = true;
    u32 cur_cluster = parent.iso ? iso_root_lba_ : fat_root_cluster_;
    u32 cur_size = parent.iso ? iso_root_size_ : 0;
    std::string resolved;
    for (std::size_t i = 0; i < parts.size(); ++i) {
      FatEntry entry;
      const bool found = parent.iso
          ? iso_find_child(cur_cluster, cur_root ? iso_root_size_ : cur_size,
                           parts[i], entry)
          : fat_find_child(cur_root, cur_cluster, parts[i], entry);
      if (!found) return false;
      if (i + 1 < parts.size() && (entry.attributes & 0x10) == 0) return false;
      result = entry;
      cur_root = false;
      cur_cluster = entry.first_cluster;
      cur_size = entry.size;
      if (!resolved.empty()) resolved += '\\';
      resolved += entry.name;
    }
    result_path = resolved;
    return true;
  }

  std::string read_efi_string(Mmu& mmu, u64 address) const {
    std::string s;
    if (!address) return s;
    for (u64 i = 0; i < 1024; ++i) {
      u16 c = 0;
      if (!mmu.read_u16(address + i * 2, c) || c == 0) break;
      s.push_back(c < 0x80 ? (char)c : '?');
    }
    return s;
  }

  u64 file_open(Mmu& mmu, u64 this_iface, u64 out_ptr, u64 name_ptr, u64 mode) {
    EfiOpenFile* parent = find_open_file(this_iface);
    if (!parent || !parent->directory() || !out_ptr || !name_ptr) return kInvalidParameter;
    if ((mode & ~1ull) != 0) return kWriteProtected;
    const std::string name = read_efi_string(mmu, name_ptr);
    FatEntry entry; std::string path; bool root = false;
    if (!resolve_path(*parent, name, entry, path, root)) {
      if (missed_opens_.size() < 32) missed_opens_.push_back(name);
      return kNotFound;
    }
    u32 cluster = root ? (parent->iso ? iso_root_lba_ : fat_root_cluster_)
                       : entry.first_cluster;
    const u32 size = root ? (parent->iso ? iso_root_size_ : 0) : entry.size;
    const u8 attr = root ? 0x10 : entry.attributes;
    return make_file_handle(mmu, path, cluster, size, attr, root, out_ptr, parent->iso)
               ? kSuccess : kOutOfResources;
  }

  u64 file_read(Mmu& mmu, u64 this_iface, u64 size_ptr, u64 buffer) {
    EfiOpenFile* file = find_open_file(this_iface);
    if (!file || !size_ptr) return kInvalidParameter;
    u64 requested = 0; mmu.read_u64(size_ptr, requested);
    if (!buffer && requested) return kInvalidParameter;
    if (file->directory()) {
      const std::vector<FatEntry> entries = file->iso
          ? iso_directory_entries(file->first_cluster, file->size)
          : fat_directory_entries(file->root, file->first_cluster);
      if (file->position >= entries.size()) { mmu.write_u64(size_ptr, 0); return kSuccess; }
      const FatEntry& e = entries[(std::size_t)file->position];
      const std::size_t name_bytes = (e.name.size() + 1) * 2;
      const u64 need = 80 + name_bytes;
      if (requested < need) { mmu.write_u64(size_ptr, need); return kBufferTooSmall; }
      std::vector<u8> info((std::size_t)need, 0);
      auto put64 = [&](std::size_t o, u64 v) { for (int i = 0; i < 8; ++i) info[o + i] = (u8)(v >> (i * 8)); };
      put64(0, need); put64(8, e.size); put64(16, e.size);
      put64(72, (e.attributes & 0x10) ? 0x10 : 0x20);
      for (std::size_t i = 0; i < e.name.size(); ++i) {
        info[80 + 2 * i] = (u8)e.name[i];
      }
      if (!mmu.write(buffer, info.data(), info.size())) return kInvalidParameter;
      mmu.write_u64(size_ptr, need);
      ++file->position;
      return kSuccess;
    }
    if (file->position >= file->size || requested == 0) {
      mmu.write_u64(size_ptr, 0); return kSuccess;
    }
    const u64 count = std::min<u64>(requested, (u64)file->size - file->position);
    if (file->iso) {
      constexpr u64 kIsoBlock = 2048;
      const u64 source = (u64)file->first_cluster * kIsoBlock + file->position;
      std::vector<u8> chunk((std::size_t)std::min<u64>(count, 1ull << 20));
      u64 done = 0;
      while (done < count) {
        const std::size_t n = (std::size_t)std::min<u64>(count - done, chunk.size());
        if (!read_disk_bytes(source + done, chunk.data(), n) ||
            !mmu.write(buffer + done, chunk.data(), n)) return kInvalidParameter;
        done += n;
      }
      file->position += count;
      mmu.write_u64(size_ptr, count);
      return kSuccess;
    }
    const u64 cluster_bytes = (u64)fat_bytes_per_sector_ * fat_sectors_per_cluster_;
    u64 done = 0;
    while (done < count) {
      const u64 absolute = file->position + done;
      const u64 index = absolute / cluster_bytes;
      if (index >= file->clusters.size()) return kInvalidParameter;
      const u64 within = absolute % cluster_bytes;
      const u64 n = std::min<u64>(count - done, cluster_bytes - within);
      const u32 cluster = file->clusters[(std::size_t)index];
      const u64 sector = fat_first_data_sector_ + (u64)(cluster - 2) * fat_sectors_per_cluster_;
      const u64 off = sector * fat_bytes_per_sector_ + within;
      if (off + n > disk_size_) return kInvalidParameter;
      std::vector<u8> bytes((std::size_t)n);
      if (!read_disk_bytes(off, bytes.data(), bytes.size()) ||
          !mmu.write(buffer + done, bytes.data(), bytes.size())) return kInvalidParameter;
      done += n;
    }
    file->position += count;
    mmu.write_u64(size_ptr, count);
    return kSuccess;
  }

  u64 file_get_info(Mmu& mmu, u64 this_iface, u64 guid_ptr, u64 size_ptr, u64 buffer) {
    EfiOpenFile* file = find_open_file(this_iface);
    if (!file || !guid_ptr || !size_ptr) return kInvalidParameter;
    Guid g{0, 0}; mmu.read_u64(guid_ptr, g.lo); mmu.read_u64(guid_ptr + 8, g.hi);
    const bool info = g.lo == kGuidFileInfo.lo && g.hi == kGuidFileInfo.hi;
    const bool fsinfo = g.lo == kGuidFileSystemInfo.lo && g.hi == kGuidFileSystemInfo.hi;
    if (!info && !fsinfo) return kUnsupported;
    std::string name = file->path.empty() ? std::string("\\") : file->path;
    const std::string& volume_label = file->iso ? iso_volume_label_ : fat_volume_label_;
    const u64 need = info ? 80 + (name.size() + 1) * 2 : 40 + (volume_label.size() + 1) * 2;
    u64 have = 0; mmu.read_u64(size_ptr, have);
    if (!buffer || have < need) { mmu.write_u64(size_ptr, need); return kBufferTooSmall; }
    std::vector<u8> data((std::size_t)need, 0);
    auto put64 = [&](std::size_t o, u64 v) { for (int i = 0; i < 8; ++i) data[o + i] = (u8)(v >> (i * 8)); };
    if (info) {
      put64(0, need); put64(8, file->size); put64(16, file->size);
      put64(72, file->directory() ? 0x10 : 0x20);
      for (std::size_t i = 0; i < name.size(); ++i) data[80 + 2 * i] = (u8)name[i];
    } else {
      put64(0, need); data[8] = 1;  // EFI_FILE_SYSTEM_INFO.ReadOnly
      put64(16, file->iso ? iso_volume_bytes_
                          : (u64)fat_total_sectors_ * fat_bytes_per_sector_);
      put64(24, 0); put64(32, file->iso ? 2048 : fat_bytes_per_sector_);
      for (std::size_t i = 0; i < volume_label.size(); ++i)
        data[40 + 2 * i] = (u8)volume_label[i];
    }
    if (!mmu.write(buffer, data.data(), data.size())) return kInvalidParameter;
    mmu.write_u64(size_ptr, need);
    return kSuccess;
  }

  u64 file_service(Mmu& mmu, u64 idx, u64 rcx, u64 rdx, u64 r8, u64 r9,
                   u64 stack0) {
    EfiOpenFile* file = find_open_file(rcx);
    if (idx == fiClose) {
      if (!file) return kInvalidParameter;
      file->closed = true; return kSuccess;
    }
    if (!file) return kInvalidParameter;
    switch (idx) {
      case fiOpen: return file_open(mmu, rcx, rdx, r8, r9);
      case fiDelete: return kWriteProtected;
      case fiRead: return file_read(mmu, rcx, rdx, r8);
      case fiWrite: return kWriteProtected;
      case fiGetPosition:
        if (!rdx) return kInvalidParameter;
        mmu.write_u64(rdx, file->position); return kSuccess;
      case fiSetPosition:
        if (file->directory()) file->position = (rdx == ~0ull) ? 0 : rdx;
        else file->position = std::min<u64>(rdx, file->size);
        return kSuccess;
      case fiGetInfo: return file_get_info(mmu, rcx, rdx, r8, r9);
      case fiSetInfo: return kWriteProtected;
      case fiFlush: return kSuccess;
      default: return kUnsupported;
    }
  }

  bool fat_read_file(const FatEntry& file, std::vector<u8>& out) const {
    if ((file.attributes & 0x10) != 0 || file.size == 0 || file.size > (256u << 20))
      return false;
    const std::vector<u32> chain = fat_chain(file.first_cluster);
    const u64 cluster_bytes = (u64)fat_bytes_per_sector_ * fat_sectors_per_cluster_;
    out.assign(file.size, 0);
    u64 copied = 0;
    for (u32 c : chain) {
      if (copied >= file.size) break;
      const u64 sector = fat_first_data_sector_ + (u64)(c - 2) * fat_sectors_per_cluster_;
      const u64 off = sector * fat_bytes_per_sector_;
      const u64 n = std::min<u64>(cluster_bytes, (u64)file.size - copied);
      if (off + n > disk_size_ ||
          !read_disk_bytes(off, out.data() + (std::size_t)copied, (std::size_t)n)) {
        out.clear(); return false;
      }
      copied += n;
    }
    if (copied != file.size) { out.clear(); return false; }
    return true;
  }

  bool iso_read_file(const FatEntry& file, std::vector<u8>& out) const {
    constexpr u64 kIsoBlock = 2048;
    if ((file.attributes & 0x10) != 0 || file.size == 0 || file.size > (256u << 20))
      return false;
    const u64 off = (u64)file.first_cluster * kIsoBlock;
    if (off > iso_volume_bytes_ || file.size > iso_volume_bytes_ - off) return false;
    out.resize(file.size);
    if (!read_disk_bytes(off, out.data(), out.size())) { out.clear(); return false; }
    return true;
  }

  std::string device_path_filename(Mmu& mmu, u64 path) const {
    std::string filename;
    if (!path) return filename;
    for (u64 off = 0; off < 4096;) {
      u8 type = 0, sub = 0; u16 length = 0;
      if (!mmu.read_u8(path + off, type) || !mmu.read_u8(path + off + 1, sub) ||
          !mmu.read_u16(path + off + 2, length) || length < 4 || off + length > 4096)
        break;
      if (type == 0x7F) break;
      if (type == 0x04 && sub == 0x04) {
        if (!filename.empty() && filename.back() != '\\') filename.push_back('\\');
        for (u64 p = off + 4; p + 1 < off + length; p += 2) {
          u16 c = 0;
          if (!mmu.read_u16(path + p, c) || c == 0) break;
          filename.push_back(c < 0x80 ? (char)c : '?');
        }
      }
      off += length;
    }
    return filename;
  }

  u64 build_image_device_path(Mmu& mmu, const std::string& filename) {
    const u64 dp = mmu.alloc_page();
    if (!dp) return 0;
    auto hdr = [&](u64 p, u8 type, u8 sub, u16 length) {
      mmu.write_u8(p, type); mmu.write_u8(p + 1, sub); mmu.write_u16(p + 2, length);
    };
    u64 p = dp;
    const bool iso_disk = iso_valid_ && !fat_valid_;
    if (iso_disk) {
      // Keep the child image's origin consistent with the parent handle. GRUB
      // uses this node to discover its prefix device after Shim loads it.
      hdr(p, 0x04, 0x02, 24);  // MEDIA_CDROM_DP
      mmu.write_u32(p + 4, 0);  // BootEntry
      mmu.write_u64(p + 8, 0);  // PartitionStart
      mmu.write_u64(p + 16, iso_volume_bytes_ / 2048);
      p += 24;
    } else {
      hdr(p, 0x04, 0x01, 30);  // MEDIA_HARDDRIVE_DP
      mmu.write_u32(p + 4, 1);
      mmu.write_u32(p + 8, 0);
      mmu.write_u8(p + 28, 1);  // MBR signature format
      mmu.write_u8(p + 29, 2);  // legacy MBR partition
      p += 30;
    }
    const std::string name = filename.empty() ? image_name_ : filename;
    const u16 file_node_len = (u16)(4 + (name.size() + 1) * 2);
    hdr(p, 0x04, 0x04, file_node_len);
    for (std::size_t i = 0; i < name.size(); ++i)
      mmu.write_u16(p + 4 + 2 * i, (u8)name[i]);
    mmu.write_u16(p + 4 + 2 * name.size(), 0);
    p += file_node_len;
    hdr(p, 0x7F, 0xFF, 4);
    return dp;
  }

  u64 map_secondary_efi_image(Mmu& mmu, const std::vector<u8>& file,
                              u64& base_out, u64& size_out) {
    PeInfo info;
    if (!parse_pe(file, info) || info.size_of_image == 0 || info.nsections > 96)
      return 0;
    const std::size_t lfanew = (std::size_t)info_raw32(file, 0x3C);
    const std::size_t opt = lfanew + 4 + 20;
    const std::size_t sec = opt + info.size_of_optional_header;
    if (sec + (std::size_t)info.nsections * 40 > file.size()) return 0;
    u64 base = info.image_base;
    if (base == 0) {
      const u64 pages = (info.size_of_image + 0xFFF) / 4096;
      if (pages == 0 || pages > mmu.ram_size() / 4096) return 0;
      base = mmu.alloc_page();
      if (!base) return 0;
      for (u64 i = 1; i < pages; ++i) if (!mmu.alloc_page()) return 0;
    }
    for (int i = 0; i < info.nsections; ++i) {
      const std::size_t e = sec + (std::size_t)i * 40;
      const u64 vsize = info_raw32(file, e + 8);
      const u64 vaddr = info_raw32(file, e + 12);
      const u64 rsize = info_raw32(file, e + 16);
      const u64 rptr = info_raw32(file, e + 20);
      if (vaddr + vsize > info.size_of_image || rptr + rsize > file.size()) return 0;
      const u64 n = std::min(vsize, rsize);
      if (n && !mmu.write(base + vaddr, file.data() + (std::size_t)rptr, (std::size_t)n))
        return 0;
      if (vsize > n) {
        std::vector<u8> zeros((std::size_t)(vsize - n), 0);
        if (!mmu.write(base + vaddr + n, zeros.data(), zeros.size())) return 0;
      }
    }
    if (base != info.image_base) apply_relocations(mmu, base, base - info.image_base, info);
    base_out = base;
    size_out = info.size_of_image;
    return base + info.entry_rva;
  }

  void publish_loaded_image(Mmu& mmu, u64 handle, u64 base, u64 size,
                            const std::string& path) {
    const u64 li = mmu.alloc_page();
    const u64 dp = build_image_device_path(mmu, path);
    if (!li || !dp) return;
    mmu.write_u64(li + 0x00, 0x00001000);
    mmu.write_u64(li + 0x08, image_handle_);
    mmu.write_u64(li + 0x10, st_base_);
    mmu.write_u64(li + 0x18, disk_handle_);
    mmu.write_u64(li + 0x20, dp);
    mmu.write_u64(li + 0x28, 0);
    mmu.write_u32(li + 0x30, 0);
    mmu.write_u64(li + 0x38, 0);
    mmu.write_u64(li + 0x40, base);
    mmu.write_u64(li + 0x48, size);
    mmu.write_u32(li + 0x50, 2);
    mmu.write_u32(li + 0x54, 3);
    mmu.write_u64(li + 0x58, 0);
    install_proto(handle, kGuidLoadedImage, li);
    install_proto(handle, kGuidLoadedImageDevicePath, dp);
  }

  u64 load_image_service(Mmu& mmu, u64 source_buffer, u64 source_size,
                         u64 device_path, u64 image_handle_out) {
    if (!image_handle_out) return kInvalidParameter;
    std::vector<u8> image;
    std::string path = device_path_filename(mmu, device_path);
    if (source_buffer && source_size) {
      if (source_size > (256ull << 20)) return kOutOfResources;
      image.resize((std::size_t)source_size);
      if (!mmu.read(source_buffer, image.data(), image.size())) return kInvalidParameter;
    } else {
      const bool iso = !fat_valid_ && iso_valid_;
      if ((!fat_valid_ && !iso_valid_) || path.empty()) return kNotFound;
      EfiOpenFile root;
      root.root = true;
      root.iso = iso;
      root.attributes = 0x10;
      root.first_cluster = iso ? iso_root_lba_ : fat_root_cluster_;
      root.size = iso ? iso_root_size_ : 0;
      FatEntry entry; std::string resolved; bool is_root = false;
      if (!resolve_path(root, path, entry, resolved, is_root) || is_root ||
          !(iso ? iso_read_file(entry, image) : fat_read_file(entry, image)))
        return kNotFound;
      path = resolved;
    }
    u64 base = 0, size = 0;
    const u64 entry = map_secondary_efi_image(mmu, image, base, size);
    if (!entry) return kLoadError;
    publish_loaded_image(mmu, base, base, size, path);
    loaded_images_.push_back(LoadedImageRecord{base, entry});
    mmu.write_u64(image_handle_out, base);
    return kSuccess;
  }

  u64 start_image_service(Mmu& mmu, CpuState& st, u64 handle) {
    auto it = std::find_if(loaded_images_.begin(), loaded_images_.end(),
                           [&](const LoadedImageRecord& i) { return i.handle == handle; });
    if (it == loaded_images_.end() || !stub_arena_) return kNotFound;
    if (!start_image_return_stub_) {
      const u64 at = stub_arena_ + stub_off_;
      const u64 sel = kClsBs + 0xFFEu;
      u8 b[11] = {0x48, 0xC7, 0xC0, (u8)sel, (u8)(sel >> 8), (u8)(sel >> 16),
                  (u8)(sel >> 24), 0x0F, 0x01, 0xC1, 0xC3};
      mmu.write(at, b, sizeof b); stub_off_ += sizeof b;
      start_image_return_stub_ = at;
    }
    start_image_parents_.push_back(st);
    const u64 stack = mmu.phys_base() + mmu.ram_size() -
                      (u64)(start_image_parents_.size() + 1) * 0x10000ull - 8;
    mmu.write_u64(stack, start_image_return_stub_);
    st.pc = it->entry;
    st.regs[4] = stack;
    st.regs[1] = handle;
    st.regs[2] = st_base_;
    st.rflags(2);
    st.halted = false;
    st.exited = false;
    return kSuccess;
  }

  u64 resume_started_image(CpuState& st) {
    if (start_image_parents_.empty()) return kUnsupported;
    st = start_image_parents_.back();
    start_image_parents_.pop_back();
    return kSuccess;
  }

  u64 file_stub(Mmu& mmu, u64 idx) {
    const u64 at = stub_arena_ + stub_off_;
    const u64 sel = kClsFile + idx;
    u8 b[11] = {0x48, 0xC7, 0xC0, (u8)sel, (u8)(sel >> 8), (u8)(sel >> 16),
                (u8)(sel >> 24), 0x0F, 0x01, 0xC1, 0xC3};
    mmu.write(at, b, sizeof b); stub_off_ += sizeof b;
    return at;
  }

  u64 simple_fs_stub(Mmu& mmu, u64 idx) {
    const u64 at = stub_arena_ + stub_off_;
    const u64 sel = kClsSimpleFs + idx;
    u8 b[11] = {0x48, 0xC7, 0xC0, (u8)sel, (u8)(sel >> 8), (u8)(sel >> 16),
                (u8)(sel >> 24), 0x0F, 0x01, 0xC1, 0xC3};
    mmu.write(at, b, sizeof b); stub_off_ += sizeof b;
    return at;
  }

  // Emit a kClsBlockIo dispatch stub into the service-table page arena.
  u64 blockio_stub(Mmu& mmu, u64 idx) {
    const u64 at = stub_arena_ + stub_off_;
    const u64 sel = kClsBlockIo + idx;
    u8 b[11];
    b[0] = 0x48; b[1] = 0xC7; b[2] = 0xC0;                 // mov rax, imm32
    b[3] = (u8)(sel & 0xFF); b[4] = (u8)((sel >> 8) & 0xFF);
    b[5] = (u8)((sel >> 16) & 0xFF); b[6] = (u8)((sel >> 24) & 0xFF);
    b[7] = 0x0F; b[8] = 0x01; b[9] = 0xC1;                 // vmcall
    b[10] = 0xC3;                                          // ret
    mmu.write(at, b, sizeof b);
    stub_off_ += sizeof b;
    return at;
  }

  u64 diskio_stub(Mmu& mmu, u64 idx) {
    const u64 at = stub_arena_ + stub_off_;
    const u64 sel = kClsDiskIo + idx;
    u8 b[11] = {0x48, 0xC7, 0xC0, (u8)sel, (u8)(sel >> 8), (u8)(sel >> 16),
                (u8)(sel >> 24), 0x0F, 0x01, 0xC1, 0xC3};
    mmu.write(at, b, sizeof b); stub_off_ += sizeof b;
    return at;
  }

  // Publish the device stack once the image is loaded: one disk handle
  // carrying EFI_BLOCK_IO + both device-path flavours, and the image handle
  // carrying EFI_LOADED_IMAGE (+ its device path).  Field offsets follow the
  // UEFI 2.10 structures exactly -- a real GRUB indexes them by byte offset.
  void publish_devices(Mmu& mmu) {
    if (!real_mode_ || !disk_attached_ || !stub_arena_) return;
    fat_mount();
    if (!fat_valid_) iso_mount();
    auto w64 = [&](u64 a, u64 v) { mmu.write_u64(a, v); };
    auto w32 = [&](u64 a, u32 v) { mmu.write_u32(a, v); };
    auto w16 = [&](u64 a, u16 v) { mmu.write_u16(a, v); };

    // ---- device path: media node + FILEPATH node + END --------------------
    // Every EFI_DEVICE_PATH node is {u8 Type, u8 SubType, u16 Length} and a
    // walker advances to Node+Length.  The previous encoding packed SubType
    // into the wrong byte and wrote the FILEPATH Length as 0x0404 (~1KB), so a
    // real GRUB jumped past the buffer end and called through a null next-node
    // pointer.  Emit byte-exact nodes.
    const u64 dp = mmu.alloc_page();
    if (!dp) return;
    const std::string fname =
        image_name_.empty() ? std::string("EFI\\BOOT\\BOOTX64.EFI") : image_name_;
    auto node_hdr = [&](u64 at, u8 type, u8 sub, u16 len) {
      mmu.write_u8(at + 0, type);
      mmu.write_u8(at + 1, sub);
      w16(at + 2, len);
    };
    u64 p = dp;
    const bool iso_disk = iso_valid_ && !fat_valid_;
    if (iso_disk) {
      // MEDIA_CDROM_DP lets bootloaders classify the raw ISO as optical media
      // and probe it as cd0 instead of treating its zero-filled MBR area as a
      // hard-drive partition table.  Offsets and sizes are in 2048-byte blocks.
      constexpr u16 kCdRomNodeLength = 24;
      node_hdr(p, 0x04 /*MEDIA*/, 0x02 /*CDROM*/, kCdRomNodeLength);
      w32(p + 4, 0);  // BootEntry
      w64(p + 8, 0);  // PartitionStart
      w64(p + 16, iso_volume_bytes_ / 2048);
      p += kCdRomNodeLength;
    } else {
      // MEDIA_HARDDRIVE_DP: PartNo(4) RelPathLen(4) Signature[16] Format(1) SubType(1)
      const u16 hd_len = 4 + 4 + 4 + 16 + 1 + 1;   // 30
      node_hdr(p, 0x04 /*MEDIA*/, 0x01 /*HARDDRIVE*/, hd_len);
      w32(p + 4, 1);                               // PartitionNumber = 1
      w32(p + 8, 0);                               // RelativePathLength = 0
      for (int i = 0; i < 16; ++i) mmu.write_u8(p + 12 + i, 0);  // Signature (MBR: zero)
      mmu.write_u8(p + 28, 0x01);                  // Format = EFI_HDD_MBR
      mmu.write_u8(p + 29, 0x02);                  // SubType = legacy MBR partition
      p += hd_len;
    }
    // MEDIA_FILEPATH_DP: UCS-2 filename, NUL terminated.
    std::vector<u8> name;
    for (unsigned char ch : fname) { name.push_back(ch); name.push_back(0); }
    name.push_back(0); name.push_back(0);
    const u16 fp_len = (u16)(4 + name.size());
    node_hdr(p, 0x04 /*MEDIA*/, 0x04 /*FILEPATH*/, fp_len);
    mmu.write(p + 4, name.data(), name.size());
    p += fp_len;
    // END (entire): 0xFF 0xFF 0x04 0x00 -- terminates the walker.
    node_hdr(p, 0xFF, 0xFF, 4);
    p += 4;

    // ---- disk handle: EFI_BLOCK_IO_PROTOCOL + media segment ---------------
    disk_handle_ = mmu.alloc_page();
    const u64 blk = disk_handle_;
    if (!blk) return;
    const u64 media = blk + 0x400;
    w64(blk + 0x00, 0x00020000);                     // Revision 2.0
    w64(blk + 0x08, media);
    w64(blk + 0x10, blockio_stub(mmu, biReset));
    w64(blk + 0x18, blockio_stub(mmu, biReadBlocks));
    w64(blk + 0x20, blockio_stub(mmu, biWriteBlocks));
    w64(blk + 0x28, blockio_stub(mmu, biFlushBlocks));
    const u32 block_size = iso_disk ? 2048u : 512u;
    const u64 media_bytes = iso_disk ? iso_volume_bytes_ : disk_size_;
    const u64 last_block = media_bytes / block_size;
    w32(media + 0x00, 0x19761205);                   // MediaId
    mmu.write_u8(media + 0x04, 1);                   // Removable
    mmu.write_u8(media + 0x05, 1);                   // Present
    mmu.write_u8(media + 0x06, iso_disk ? 0 : 1);    // LogicalPartition
    mmu.write_u8(media + 0x07, 1);                   // ReadOnly (captured image)
    mmu.write_u8(media + 0x08, 0);                   // WriteCaching
    w32(media + 0x0C, block_size);                   // BlockSize
    w32(media + 0x10, 0);                            // IoAlign
    w64(media + 0x18, last_block - 1);               // LastBlock
    w64(media + 0x20, 0);                            // LowestAlignedLba
    w32(media + 0x28, 0);                            // LogicalBlocksPerPhysicalBlock
    w32(media + 0x2C, 0);                            // OptimalTransferLengthGranularity
    // The EFI_DEVICE_PATH protocol interface *is* the path node stream, but
    // the handle-protocol call-in struct leads with its GUID; point the
    // installed interface at a tiny header so both views stay honest.
    install_proto(blk, kGuidBlockIo, blk);
    // UEFI firmware installs Disk I/O on every Block I/O handle. Several EFI
    // loaders use byte-offset reads through this protocol while probing media.
    const u64 disk_io = mmu.alloc_page();
    if (disk_io) {
      w64(disk_io + 0x00, 0x00010000);  // EFI_DISK_IO_PROTOCOL revision 1.0
      w64(disk_io + 0x08, diskio_stub(mmu, diReadDisk));
      w64(disk_io + 0x10, diskio_stub(mmu, diWriteDisk));
      install_proto(blk, kGuidDiskIo, disk_io);
    }
    install_proto(blk, kGuidDevicePath, dp);
    install_proto(blk, kGuidLoadedImageDevicePath, dp);
    if (fat_valid_ || iso_valid_) {
      const u64 fs = mmu.alloc_page();
      if (fs) {
        w64(fs + 0, 0x00010000ull);  // EFI_SIMPLE_FILE_SYSTEM_PROTOCOL revision 1.0
        w64(fs + 8, simple_fs_stub(mmu, fsOpenVolume));
        simple_fs_iface_ = fs;
        install_proto(blk, kGuidSimpleFileSystem, fs);
      }
    }

    // ---- image handle: EFI_LOADED_IMAGE_PROTOCOL ---------------------------
    const u64 li = mmu.alloc_page();
    w64(li + 0x00, 0x00001000);                      // Revision 1.0
    w64(li + 0x08, 0);                               // ParentHandle (root)
    w64(li + 0x10, st_base_);                        // SystemTable
    w64(li + 0x18, blk);                             // DeviceHandle
    w64(li + 0x20, dp);                              // FilePath
    w64(li + 0x28, 0);                               // Reserved
    w32(li + 0x30, 0);                               // LoadOptionsSize
    w64(li + 0x38, 0);                               // LoadOptions
    if (!load_options_.empty() && load_options_.size() < 2047) {
      const u64 options = mmu.alloc_page();
      if (options) {
        for (std::size_t i = 0; i < load_options_.size(); ++i)
          w16(options + 2 * i, (u8)load_options_[i]);
        w16(options + 2 * load_options_.size(), 0);
        w32(li + 0x30, (u32)((load_options_.size() + 1) * 2));
        w64(li + 0x38, options);
      }
    }
    w64(li + 0x40, load_base_);                      // ImageBase
    w64(li + 0x48, image_size_);                     // ImageSize
    w32(li + 0x50, 2);                               // ImageCodeType (BS code)
    w32(li + 0x54, 3);                               // ImageDataType  (BS data)
    // Unload(): a stub whose selector names no modelled service -> kUnsupported.
    {
      const u64 at = stub_arena_ + stub_off_;
      const u64 sel = kClsBs + 0xFFF;
      u8 b[11] = {0x48, 0xC7, 0xC0, 0, 0, 0, 0, 0x0F, 0x01, 0xC1, 0xC3};
      b[3] = (u8)(sel & 0xFF); b[4] = (u8)((sel >> 8) & 0xFF);
      b[5] = (u8)((sel >> 16) & 0xFF); b[6] = (u8)((sel >> 24) & 0xFF);
      mmu.write(at, b, sizeof b);
      stub_off_ += sizeof b;
      w64(li + 0x58, at);                            // Unload
    }
    install_proto(image_handle_, kGuidLoadedImage, li);
    install_proto(image_handle_, kGuidLoadedImageDevicePath, dp);
    // ---- GOP: Graphics Output Protocol ---------------------------------
    // Allocate a framebuffer (800x600x32) and expose it via GOP so a real
    // bootloader can render text/graphics instead of using ConOut only.
    {
      const u32 w = 800, h = 600;
      const u64 fb_bytes = (u64)w * h * 4;
      const u64 fb_pages = (fb_bytes + 4095) / 4096;
      const u64 fb = mmu.alloc_page();
      if (fb) {
        // reserve contiguous pages
        for (u64 i = 1; i < fb_pages; ++i) mmu.alloc_page();
        fb_base_ = fb;
        fb_w_ = w;
        fb_h_ = h;
        // clear to black
        std::vector<u8> zero(fb_bytes, 0);
        mmu.write_phys(fb, zero.data(), zero.size());
        // mode info struct
        const u64 modeinfo = mmu.alloc_page();
        if (modeinfo) {
          mmu.write_u32(modeinfo + 0, 0);       // Version
          mmu.write_u32(modeinfo + 4, w);       // HorizontalResolution
          mmu.write_u32(modeinfo + 8, h);       // VerticalResolution
          mmu.write_u32(modeinfo + 12, 0);      // PixelFormat = RGB (PixelRedGreenBlueReserved8BitPerColor)
          // PixelInformation (4 u32 masks) - leave 0 for RGB format (spec says ignored)
          mmu.write_u32(modeinfo + 16, 0);
          mmu.write_u32(modeinfo + 20, 0);
          mmu.write_u32(modeinfo + 24, 0);
          mmu.write_u32(modeinfo + 28, 0);
          mmu.write_u32(modeinfo + 32, w);      // PixelsPerScanLine
          gop_modeinfo_ = modeinfo;
        }
        // mode struct
        const u64 modestruct = mmu.alloc_page();
        if (modestruct) {
          mmu.write_u32(modestruct + 0, 1);     // MaxMode
          mmu.write_u32(modestruct + 4, 0);     // Mode
          mmu.write_u64(modestruct + 8, modeinfo); // Info
          mmu.write_u64(modestruct + 16, 36);   // SizeOfInfo
          mmu.write_u64(modestruct + 24, fb);   // FrameBufferBase
          mmu.write_u64(modestruct + 32, fb_bytes); // FrameBufferSize
          gop_mode_ = modestruct;
        }
        // GOP protocol interface
        const u64 gop = mmu.alloc_page();
        if (gop) {
          const u64 qm = stub_arena_ + stub_off_;
          // QueryMode stub
          { u8 b[11] = {0x48,0xC7,0xC0,0,0,0,0,0x0F,0x01,0xC1,0xC3};
            u64 sel = kClsGop + 0;
            b[3]=(u8)(sel&0xFF); b[4]=(u8)((sel>>8)&0xFF); b[5]=(u8)((sel>>16)&0xFF); b[6]=(u8)((sel>>24)&0xFF);
            mmu.write(qm, b, 11); stub_off_ += 11; }
          const u64 sm = stub_arena_ + stub_off_;
          { u8 b[11] = {0x48,0xC7,0xC0,0,0,0,0,0x0F,0x01,0xC1,0xC3};
            u64 sel = kClsGop + 1;
            b[3]=(u8)(sel&0xFF); b[4]=(u8)((sel>>8)&0xFF); b[5]=(u8)((sel>>16)&0xFF); b[6]=(u8)((sel>>24)&0xFF);
            mmu.write(sm, b, 11); stub_off_ += 11; }
          const u64 bl = stub_arena_ + stub_off_;
          { u8 b[11] = {0x48,0xC7,0xC0,0,0,0,0,0x0F,0x01,0xC1,0xC3};
            u64 sel = kClsGop + 2;
            b[3]=(u8)(sel&0xFF); b[4]=(u8)((sel>>8)&0xFF); b[5]=(u8)((sel>>16)&0xFF); b[6]=(u8)((sel>>24)&0xFF);
            mmu.write(bl, b, 11); stub_off_ += 11; }
          mmu.write_u64(gop + 0, qm);   // QueryMode
          mmu.write_u64(gop + 8, sm);   // SetMode
          mmu.write_u64(gop + 16, bl);  // Blt
          mmu.write_u64(gop + 24, gop_mode_); // Mode
          gop_iface_ = gop;
          install_proto(image_handle_, kGuidGop, gop);
        }
      }
    }
    devices_published_ = true;
  }

 public:
  u64 service_real(Mmu& mmu, CpuState& st) {
    const u64 sel = st.regs[0];
    const u64 rcx = st.regs[1], rdx = st.regs[2], r8 = st.regs[8], r9 = st.regs[9];
    auto stack_arg = [&](int n) -> u64 {  // n = 0-based index of the 5th+ arg
      u64 p = 0;
      // x64 EFIAPI uses the Microsoft ABI: return address, 32-byte shadow
      // space, then argument 5 at RSP+40 on callee entry.
      mmu.read_u64(st.regs[4] + 40 + (u64)n * 8, p);
      return p; };
    const u64 cls = sel & 0xF000, idx = sel & 0xFFF;
    u64 status = kUnsupported;
    u64 return_value = 0;
    bool override_return_value = false;
    u64 dbg_glo = 0, dbg_ghi = 0;  // protocol GUID the guest passed, when any
    if (cls == kClsBs) {
      switch (idx) {
        case bsRaiseTPL: tpl_ = rdx; status = kSuccess; break;   // RDX = TPL
        case bsRestoreTPL: status = kSuccess; break;
        case bsAllocatePages: status = allocate_pages(mmu, r8, r9);
          break;
        case bsFreePages: status = kSuccess; break;
        case bsGetMemoryMap:
          status = get_memory_map(mmu, rcx, rdx, r8, r9, stack_arg(0), true);
          break;
        case bsAllocatePool: status = allocate_pool(mmu, rdx, r8);
          break;
        case bsFreePool: status = kSuccess; break;
        case bsCreateEvent: status = create_event(mmu, stack_arg(0)); break;
        case bsSetTimer: status = kSuccess; break;
        case bsWaitForEvent:
          if (r8) mmu.write_u64(r8, 0);
          status = kSuccess;
          break;
        case bsSignalEvent: status = kSuccess; break;
        case bsCloseEvent: status = kSuccess; break;
        case bsCheckEvent: status = kSuccess; break;
        case bsHandleProtocol:
        case bsOpenProtocol: {
          // rcx = handle, rdx = GUID*, r8 = (out|BY_HANDLE) / caller, ...
          Guid g{0, 0};
          if (rdx) { mmu.read_u64(rdx, g.lo); mmu.read_u64(rdx + 8, g.hi); }
          dbg_glo = g.lo; dbg_ghi = g.hi;
          u64 iface = 0;
          if (!find_proto(rcx, g, iface)) { status = kNotFound; break; }
          const u64 out = r8;  // both services return Interface** in argument 3
          if (out) mmu.write_u64(out, iface);
          status = kSuccess;
          break;
        }
        case bsCloseProtocol: status = kSuccess; break;
        case bsLocateHandle: {                           // rcx=SearchType rdx=Protocol
          // r8=Notification r9=NumberHandle*(IN/OUT) stack=Buffer
          // A real GRUB enumerates BlockIo / DevicePath handles here to find
          // its boot disk; without this it sees no devices and resets.
          std::vector<u64> found;
          if (rcx == 0 /*AllHandles*/ || rcx == 2 /*ByProtocol*/) {
            Guid g{0, 0};
            if (rcx == 2) {
              if (rdx) { mmu.read_u64(rdx, g.lo); mmu.read_u64(rdx + 8, g.hi); }
              dbg_glo = g.lo; dbg_ghi = g.hi;
            }
            for (const auto& h : handles_) {
              if (rcx == 0) { found.push_back(h.handle); continue; }
              for (const auto& p : h.protos)
                if (p.glo == g.lo && p.ghi == g.hi) { found.push_back(h.handle); break; }
            }
          } else if (rcx == 1 /*ByRegisterNotify*/) {
            status = kNotFound; break;
          } else {
            status = kInvalidParameter; break;
          }
          const u64 buffer = stack_arg(0);
          const u64 req = found.size();
          if (found.empty()) {  // EFI spec: no matching handle -> EFI_NOT_FOUND
            if (r9) mmu.write_u64(r9, 0);
            status = kNotFound;
            break;
          }
          u64 have = 0;
          if (r9) mmu.read_u64(r9, have);
          if (!buffer || have < req) {  // caller must (re)allocate; report count
            if (r9) mmu.write_u64(r9, req);
            status = kBufferTooSmall;
            break;
          }
          for (u64 i = 0; i < req; ++i) mmu.write_u64(buffer + 8 * i, found[i]);
          if (r9) mmu.write_u64(r9, req);
          status = kSuccess;
          break;
        }
        case bsLocateDevicePath: status = kNotFound; break;
        case bsRegisterProtocolNotify: {                 // rdx = Registration**
          status = rdx ? create_event(mmu, rdx) : kSuccess;
          break;
        }
        case bsInstallProtocolInterface: {               // rcx=&handle rdx=guid r8=if r9=iface
          Guid g{0, 0};
          u64 h = 0, iface = 0;
          if (rcx && mmu.read_u64(rcx, h)) {
            if (rdx) { mmu.read_u64(rdx, g.lo); mmu.read_u64(rdx + 8, g.hi); }
            mmu.read_u64(r9, iface);
            install_proto(h, g, iface);
            status = kSuccess;
          } else status = kInvalidParameter;
          break;
        }
        case bsReinstallProtocolInterface: status = kSuccess; break;
        case bsUninstallProtocolInterface: status = kSuccess; break;
        case bsLocateProtocol: {                         // rcx=guid rdx=event r8=iface**
          Guid g{0, 0};
          if (rcx) { mmu.read_u64(rcx, g.lo); mmu.read_u64(rcx + 8, g.hi); }
          dbg_glo = g.lo; dbg_ghi = g.hi;
          u64 iface = 0;
          if (!find_protocol(g, iface)) { status = kNotFound; break; }
          if (r8) mmu.write_u64(r8, iface);
          status = kSuccess;
          break;
        }
        case bsProtocolsPerHandle: {                     // rcx=h rdx=*** r8=count*
          for (const auto& h : handles_) {
            if (h.handle != rcx || h.protos.empty()) continue;
            u64 arr = 0;
            if (allocate_pool(mmu, 16 + 8 * h.protos.size(), arr) != kSuccess) {
              status = kOutOfResources; break;
            }
            u64 guid_area = arr + 8 * h.protos.size() + 8;
            for (std::size_t i = 0; i < h.protos.size(); ++i) {
              mmu.write_u64(arr + 8 * i, guid_area + 16 * i);
              mmu.write_u64(guid_area + 16 * i, h.protos[i].glo);
              mmu.write_u64(guid_area + 16 * i + 8, h.protos[i].ghi);
            }
            if (rdx) mmu.write_u64(rdx, arr);
            if (r8) mmu.write_u64(r8, h.protos.size());
            status = kSuccess;
            break;
          }
          break;
        }
        case bsLocateHandleBuffer: {                     // rcx=type, rdx=GUID, r9=count*, stack=buffer**
          std::vector<u64> found;
          if (rcx == 0 /*AllHandles*/) {
            for (const auto& h : handles_) found.push_back(h.handle);
          } else if (rcx == 2 /*ByProtocol*/ && rdx) {
            Guid g{0, 0};
            mmu.read_u64(rdx, g.lo); mmu.read_u64(rdx + 8, g.hi);
            dbg_glo = g.lo; dbg_ghi = g.hi;
            for (const auto& h : handles_)
              for (const auto& p : h.protos)
                if (p.glo == g.lo && p.ghi == g.hi) { found.push_back(h.handle); break; }
          } else {
            status = kInvalidParameter;
            break;
          }
          if (found.empty()) {
            if (r9) mmu.write_u64(r9, 0);
            status = kNotFound; break;
          }
          u64 arr = 0;
          if (allocate_pool(mmu, 8 * found.size(), arr) != kSuccess) {
            status = kOutOfResources; break;
          }
          for (std::size_t i = 0; i < found.size(); ++i) mmu.write_u64(arr + 8 * i, found[i]);
          if (r9) mmu.write_u64(r9, found.size());
          if (stack_arg(0)) mmu.write_u64(stack_arg(0), arr);
          status = kSuccess;
          break;
        }
        case bsLoadImage:
          status = load_image_service(mmu, r9, stack_arg(0), r8, stack_arg(1));
          break;
        case bsInstallConfigurationTable: status = kSuccess; break;
        case bsStartImage: status = start_image_service(mmu, st, rcx); break;
        case 0xFFEu: status = resume_started_image(st); break;
        case bsCalculateCrc32: status = crc32_service(mmu, rcx, rdx, r8);
          break;
        case bsStall: stall_microseconds_ += rcx; status = kSuccess; break;
        case bsSetWatchdogTimer: status = kSuccess; break;
        case bsConnectController: status = kSuccess; break;
        case bsDisconnectController: status = kSuccess; break;
        case bsInstallMultipleProtocolInterfaces: status = kUnsupported; break;
        case bsUninstallMultipleProtocolInterfaces: status = kUnsupported; break;
        case bsCopyMem: {
          u8 bytes[256];
          u64 copied = 0;
          while (copied < r8) {
            const std::size_t n = (std::size_t)std::min<u64>(sizeof bytes, r8 - copied);
            if (!mmu.read(rdx + copied, bytes, n) || !mmu.write(rcx + copied, bytes, n)) {
              status = kInvalidParameter; break;
            }
            copied += n;
          }
          if (copied == r8) status = kSuccess;
          return_value = rcx;  // CopyMem returns Destination, not EFI_STATUS
          override_return_value = true;
          break;
        }
        case bsSetMem: {
          u8 bytes[256];
          std::memset(bytes, (u8)r8, sizeof bytes);
          u64 written = 0;
          while (written < rdx) {
            const std::size_t n = (std::size_t)std::min<u64>(sizeof bytes, rdx - written);
            if (!mmu.write(rcx + written, bytes, n)) { status = kInvalidParameter; break; }
            written += n;
          }
          if (written == rdx) status = kSuccess;
          return_value = rcx;  // SetMem returns Buffer, not EFI_STATUS
          override_return_value = true;
          break;
        }
        case bsCreateEventEx: status = create_event(mmu, stack_arg(1)); break;
        case bsGetNextMonotonicCount: ++monotonic_;
          if (rcx) mmu.write_u64(rcx, monotonic_);
          status = kSuccess; break;
        case bsExitBootServices: exit_boot_ = true; status = kSuccess; break;
        case bsExit: exit_image_requested_ = true; status = kSuccess; break;
        default: status = kUnsupported; break;
      }
    } else if (cls == kClsSimpleFs) {
      if (idx == fsOpenVolume && rcx == simple_fs_iface_ &&
          (fat_valid_ || iso_valid_) && rdx) {
        const bool iso = !fat_valid_ && iso_valid_;
        const u32 root = iso ? iso_root_lba_ : fat_root_cluster_;
        const u32 size = iso ? iso_root_size_ : 0;
        status = make_file_handle(mmu, "", root, size, 0x10, true, rdx, iso)
                     ? kSuccess : kOutOfResources;
      }
    } else if (cls == kClsFile) {
      status = file_service(mmu, idx, rcx, rdx, r8, r9, stack_arg(0));
    } else if (cls == kClsConIn) {
      // ReadKeyStroke has no queued key yet. NOT_READY keeps the prompt
      // alive instead of dereferencing a missing input protocol.
      if (idx == 1) {
        u64 key_ptr = rdx;
        status = con_in_read_key(mmu, key_ptr);
      } else {
        status = kSuccess;
      }
    } else if (cls == kClsConOut) {
      status = con_out_service(mmu, idx, rdx);
    } else if (cls == kClsBlockIo) {
      // EFI_BLOCK_IO_PROTOCOL.  Real sectors come straight out of the host
      // file backing the disk; writes are refused because the captured media
      // is published read-only.
      if (!disk_attached_) {
        status = (idx == biReset) ? kSuccess : kNoMedia;
      } else switch (idx) {
        case biReset: status = kSuccess; break;
        case biFlushBlocks: status = kWriteProtected; break;
        case biWriteBlocks: status = kWriteProtected; break;
        case biReadBlocks: {
          // rcx=This rdx=MediaId r8=LBA r9=BufferSize, stack: Buffer
          const u64 buffer = stack_arg(0);
          u64 media = 0;
          u32 media_id = 0;
          if (rcx) mmu.read_u64(rcx + 8, media);
          if (media) mmu.read_u32(media + 0, media_id);
          if (rdx != (u64)media_id) status = kNoMedia;
          else {
            u32 block_size = 0;
            if (media) mmu.read_u32(media + 0x0C, block_size);
            const u64 media_bytes = (iso_valid_ && !fat_valid_)
                                        ? iso_volume_bytes_ : disk_size_;
            if (block_size == 0 || r9 < block_size || r9 % block_size != 0 || !buffer) {
              status = kInvalidParameter;
              break;
            }
            const u64 block_count = media_bytes / block_size;
            if (r9 / block_size > block_count ||
                r8 > block_count - r9 / block_size) {
              status = kInvalidParameter;
              break;
            }
            const u64 src = r8 * block_size;
            constexpr u64 kReadChunk = 1ull << 20;
            std::vector<u8> chunk((std::size_t)std::min<u64>(r9, kReadChunk));
            u64 done = 0;
            while (done < r9) {
              const std::size_t n = (std::size_t)std::min<u64>(r9 - done, chunk.size());
              if (!read_disk_bytes(src + done, chunk.data(), n) ||
                  !mmu.write(buffer + done, chunk.data(), n)) {
                status = kInvalidParameter;
                break;
              }
              done += n;
            }
            if (done == r9) status = kSuccess;
          }
          break;
        }
        default: status = kUnsupported; break;
      }
    } else if (cls == kClsDiskIo) {
      // EFI_DISK_IO_PROTOCOL uses byte offsets, so unaligned filesystem
      // metadata reads do not need to be rounded by the caller.
      if (!disk_attached_) {
        status = kNoMedia;
      } else if (idx == diWriteDisk) {
        status = kWriteProtected;
      } else if (idx == diReadDisk) {
        const u64 buffer = stack_arg(0);
        u64 media = 0;
        u32 media_id = 0;
        if (rcx) mmu.read_u64(rcx + 8, media);
        if (media) mmu.read_u32(media, media_id);
        const u64 media_bytes = (iso_valid_ && !fat_valid_)
                                    ? iso_volume_bytes_ : disk_size_;
        if (rdx != (u64)media_id) status = kNoMedia;
        else if (!buffer || r9 == 0 || r8 > media_bytes || r9 > media_bytes - r8)
          status = kInvalidParameter;
        else {
          constexpr u64 kReadChunk = 1ull << 20;
          std::vector<u8> chunk((std::size_t)std::min<u64>(r9, kReadChunk));
          u64 done = 0;
          while (done < r9) {
            const std::size_t n = (std::size_t)std::min<u64>(r9 - done, chunk.size());
            if (!read_disk_bytes(r8 + done, chunk.data(), n) ||
                !mmu.write(buffer + done, chunk.data(), n)) {
              status = kInvalidParameter;
              break;
            }
            done += n;
          }
          if (done == r9) status = kSuccess;
        }
      } else {
        status = kUnsupported;
      }
    } else if (cls == kClsGop) {
      // EFI_GRAPHICS_OUTPUT_PROTOCOL
      if (idx == 0) { // QueryMode
        if (r8) mmu.write_u64(r8, 36);
        if (r9) mmu.write_u64(r9, gop_modeinfo_);
        status = kSuccess;
      } else if (idx == 1) { // SetMode
        status = kSuccess;
      } else if (idx == 2) { // Blt
        u64 srcY = stack_arg(0);
        u64 dstX = stack_arg(1);
        u64 dstY = stack_arg(2);
        u64 width = stack_arg(3);
        u64 height = stack_arg(4);
        u64 delta = stack_arg(5);
        u32 op = (u32)r8;
        if (width == 0) width = fb_w_;
        if (height == 0) height = fb_h_;
        if (op == 0) { // EfiBltVideoFill
          u32 color = 0;
          if (rdx) mmu.read_u32(rdx, color);
          for (u64 y = dstY; y < dstY + height && y < fb_h_; ++y)
            for (u64 x = dstX; x < dstX + width && x < fb_w_; ++x)
              mmu.write_u32(fb_base_ + (y * fb_w_ + x) * 4, color);
          status = kSuccess;
        } else if (op == 2) { // EfiBltBufferToVideo
          u64 srcStride = (delta == 0) ? (width * 4) : delta;
          for (u64 y = 0; y < height && (dstY + y) < fb_h_; ++y)
            for (u64 x = 0; x < width && (dstX + x) < fb_w_; ++x) {
              u32 px = 0;
              mmu.read_u32(rdx + (y * srcStride + x * 4), px);
              mmu.write_u32(fb_base_ + ((dstY + y) * fb_w_ + (dstX + x)) * 4, px);
            }
          status = kSuccess;
        } else if (op == 3) { // EfiBltVideoToVideo
          u64 srcX = r9;
          for (u64 y = 0; y < height; ++y)
            for (u64 x = 0; x < width; ++x) {
              u32 px = 0;
              mmu.read_u32(fb_base_ + ((srcY + y) * fb_w_ + (srcX + x)) * 4, px);
              mmu.write_u32(fb_base_ + ((dstY + y) * fb_w_ + (dstX + x)) * 4, px);
            }
          status = kSuccess;
        } else {
          status = kUnsupported;
        }
      } else {
        status = kUnsupported;
      }
    } else if (cls == kClsRs) {
      switch (idx) {
        case rsGetVariable: {
          // Read VariableName (UTF-16) from rcx
          char name[128] = {0};
          if (rcx) {
            for (int i = 0; i < 127; ++i) {
              u16 c = 0;
              mmu.read_u16(rcx + i * 2, c);
              if (c == 0) break;
              name[i] = (char)(c & 0x7f);
            }
          }
          // Read VendorGuid from rdx
          u32 g0 = 0, g3 = 0; u16 g1 = 0, g2 = 0; u8 g4[8] = {0};
          if (rdx) {
            mmu.read_u32(rdx, g0);
            mmu.read_u16(rdx + 4, g1);
            mmu.read_u16(rdx + 6, g2);
            for (int i = 0; i < 8; ++i) mmu.read_u8(rdx + 8 + i, g4[i]);
          }
          // Check if global variable GUID: {8be4df61-93ca-11d2-aa0d-00e098032b8c}
          bool globalGuid = (g0 == 0x8be4df61 && g1 == 0x93ca && g2 == 0x11d2 &&
                             g4[0] == 0xaa && g4[1] == 0x0d && g4[2] == 0x00 &&
                             g4[3] == 0xe0 && g4[4] == 0x98 && g4[5] == 0x03 &&
                             g4[6] == 0x2b && g4[7] == 0x8c);
          if (globalGuid && std::strcmp(name, "SecureBoot") == 0) {
            // SecureBoot = 0 (disabled)
            u64 dataSize = 0;
            if (r9) mmu.read_u64(r9, dataSize);
            if (dataSize < 1) { if (r9) mmu.write_u64(r9, 1); status = kBufferTooSmall; break; }
            u64 dataPtr = stack_arg(0);
            if (dataPtr) mmu.write_u8(dataPtr, 0);
            if (r9) mmu.write_u64(r9, 1);
            if (r8) mmu.write_u32(r8, 0x00000007); // EFI_VARIABLE_BOOTSERVICE_ACCESS | RUNTIME_ACCESS | NON_VOLATILE
            status = kSuccess;
          } else if (globalGuid && std::strcmp(name, "SetupMode") == 0) {
            // SetupMode = 1 (setup mode, no keys enrolled)
            u64 dataSize = 0;
            if (r9) mmu.read_u64(r9, dataSize);
            if (dataSize < 1) { if (r9) mmu.write_u64(r9, 1); status = kBufferTooSmall; break; }
            u64 dataPtr = stack_arg(0);
            if (dataPtr) mmu.write_u8(dataPtr, 1);
            if (r9) mmu.write_u64(r9, 1);
            if (r8) mmu.write_u32(r8, 0x00000007);
            status = kSuccess;
          } else if (globalGuid && (std::strcmp(name, "PK") == 0 || std::strcmp(name, "KEK") == 0 ||
                                    std::strcmp(name, "db") == 0 || std::strcmp(name, "dbx") == 0)) {
            status = kNotFound;
          } else {
            status = kNotFound;
          }
          break;
        }
        case rsGetNextVariableName: status = kNotFound; break;  // NVRAM has none
        // SetVariable: accept the write.  shim/GRUB's import_mok_state() tries
        // to (re)create MokListRT/XRT/TrustedRT; a benign success lets it move
        // on instead of aborting the boot with "import_mok_state() failed".
        case rsSetVariable: status = kSuccess; break;
        // QueryVariableInfo(Attributes rcx, MaxStorage* rdx, Remaining* r8,
        // MaxVarSize* r9): report a plausible, roomy variable store so shim's
        // "Could not get variable storage info" path succeeds.
        case rsQueryVariableInfo: {
          if (rdx) mmu.write_u64(rdx, 0x40000ull);   // 256 KiB total store
          if (r8) mmu.write_u64(r8, 0x30000ull);     // free
          if (r9) mmu.write_u64(r9, 0x2000ull);      // 8 KiB per variable
          status = kSuccess;
          break;
        }
        // ResetSystem is terminal: a guest that calls it (e.g. GRUB after it
        // finds no boot medium) has finished; halt rather than stumble through
        // its own post-reset shutdown code.
        case rsResetSystem: reset_requested_ = true; status = kSuccess; break;
        default: status = kUnsupported; break;
      }
    }
    st.regs[0] = override_return_value ? return_value : status;
    if (efi_trace_.size() < 4096) efi_trace_.push_back(EfiCall{sel, status, rcx, rdx, r8, r9, dbg_glo, dbg_ghi});
    return status;
  }

  u64 system_table() const { return st_base_; }
  u64 boot_services() const { return bs_base_; }
  u64 image_entry() const { return entry_va_; }
  u64 image_handle() const { return image_handle_; }
  bool exited_boot() const { return exit_boot_; }
  bool exit_image_requested() const { return exit_image_requested_; }
  bool reset_requested() const { return reset_requested_; }
  u64 pool_allocated() const { return pool_used_; }

  // ---- boot-service dispatch (vmcall trap) ------------------------------
  // ABI: RAX = Service selector; args in RCX, RDX, R8, R9; result in RAX
  // (an EFI_STATUS), any output value in RDX.  Every service does real work
  // against the guest's own page tables, not a canned reply.
  struct CallResult { u64 status; u64 out; };

  CallResult service(Mmu& mmu, u64 sel, u64 a0, u64 a1, u64 a2, u64 a3) {
    switch (sel) {
      case svcSetWatchdogTimer:
        return {kSuccess, 0};
      case svcExitBootServices:
        exit_boot_ = true;
        return {kSuccess, 0};
      case svcStall:
        stall_microseconds_ += a0;  // record the delay the guest asked for
        return {kSuccess, 0};
      case svcCrc32: {
        u64 data = a0, length = a1, outp = a2;
        if (length > (16ull << 20)) return {kInvalidParameter, 0};
        std::vector<u8> buf((std::size_t)length);
        if (length && !mmu.read(data, buf.data(), (std::size_t)length))
          return {kInvalidParameter, 0};
        u32 crc = 0xFFFFFFFFu;
        for (u8 byte : buf) {
          crc ^= byte;
          for (int k = 0; k < 8; ++k)
            crc = (crc & 1) ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
        }
        crc = ~crc;
        if (!mmu.write_u32(outp, crc)) return {kInvalidParameter, 0};
        return {kSuccess, crc};
      }
      case svcAllocatePool: {
        u64 size = a0;  // (a1 = buffer_ptr in real EFI; here we return the VA)
        if (size == 0 || size > (64ull << 20)) return {kOutOfResources, 0};
        if (pool_next_ == 0 || pool_used_ + size > pool_span_) {
          pool_next_ = mmu.alloc_page();
          if (!pool_next_) return {kOutOfResources, 0};
          pool_page_used_ = 0;
        }
        const u64 where = pool_next_ + pool_page_used_;
        pool_page_used_ += (size + 15) & ~15ull;  // 16-byte aligned bump
        if (pool_page_used_ > 4096) pool_next_ = 0;  // next call refills
        pool_used_ += size;
        // Zero the freshly allocated region so reads are deterministic.
        std::vector<u8> zeros((std::size_t)size, 0);
        mmu.write(where, zeros.data(), (std::size_t)size);
        return {kSuccess, where};
      }
      case svcFreePool:
        return {kSuccess, 0};  // bump allocator: individual free is a no-op
      case svcLocateProtocol:
      case svcHandleProtocol: {
        const Guid g{a0, a1};
        for (const auto& installed : installed_)
          if (installed.lo == g.lo && installed.hi == g.hi)
            return {kSuccess, (u64)(&installed)};  // a stable interface pointer
        (void)a2; (void)a3;
        return {kNotFound, 0};
      }
      case svcGetMemoryMap: {
        // Two EFI_MEMORY_DESCRIPTORs: the in-use region (everything the bump
        // allocator has already handed out -- page tables, EFI tables, the
        // loaded image, pools) typed EfiLoaderCode, and the remaining RAM typed
        // EfiConventionalMemory.  a0..a3 = the caller's out-pointers.
        const u64 ppSize = a0;   // guest u64* holding the map byte size
        const u64 ppMap = a1;    // guest u64* to receive the map pointer
        const u64 ppKey = a2;    // guest u64* map key
        const u64 ppDesc = a3;   // guest u64* descriptor size
        if (!map_base_) {
          map_base_ = mmu.alloc_page();
          if (!map_base_) return {kOutOfResources, 0};
        }
        const u64 ram = mmu.ram_size();
        const u64 pbase = mmu.phys_base();
        u64 used_hi = mmu.alloc_high() + 0x1000ull * 16;
        if (used_hi > pbase + ram) used_hi = pbase + ram;
        used_hi &= ~0xFFFull;
        if (used_hi <= pbase + 0x1000ull) used_hi = pbase + 0x1000ull;
        const u64 desc = map_base_;   // two packed EFI_MEMORY_DESCRIPTORs
        // EFI_MEMORY_DESCRIPTOR: Type, Pad, PhysicalStart, VirtualStart,
        // NumberOfPages, Attribute.
        mmu.write_phys_u32(desc + 0, 1);                        // EfiLoaderCode
        mmu.write_phys_u64(desc + 8, pbase);                    // PhysicalStart
        mmu.write_phys_u64(desc + 16, pbase);                   // VirtualStart
        mmu.write_phys_u64(desc + 24, (used_hi - pbase) / 4096ull);
        mmu.write_phys_u64(desc + 32, 0x000000000000000Full);
        mmu.write_phys_u32(desc + 40, 7);                       // Conventional
        mmu.write_phys_u64(desc + 48, used_hi);                  // PhysicalStart
        mmu.write_phys_u64(desc + 56, used_hi);                  // VirtualStart
        mmu.write_phys_u64(desc + 64, (pbase + ram - used_hi) / 4096ull);
        mmu.write_phys_u64(desc + 72, 0x000000000000000Full);
        mmu.write_u64(ppMap, desc);
        mmu.write_u64(ppSize, 80);
        mmu.write_u64(ppDesc, 40);
        mmu.write_u64(ppKey, 0);
        return {kSuccess, 2};  // two descriptors
      }
      default:
        return {kUnsupported, 0};
    }
  }

  u64 stall_microseconds() const { return stall_microseconds_; }
  const std::string& efi_console() const { return efi_console_; }
  u64 gop_fb_base() const { return fb_base_; }
  u32 gop_fb_w() const { return (u32)fb_w_; }
  u32 gop_fb_h() const { return (u32)fb_h_; }
  void inject_key(u16 scan, u16 unicode) { key_queue_.push_back({scan, unicode}); }
  const std::vector<std::string>& missed_opens() const { return missed_opens_; }
  u64 con_out_table() const { return con_out_base_; }

  // Human-readable name for a vmcall selector, used to report the EFI call
  // trace a real bootloader produced.  Returns "Unknown" for slots we do not
  // name; the numeric selector is still recorded in the trace.
  static const char* efi_service_name(u64 sel) {
    const u64 cls = sel & 0xF000, idx = sel & 0xFFF;
    if (cls == kClsBs) {
      switch (idx) {
        case bsRaiseTPL: return "BS.RaiseTPL";
        case bsRestoreTPL: return "BS.RestoreTPL";
        case bsAllocatePages: return "BS.AllocatePages";
        case bsFreePages: return "BS.FreePages";
        case bsGetMemoryMap: return "BS.GetMemoryMap";
        case bsAllocatePool: return "BS.AllocatePool";
        case bsFreePool: return "BS.FreePool";
        case bsCreateEvent: return "BS.CreateEvent";
        case bsSetTimer: return "BS.SetTimer";
        case bsWaitForEvent: return "BS.WaitForEvent";
        case bsSignalEvent: return "BS.SignalEvent";
        case bsCloseEvent: return "BS.CloseEvent";
        case bsCheckEvent: return "BS.CheckEvent";
        case bsInstallProtocolInterface: return "BS.InstallProtocolInterface";
        case bsReinstallProtocolInterface: return "BS.ReinstallProtocolInterface";
        case bsUninstallProtocolInterface: return "BS.UninstallProtocolInterface";
        case bsHandleProtocol: return "BS.HandleProtocol";
        case bsRegisterProtocolNotify: return "BS.RegisterProtocolNotify";
        case bsLocateHandle: return "BS.LocateHandle";
        case bsLocateDevicePath: return "BS.LocateDevicePath";
        case bsOpenProtocol: return "BS.OpenProtocol";
        case bsCloseProtocol: return "BS.CloseProtocol";
        case bsOpenProtocolInformation: return "BS.OpenProtocolInformation";
        case bsProtocolsPerHandle: return "BS.ProtocolsPerHandle";
        case bsLocateHandleBuffer: return "BS.LocateHandleBuffer";
        case bsLocateProtocol: return "BS.LocateProtocol";
        case bsInstallConfigurationTable: return "BS.InstallConfigurationTable";
        case bsLoadImage: return "BS.LoadImage";
        case bsStartImage: return "BS.StartImage";
        case bsExit: return "BS.Exit";
        case bsExitBootServices: return "BS.ExitBootServices";
        case bsGetNextMonotonicCount: return "BS.GetNextMonotonicCount";
        case bsStall: return "BS.Stall";
        case bsSetWatchdogTimer: return "BS.SetWatchdogTimer";
        case bsConnectController: return "BS.ConnectController";
        case bsDisconnectController: return "BS.DisconnectController";
        case bsCalculateCrc32: return "BS.CalculateCrc32";
        default: return "BS.Unknown";
      }
    }
    if (cls == kClsRs) {
      switch (idx) {
        case rsGetTime: return "RT.GetTime";
        case rsGetVariable: return "RT.GetVariable";
        case rsGetNextVariableName: return "RT.GetNextVariableName";
        case rsQueryVariableInfo: return "RT.QueryVariableInfo";
        case rsResetSystem: return "RT.ResetSystem";
        default: return "RT.Unknown";
      }
    }
    if (cls == kClsConOut) {
      switch (idx) {
        case coReset: return "ConOut.Reset";
        case coOutputString: return "ConOut.OutputString";
        case coSetAttribute: return "ConOut.SetAttribute";
        case coClearScreen: return "ConOut.ClearScreen";
        case coQueryMode: return "ConOut.QueryMode";
        case coSetMode: return "ConOut.SetMode";
        default: return "ConOut.Unknown";
      }
    }
    if (cls == kClsBlockIo) {
      switch (idx) {
        case biReset: return "BlockIo.Reset";
        case biReadBlocks: return "BlockIo.ReadBlocks";
        case biWriteBlocks: return "BlockIo.WriteBlocks";
        case biFlushBlocks: return "BlockIo.FlushBlocks";
        default: return "BlockIo.Unknown";
      }
    }
    if (cls == kClsDiskIo)
      return idx == diReadDisk ? "DiskIo.ReadDisk" : "DiskIo.WriteDisk";
    if (cls == kClsGop)
      return idx == 0 ? "Gop.QueryMode" : (idx == 1 ? "Gop.SetMode" : "Gop.Blt");
    if (cls == kClsSimpleFs && idx == fsOpenVolume) return "SimpleFS.OpenVolume";
    if (cls == kClsFile) {
      switch (idx) {
        case fiOpen: return "File.Open";
        case fiClose: return "File.Close";
        case fiDelete: return "File.Delete";
        case fiRead: return "File.Read";
        case fiWrite: return "File.Write";
        case fiGetPosition: return "File.GetPosition";
        case fiSetPosition: return "File.SetPosition";
        case fiGetInfo: return "File.GetInfo";
        case fiSetInfo: return "File.SetInfo";
        case fiFlush: return "File.Flush";
        default: return "File.Unknown";
      }
    }
    return "Unknown";
  }

 private:
  static u32 info_raw16(const std::vector<u8>& f, std::size_t o) {
    return o + 1 < f.size() ? (u32)f[o] | ((u32)f[o + 1] << 8) : 0; }
  static u64 info_raw32(const std::vector<u8>& f, std::size_t o) {
    if (o + 3 >= f.size()) return 0;
    return (u64)f[o] | ((u64)f[o + 1] << 8) | ((u64)f[o + 2] << 16) |
           ((u64)f[o + 3] << 24); }

  u64 st_base_ = 0, bs_base_ = 0;
  u64 entry_va_ = 0, image_handle_ = 0, image_size_ = 0;
  bool exit_boot_ = false;
  bool exit_image_requested_ = false;
  bool reset_requested_ = false;
  u64 stall_microseconds_ = 0;
  u64 pool_next_ = 0, pool_page_used_ = 0, pool_used_ = 0;
  u64 pool_span_ = 4096;
  u64 map_base_ = 0;
  std::vector<Guid> installed_;

  // ---- real-mode firmware state ------------------------------------------
  bool real_mode_ = false;
  u64 load_base_ = 0, rs_base_ = 0, con_out_base_ = 0;
  u64 tpl_ = 0, monotonic_ = 0, map_key_ = 0;
  u64 event_base_ = 0, event_seq_ = 0;
  std::vector<EfiCall> efi_trace_;
  // ConIn state: a queue of EFI_INPUT_KEY {ScanCode, UnicodeChar}
  std::vector<std::pair<u16,u16>> key_queue_;
  u64 con_in_read_key(Mmu& mmu, u64 key_ptr) {
    if (key_queue_.empty()) return 0x8000000000000006ULL; // EFI_NOT_READY
    auto k = key_queue_.front();
    key_queue_.erase(key_queue_.begin());
    if (key_ptr) {
      mmu.write_u16(key_ptr, k.first);      // ScanCode
      mmu.write_u16(key_ptr + 2, k.second); // UnicodeChar
    }
    return 0; // EFI_SUCCESS
  }
  std::string efi_console_;
  std::vector<std::string> missed_opens_;
  // ---- GOP state ---------------------------------------------------------
  u64 fb_base_ = 0, fb_w_ = 0, fb_h_ = 0;
  u64 gop_iface_ = 0, gop_mode_ = 0, gop_modeinfo_ = 0;

  // ---- EFI device layer state --------------------------------------------
  // Host-file-backed disk plus the handle/protocol database the boot
  // services answer from.  One handle record per EFI handle, each carrying
  // the (GUID -> interface pointer) pairs installed on it.
  struct ProtoEnt { u64 glo, ghi, iface; };
  struct HandleRec { u64 handle = 0; std::vector<ProtoEnt> protos; };
  std::vector<HandleRec> handles_;
  std::vector<u8> disk_;          // cached raw bytes for small attached disks
  mutable std::ifstream disk_file_; // on-demand source for large disk images
  void* disk_file_handle_ = nullptr;  // host mapping of a large disk image
  void* disk_map_handle_ = nullptr;
  const u8* disk_view_base_ = nullptr;
  const u8* disk_view_ = nullptr;
  void release_disk_view();
  bool map_disk_view(const std::string& path, u64 off, u64 size);
  std::string disk_path_;         // host file the bytes came from
  u64 disk_off_ = 0;              // byte offset of the window inside the file
  u64 disk_size_ = 0;             // byte length of the attached window
  bool disk_attached_ = false;
  u64 disk_handle_ = 0;           // handle carrying BlockIo + device paths
  u64 stub_arena_ = 0, stub_off_ = 0;  // dispatch-stub page (BlockIo stubs)
  std::string image_name_;        // UCS-2 file path published in the device path
  std::string load_options_;      // optional UTF-8 command line published to EFI
  bool devices_published_ = false;
  bool fat_valid_ = false;
  u32 fat_bytes_per_sector_ = 0, fat_sectors_per_cluster_ = 0;
  u32 fat_reserved_sectors_ = 0, fat_count_ = 0, fat_root_entries_ = 0;
  u32 fat_total_sectors_ = 0, fat_sectors_per_fat_ = 0, fat_root_sectors_ = 0;
  u32 fat_first_root_sector_ = 0, fat_first_data_sector_ = 0, fat_cluster_count_ = 0;
  u32 fat_root_cluster_ = 0, fat_bits_ = 0;
  std::string fat_volume_label_;
  bool iso_valid_ = false;
  bool iso_joliet_ = false;
  u32 iso_root_lba_ = 0, iso_root_size_ = 0;
  u64 iso_volume_bytes_ = 0;
  std::string iso_volume_label_;
  u64 simple_fs_iface_ = 0;
  std::vector<EfiOpenFile> open_files_;
  std::vector<LoadedImageRecord> loaded_images_;
  std::vector<CpuState> start_image_parents_;
  u64 start_image_return_stub_ = 0;

  // Allocate `npages` contiguous pages and hand the physical address back
  // through *out_ptr, mirroring EFI AllocatePages (AllocateAddress-free bump).
  u64 allocate_pages(Mmu& mmu, u64 npages, u64 out_ptr) {
    if (npages == 0 || npages > mmu.ram_size() / 4096) return kInvalidParameter;
    const u64 base = mmu.alloc_page();
    if (!base) return kOutOfResources;
    for (u64 i = 1; i < npages; ++i)
      if (!mmu.alloc_page()) return kOutOfResources;
    if (out_ptr) mmu.write_u64(out_ptr, base);
    return kSuccess;
  }

  u64 allocate_pool(Mmu& mmu, u64 size, u64 buf_pp) {
    if (size == 0 || size > (32ull << 20)) return kInvalidParameter;
    const u64 npages = (size + 0xFFF) / 4096;
    const u64 base = mmu.alloc_page();
    if (!base) return kOutOfResources;
    for (u64 i = 1; i < npages; ++i)
      if (!mmu.alloc_page()) return kOutOfResources;
    if (buf_pp) mmu.write_u64(buf_pp, base);
    pool_used_ += size;
    return kSuccess;
  }

  u64 create_event(Mmu& mmu, u64 event_pp) {
    if (!event_base_) { event_base_ = mmu.alloc_page(); if (!event_base_) return kOutOfResources; }
    const u64 handle = event_base_ + (++event_seq_) * 8;  // a stable fake handle
    if (event_pp) mmu.write_u64(event_pp, handle);
    return kSuccess;
  }

  // Two EFI_MEMORY_DESCRIPTORs (40 bytes each on x86-64): an in-use region
  // covering everything the firmware has already bump-allocated (page tables,
  // the system/boot/runtime tables, the loaded image, stub arena, pools) typed
  // as EfiLoaderCode so a guest bootloader will not reclaim it, and the
  // remaining RAM typed EfiConventionalMemory for the guest to carve its heap
  // out of.  Out-params are written through the pointers the caller supplies.
  u64 get_memory_map(Mmu& mmu, u64 size_pp, u64 map_arg, u64 key_pp,
                     u64 desc_pp, u64 ver_pp, bool real_api = false) {
    if (!size_pp) return kInvalidParameter;
    if (!map_base_) {
      map_base_ = mmu.alloc_page();
      if (!map_base_) return kOutOfResources;
      ++map_key_;
    }
    const u64 ram = mmu.ram_size();
    const u64 base = mmu.phys_base();
    // Round the in-use high-water up to a page and keep at least one page of
    // slack so a subsequent firmware allocation cannot stale the map.
    u64 used_hi = mmu.alloc_high() + 0x1000ull * 16;
    if (used_hi > base + ram) used_hi = base + ram;
    used_hi &= ~0xFFFull;
    if (used_hi <= base + 0x1000ull) used_hi = base + 0x1000ull;
    const u64 free_pages = (base + ram - used_hi) / 4096ull;
    const u64 d = map_base_;
    // EFI_MEMORY_DESCRIPTOR: Type, Pad, PhysicalStart, VirtualStart,
    // NumberOfPages, Attribute.
    // Descriptor 0: [base, used_hi) reserved as loader code.
    mmu.write_phys_u32(d + 0, 1);                         // EfiLoaderCode
    mmu.write_phys_u32(d + 4, 0);                         // padding
    mmu.write_phys_u64(d + 8, base);                      // PhysicalStart
    mmu.write_phys_u64(d + 16, base);                     // VirtualStart
    mmu.write_phys_u64(d + 24, (used_hi - base) / 4096ull); // NumberOfPages
    mmu.write_phys_u64(d + 32, 0x000000000000000Full);    // Attribute
    // Descriptor 1: [used_hi, ram) free conventional memory.
    mmu.write_phys_u32(d + 40, 7);                        // EfiConventionalMemory
    mmu.write_phys_u32(d + 44, 0);
    mmu.write_phys_u64(d + 48, used_hi);                  // PhysicalStart
    mmu.write_phys_u64(d + 56, used_hi);                  // VirtualStart
    mmu.write_phys_u64(d + 64, free_pages);               // NumberOfPages
    mmu.write_phys_u64(d + 72, 0x000000000000000Full);    // Attribute
    if (real_api) {
      // EFI GetMemoryMap takes a caller-owned buffer.  Return the required
      // size on the usual probe call, then copy descriptors into that buffer.
      u64 capacity = 0;
      if (!mmu.read_u64(size_pp, capacity)) return kInvalidParameter;
      if (!map_arg || capacity < 80) {
        mmu.write_u64(size_pp, 80);
        if (desc_pp) mmu.write_u64(desc_pp, 40);
        if (ver_pp) mmu.write_u32(ver_pp, 1);
        return kBufferTooSmall;
      }
      u8 descriptors[80] = {};
      if (!mmu.read(d, descriptors, sizeof descriptors) ||
          !mmu.write(map_arg, descriptors, sizeof descriptors))
        return kInvalidParameter;
      mmu.write_u64(size_pp, 80);
    } else {
      // Legacy synthetic service ABI uses a pointer-to-pointer result.
      mmu.write_u64(size_pp, 80);
      if (map_arg) mmu.write_u64(map_arg, d);
    }
    if (key_pp) mmu.write_u64(key_pp, map_key_);
    if (desc_pp) mmu.write_u64(desc_pp, 40);
    if (ver_pp) mmu.write_u32(ver_pp, 1);
    return kSuccess;
  }

  u64 crc32_service(Mmu& mmu, u64 data, u64 size, u64 out) {
    return service(mmu, svcCrc32, data, size, out, 0).status;
  }

  // SIMPLE_TEXT_OUTPUT_PROTOCOL: OutputString hands a CHAR16* in the 2nd slot
  // (RDX); decode the Latin-1 range into the firmware console so a real boot
  // loader's text genuinely appears.  The rest are faithful no-op successes.
  u64 con_out_service(Mmu& mmu, u64 idx, u64 str) {
    if (idx == coOutputString && str) {
      u64 p = str;
      for (int n = 0; n < 8192; ++n) {
        u16 ch = 0;
        if (!mmu.read_u16(p, ch) || ch == 0) break;
        p += 2;
        efi_console_ += (char)(ch < 0x100 ? ch : '?');
      }
    }
    return kSuccess;
  }
};

// ---------------------------------------------------------------------------
// VM and hypervisor
// ---------------------------------------------------------------------------
// The device models are defined at the bottom of this header, but Vm holds
// them as unique_ptr members and exposes them by reference, so name them here.
class BlockDevice;
class NetworkDevice;
class GpuDevice;
class VaccDevice;

struct VmConfig {
  std::string name = "vm0";
  Isa isa = Isa::RiscV64;
  SyscallAbi abi = SyscallAbi::Linux;
  u64 ram_bytes = 16ull << 20;
  u64 entry = 0;      // 0 => ISA default entry
  u64 stack_top = 0;  // 0 => top of RAM, 16-byte aligned
  bool enable_paging = false;  // x86: set CR0.PG and identity-map RAM
  u32 num_cpus = 1;   // SMP: number of vCPUs sharing this VM's RAM
  u64 gpu_vram_bytes = 16ull << 20;  // dedicated video memory for the vGPU
  // Memory overcommit: when true, idle guest-RAM pages are transparently
  // compressed (lossless LZSS) so a larger ram_bytes costs less host memory.
  // Sparse zero-page elision is always active regardless of this flag.
  bool ram_compression = false;
  // Cross-VM page dedup: Raw pages are interned into a process-wide store so
  // identical pages across VMs share one backing allocation (COW on write).
  bool ram_dedup = false;
  // Opt-in timing model: charge simulated cycles (L1 hit vs DRAM miss) per
  // physical access.  A fidelity *prediction*, not a slowdown; off by default.
  bool timing_model = false;
};

// Power/performance accounting for a VM.  All figures are estimates derived
// from architectural activity counters with stated, order-of-magnitude energy
// constants — they are a model, not a wall-meter reading.  The key insight for
// "cheap power": DRAM refresh/leakage scales with *committed* capacity, so a
// compressed/sparse VM genuinely draws less than its guest-visible ram_bytes.
struct VmPowerStats {
  u64 instructions = 0;        // retired guest instructions
  u64 mem_read_bytes = 0;      // dynamic RAM read traffic
  u64 mem_write_bytes = 0;     // dynamic RAM write traffic
  u64 committed_bytes = 0;     // host-committed RAM (refresh/leakage basis)
  u64 resident_pages = 0;
  u64 compressed_pages = 0;
  u64 vacc_cycles = 0;         // accelerator work units (MACs/bytes/rounds)
  double energy_joules = 0;    // estimated total energy since boot
  double refresh_power_w = 0;  // DRAM refresh+leakage from committed capacity
};

struct VmRunResult {
  bool exited = false;
  bool halted = false;
  i64 exit_code = 0;
  u64 steps = 0;
  Trap last_trap = Trap::None;
  std::string console;
};

class Vm {
 public:
  explicit Vm(const VmConfig& cfg);

  bool load(const void* data, std::size_t n, u64 addr);
  bool load(const std::vector<u8>& image);
  bool load_file(const std::string& path);
  // Load a flat (raw) x86-64 kernel at link_addr, with an optional 2-byte
  // boot signature and minimal identity page table when enable_paging.
  bool load_raw_kernel(const std::string& path, u64 link_addr,
                       bool enable_paging);
  void boot();
  void reboot();  // reset the vCPU and syscall latch without reloading RAM
  StepResult step();
  VmRunResult run(u64 max_steps);

  const VmConfig& config() const { return cfg_; }
  u64 entry() const { return entry_; }
  u64 stack_top() const { return stack_top_; }
  Mmu& mmu() { return mmu_; }
  Vfs& vfs() { return vfs_; }
  SyscallBus& syscalls() { return syscalls_; }
  ICpu& cpu() { return *cpus_.front(); }
  ICpu& cpu(std::size_t i) { return *cpus_[i]; }
  std::size_t cpu_count() const { return cpus_.size(); }
  InterruptController& pic() { return pic_; }
  LocalApic& apic() { return apics_[current_cpu_]; }
  const LocalApic& apic() const { return apics_[current_cpu_]; }
  LocalApic& apic(std::size_t i) { return apics_[i]; }
  const LocalApic& apic(std::size_t i) const { return apics_[i]; }
  std::size_t apic_count() const { return apics_.size(); }
  std::size_t current_cpu() const { return current_cpu_; }
  void set_current_cpu(std::size_t i) { current_cpu_ = i; }
  IoApic& ioapic() { return ioapic_; }
  const IoApic& ioapic() const { return ioapic_; }
  AcpiTables& acpi() { return acpi_; }
  const AcpiTables& acpi() const { return acpi_; }
  VirtioMmioBlock& virtio() { return virtio_; }
  const VirtioMmioBlock& virtio() const { return virtio_; }
  EfiFirmware& firmware() { return firmware_; }
  const EfiFirmware& firmware() const { return firmware_; }
  // Load and enter a PE/COFF EFI application: maps its sections into guest
  // RAM, builds the EFI system table and prepares the EFIAPI handoff (RIP at
  // the image entry, RCX = ImageHandle, RDX = SystemTable).  Call boot() after
  // this and the vCPU starts executing the image's entry point.
  bool load_efi_app(const std::vector<u8>& file);
  // Load and enter a genuine position-independent EFI application (shim /
  // grubx64.efi): it is relocated into RAM, a spec-correct BootServices /
  // RuntimeServices / ConOut table of dispatch stubs is installed, the vCPU is
  // brought into IA32e paging mode by the firmware, and control enters the real
  // image at its entry with RCX = ImageHandle, RDX = SystemTable.  Every EFI
  // service the image calls is traced for honest reporting.
  bool load_real_efi_app(const std::vector<u8>& file);
  BlockDevice& block() { return *block_dev_; }
  GpuDevice& gpu() { return *gpu_dev_; }
  NetworkDevice& net() { return *net_dev_; }
  VaccDevice& vacc() { return *vacc_dev_; }
  PciBus& pci() { return pci_; }
  const PciBus& pci() const { return pci_; }
  // 16550 transmitter capture.  A guest that programs COM1 and does OUT gets
  // its bytes here, exactly like a serial console on a physical board.
  const std::string& serial_log() const { return serial_log_; }
  const CpuState& cpu_state() const { return cpus_.front()->state(); }
  // Estimated power/energy from architectural activity.  See VmPowerStats.
  VmPowerStats power_stats() const;
  // Timing-model counters: simulated cycles, L1 hits/misses, effective IPC.
  struct TimingStats {
    u64 sim_cycles = 0;
    u64 l1_hits = 0;
    u64 l1_misses = 0;
    u64 instructions = 0;
    double ipc = 0.0;  // instructions per simulated cycle
  };
  TimingStats timing_stats() const;
  bool exited() const { return cpus_.front()->state().exited; }
  i64 exit_code() const { return cpus_.front()->state().exit_code; }
  u64 gpu_mmio_writes() const { return gpu_mmio_writes_; }
  void set_instruction_trace(bool enabled) { instruction_trace_enabled_ = enabled; }
  // Hardware-style RIP breakpoints: the next instruction at any registered
  // address stops the run before it executes, exactly like a debugger's
  // breakpoint.  This exists so the x86-64 EFI paths can be inspected on a
  // live guest instead of by post-mortem guesswork.
  void add_break_rip(u64 addr, u64 skip = 0) {
    break_rips_.push_back(addr);
    break_rips_skip_.push_back(skip);
    break_rips_hits_.push_back(0);
  }
  // How many times each registered RIP was seen (before skip processing).
  const std::vector<u64>& break_hits() const { return break_rips_hits_; }
  bool break_hit() const { return break_hit_; }
  u64 break_hit_rip() const { return break_hit_rip_; }
  // Non-stopping breakpoint log: each time the guest reaches one of these
  // RIPs, snapshot the register file and keep running.  Unlike a breakpoint
  // this never halts the run, so a hot path can be observed in one pass and
  // the last few hits before a failure examined afterwards.
  struct BreakLogRec {
    u64 rip;
    u64 regs[16];  // RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8..R15
    u64 rflags;
  };
  void add_break_log(u64 addr) { break_log_rips_.push_back(addr); }
  const std::vector<BreakLogRec>& break_log() const { return break_log_; }

  // Instruction-trace ring: the last kItraceN executed instructions with a few
  // live registers, so a wild branch can be diagnosed from the real stream
  // rather than the post-halt state alone.  Recorded in run(); read via itrace().
  struct ITraceRec { u64 pc, rax, rbx, rdx, rsp; u8 bytes[10]; };
  static const int kItraceN = 65536;
  std::vector<ITraceRec> itrace() const {
    std::vector<ITraceRec> out;
    out.reserve((std::size_t)itrace_n_);
    int start = (itrace_fill_ < kItraceN) ? 0 : itrace_i_;
    for (int k = 0; k < itrace_n_; ++k)
      out.push_back(itrace_ring_[(std::size_t)(start + k) % kItraceN]);
    return out;
  }

 private:
  VmConfig cfg_;
  Mmu mmu_;
  Vfs vfs_;
  SyscallBus syscalls_;
  InterruptController pic_;
  std::size_t current_cpu_ = 0;
  std::vector<LocalApic> apics_;
  IoApic ioapic_;
  AcpiTables acpi_;
  // ---- 16550-compatible UART (COM1, 0x3F8) ------------------------------
  u8 serial_thr_ = 0;   // transmit holding register
  u8 serial_rbr_ = 0;   // receive buffer
  u8 serial_ier_ = 0;   // interrupt enable
  u8 serial_lcr_ = 0;   // line control
  u8 serial_mcr_ = 0;   // modem control
  u8 serial_lsr_ = 0x60; // line status: THRE + TEMT
  u8 serial_iir_ = 0x01; // no interrupt pending
  u8 serial_dll_ = 0, serial_dlm_ = 0;
  bool serial_dlab_ = false;
  std::vector<u8> serial_rx_;
  // ---- 8253/8254 PIT (0x40-0x43) --------------------------------------
  u16 pit_reload_[3] = {0xFFFF, 0xFFFF, 0xFFFF};
  u8 pit_mode_[3] = {3, 3, 3};   // mode 3 square wave
  u8 pit_access_[3] = {3, 3, 3}; // 0=latch,1=lobyte,2=hibyte,3=lobyte+hibyte
  u8 pit_latch_[3] = {};
  bool pit_latched_[3] = {false, false, false};
  u64 pit_count_[3] = {0xFFFF, 0xFFFF, 0xFFFF};
  u64 pit_divider_[3] = {1, 1, 1};
  // ---- 8042 keyboard controller (0x60/0x64) ----------------------------
  u8 kbd_status_ = 0x1C;   // self-test OK, no key
  std::vector<u8> kbd_queue_;
  // ---- HPET (0xFED00000) -----------------------------------------------
  u64 hpet_config_ = 0;
  u64 hpet_counter_ = 0;
  u64 hpet_period_ = 100000;  // femtoseconds-ish ticks
  bool hpet_enabled_ = false;
  VirtioMmioBlock virtio_{256 * 1024};  // matches the 128 MiB backing disk
  PciBus pci_;
  u32 pci_config_addr_ = 0;
  std::string serial_log_;
  u8 echo_80_ = 0;
  u8 pit_port_lo_[3] = {};
  bool pit_port_half_[3] = {};
  EfiFirmware firmware_;
  std::unique_ptr<BlockDevice> block_dev_;
  std::unique_ptr<GpuDevice> gpu_dev_;
  std::unique_ptr<NetworkDevice> net_dev_;
  std::unique_ptr<VaccDevice> vacc_dev_;
  std::vector<std::unique_ptr<ICpu>> cpus_;
  u64 entry_ = 0;
  u64 stack_top_ = 0;
  bool efi_handoff_ = false;  // boot() must load RCX/RDX for the EFI entry
  bool real_efi_handoff_ = false;  // boot() must also enter IA32e paging mode
  bool instruction_trace_enabled_ = false;
  std::vector<u64> break_rips_;
  std::vector<u64> break_rips_skip_;  // hits to skip before stopping (0 = stop at first)
  std::vector<u64> break_rips_hits_;  // times each RIP was seen, for reporting
  bool break_hit_ = false;
  u64 break_hit_rip_ = 0;
  std::vector<u64> break_log_rips_;
  std::vector<BreakLogRec> break_log_;
  u64 lba_ = 0;  // block device MMIO LBA register
  u64 gpu_mmio_writes_ = 0;  // pixel writes the guest made to the GPU MMIO
  // Heap-allocated ring: a 65536-entry C array would not fit on the stack.
  std::vector<ITraceRec> itrace_ring_{static_cast<std::size_t>(kItraceN)};
  int itrace_i_ = 0;   // next write slot (ring)
  int itrace_fill_ = 0;  // total slots written (capped at kItraceN)
  int itrace_n_ = 0;   // records currently valid

  // ---- x86 port I/O space (a separate 64 KiB address space) --------------
  u32 port_in(u16 port, int width);
  void port_out(u16 port, u64 value, int width);
  void serial_putc(u8 ch);
  void wire_io_callbacks();
  void wire_pci();
};

class Hypervisor {
 public:
  int create_vm(const VmConfig& cfg);
  Vm& vm(int index);
  const Vm& vm(int index) const;
  std::size_t vm_count() const { return vms_.size(); }
  void run_round_robin(u64 steps_each);

 private:
  std::vector<std::unique_ptr<Vm>> vms_;
  std::size_t cursor_ = 0;
};

// ---------------------------------------------------------------------------
// Device models (MMIO / driver back ends)
// ---------------------------------------------------------------------------
class BlockDevice {
 public:
  explicit BlockDevice(u64 sectors, u32 sector_size = 512);
  u64 sectors() const { return sectors_; }
  u32 sector_size() const { return sector_size_; }
  bool read(u64 lba, void* dst, u32 count) const;
  bool write(u64 lba, const void* src, u32 count);
  void set_capacity(u64 sectors) { sectors_ = sectors; }
  u64 reads() const { return reads_; }
  u64 writes() const { return writes_; }

 private:
  u64 sectors_ = 0;
  u32 sector_size_ = 512;
  std::vector<u8> data_;
  mutable u64 reads_ = 0;
  mutable u64 writes_ = 0;
};

// ---------------------------------------------------------------------------
// VirtioMmioBlock request path (needs the complete Mmu and BlockDevice).
// ---------------------------------------------------------------------------
inline void VirtioMmioBlock::read_config(u32 off, u64& val, int size) const {
  const u32 geometry_off = 4;  // blk configuration lives at kCfg + 4
  const u32 rel = off - kCfg;
  if (rel < geometry_off) {  // capacity: u64 little-endian sector count
    const u64 cap = sectors_;
    u8 b[8];
    for (int i = 0; i < 8; ++i) b[i] = (u8)(cap >> (8 * i));
    u64 v = 0;
    for (int i = 0; i < size && rel + (u32)i < 8; ++i)
      v |= (u64)b[rel + i] << (8 * i);
    val = v;
    return;
  }
  val = 0;  // geometry fields report zero (requests may span one segment)
}

inline bool VirtioMmioBlock::process(Mmu& mmu, BlockDevice& bd) {
  if (!ready()) return false;
  bd.set_capacity(sectors_);  // keep the backing disk geometry in sync
  u16 idx = 0;
  if (!mmu.read_u16(avail_ + 2, idx)) return false;  // avail->idx
  u16 last = 0;
  mmu.read_u16(used_ + 2, last);  // used->idx (fresh ring starts at 0)
  bool did = false;
  int guard = 0;
  for (; last != idx && guard <= (int)queue_num_; ++last, ++guard) {
    u16 head = 0;
    if (!mmu.read_u16(avail_ + 4 + (last % queue_num_) * 2ull, head)) break;
    did = true;
    if (!process_chain(mmu, bd, head)) break;
  }
  return did;
}

inline bool VirtioMmioBlock::process_chain(Mmu& mmu, BlockDevice& bd,
                                           u16 head) {
  u64 hdr_src = 0, hdr_len = 0;    // virtio_blk_outhdr (device-readable)
  u64 data_dev = 0, data_len = 0;  // payload buffer
  u64 status_pa = 0;
  bool saw_hdr = false, have_status = false, data_writable = false;
  int guard = 0;  // a chain never legitimately exceeds the queue size

  for (u16 i = head; ; ) {
    if (++guard > (int)queue_num_ + 1) break;  // malformed/cyclic chain
    u64 addr = 0, len = 0, flags = 0, next = 0;
    u32 len32 = 0, f = 0;
    if (!mmu.read_u64(desc_ + i * 16ull, addr) ||
        !mmu.read_u32(desc_ + i * 16ull + 8, len32)) break;
    len = len32;
    if (!mmu.read_u32(desc_ + i * 16ull + 12, f)) break;
    flags = f & 0xFFFF;
    next = (u16)(f >> 16);
    if (flags & kDescWrite) {
      if (!saw_hdr) break;  // nothing device-readable first: not a request
      if (data_len) {       // payload already claimed: this is the status
        status_pa = addr;
        have_status = true;
      } else {
        data_dev = addr; data_len = len; data_writable = true;
      }
    } else {
      if (!saw_hdr) { hdr_src = addr; hdr_len = len; saw_hdr = true; }
      else if (!data_len) { data_dev = addr; data_len = len; }
    }
    if (!(flags & kDescNext)) break;
    i = (u16)next;
  }

  u32 status;
  bool ok = false;
  if (saw_hdr && hdr_len >= 16 && have_status) {
    u8 hdr[16] = {};
    if (mmu.read(hdr_src, hdr, 16)) {
      const u32 type = (u32)hdr[0] | ((u32)hdr[1] << 8) |
                       ((u32)hdr[2] << 16) | ((u32)hdr[3] << 24);
      u64 sector = 0;
      for (int b = 0; b < 8; ++b) sector |= (u64)hdr[8 + b] << (8 * b);
      const u32 nlba = (u32)(data_len / 512u);
      if (type == kFlush) {
        ok = true;  // write-through model: nothing buffered
      } else if (nlba && sector + nlba <= bd.sectors()) {
        std::vector<u8> buf(data_len);
        if (type == kOut) {
          ok = mmu.read(data_dev, buf.data(), data_len) &&
               bd.write(sector, buf.data(), nlba);
        } else if (type == kIn) {
          ok = bd.read(sector, buf.data(), nlba) &&
               mmu.write(data_dev, buf.data(), data_len);
        }
      }
      status = ok ? kOk : (type <= kOut || type == kFlush ? kIoErr : kUnsupp);
    } else {
      status = kIoErr;
    }
  } else {
    status = kUnsupp;
  }
  if (have_status) mmu.write_u8(status_pa, (u8)status);
  retire(mmu, head);
  ++requests_;
  return ok;
}

inline void VirtioMmioBlock::retire(Mmu& mmu, u16 head) {
  u16 used_idx = 0;
  if (!mmu.read_u16(used_ + 2, used_idx)) return;
  const u64 slot = used_ + 4ull + (u64)(used_idx % queue_num_) * 8ull;
  mmu.write_u32(slot, head);    // used->ring[idx].id
  mmu.write_u32(slot + 4, 0);   // used->ring[idx].len
  mmu.write_u16(used_ + 2, (u16)(used_idx + 1));
  irq_ |= 1;  // VIRTIO_MMIO_INT_VRING
}

class NetworkDevice {
 public:
  bool send(const void* data, std::size_t n);
  std::size_t recv(void* dst, std::size_t n);
  u64 tx_packets() const { return tx_packets_; }
  u64 rx_packets() const { return rx_packets_; }
  // TCP/IP stack configuration
  void set_mac(const u8 mac[6]);
  void set_ip(u32 ip);          // network byte order not required; stored host order
  u32 ip() const { return ip_; }
  // Process one inbound frame from the host (queues reply frames for recv()).
  void inject(const void* data, std::size_t n);
  // Run the stack: drains TX queue (frames sent by guest), generates replies,
  // and bridges to host sockets when host passthrough is enabled.
  void process();
  // Enable host TCP passthrough: connect to host:port and bridge byte streams.
  bool host_connect(const std::string& host, u16 port);
  void host_disconnect();
  bool host_connected() const { return host_sock_ != (void*)-1 && host_sock_ != nullptr; }

 private:
  std::vector<std::vector<u8>> queue_;   // RX queue (frames for guest)
  std::vector<std::vector<u8>> txq_;     // TX queue (frames from guest)
  u64 tx_packets_ = 0;
  u64 rx_packets_ = 0;
  u8 mac_[6] = {0x52,0x54,0x00,0x12,0x34,0x56};
  u32 ip_ = 0xC0A80002;  // 192.168.0.2
  u32 gw_ = 0xC0A80001;  // 192.168.0.1
  u32 mask_ = 0xFFFFFF00;
  // ARP cache: ip -> mac
  std::map<u32, std::vector<u8>> arp_;
  // Host passthrough socket (opaque void*; -1/0 = none)
  void* host_sock_ = nullptr;
  std::string host_addr_;
  u16 host_port_ = 0;
  // TCP connection state (single connection for minimal stack)
  struct TcpConn {
    u32 remote_ip = 0;
    u16 remote_port = 0;
    u16 local_port = 0;
    u32 seq = 1000, ack = 0;
    int state = 0; // 0 closed,1 syn_sent,2 established,3 fin
    std::vector<u8> rxbuf, txbuf;
  };
  TcpConn tcp_;
  void handle_frame(const std::vector<u8>& frame);
  void send_frame(const std::vector<u8>& frame);
  static u16 csum(const void* data, std::size_t n);
  static u16 csum_pseudo(u32 src, u32 dst, u8 proto, const void* data, std::size_t n);
};

// ---------------------------------------------------------------------------
// GpuDevice: a real virtual GPU with dedicated VRAM, a mode/scanout register
// set and a command ring.  The guest programs it exactly like a physical card:
// it sets the display mode (width/height/bpp/stride/framebuffer offset), writes
// command packets into VRAM, rings the doorbell, and the device executes them
// against VRAM.  The scanout engine then reads the front buffer back out of VRAM
// to produce the pixels a display would show.  VRAM itself is a plain
// byte-addressable array the guest can also read and write directly through the
// MMIO aperture, so it behaves like real video memory rather than a magic
// mailbox.
class GpuDevice {
 public:
  static constexpr u32 kMagic = 0x47544750;  // "GTGP"
  static constexpr u32 kVersion = 2;
  static constexpr u64 kDefaultVram = 16ull << 20;  // 16 MiB

  explicit GpuDevice(u32 width = 640, u32 height = 400,
                     u64 vram_bytes = kDefaultVram);

  // ---- VRAM -------------------------------------------------------------
  u64 vram_size() const { return vram_.size(); }
  // Byte-granular VRAM access for the MMIO aperture.  size is 1, 2, 4 or 8 and
  // values are little-endian.  Returns false when the range leaves VRAM.
  bool vram_read(u64 off, u64& val, int size) const;
  bool vram_write(u64 off, u64 val, int size);
  // Bulk VRAM copy for the accelerator DMA path (byte granular, LE).
  bool vram_read_bulk(u64 off, void* dst, u64 n) const;
  bool vram_write_bulk(u64 off, const void* src, u64 n);
  // Host pointer to real video memory, for true zero-bounce DMA.  Valid until
  // the next resize (VRAM is allocated once at construction and never grows).
  u8* vram_data() { return vram_.data(); }
  const u8* vram_data() const { return vram_.data(); }

  // ---- MMIO register + VRAM aperture -----------------------------------
  // One implementation shared by the legacy 0xFF000000 window and the PCI
  // function's BARs, so both aliases behave identically.
  //   regs 0x00-0xFF: identity/mode/ring/cursor registers
  //   0x1000 + off:   VRAM aperture
  bool mmio_read(u64 off, u64& val, int size) const;
  bool mmio_write(u64 off, u64 val, int size);

  // ---- mode / scanout registers ----------------------------------------
  u32 mode_width() const { return mode_w_; }
  u32 mode_height() const { return mode_h_; }
  u32 bpp() const { return bpp_; }           // bytes per pixel (2 or 4)
  u32 stride() const;                        // effective bytes per scanline
  u64 fb_offset() const { return fb_off_; }  // VRAM offset of the front buffer
  void set_mode_w(u32 v) { mode_w_ = v; scanout_dirty_ = true; }
  void set_mode_h(u32 v) { mode_h_ = v; scanout_dirty_ = true; }
  void set_bpp(u32 v) { bpp_ = (v == 2 ? 2u : 4u); scanout_dirty_ = true; }
  void set_stride(u32 v) { stride_ = v; scanout_dirty_ = true; }  // 0 = auto
  void set_fb_off(u64 v) { fb_off_ = v; scanout_dirty_ = true; }
  bool mode_valid() const { return mode_w_ && mode_h_ && fb_off_ < vram_.size(); }

  // ---- command ring ------------------------------------------------------
  // The guest writes command packets into VRAM, publishes the tail offset with
  // set_cmd_tail() and rings doorbell().  The device consumes packets from
  // cmd_head_ up to cmd_tail_ (both VRAM byte offsets) and advances cmd_head_.
  u32 cmd_head() const { return cmd_head_; }
  u32 cmd_tail() const { return cmd_tail_; }
  void set_cmd_tail(u32 off) { cmd_tail_ = off; }
  u32 cmd_base() const { return cmd_base_; }
  // Point the ring at a VRAM offset and empty it (head = tail = base).
  void set_cmd_base(u32 off) { cmd_base_ = off; cmd_head_ = off; cmd_tail_ = off; }
  void doorbell();
  bool cmd_error() const { return cmd_error_; }
  void clear_cmd_error() { cmd_error_ = false; }
  u64 commands() const { return commands_; }

  // ---- cursor ------------------------------------------------------------
  void set_cursor(u32 x, u32 y, u32 rgba, bool enable);
  void set_cursor_x(u32 v) { cur_x_ = v; scanout_dirty_ = true; }
  void set_cursor_y(u32 v) { cur_y_ = v; scanout_dirty_ = true; }
  void set_cursor_color(u32 v) { cur_color_ = v; scanout_dirty_ = true; }
  void set_cursor_enable(bool v) { cur_en_ = v; scanout_dirty_ = true; }
  u32 cursor_x() const { return cur_x_; }
  u32 cursor_y() const { return cur_y_; }
  u32 cursor_color() const { return cur_color_; }
  bool cursor_enabled() const { return cur_en_; }

  // ---- status ------------------------------------------------------------
  // bit0 busy, bit1 vblank, bit2 command error, bit3 scanout dirty
  u32 status() const;
  void mark_scanout_dirty() { scanout_dirty_ = true; }

  // ---- drawing primitives (host API; each refreshes the scanout) ---------
  void clear(u32 rgba);
  void fill_rect(u32 x, u32 y, u32 w, u32 h, u32 rgba);
  void set_pixel(u32 x, u32 y, u32 rgba);
  u32 blit(u32 x, u32 y, u32 w, const u32* rgba);
  void line(u32 x0, u32 y0, u32 x1, u32 y1, u32 rgba, u32 thickness);

  // ---- scanout -----------------------------------------------------------
  // Compose the VRAM front buffer into an RGBA framebuffer for display.
  // Returns the number of pixels written (width_*height_).
  u32 compose();
  const std::vector<u32>& framebuffer() const { return fb_; }
  u32* data() { return fb_.data(); }
  u32 width() const { return mode_w_; }
  u32 height() const { return mode_h_; }

 private:
  // pixel helpers: convert between RGBA u32 and the VRAM pixel format (bpp_).
  u64 pack_pixel(u32 rgba) const;
  u32 unpack_pixel(u64 raw) const;
  u64 pixel_offset(u32 x, u32 y) const;  // VRAM byte offset of mode pixel (x,y)
  bool get_px(u32 x, u32 y, u32& rgba) const;
  void put_px(u32 x, u32 y, u32 rgba);

  // command engine
  u32 cmd_packet_words(u32 opcode) const;      // total u32 words incl. header
  void exec_command(u32 opcode, const u32* args, const u32* payload);
  // drawing kernels (no compose; doorbell() composes once per burst)
  void apply_clear(u32 rgba);
  void apply_fill_rect(u32 x, u32 y, u32 w, u32 h, u32 rgba);
  void apply_set_pixel(u32 x, u32 y, u32 rgba);
  u32 apply_blit(u32 x, u32 y, u32 w, const u32* rgba);
  void apply_line(u32 x0, u32 y0, u32 x1, u32 y1, u32 rgba, u32 thickness);
  void apply_copy(u64 src, u64 dst, u32 w, u32 h, u32 bpp,
                  u32 src_pitch, u32 dst_pitch);

  std::vector<u8> vram_;
  std::vector<u32> fb_;        // composed RGBA scanout
  // mode
  u32 mode_w_ = 0, mode_h_ = 0;
  u32 bpp_ = 4, stride_ = 0;
  u64 fb_off_ = 0;
  // command ring (absolute VRAM byte offsets)
  u32 cmd_base_ = 0, cmd_head_ = 0, cmd_tail_ = 0;
  bool cmd_error_ = false;
  bool cmd_busy_ = false;
  bool scanout_dirty_ = true;
  u64 commands_ = 0;
  // cursor
  u32 cur_x_ = 0, cur_y_ = 0, cur_color_ = 0;
  bool cur_en_ = false;
};

// ---------------------------------------------------------------------------
// VaccDevice: virtual accelerator ("macro-op" engine).
//
// A guest issues ONE MMIO write and the host performs an entire operation that
// would otherwise take the guest thousands of instructions: a matrix multiply, a
// SHA-256 hash, an AES block cipher, or a bulk DMA copy.  This is the honest
// "virtual hardware faster than an equivalent physical chip for that op" case —
// the guest is not simulating a real chip's limitations, it is being offered a
// capability the host CPU does not expose as a single instruction.
//
// Register file (MMIO base 0xFE000000, one 4 KiB page):
//   0x00 MAGIC (ro)        0x04 VERSION (ro)
//   0x08 STATUS (ro)       bit0 busy, bit1 error
//   0x0C OP   (wo)         write op code -> execute with current args
//   0x10..0x2C ARG0..ARG7  (rw) op arguments (guest-physical addresses, dims)
//   0x30 RESULT (ro)       return value (e.g. dot product, status)
//   0x34 CYCLES (ro)       host cycles spent on the last op (perf accounting)
//   0x38 COMMANDS (ro)     total ops executed
//   0x3C RESET (wo)        clear error/busy
// ---------------------------------------------------------------------------
class VaccDevice {
 public:
  static constexpr u32 kMagic = 0x56414343;  // "VACC"
  static constexpr u32 kVersion = 1;
  static constexpr u64 kMmioBase = 0xFE000000ull;

  // Ops (written to OP register).
  enum Op : u32 {
    OP_NONE = 0,
    OP_VEC_ADD = 1,    // c[i] = a[i] + b[i]            f32, args {n,a,b,c}
    OP_VEC_MUL = 2,    // c[i] = a[i] * b[i]            f32, args {n,a,b,c}
    OP_VEC_DOT = 3,    // RESULT = sum(a[i]*b[i])       f32, args {n,a,b}
    OP_GEMM = 4,       // C[m][n] = A[m][k]*B[k][n]     f32, args {m,k,n,a,b,c}
    OP_SHA256 = 5,     // digest(32B) = SHA256(data)   args {data,len,out}
    OP_AES128_ENC = 6, // AES-128-ECB encrypt           args {key,data,len,out}
    OP_AES128_DEC = 7, // AES-128-ECB decrypt           args {key,data,len,out}
    OP_DMA = 8,        // bulk copy                     args {src,dst,len,src_sp,dst_sp}
    OP_VECCOS = 9,     // RESULT = sum(cos(a[i]))       f32 approx, args {n,a}
  };

  // DMA spaces.
  enum Space : u32 { SP_RAM = 0, SP_VRAM = 1 };

  VaccDevice() = default;

  // Bind the device to the VM's subsystems once at construction.
  void bind(Mmu* mmu, GpuDevice* gpu, BlockDevice* block) {
    mmu_ = mmu; gpu_ = gpu; block_ = block;
  }

  // MMIO entry point.  Returns false for unhandled offsets/sizes.
  bool access(u64 off, u64& val, int size, bool is_write);

  // Execute the pending op (called by access() on an OP write).
  void submit();

  // Accounting.
  u64 commands() const { return commands_; }
  u64 cycles() const { return last_cycles_; }
  bool error() const { return error_; }
  u64 result() const { return result_; }

  // PCI bus-master gate: a function that has not been granted bus-master
  // enable must not touch guest memory.  The legacy MMIO alias stays enabled.
  void set_dma_enabled(bool v) { dma_enabled_ = v; }
  bool dma_enabled() const { return dma_enabled_; }

 private:
  // op implementations; each returns false on a bad guest address/size.
  bool op_vec_add();
  bool op_vec_mul();
  bool op_vec_dot();
  bool op_gemm();
  bool op_sha256();
  bool op_aes128(bool encrypt);
  bool op_dma();
  bool op_veccos();

  // helpers
  bool read_guest(u64 pa, void* dst, u64 n);
  bool write_guest(u64 pa, const void* src, u64 n);
  bool read_vram(u64 off, void* dst, u64 n);
  bool write_vram(u64 off, const void* src, u64 n);
  void set_error() { error_ = true; }

  Mmu* mmu_ = nullptr;
  GpuDevice* gpu_ = nullptr;
  BlockDevice* block_ = nullptr;

  u64 args_[8] = {};
  u32 op_ = OP_NONE;
  u64 result_ = 0;
  u64 last_cycles_ = 0;
  u64 commands_ = 0;
  bool busy_ = false;
  bool error_ = false;
  bool dma_enabled_ = true;
  // Reused staging buffers: ops run back-to-back and allocating three vectors
  // per op was measurable overhead on small transfers.
  std::vector<float> fa_, fb_, fc_;
  std::vector<u8> bytes_;
};

// ---------------------------------------------------------------------------
// PCI functions for the GT devices.  These are thin, honest bridges: the
// register semantics live in the device models above, the PCI layer adds the
// things a real add-in card has (config space, BAR sizing, bus-master enable,
// MSI) and the interrupt is delivered through the same LAPIC/IOAPIC path a
// physical card uses.
// ---------------------------------------------------------------------------
class HostBridgePciFunction : public PciFunction {
 public:
  HostBridgePciFunction() {
    vendor_id = 0x8086;  // host bridge identity, as firmware expects
    device_id = 0x1237;
    class_code = 0x06;
    subclass = 0x00;
    header_type = 0x00;
    irq_pin = 0;
  }
};

class VaccPciFunction : public PciFunction {
 public:
  static constexpr u64 kBarBase = 0xE1000000ull;
  static constexpr u64 kBarSize = 0x10000ull;  // 64 KiB register window

  explicit VaccPciFunction(VaccDevice& dev) : dev_(dev) {
    vendor_id = 0x4754;  // "GT"
    device_id = 0x1001;  // GT tensor/crypto/DMA engine
    class_code = 0x0B;   // processor
    subclass = 0x40;     // co-processor
    header_type = 0x00;
    bars[0].size = kBarSize;
    bars[0].base = kBarBase;
    bars[0].def_base = kBarBase;
    msi_capable = true;
    status = 0x0010;     // capabilities list present
  }

  bool bar_read(int bar, u64 off, u64& val, int size) override {
    if (bar != 0) return false;
    return dev_.access(off, val, size, false);
  }
  bool bar_write(int bar, u64 off, u64 val, int size) override {
    if (bar != 0) return false;
    if (!dev_.access(off, val, size, true)) return false;
    // Writing OP is the doorbell: the host executes the macro-op and the
    // function raises its interrupt when the work is complete.
    if (off == 0x0C) notify();
    return true;
  }
  void command_changed() override { dev_.set_dma_enabled(bus_master()); }
  void reset() override { dev_.set_dma_enabled(false); }

 private:
  VaccDevice& dev_;
};

class GpuPciFunction : public PciFunction {
 public:
  static constexpr u64 kRegsBase = 0xE1100000ull;
  static constexpr u64 kVramBase = 0xE2000000ull;

  GpuPciFunction(GpuDevice& gpu, u64 vram_bar_base)
      : gpu_(gpu), vram_base_(vram_bar_base) {
    vendor_id = 0x4754;
    device_id = 0x2001;  // GT display adapter
    class_code = 0x03;   // display controller
    subclass = 0x00;     // VGA compatible
    header_type = 0x00;
    bars[0].size = 0x1000;
    bars[0].base = kRegsBase;
    bars[0].def_base = kRegsBase;
    bars[1].size = gpu.vram_size();
    bars[1].base = vram_base_;
    bars[1].def_base = vram_base_;
    bars[1].prefetch = true;
    msi_capable = true;
    status = 0x0010;
  }

  bool bar_read(int bar, u64 off, u64& val, int size) override {
    if (bar == 0) return gpu_.mmio_read(off, val, size);
    if (bar == 1) return gpu_.vram_read(off, val, size);
    return false;
  }
  bool bar_write(int bar, u64 off, u64 val, int size) override {
    if (bar == 0) {
      if (!gpu_.mmio_write(off, val, size)) return false;
      if (off == 0x28) notify();  // doorbell: scanout/command burst complete
      return true;
    }
    if (bar == 1) return gpu_.vram_write(off, val, size);
    return false;
  }

 private:
  GpuDevice& gpu_;
  u64 vram_base_;
};

class VirtioPciFunction : public PciFunction {
 public:
  static constexpr u64 kBarBase = 0xE1200000ull;

  VirtioPciFunction(VirtioMmioBlock& v, Mmu& mmu, BlockDevice& disk)
      : v_(v), mmu_(mmu), disk_(disk) {
    vendor_id = 0x1AF4;  // Red Hat / virtio
    device_id = 0x1001;  // virtio-blk (legacy PCI device ID)
    class_code = 0x01;   // mass storage
    subclass = 0x00;
    header_type = 0x00;
    bars[0].size = 0x1000;
    bars[0].base = kBarBase;
    bars[0].def_base = kBarBase;
    msi_capable = true;
    status = 0x0010;
  }

  bool bar_read(int bar, u64 off, u64& val, int size) override {
    if (bar != 0) return false;
    if (off >= VirtioMmioBlock::kCfg) {
      v_.read_config((u32)off, val, size);
      return true;
    }
    if (size != 4) return false;
    u32 v = 0;
    v_.read_reg((u32)off, v);
    val = v;
    return true;
  }
  bool bar_write(int bar, u64 off, u64 val, int size) override {
    if (bar != 0) return false;
    if (off >= VirtioMmioBlock::kCfg) return true;  // read-only config
    if (size != 4) return false;
    v_.write_reg((u32)off, (u32)val);
    if (off == VirtioMmioBlock::kQueueNotify) {
      v_.process(mmu_, disk_);
      if (v_.interrupt_status()) notify();
    }
    return true;
  }

 private:
  VirtioMmioBlock& v_;
  Mmu& mmu_;
  BlockDevice& disk_;
};

// Small helpers
std::string hex64(u64 value);

}  // namespace gt::hyper

#endif  // GT_HYPER_HPP
