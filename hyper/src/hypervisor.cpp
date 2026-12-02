#include "gt/hyper.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <functional>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace gt::hyper {

void EfiFirmware::release_disk_view() {
#ifdef _WIN32
  if (disk_view_base_) UnmapViewOfFile(disk_view_base_);
  if (disk_map_handle_) CloseHandle((HANDLE)disk_map_handle_);
  if (disk_file_handle_) CloseHandle((HANDLE)disk_file_handle_);
#endif
  disk_view_base_ = nullptr;
  disk_view_ = nullptr;
  disk_map_handle_ = nullptr;
  disk_file_handle_ = nullptr;
}

bool EfiFirmware::map_disk_view(const std::string& path, u64 off, u64 size) {
#ifndef _WIN32
  (void)path; (void)off; (void)size;
  return false;
#else
  if (off > (u64)SIZE_MAX - size) return false;
  std::wstring wide;
  wide.reserve(path.size());
  for (unsigned char c : path) wide.push_back((wchar_t)c);
  HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return false;
  HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping) {
    CloseHandle(file);
    return false;
  }
  auto* view = static_cast<const u8*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
  if (!view) {
    CloseHandle(mapping);
    CloseHandle(file);
    return false;
  }
  disk_file_handle_ = file;
  disk_map_handle_ = mapping;
  disk_view_base_ = view;
  disk_view_ = view + off;
  return true;
#endif
}

// Implemented in the per-ISA translation units.
std::unique_ptr<ICpu> make_riscv_cpu();
std::unique_ptr<ICpu> make_x86_cpu();
std::unique_ptr<ICpu> make_arm64_cpu();

// ---------------------------------------------------------------------------
// Interrupt controller
// ---------------------------------------------------------------------------
IoApic::IoApic() {
  // Default RTE: masked, edge-triggered, active high, fixed delivery.
  for (int i = 0; i < 24; ++i) {
    rte_lo_[i] = 1u << 16;  // masked
    rte_hi_[i] = 0;
  }
  id_ = 0;
  arb_id_ = 0;
  irq_base_ = 0;
}

u32 IoApic::read(u32 off) const {
  // off is the register index selected via IOREGSEL (0xFEC00000),
  // data read from IOWIN (0xFEC00010). We model direct register access.
  switch (off) {
    case 0x00: return id_ << 24;
    case 0x01: return ((24 - 1) << 16) | version_;
    case 0x02: return arb_id_ << 24;
    default: break;
  }
  if (off >= 0x10 && off < 0x10 + 2 * 24) {
    const int idx = (off - 0x10) / 2;
    if ((off - 0x10) % 2 == 0) return rte_lo_[idx];
    return rte_hi_[idx];
  }
  return 0;
}

void IoApic::write(u32 off, u32 val) {
  switch (off) {
    case 0x00: id_ = (val >> 24) & 0xFu; break;
    case 0x01: break;  // version read-only
    case 0x02: arb_id_ = (val >> 24) & 0xFu; break;
    default:
      if (off >= 0x10 && off < 0x10 + 2 * 24) {
        const int idx = (off - 0x10) / 2;
        if ((off - 0x10) % 2 == 0) rte_lo_[idx] = val;
        else rte_hi_[idx] = val;
      }
      break;
  }
}

void IoApic::pulse_irq(int irq) {
  if (irq < 0 || irq >= 24) return;
  irq_pending_[irq] = true;
  irq_level_[irq] = false;
}

void IoApic::set_irq(int irq, bool level) {
  if (irq < 0 || irq >= 24) return;
  if (level && !irq_level_[irq]) irq_pending_[irq] = true;
  irq_level_[irq] = level;
  if (!level) {
    // edge completion handled by deliver
  }
}

void IoApic::deliver_to(LocalApic& apic) {
  for (int i = 0; i < 24; ++i) {
    const u32 lo = rte_lo_[i];
    const bool masked = (lo & (1u << 16)) != 0;
    if (masked) continue;
    const bool trigger_level = (lo & (1u << 15)) != 0;
    bool fire = false;
    if (trigger_level) {
      fire = irq_level_[i];
    } else {
      fire = irq_pending_[i];
    }
    if (!fire) continue;
    const u8 vector = (u8)(lo & 0xFFu);
    apic.submit(vector);
    if (!trigger_level) irq_pending_[i] = false;
    // delivery status bit 12 set briefly - leave 0 (idle)
  }
}

InterruptController::InterruptController() {}

void InterruptController::raise_irq(int irq) {
  if (irq < 0 || irq > 63) return;
  irq_pending_ |= (1ull << irq);
}

void InterruptController::timer_tick() {
  if (!timer_enabled_ || timer_interval_ == 0) return;
  if (timer_counter_ == 0) {
    timer_counter_ = timer_interval_;
    raise_irq(0);
  } else {
    --timer_counter_;
  }
}

void InterruptController::timer_set_interval(u64 ticks) {
  timer_interval_ = ticks;
  timer_counter_ = ticks;
}

void InterruptController::timer_enable(bool on) { timer_enabled_ = on; }

int InterruptController::pop() {
  // Exceptions take priority over IRQs in this simplified model.
  if (exc_pending_) {
    int v = 0;
    while (v < 64 && !(exc_pending_ & (1ull << v))) ++v;
    if (v < 64) {
      exc_pending_ &= ~(1ull << v);
      return v;
    }
  }
  if (irq_pending_) {
    int v = 0;
    while (v < 64 && !(irq_pending_ & (1ull << v))) ++v;
    if (v < 64) {
      irq_pending_ &= ~(1ull << v);
      return v;
    }
  }
  return -1;
}

// ---------------------------------------------------------------------------
// PCI bus
// ---------------------------------------------------------------------------
void PciFunction::notify() {
  if (bus_) bus_->raise_irq(*this);
}

void PciBus::add(u8 dev, u8 fn, std::unique_ptr<PciFunction> f) {
  f->set_bus(this);
  for (auto& b : f->bars) {
    if (b.size) b.base = b.def_base;
  }
  funcs_.push_back({dev, fn, std::move(f)});
}

PciBus::Slot* PciBus::slot(u8 dev, u8 fn) {
  for (auto& s : funcs_)
    if (s.dev == dev && s.fn == fn) return &s;
  return nullptr;
}

const PciBus::Slot* PciBus::slot(u8 dev, u8 fn) const {
  for (const auto& s : funcs_)
    if (s.dev == dev && s.fn == fn) return &s;
  return nullptr;
}

PciFunction* PciBus::function(u8 dev, u8 fn) {
  Slot* s = slot(dev, fn);
  return s ? s->f.get() : nullptr;
}

const PciFunction* PciBus::function(u8 dev, u8 fn) const {
  const Slot* s = slot(dev, fn);
  return s ? s->f.get() : nullptr;
}

u32 PciBus::config_dword(const PciFunction& f, u8 off) const {
  u8 b[4] = {0, 0, 0, 0};
  const auto put16 = [&](int o, u16 v) {
    b[o] = (u8)(v & 0xFF);
    b[o + 1] = (u8)(v >> 8);
  };
  const auto put32 = [&](int o, u32 v) {
    for (int i = 0; i < 4; ++i) b[o + i] = (u8)((v >> (8 * i)) & 0xFF);
  };
  b[3] = 0;
  switch (off) {
    case 0x00: put16(0, f.vendor_id); put16(2, f.device_id); break;
    case 0x04: put16(0, f.command); put16(2, (u16)(f.status | 0x0010u)); break;
    case 0x08:
      b[0] = f.revision;
      b[1] = f.prog_if;
      b[2] = f.subclass;
      b[3] = f.class_code;
      break;
    case 0x0C: b[2] = f.header_type; break;
    case 0x2C: put16(0, f.subsys_vendor); put16(2, f.subsys_id); break;
    case 0x34: b[0] = f.msi_capable ? (u8)PciBus::kMsiCap : 0; break;
    case 0x3C: b[0] = f.irq_line; b[1] = f.irq_pin; break;
    default: break;
  }
  if (off >= 0x10 && off < 0x28) {
    const int idx = (off - 0x10) / 4;
    const PciFunction::Bar& bar = f.bars[idx];
    if (bar.size) {
      if (f.bar_sizing & (1u << idx)) {
        // Size probe: low four bits carry the BAR type, every other address
        // bit is one up to the window size.
        u32 mask = (u32)(~(bar.size - 1));
        if (bar.io) mask |= 1u;
        else if (bar.prefetch) mask |= 8u;
        put32(0, mask);
      } else {
        put32(0, (u32)bar.base | (bar.io ? 1u : 0u) | (bar.prefetch ? 8u : 0u));
      }
    }
  }
  if (f.msi_capable && off >= (u8)PciBus::kMsiCap &&
      off < (u8)(PciBus::kMsiCap + 0x18)) {
    // The MSI register map is: +0 CAP/next, +2 ctl(2), +4..+8 addr(lo/hi),
    // +12 data(2), +16 mask(4).  The helpers below see dword-aligned offsets,
    // so compare against the dword-aligned base of each field.
    const u8 f_ctl  = (u8)(PciBus::kMsiCtl  & ~3);
    const u8 f_addr = (u8)(PciBus::kMsiAddrLo & ~3);
    const u8 f_data = (u8)(PciBus::kMsiData  & ~3);
    const u8 f_mask = (u8)(PciBus::kMsiMask  & ~3);
    const u8 f_pend = (u8)(PciBus::kMsiPending & ~3);
    if (off == PciBus::kMsiCap) {
      b[0] = 0x05; b[1] = 0;   // cap ID 0x05, next pointer
    } else if (off == f_ctl) {
      // Bit 7 advertises 64-bit message addresses; the rest is guest state.
      put16(0, (u16)(f.msi_ctl | (1u << 7)));
    } else if (off == f_addr) {
      put32(0, (u32)f.msi_addr);
    } else if (off == f_addr + 4) {
      put32(0, (u32)(f.msi_addr >> 32));
    } else if (off == f_data) {
      put32(0, f.msi_data);
    } else if (off == f_mask) {
      put32(0, f.msi_mask);
    } else if (off == f_pend) {
      put32(0, f.msi_pending);
    }
  }
  return (u32)b[0] | ((u32)b[1] << 8) | ((u32)b[2] << 16) |
         ((u32)b[3] << 24);
}

void PciBus::config_write_dword(PciFunction& f, u8 off, u32 value) {
  if (off == 0x04) {
    const u16 old = f.command;
    f.command = (u16)(value & 0xFFFF);
    if (old != f.command) f.command_changed();
    return;
  }
  if (off >= 0x10 && off < 0x28) {
    const int idx = (off - 0x10) / 4;
    PciFunction::Bar& bar = f.bars[idx];
    if (!bar.size) return;
    if (value == 0xFFFFFFFFu) {
      f.bar_sizing |= (u8)(1u << idx);  // next read reports the size mask
    } else {
      f.bar_sizing &= (u8)~(1u << idx);
      bar.base = (u64)value & ~(bar.size - 1);
    }
    return;
  }
  if (f.msi_capable) {
    const u8 f_ctl  = (u8)(PciBus::kMsiCtl  & ~3);
    const u8 f_addr = (u8)(PciBus::kMsiAddrLo & ~3);
    const u8 f_data = (u8)(PciBus::kMsiData  & ~3);
    const u8 f_mask = (u8)(PciBus::kMsiMask  & ~3);
    if (off == f_ctl) {
      f.msi_ctl = (u16)(value & 0xFFFF);
    } else if (off == f_addr) {
      f.msi_addr = (f.msi_addr & 0xFFFFFFFF00000000ull) | value;
    } else if (off == f_addr + 4) {
      f.msi_addr = (f.msi_addr & 0xFFFFFFFFull) | ((u64)value << 32);
    } else if (off == f_data) {
      f.msi_data = value & 0xFFFFu;
    } else if (off == f_mask) {
      f.msi_mask = value;
      // Unmasking a vector with pending work delivers it immediately, as the
      // MSI capability requires.
      if ((f.msi_mask & 1u) == 0 && (f.msi_pending & 1u)) {
        f.msi_pending &= ~1u;
        raise_irq(f);
      }
    }
  }
}

u32 PciBus::config_read(u32 addr, int size) const {
  if ((addr & 0x80000000u) == 0) return 0xFFFFFFFFu;
  const u8 bus = (u8)((addr >> 16) & 0xFF);
  const u8 dev = (u8)((addr >> 11) & 0x1F);
  const u8 fn = (u8)((addr >> 8) & 0x07);
  if (bus != 0) return 0xFFFFFFFFu;
  const PciFunction* f = function(dev, fn);
  if (!f) return 0xFFFFFFFFu;
  const u8 off = (u8)(addr & 0xFC);
  u32 dword = config_dword(*f, off);
  const int lane = (int)(addr & 3);
  if (size >= 4) return dword;
  dword >>= 8 * lane;
  if (size == 2) return dword & 0xFFFFu;
  return dword & 0xFFu;
}

void PciBus::config_write(u32 addr, u32 value, int size) {
  if ((addr & 0x80000000u) == 0) return;
  const u8 bus = (u8)((addr >> 16) & 0xFF);
  const u8 dev = (u8)((addr >> 11) & 0x1F);
  const u8 fn = (u8)((addr >> 8) & 0x07);
  if (bus != 0) return;
  PciFunction* f = function(dev, fn);
  if (!f) return;
  const u8 off = (u8)(addr & 0xFC);
  const int lane = (int)(addr & 3);
  if (size < 4) {
    // Byte/word lane: merge into the containing dword.
    const u32 cur = config_dword(*f, off);
    const u32 lanes = (size == 2) ? 0xFFFFu : 0xFFu;
    const u32 mask = lanes << (8 * lane);
    config_write_dword(*f, off,
                       (cur & ~mask) | ((value << (8 * lane)) & mask));
    return;
  }
  // 32-bit (and 64-bit split into two) accesses are dword writes.
  config_write_dword(*f, off, (u32)value);
}

bool PciBus::ecam_read(u64 pa, u64& val, int size) const {
  if (pa < kEcamBase || pa - kEcamBase >= kEcamSize) return false;
  const u64 off = pa - kEcamBase;
  const u8 dev = (u8)((off >> 15) & 0x1F);
  const u8 fn = (u8)((off >> 12) & 0x07);
  const u16 reg = (u16)(off & 0xFFF);
  const PciFunction* f = function(dev, fn);
  if (!f) { val = 0xFFFFFFFFu; return true; }
  if (size == 8) {
    const u32 lo = config_dword(*f, (u8)(reg & 0xFC)) >> (8 * (reg & 3));
    const u32 hi = config_dword(*f, (u8)((reg + 4) & 0xFC));
    val = (u64)lo | ((u64)hi << 32);
    return true;
  }
  const u32 dword = config_dword(*f, (u8)(reg & 0xFC)) >> (8 * (reg & 3));
  if (size == 4) val = dword;
  else if (size == 2) val = dword & 0xFFFFu;
  else val = dword & 0xFFu;
  return true;
}

bool PciBus::ecam_write(u64 pa, u64 val, int size) {
  if (pa < kEcamBase || pa - kEcamBase >= kEcamSize) return false;
  const u64 off = pa - kEcamBase;
  const u8 dev = (u8)((off >> 15) & 0x1F);
  const u8 fn = (u8)((off >> 12) & 0x07);
  const u16 reg = (u16)(off & 0xFFF);
  PciFunction* f = function(dev, fn);
  if (!f) return true;
  if (size == 8) {
    ecam_write(pa, val & 0xFFFFFFFFu, 4);
    ecam_write(pa + 4, (val >> 32) & 0xFFFFFFFFu, 4);
    return true;
  }
  const u8 aligned = (u8)(reg & 0xFC);
  const u32 cur = config_dword(*f, aligned);
  const int lane = (int)(reg & 3);
  const u32 lanes = (size >= 4) ? 0xFFFFFFFFu
                                : (((1u << (8 * size)) - 1u) << (8 * lane));
  const u32 merged =
      (cur & ~lanes) | (((u32)val << (8 * lane)) & lanes);
  config_write_dword(*f, aligned, merged);
  return true;
}

bool PciBus::mmio_read(u64 pa, u64& val, int size) const {
  if (pa < kMmioBase || pa - kMmioBase >= kMmioSize) return false;
  for (const auto& s : funcs_) {
    if ((s.f->command & 0x0002u) == 0) continue;  // memory space disabled
    const int bar = s.f->bar_for(pa);
    if (bar < 0) continue;
    return s.f->bar_read(bar, pa - s.f->bars[bar].base, val, size);
  }
  return false;
}

bool PciBus::mmio_write(u64 pa, u64 val, int size) {
  if (pa < kMmioBase || pa - kMmioBase >= kMmioSize) return false;
  for (auto& s : funcs_) {
    if ((s.f->command & 0x0002u) == 0) continue;
    const int bar = s.f->bar_for(pa);
    if (bar < 0) continue;
    return s.f->bar_write(bar, pa - s.f->bars[bar].base, val, size);
  }
  return false;
}

void PciBus::raise_irq(PciFunction& f) {
  if (f.msi_capable && (f.msi_ctl & 1u)) {
    if (f.msi_mask & 1u) {
      f.msi_pending |= 1u;  // held until the vector is unmasked
      return;
    }
    if (msi_send_) msi_send_(f.msi_addr, f.msi_data);
    return;
  }
  // MSI disabled: use the legacy INTx line the guest programmed.
  if (intx_send_ && f.irq_line != 0xFF) intx_send_(f.irq_line);
}

// ---------------------------------------------------------------------------
// Physical base and defaults (anonymous namespace, internal linkage)
// ---------------------------------------------------------------------------
namespace {

u64 phys_base_for(Isa isa) {
  switch (isa) {
    case Isa::X86_64:
      return 0;  // conventional low PC memory
    case Isa::Arm64:
      return 0x40000000ull;
    case Isa::RiscV64:
      return 0x80000000ull;
  }
  return 0;
}

u64 default_entry_for(Isa isa) {
  switch (isa) {
    case Isa::X86_64:
      return 0x100000ull;  // 1 MiB
    case Isa::Arm64:
      return 0x40000000ull;
    case Isa::RiscV64:
      return 0x80000000ull;
  }
  return 0;
}

u64 default_stack_for(Isa isa, u64 ram_bytes) {
  const u64 top = phys_base_for(isa) + ram_bytes;
  return (top - 16) & ~0xFull;
}

}  // namespace

std::unique_ptr<ICpu> make_cpu(Isa isa) {
  switch (isa) {
    case Isa::X86_64:
      return make_x86_cpu();
    case Isa::Arm64:
      return make_arm64_cpu();
    case Isa::RiscV64:
      return make_riscv_cpu();
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// MMIO device adapters (anonymous namespace)
// ---------------------------------------------------------------------------
namespace {

// Simple MMIO register block: a window with read/write callbacks.
class MmioRegisterBlock {
 public:
  using Handler = std::function<bool(u64 offset, u64& value, int size,
                                     bool is_write)>;
  MmioRegisterBlock(u64 base, u64 size, Handler h)
      : base_(base), size_(size), h_(std::move(h)) {}
  u64 base() const { return base_; }
  u64 size() const { return size_; }
  bool access(u64 offset, u64& value, int size, bool is_write) {
    if (offset >= size_) return false;
    return h_(offset, value, size, is_write);
  }

 private:
  u64 base_;
  u64 size_;
  Handler h_;
};

}  // namespace

// ---------------------------------------------------------------------------
// Guest-IDT exception/interrupt delivery (x86-64 long mode).
// ---------------------------------------------------------------------------
namespace {

// Vectors that push an error code onto the handler stack (Intel SDM Vol 3).
bool idt_has_error(int vec) {
  switch (vec) {
    case 8: case 10: case 11: case 12: case 13: case 14: case 17:
    case 21: case 29: case 30:
      return true;
    default:
      return false;
  }
}

// Deliver `vec` through the guest's own IDT.  A real 16-byte interrupt-gate
// descriptor is read from [IDTR.base + vec*16]; the same-privilege stack frame
// (RIP, CS, RFLAGS, [error code]) is pushed onto the guest stack and RIP is set
// to the handler.  Returns false when long mode is off or no present handler
// gate is loaded, leaving the caller's fallback (halt / legacy) intact.
bool deliver_idt(CpuState& st, Mmu& mmu, int vec, u64 err_code) {
  if (!st.long_mode() || st.idtr.base == 0) return false;
  const u64 slot = (u64)vec * 16ull;
  if (slot + 15ull > (u64)st.idtr.limit) return false;
  const u64 g = st.idtr.base + slot;
  u16 off_lo = 0, sel = 0, off_mid = 0;
  u8 attr_hi = 0;
  u32 off_hi = 0;
  if (!mmu.read_u16(g + 0, off_lo)) return false;
  mmu.read_u16(g + 2, sel);
  mmu.read_u8(g + 5, attr_hi);
  mmu.read_u16(g + 6, off_mid);
  mmu.read_u32(g + 8, off_hi);
  if ((attr_hi & 0x80) == 0) return false;  // gate not present
  const u64 handler = ((u64)off_hi << 32) | ((u64)off_mid << 16) | (u64)off_lo;

  const int rsp_idx = 4;  // x86 reg file: RAX=0,RCX=1,RDX=2,RBX=3,RSP=4
  const u64 rip = st.pc;
  const u64 cs = st.cs.sel ? (u64)st.cs.sel : 0x08ull;
  const u64 rfl = st.rflags();
  const auto pushq = [&](u64 v) {
    st.regs[rsp_idx] -= 8;
    mmu.write_u64(st.regs[rsp_idx], v);
  };
  pushq(rfl);
  pushq(cs);
  pushq(rip);
  if (idt_has_error(vec)) pushq(err_code);
  st.set_interrupts(false);  // IF is masked while the handler runs
  st.pc = handler;
  st.halted = false;
  (void)sel;
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Vm
// ---------------------------------------------------------------------------
Vm::Vm(const VmConfig& cfg)
    : cfg_(cfg),
      mmu_(cfg.ram_bytes, phys_base_for(cfg.isa)),
      vfs_(),
      syscalls_(vfs_, mmu_, cfg.abi) {
  mmu_.set_compression_enabled(cfg.ram_compression);
  mmu_.set_dedup_enabled(cfg.ram_dedup);
  mmu_.set_timing_enabled(cfg.timing_model);
  const u32 n = cfg.num_cpus ? cfg.num_cpus : 1;
  for (u32 i = 0; i < n; ++i) cpus_.push_back(make_cpu(cfg.isa));
  apics_.resize(n);
  for (u32 i = 0; i < n; ++i) apics_[i].set_id(i);
  entry_ = cfg.entry ? cfg.entry : default_entry_for(cfg.isa);
  stack_top_ = cfg.stack_top ? cfg.stack_top
                             : default_stack_for(cfg.isa, cfg.ram_bytes);

  // Create device models.
  block_dev_ = std::make_unique<BlockDevice>(256 * 1024);  // 128 MiB disk
  gpu_dev_ = std::make_unique<GpuDevice>(640, 400, cfg.gpu_vram_bytes);
  net_dev_ = std::make_unique<NetworkDevice>();
  vacc_dev_ = std::make_unique<VaccDevice>();
  vacc_dev_->bind(&mmu_, gpu_dev_.get(), block_dev_.get());

  // Wire up default MMIO regions for x86-64.
  if (cfg.isa == Isa::X86_64) {
    // 0xFEE00000 - 0xFEE01000: local APIC.  A register-compatible model whose
    // timer, IRR/ISR priority, EOI and guest-IDT delivery are genuinely live
    // (see LocalApic and Vm::step).  Replaces the previous ack-only stub.
    mmu_.mmio_register(LocalApic::mmio_base(),
                       LocalApic::mmio_base() + 0x1000ull,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          if (is_write) apics_[current_cpu_].write((u32)off, (u32)val);
          else val = apics_[current_cpu_].read((u32)off);
          return true;
        });
    // 0xFD000000 - 0xFD001000: GT virtual block device
    //   0x00: sector count (ro)  0x08: LBA (rw)
    //   0x10: data port (sector bytes)  0x18: command (wo: 0=read,1=write)
    mmu_.mmio_register(0xFD000000ull, 0xFD001000ull,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          auto& bd = *block_dev_;
          if (off == 0x00 && !is_write) { val = bd.sectors(); return true; }
          if (off == 0x08 && size == 8) {
            if (is_write) { lba_ = val; } else { val = lba_; }
            return true;
          }
          if (off == 0x10 && size == 8) {
            if (is_write) {
              return bd.write(lba_, &val, 1);
            } else {
              return bd.read(lba_, &val, 1);
            }
          }
          if (off == 0x18 && is_write && size == 1) {
            // command: no-op ack
            return true;
          }
          return false;
        });
    // 0x1000000 - 0x1001000: virtio-mmio block (legacy register interface).
    // Writing the QueueNotify doorbell genuinely processes the split
    // virtqueue the guest published in its own memory and services every
    // request against the same BlockDevice the USB back end uses.  When RAM
    // is large enough to overlap the window, MMIO handlers take precedence
    // (same convention as the local APIC page).
    mmu_.mmio_register(VirtioMmioBlock::mmio_base(),
                       VirtioMmioBlock::mmio_base() + 0x1000ull,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          if (off >= VirtioMmioBlock::kCfg) {
            if (is_write) return true;
            virtio_.read_config((u32)off, val, size);
            return true;
          }
          if (size != 4) return false;  // virtio-mmio registers are 32-bit
          if (is_write) {
            virtio_.write_reg((u32)off, (u32)val);
            if (off == VirtioMmioBlock::kQueueNotify)
              virtio_.process(mmu_, *block_dev_);  // doorbell rings
            return true;
          }
          u32 v = 0;
          virtio_.read_reg((u32)off, v);
          val = v;
          return true;
        });
  }

    // 0xFEC00000 - 0xFEC01000: IO APIC.  Routes device IRQ lines 0..23 to
    // the local APIC through the Redirection Table; MMIO via IOREGSEL/IOWIN.
    mmu_.mmio_register(IoApic::mmio_base(),
                       IoApic::mmio_base() + 0x1000ull,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          if (off == 0x00) {  // IOREGSEL
            if (is_write) ioapic_.select((u32)val);
            else val = ioapic_.selected();
            return true;
          }
          if (off == 0x10) {  // IOWIN
            const u32 reg = ioapic_.selected();
            if (is_write) ioapic_.write(reg, (u32)val);
            else val = ioapic_.read(reg);
            return true;
          }
          return false;
        });

    // 0x0040 - 0x0043: 8253/8254 PIT (channel 0 used as system timer, IRQ0).
    mmu_.mmio_register(0x0040ull, 0x0044ull,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          const int ch = (int)off;  // 0..2
          if (off == 3) {
            // control word at 0x43
            if (is_write) {
              const u8 cw = (u8)val;
              const int c = (cw >> 6) & 3;
              if (c < 3) {
                pit_access_[c] = (cw >> 4) & 3;
                pit_mode_[c] = (cw >> 1) & 7;
                if (pit_access_[c] == 0) { pit_latched_[c] = true; pit_latch_[c] = (u8)(pit_count_[c] & 0xFF); }
              }
            }
            return true;
          }
          if (ch < 0 || ch > 2) return false;
          if (is_write) {
            if (pit_access_[ch] == 1) { pit_reload_[ch] = (u16)val; pit_count_[ch] = pit_reload_[ch]; }
            else if (pit_access_[ch] == 2) { pit_reload_[ch] = (u16)((pit_reload_[ch] & 0x00FF) | ((val & 0xFF) << 8)); pit_count_[ch] = pit_reload_[ch]; }
            else { // lobyte+hibyte
              static u8 pit_lo[3] = {0,0,0};
              if (!pit_latched_[ch]) { pit_lo[ch] = (u8)val; pit_latched_[ch] = true; }
              else { pit_reload_[ch] = (u16)(pit_lo[ch] | ((val & 0xFF) << 8)); pit_count_[ch] = pit_reload_[ch]; pit_latched_[ch] = false; }
            }
          } else {
            if (pit_latched_[ch]) { val = pit_latch_[ch]; pit_latched_[ch] = false; }
            else { val = pit_count_[ch] & 0xFF; pit_latched_[ch] = (pit_access_[ch] == 3); if (pit_latched_[ch]) pit_latch_[ch] = (u8)((pit_count_[ch] >> 8) & 0xFF); }
          }
          return true;
        });

    // 0x03F8 - 0x03FF: 16550 UART (COM1).
    mmu_.mmio_register(0x03F8ull, 0x0400ull,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          switch (off) {
            case 0: // RBR/THR
              if (is_write) {
                serial_thr_ = (u8)val;
                serial_lsr_ &= ~0x20u; // THRE cleared briefly
                serial_lsr_ |= 0x20u;  // instantly ready again
                serial_lsr_ |= 0x40u;
                if (serial_ier_ & 0x02) ioapic_.pulse_irq(4);
                return true;
              } else {
                if (serial_dlab_) { val = serial_dll_; return true; }
                if (!serial_rx_.empty()) { val = serial_rx_.front(); serial_rx_.erase(serial_rx_.begin()); if (serial_rx_.empty()) serial_lsr_ &= ~0x01u; return true; }
                val = 0;
                return true;
              }
            case 1: // IER / DLL
              if (is_write) {
                if (serial_dlab_) serial_dlm_ = (u8)val; else serial_ier_ = (u8)val;
              } else {
                if (serial_dlab_) val = serial_dlm_; else val = serial_ier_;
              }
              return true;
            case 2: // IIR / FCR
              if (is_write) return true;
              val = serial_iir_;
              return true;
            case 3: // LCR
              if (is_write) { serial_lcr_ = (u8)val; serial_dlab_ = (serial_lcr_ & 0x80) != 0; }
              else val = serial_lcr_;
              return true;
            case 4: // MCR
              if (is_write) serial_mcr_ = (u8)val; else val = serial_mcr_;
              return true;
            case 5: // LSR
              if (is_write) return true;
              val = serial_lsr_ | 0x60u;
              return true;
            case 6: // MSR
              if (is_write) return true;
              val = 0xB0; // CTS/DSR/RI/CD all set
              return true;
            case 7: // SCR
              if (is_write) serial_thr_ = (u8)val; else val = serial_thr_;
              return true;
            default: return false;
          }
        });

    // 0x0060 / 0x0064: 8042 keyboard controller.
    mmu_.mmio_register(0x0060ull, 0x0061ull,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          if (is_write) { if (!kbd_queue_.empty()) kbd_queue_.erase(kbd_queue_.begin()); return true; }
          if (!kbd_queue_.empty()) { val = kbd_queue_.front(); }
          else val = 0;
          return true;
        });
    mmu_.mmio_register(0x0064ull, 0x0065ull,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          if (is_write) return true; // command
          val = kbd_status_;
          return true;
        });

    // 0xFED00000 - 0xFED01000: HPET.
    mmu_.mmio_register(0xFED00000ull, 0xFED01000ull,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          if (off == 0x010) { // general configuration
            if (is_write) { hpet_config_ = val; hpet_enabled_ = (val & 1) != 0; }
            else val = hpet_config_;
            return true;
          }
          if (off == 0x0F0) { // main counter
            if (is_write) hpet_counter_ = val; else val = hpet_counter_;
            return true;
          }
          if (off == 0x000) { // capabilities/ID
            if (is_write) return true;
            val = (1ull << 32) | (hpet_period_ & 0xFFFFFFFFull); // 1 timer, period
            return true;
          }
          return true;
        });
  // A real virtual GPU: a register file for mode/scanout/command-ring/cursor
  // plus a byte-addressable VRAM aperture the guest reads and writes like real
  // video memory.  The guest sets the mode, writes command packets into VRAM,
  // rings the doorbell and the device executes them; the scanout engine reads
  // the front buffer back out of VRAM for display.
  //   registers (0x00-0xFF):
  //     0x00 magic(ro) 0x04 version(ro) 0x08 vram_size(ro)
  //     0x0C mode_w 0x10 mode_h 0x14 bpp 0x18 stride 0x1C fb_offset
  //     0x20 cmd_tail(rw) 0x24 cmd_head(ro) 0x28 doorbell(wo) 0x2C status(ro)
  //     0x30 cursor_x 0x34 cursor_y 0x38 cursor_color 0x3C cursor_enable
  //   0x1000 + : VRAM aperture (rw, vram_size bytes)
  {
    // Shared register/VRAM window: used verbatim by the 0xFF000000 legacy
    // alias and by the GpuPciFunction BAR0.
    const u64 vram = (u64)gpu_dev_->vram_size();
    mmu_.mmio_register(0xFF000000ull, 0xFF000000ull + 0x1000ull + vram,
        [this](u64 off, u64& val, int size, bool is_write) -> bool {
          if (off >= 0x1000) {
            // VRAM aperture: the guest's window into real video memory.
            if (is_write) {
              if (gpu_dev_->vram_write(off - 0x1000, val, size)) {
                ++gpu_mmio_writes_;
                return true;
              }
              return false;
            }
            return gpu_dev_->vram_read(off - 0x1000, val, size);
          }
          if (is_write) return gpu_dev_->mmio_write(off, val, size);
          return gpu_dev_->mmio_read(off, val, size);
        });
  }

  // 0xFE000000 - 0xFE001000: GT virtual accelerator ("macro-op" engine).
  // The guest writes op arguments then the op code; the host performs the whole
  // operation (tensor math, hashing, cipher, DMA) in one shot.
  mmu_.mmio_register(VaccDevice::kMmioBase, VaccDevice::kMmioBase + 0x1000ull,
      [this](u64 off, u64& val, int size, bool is_write) -> bool {
        return vacc_dev_->access(off, val, size, is_write);
      });

  // A real chipset: PCI config space, BAR aperture, MSI -> LAPIC, INTx ->
  // IO APIC, and a port-I/O bus for the legacy devices.
  wire_pci();
  wire_io_callbacks();
}

// Build the PCI topology.  Addresses are the firmware-assigned defaults; a
// guest can relocate every BAR through config space and the bus follows.
void Vm::wire_pci() {
  if (cfg_.isa != Isa::X86_64) return;

  pci_.add(0, 0, std::make_unique<HostBridgePciFunction>());

  auto vacc = std::make_unique<VaccPciFunction>(*vacc_dev_);
  vacc->command = 0x0000;  // memory space and bus master off until the OS says so
  pci_.add(4, 0, std::move(vacc));

  auto gpu = std::make_unique<GpuPciFunction>(*gpu_dev_, GpuPciFunction::kVramBase);
  gpu->command = 0x0000;
  pci_.add(5, 0, std::move(gpu));

  auto blk = std::make_unique<VirtioPciFunction>(virtio_, mmu_, *block_dev_);
  blk->command = 0x0000;
  pci_.add(6, 0, std::move(blk));

  // Message-signalled interrupts are ordinary memory writes to the local
  // APIC's MSI window: bits 19:12 of the address select the destination APIC,
  // the low byte of the data is the vector.
  pci_.set_msi_sender([this](u64 addr, u32 data) {
    const std::size_t dest = (std::size_t)((addr >> 12) & 0xFF);
    const u32 vec = data & 0xFFu;
    if (apics_.empty()) return;
    LocalApic& target = apics_[dest < apics_.size() ? dest : 0];
    target.submit(vec);
  });
  // INTx falls back to the IO APIC redirection table, exactly as a physical
  // card asserts its interrupt pin.
  pci_.set_intx_sender([this](int line) { ioapic_.pulse_irq(line); });

  // ECAM: one 4 KiB configuration page per function.
  mmu_.mmio_register(PciBus::kEcamBase, PciBus::kEcamBase + PciBus::kEcamSize,
      [this](u64 off, u64& val, int size, bool is_write) -> bool {
        const u64 pa = PciBus::kEcamBase + off;
        return is_write ? pci_.ecam_write(pa, val, size)
                        : pci_.ecam_read(pa, val, size);
      });
  // The MMIO aperture is resolved against the live BARs on every access, so a
  // BAR the guest programs at runtime takes effect immediately.
  mmu_.mmio_register(PciBus::kMmioBase, PciBus::kMmioBase + PciBus::kMmioSize,
      [this](u64 off, u64& val, int size, bool is_write) -> bool {
        const u64 pa = PciBus::kMmioBase + off;
        return is_write ? pci_.mmio_write(pa, val, size)
                        : pci_.mmio_read(pa, val, size);
      });
}

void Vm::wire_io_callbacks() {
  if (cfg_.isa != Isa::X86_64) return;
  for (auto& cpu : cpus_) {
    cpu->set_io_callbacks(
        [this](u16 port, int width) { return port_in(port, width); },
        [this](u16 port, u64 value, int width) {
          port_out(port, value, width);
        });
  }
}

void Vm::serial_putc(u8 ch) {
  serial_log_.push_back((char)ch);
  // Keep a runaway guest from growing the host log without bound.
  if (serial_log_.size() > (1u << 20)) serial_log_.erase(0, 1u << 20);
}

u32 Vm::port_in(u16 port, int width) {
  // PCI configuration mechanism #1: 0xCF8 selects, 0xCFC..0xCFF returns data.
  if (port >= 0xCF8 && port <= 0xCFF) {
    if (port == 0xCF8) {
      return (width >= 4) ? pci_config_addr_ : 0;
    }
    const u32 addr = pci_config_addr_ | (u32)((port - 0xCFC) & 3);
    return pci_.config_read(addr, width);
  }
  if (port >= 0x3F8 && port <= 0x3FF) {
    const u16 off = (u16)(port - 0x3F8);
    if (off == 0) {  // RBR / DLL
      if (serial_dlab_) return serial_dll_;
      if (!serial_rx_.empty()) {
        const u8 v = serial_rx_.front();
        serial_rx_.erase(serial_rx_.begin());
        if (serial_rx_.empty()) serial_lsr_ &= (u8)~0x01u;
        return v;
      }
      return 0;
    }
    if (off == 1) return serial_dlab_ ? serial_dlm_ : serial_ier_;
    if (off == 2) return serial_iir_;
    if (off == 3) return serial_lcr_;
    if (off == 4) return serial_mcr_;
    if (off == 5) return (u32)(serial_lsr_ | 0x60u);
    if (off == 6) return 0xB0u;
    return serial_thr_;
  }
  if (port == 0x61) {
    // TIMER2 output, toggling with each retired instruction as a cheap GRUB
    // early-boot timeout; the PIT status nibble the keyboard cares about is 0.
    const u64 inst = cpus_.empty() ? 0 : cpus_.front()->state().instret;
    return (u32)((inst & 1u) ? 0x20u : 0u);
  }
  if (port == 0x64) return kbd_status_;
  if (port == 0x60) {
    if (!kbd_queue_.empty()) {
      const u8 v = kbd_queue_.front();
      kbd_queue_.erase(kbd_queue_.begin());
      return v;
    }
    return 0;
  }
  if (port == 0x80) return (u32)echo_80_;  // legacy POST-loop echo
  return 0;
}

void Vm::port_out(u16 port, u64 value, int width) {
  if (port >= 0xCF8 && port <= 0xCFF) {
    if (port == 0xCF8) {
      pci_config_addr_ = (u32)value;
      return;
    }
    const u32 addr = pci_config_addr_ | (u32)((port - 0xCFC) & 3);
    pci_.config_write(addr, (u32)value, width);
    return;
  }
  if (port >= 0x3F8 && port <= 0x3FF) {
    const u16 off = (u16)(port - 0x3F8);
    const u8 byte = (u8)value;
    switch (off) {
      case 0:  // THR / DLL
        if (serial_dlab_) { serial_dll_ = byte; return; }
        serial_thr_ = byte;
        serial_putc(byte);
        serial_lsr_ |= 0x60u;  // THRE + TEMT
        if (serial_ier_ & 0x02) {
          serial_iir_ = 0x02;  // transmitter empty interrupt
          ioapic_.pulse_irq(4);
        }
        return;
      case 1:  // IER / DLM
        if (serial_dlab_) serial_dlm_ = byte;
        else serial_ier_ = byte;
        return;
      case 3:  // LCR
        serial_lcr_ = byte;
        serial_dlab_ = (byte & 0x80) != 0;
        return;
      case 4: serial_mcr_ = byte; return;
      default: return;
    }
  }
  if (port >= 0x40 && port <= 0x43) {
    const u16 off = (u16)(port - 0x40);
    if (off == 3) {
      const u8 cw = (u8)value;
      const int c = (cw >> 6) & 3;
      if (c < 3) {
        pit_access_[c] = (u8)((cw >> 4) & 3);
        pit_mode_[c] = (u8)((cw >> 1) & 7);
        pit_port_half_[c] = false;
      }
      return;
    }
    const int ch = (int)off;
    if (ch < 0 || ch > 2) return;
    if (pit_access_[ch] == 2) {
      pit_reload_[ch] = (u16)((pit_reload_[ch] & 0x00FF) | ((value & 0xFF) << 8));
      pit_count_[ch] = pit_reload_[ch];
    } else if (pit_access_[ch] == 3) {
      if (!pit_port_half_[ch]) {
        pit_port_lo_[ch] = (u8)value;
        pit_port_half_[ch] = true;
      } else {
        pit_reload_[ch] = (u16)(pit_port_lo_[ch] | ((value & 0xFF) << 8));
        pit_count_[ch] = pit_reload_[ch];
        pit_port_half_[ch] = false;
      }
    } else {
      pit_reload_[ch] = (u16)value;
      pit_count_[ch] = pit_reload_[ch];
    }
    return;
  }
  if (port == 0x61) return;       // PIT gate / speaker
  if (port == 0x64) return;       // 8042 command
  if (port == 0x60) {             // 8042 data
    if (!kbd_queue_.empty()) kbd_queue_.erase(kbd_queue_.begin());
    return;
  }
  if (port == 0x80) { echo_80_ = (u8)value; return; }  // POST diagnostic port
}

bool Vm::load(const void* data, std::size_t n, u64 addr) {
  if (!data && n != 0) return false;
  return mmu_.write(addr, data, n);
}

VmPowerStats Vm::power_stats() const {
  VmPowerStats p;
  p.instructions = cpu_state().steps;
  p.mem_read_bytes = mmu_.mem_read_bytes();
  p.mem_write_bytes = mmu_.mem_write_bytes();
  p.committed_bytes = mmu_.committed_bytes();
  p.resident_pages = mmu_.resident_pages();
  p.compressed_pages = mmu_.compressed_pages();
  p.vacc_cycles = vacc_dev_ ? vacc_dev_->cycles() : 0;

  // Order-of-magnitude energy constants (pJ per unit), chosen to reflect a
  // modern low-power core + LPDDR-class memory.  These are a model, not a
  // measurement; the relative scaling is what matters.
  constexpr double kEjInstr = 120e-12;    // J per retired instruction
  constexpr double kEjMemByte = 4e-12;    // J per byte of DRAM traffic
  constexpr double kEjAccel = 40e-12;     // J per accelerator work unit
  // DRAM refresh+leakage: ~0.8 nW per committed byte at idle (LPDDR4-class).
  constexpr double kRefreshPerByte = 0.8e-9;

  p.energy_joules =
      (double)p.instructions * kEjInstr +
      (double)(p.mem_read_bytes + p.mem_write_bytes) * kEjMemByte +
      (double)p.vacc_cycles * kEjAccel;
  p.refresh_power_w = (double)p.committed_bytes * kRefreshPerByte;
  return p;
}

Vm::TimingStats Vm::timing_stats() const {
  TimingStats t;
  t.sim_cycles = mmu_.sim_cycles();
  t.l1_hits = mmu_.l1_hits();
  t.l1_misses = mmu_.l1_misses();
  t.instructions = cpu_state().steps;
  t.ipc = t.sim_cycles ? (double)t.instructions / (double)t.sim_cycles : 0.0;
  return t;
}

bool Vm::load(const std::vector<u8>& image) {
  return load(image.data(), image.size(), entry_);
}

bool Vm::load_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::vector<u8> image((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  if (image.empty()) return false;
  return load(image);
}

bool Vm::load_raw_kernel(const std::string& path, u64 link_addr,
                         bool enable_paging) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return false;
  std::streamsize fsize = in.tellg();
  in.seekg(0, std::ios::beg);
  std::vector<u8> image((std::size_t)fsize);
  if (!in.read(reinterpret_cast<char*>(image.data()), fsize)) return false;

  // Detect bzImage magic (0xAA55 at offset 0x1FE of the boot sector).
  bool is_bz = false;
  u64 setup_sects = 1;
  u64 kernel_offset = 0x10000;  // default: start of protected-mode kernel
  if (fsize > 0x202 && image[0x1FE] == 0x55 && image[0x1FF] == 0xAA) {
    is_bz = true;
    if (fsize > 0x1F1) setup_sects = (u64)image[0x1F1];
    kernel_offset = (setup_sects + 1) * 512;  // boot sector + setup
  }

  const u64 load_addr = link_addr ? link_addr : 0x100000ull;
  const u64 kernel_entry = load_addr + kernel_offset;
  if (!mmu_.write(kernel_entry, image.data() + kernel_offset,
                  (std::size_t)(fsize - kernel_offset)))
    return false;

  entry_ = kernel_entry;

  if (enable_paging) {
    // Minimal identity page table: map the first 2 MiB (kernel + low mem)
    // with a single 2 MiB PDE, then a 4-level page table structure.
    const u64 root = mmu_.alloc_page();  // PML4
    const u64 pdp  = mmu_.alloc_page();  // PDPTE
    const u64 pd   = mmu_.alloc_page();  // PDE (2 MiB leaf)
    if (!root || !pdp || !pd) return false;

    // PML4[0] -> PDP, present+writable
    if (!mmu_.write_phys_u64(root, ((pdp >> 12) << 10) | 3)) return false;
    // PDP[0] -> PD, present+writable+1GiB flag cleared (table pointer)
    if (!mmu_.write_phys_u64(pdp, ((pd >> 12) << 10) | 3)) return false;
    // PD[0] -> 2 MiB identity page, present+writable+exec+page-size
    const u64 pde_flags = 0x83;  // P | W | PS
    if (!mmu_.write_phys_u64(pd,
                             (((0x00000000ull >> 12) << 10) | pde_flags)))
      return false;

    mmu_.set_cr3(root);  // sync cr3_ mirror
  }

  return true;
}

void Vm::boot() {
  if (cpus_.empty() || !cpus_.front()) return;
  if (cfg_.isa == Isa::X86_64) {
    acpi_.build(0x000E0000ull, 0x000E0040ull, 0x000E4000ull, 0x000E3000ull,
                LocalApic::mmio_base(), (u32)cpus_.size(), IoApic::mmio_base());
    acpi_.install(mmu_);
  }
  for (auto& c : cpus_) c->reset(entry_, stack_top_);
  // EFI application handoff: reset zeroes the register file, so load the
  // EFIAPI entry arguments after it.  RCX = ImageHandle, RDX = SystemTable.
  if (efi_handoff_) {
    CpuState& st = cpus_.front()->state();
    // A real EFI application is entered already in IA32e (64-bit, paging) mode;
    // the firmware, not the image, establishes it.  Program CR/EFER/CR3 and the
    // identity map, then re-point RIP/RSP at the relocated entry.
    if (real_efi_handoff_) {
      firmware_.enter_long_mode(mmu_, st);
      st.pc = entry_;
      st.regs[4] = stack_top_;  // RSP
    }
    st.regs[1] = firmware_.image_handle();  // RCX
    st.regs[2] = firmware_.system_table();  // RDX
    efi_handoff_ = false;
    real_efi_handoff_ = false;
  }
}

bool Vm::load_real_efi_app(const std::vector<u8>& file) {
  firmware_.set_real_mode(true);  // load_image then builds the stub tables
  const u64 entry = firmware_.load_image(mmu_, file);
  if (!entry) return false;
  entry_ = entry;
  // Enter the image on a fresh, 16-byte aligned stack just below RAM top.
  stack_top_ = (mmu_.ram_size() - 16) & ~0xFull;
  efi_handoff_ = true;
  real_efi_handoff_ = true;
  return true;
}

bool Vm::load_efi_app(const std::vector<u8>& file) {
  const u64 entry = firmware_.load_image(mmu_, file);
  if (!entry) return false;
  entry_ = entry;
  // Enter the image on a fresh, 16-byte aligned stack just below RAM top.
  stack_top_ = (mmu_.ram_size() - 16) & ~0xFull;
  efi_handoff_ = true;
  return true;
}

void Vm::reboot() {
  if (cpus_.empty() || !cpus_.front()) return;
  syscalls_.reset();
  for (auto& c : cpus_) c->reset(entry_, stack_top_);
}

StepResult Vm::step() {
  if (cpus_.empty() || !cpus_.front()) {
    StepResult r;
    r.trap = Trap::Halt;
    return r;
  }

  // x86-64: advance the local APIC timer and deliver any pending vector
  // through the guest's own IDT, gated by RFLAGS.IF, TPR priority and the
  // APIC enable bit -- a real interrupt -> guest-handler handoff (EOI retires
  // it).  Runs before the next instruction retires, matching hardware.
  if (cfg_.isa == Isa::X86_64) {
    for (std::size_t i = 0; i < apics_.size(); ++i) apics_[i].tick();
    ioapic_.deliver_to(apics_[0]);
    // PIT channel 0 countdown -> IRQ0
    if (pit_count_[0] > 0) {
      --pit_count_[0];
      if (pit_count_[0] == 0) {
        pit_count_[0] = pit_reload_[0] ? pit_reload_[0] : 0xFFFF;
        ioapic_.pulse_irq(0);
        if (!(ioapic_.read(0x10) & (1u << 16))) {} // ensure routed
      }
    }
    if (hpet_enabled_) ++hpet_counter_;
    current_cpu_ = 0;
    CpuState& cst = cpus_.front()->state();
    if (cst.interrupts_enabled() && apics_[0].enabled()) {
      const int avec = apics_[0].ack();
      if (avec >= 0) {
        cst.last_rip = cst.pc;
        if (deliver_idt(cst, mmu_, avec, 0)) {
          ++cst.steps;
          StepResult r;
          r.trap = Trap::Interrupt;
          r.fault_cause = (u64)avec;
          r.fault_addr = cst.pc;
          return r;
        }
        apics_[0].cancel(avec);  // no guest handler gate: keep it pending
      }
    }
  }

  // Deliver pending exception or IRQ before executing the next instruction.
  int vec = pic_.pop();
  if (vec >= 0) {
    CpuState& st = cpus_.front()->state();
    st.last_rip = st.pc;
    if ((u64)vec < pic_.idt.size() && pic_.idt[(std::size_t)vec] != 0) {
      st.pc = pic_.idt[(std::size_t)vec];
    } else {
      st.pc = entry_;  // fallback: reboot entry
    }
    st.steps++;
    StepResult r;
    r.trap = Trap::Interrupt;
    r.fault_cause = (u64)vec;
    r.fault_addr = st.pc;
    return r;
  }

  pic_.timer_tick();

  StepResult r = cpus_.front()->step(mmu_, syscalls_);
  CpuState& st = cpus_.front()->state();

  // EFI boot-service call: the guest rang the vmcall firmware trap.  Dispatch
  // the selected service against the guest's own page tables and hand the
  // EFI_STATUS back in RAX (any output value in RDX), then resume execution.
  if (r.trap == Trap::Firmware && cfg_.isa == Isa::X86_64) {
    u64* rg = st.regs;
    if (firmware_.real_mode()) {
      // Genuine EFI call: the BootServices stub left (class<<12)|index in RAX
      // and arguments in the Microsoft x64 ABI registers.  Dispatch, write the
      // EFI_STATUS back in RAX, and resume on the stub's `ret`.
      const auto& trace = firmware_.efi_trace();
      firmware_.service_real(mmu_, st);
      const u64 sel = trace.empty() ? 0 : trace.back().selector;
      r.syscall_nr = sel;
      r.syscall_ret = (i64)st.regs[0];
    } else {
      const auto res = firmware_.service(mmu_, rg[0], rg[1], rg[2], rg[8], rg[9]);
      rg[0] = res.status;
      rg[2] = res.out;
      r.syscall_nr = rg[1];  // service selector, for diagnostics
      r.syscall_ret = (i64)res.status;
    }
    r.handled = true;
    // ExitBootServices ends firmware services, not the EFI application.  A
    // loader commonly continues into its kernel entry immediately afterward.
    if (firmware_.exit_image_requested() && !st.exited) {
      st.halted = true;
      st.exited = true;
      st.exit_code = 0;
    }
    if (firmware_.reset_requested() && !st.exited) {
      // Guest called ResetSystem: it has run to completion (e.g. GRUB after it
      // found no boot medium).  Treat the reset request as a clean exit.
      st.halted = true;
      st.exited = true;
      st.exit_code = 0;
    }
    return r;
  }

  // Synchronous CPU exceptions vector through the guest's own IDT when long
  // mode has a handler loaded; otherwise the fault halts the guest as before.
  if (st.halted && (r.trap == Trap::PageFault ||
                    r.trap == Trap::IllegalInstruction)) {
    const int vec = (r.trap == Trap::PageFault) ? 14 : 6;
    u64 err = 0;
    if (r.trap == Trap::PageFault) {
      st.cr2 = r.fault_addr;   // #PF records the faulting linear address
      err = r.fault_cause;     // page-fault error code from the walker
    }
    if (deliver_idt(st, mmu_, vec, err)) {
      ++st.steps;
      return r;
    }
  }

  // Handle explicit RIP overrides (sysret, iret, far jump/call).
  if (r.rip_override) {
    st.pc = r.next_rip;
    r.rip_override = false;
  }

  if (syscalls_.exit_requested() && !st.exited) {
    st.exited = true;
    st.halted = true;
    st.exit_code = syscalls_.exit_code();
  }
  // Process pending IPIs (INIT/SIPI) generated by APIC ICR writes.
  if (cfg_.isa == Isa::X86_64) {
    for (std::size_t a = 0; a < apics_.size(); ++a) {
      for (const auto& ipi : apics_[a].pending_ipis()) {
        // Find target APIC by ID.
        int target = -1;
        for (std::size_t t = 0; t < apics_.size(); ++t) {
          if (apics_[t].id() == ipi.target_apic_id) { target = (int)t; break; }
        }
        if (target < 0) continue;
        if (ipi.delivery == 5) {  // INIT
          // Reset the target CPU to real mode.
          auto& st = cpus_[target]->state();
          st.halted = false;
          st.exited = false;
          st.pc = 0;
          st.cr0 = 0;
          st.efer = 0;
          st.rflags(0x0002);
          st.cs = {0, 0, 0xFFFF, 0x0A};
          st.ds = {0, 0, 0xFFFF, 0x02};
          st.es = {0, 0, 0xFFFF, 0x02};
          st.ss = {0, 0, 0xFFFF, 0x02};
          st.fs = {0, 0, 0xFFFF, 0};
          st.gs = {0, 0, 0xFFFF, 0};
          for (int r = 0; r < 32; ++r) st.regs[r] = 0;
        } else if (ipi.delivery == 6) {  // SIPI (Startup)
          auto& st = cpus_[target]->state();
          u64 rip = (u64)ipi.vector * 0x1000ull;
          st.pc = rip;
          st.halted = false;
          st.exited = false;
          // Real mode: CS = vector << 8, IP = 0 (linear = CS_base = vector*0x1000)
          st.cs.sel = (u16)(ipi.vector << 8);
          st.cs.base = rip;
          st.cs.limit = 0xFFFF;
          st.cs.type = 0x0A;
          st.ds = {0, 0, 0xFFFF, 0x02};
          st.es = {0, 0, 0xFFFF, 0x02};
          st.ss = {0, 0, 0xFFFF, 0x02};
          st.fs = {0, 0, 0xFFFF, 0};
          st.gs = {0, 0, 0xFFFF, 0};
          st.cr0 = 0;
          st.efer = 0;
          st.rflags(0x0002);
        }
      }
      apics_[a].clear_pending_ipis();
    }
  }
  for (std::size_t i = 1; i < cpus_.size(); ++i) {
    if (!cpus_[i]) continue;
    current_cpu_ = i;
    StepResult sr = cpus_[i]->step(mmu_, syscalls_);
    CpuState& sst = cpus_[i]->state();
    if (sr.rip_override) { sst.pc = sr.next_rip; sr.rip_override = false; }
    if (sst.exited || sst.halted) {
      // propagate guest halt from any core
      if (!st.exited) { st.exited = sst.exited; st.halted = sst.halted; st.exit_code = sst.exit_code; }
    }
  }
  return r;
}

// ---------------------------------------------------------------------------
VmRunResult Vm::run(u64 max_steps) {
  VmRunResult out;
  if (cpus_.empty() || !cpus_.front()) return out;

  // max_steps == 0 means "run to halt", with a safety cap so a runaway guest
  // cannot pin a host thread forever.
  const u64 cap = max_steps ? max_steps : 100000000ull;
  u64 executed = 0;
  while (executed < cap) {
    const CpuState& st = cpus_.front()->state();
    if (st.halted || st.exited) break;
    if (!break_log_rips_.empty() && break_log_.size() < 65536) {
      for (const u64 addr : break_log_rips_) {
        if (st.pc != addr) continue;
        BreakLogRec rec;
        rec.rip = st.pc;
        for (int r = 0; r < 16; ++r) rec.regs[r] = st.regs[r];
        rec.rflags = st.rflags();
        break_log_.push_back(rec);
        break;
      }
    }
    if (!break_rips_.empty()) {
      for (std::size_t i = 0; i < break_rips_.size(); ++i) {
        if (st.pc != break_rips_[i]) continue;
        ++break_rips_hits_[i];
        if (break_rips_skip_[i]) {
          --break_rips_skip_[i];  // consumed a warm-up hit
          continue;
        }
        break_hit_ = true;
        break_hit_rip_ = st.pc;
        const_cast<CpuState&>(st).halted = true;
        break;
      }
      if (break_hit_) break;
    }
    if (instruction_trace_enabled_) {
      // Instruction tracing performs an additional guest-memory read per
      // retired instruction, so keep the hot run path clear unless requested.
      ITraceRec rec;
      rec.pc = st.pc;
      rec.rax = st.regs[0]; rec.rbx = st.regs[3];
      rec.rdx = st.regs[2]; rec.rsp = st.regs[4];
      std::memset(rec.bytes, 0, sizeof rec.bytes);
      mmu_.read(st.pc, rec.bytes, sizeof rec.bytes);
      itrace_ring_[(std::size_t)itrace_i_] = rec;
      itrace_i_ = (itrace_i_ + 1) % kItraceN;
      if (itrace_fill_ < kItraceN) {
        ++itrace_fill_;
        itrace_n_ = itrace_fill_;
      }
    }
    const StepResult r = step();
    out.last_trap = r.trap;
    ++executed;
    // Periodically reclaim idle guest-RAM pages when memory overcommit is on,
    // so a large ram_bytes keeps a small host footprint during long runs.
    if (mmu_.compression_enabled() && (executed & 0xFFFFFu) == 0) {
      mmu_.compress_idle_pages();
    }
    // Cross-VM dedup: fold Raw pages into the shared store so identical pages
    // across VMs collapse to one backing allocation.  Copy-on-write keeps it safe.
    if (mmu_.dedup_enabled() && (executed & 0xFFFFFu) == 0) {
      mmu_.dedup_idle_pages();
    }
    if (mmu_.watch_write_hit()) {
      // A guest store touched the watched byte: stop before the next
      // instruction retires so the tool can inspect who wrote it.
      const_cast<CpuState&>(cpus_.front()->state()).halted = true;
      break_hit_ = true;
      break_hit_rip_ = cpus_.front()->state().pc;
      break;
    }
  }

  const CpuState& st = cpus_.front()->state();
  out.exited = st.exited;
  out.halted = st.halted;
  out.exit_code = st.exit_code;
  out.steps = st.steps;
  out.console = vfs_.console();
  return out;
}

// ---------------------------------------------------------------------------
int Hypervisor::create_vm(const VmConfig& cfg) {
  vms_.push_back(std::make_unique<Vm>(cfg));
  return (int)vms_.size() - 1;
}

Vm& Hypervisor::vm(int index) { return *vms_[(size_t)index]; }

const Vm& Hypervisor::vm(int index) const { return *vms_[(size_t)index]; }

void Hypervisor::run_round_robin(u64 steps_each) {
  if (vms_.empty()) return;
  const u64 slice = steps_each ? steps_each : 1000;
  for (size_t i = 0; i < vms_.size(); ++i) {
    const size_t idx = (cursor_ + i) % vms_.size();
    Vm& v = *vms_[idx];
    const CpuState& st = v.cpu_state();
    if (st.halted || st.exited) continue;
    v.run(slice);
  }
  cursor_ = (cursor_ + 1) % vms_.size();
}

// AcpiTables implementation
AcpiTables::AcpiTables() {}

u8 AcpiTables::checksum(const u8* data, std::size_t n) {
  u8 sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum = (u8)(sum + data[i]);
  return (u8)(0 - sum);  // two's complement to make total 0
}

void AcpiTables::write_header(std::vector<u8>& out, const char sig[8],
                               u32 len, const char oem_id[6],
                               const char oem_table_id[8]) {
  // Generic ACPI table header (36 bytes)
  for (int i = 0; i < 4; ++i) out.push_back((u8)sig[i]);
  // length
  for (int i = 0; i < 4; ++i) out.push_back((u8)((len >> (i * 8)) & 0xFF));
  // revision
  out.push_back(2);
  // checksum placeholder
  out.push_back(0);
  // OEMID 6
  for (int i = 0; i < 6; ++i) out.push_back((u8)oem_id[i]);
  // OEM table id 8
  for (int i = 0; i < 8; ++i) out.push_back((u8)oem_table_id[i]);
  // OEM revision
  for (int i = 0; i < 4; ++i) out.push_back(0);
  // creator id
  out.push_back('G'); out.push_back('T'); out.push_back(0); out.push_back(0);
  // creator revision
  for (int i = 0; i < 4; ++i) out.push_back(0);
}

void AcpiTables::build(u64 rsdp_addr, u64 xsdt_addr, u64 facs_addr,
                       u64 dsdt_addr, u64 local_apic_addr, u32 num_cpus,
                       u64 ioapic_addr) {
  rsdp_addr_ = rsdp_addr;
  xsdt_addr_ = xsdt_addr;
  facs_addr_ = facs_addr;
  dsdt_addr_ = dsdt_addr;
  local_apic_addr_ = local_apic_addr;
  ioapic_addr_ = ioapic_addr;
  num_cpus_ = num_cpus;

  // FACS (64 bytes)
  facs_.assign(64, 0);
  facs_[0] = 'F'; facs_[1] = 'A'; facs_[2] = 'C'; facs_[3] = 'S';
  // length at offset 4
  u32 flen = 64;
  for (int i = 0; i < 4; ++i) facs_[4 + i] = (u8)((flen >> (i * 8)) & 0xFF);

  // DSDT: header only + empty AML
  dsdt_.clear();
  // header 36 bytes, then no AML. length = 36
  const char* dsig = "DSDT";
  char oem[6] = {'G', 'T', ' ', ' ', ' ', ' '};
  char tid[8] = {'G', 'T', 'D', 'S', 'D', 'T', ' ', ' '};
  write_header(dsdt_, dsig, 36, oem, tid);
  // fix signature (write_header uses first 4 of sig param as 4-byte sig)
  dsdt_[0] = 'D'; dsdt_[1] = 'S'; dsdt_[2] = 'D'; dsdt_[3] = 'T';
  // checksum
  dsdt_[9] = checksum(dsdt_.data(), dsdt_.size());

  // FADT (244 bytes ACPI 2.0)
  fadt_.assign(244, 0);
  const char* fsig = "FACP";
  char foem[6] = {'G', 'T', ' ', ' ', ' ', ' '};
  char ftid[8] = {'G', 'T', 'F', 'A', 'D', 'T', ' ', ' '};
  // Build header with length 244
  std::vector<u8> hdr;
  // We'll construct fadt_ header manually
  fadt_.clear(); fadt_.resize(244, 0);
  // signature
  fadt_[0]='F'; fadt_[1]='A'; fadt_[2]='C'; fadt_[3]='P';
  u32 len = 244;
  for (int i=0;i<4;++i) fadt_[4+i]=(u8)((len>>(i*8))&0xFF);
  fadt_[8] = 3; // revision (ACPI 2.0 = 3? use 3)
  // checksum placeholder 9
  // OEMID 10..15
  for (int i=0;i<6;++i) fadt_[10+i]=(u8)foem[i];
  // OEM table id 16..23
  for (int i=0;i<8;++i) fadt_[16+i]=(u8)ftid[i];
  // FACS address at offset 36
  for (int i=0;i<4;++i) fadt_[36+i]=(u8)((facs_addr>>(i*8))&0xFF);
  // DSDT address at offset 40
  for (int i=0;i<4;++i) fadt_[40+i]=(u8)((dsdt_addr>>(i*8))&0xFF);
  // X_DSDT at offset 140 (8 bytes) ACPI 2.0
  for (int i=0;i<8;++i) fadt_[140+i]=(u8)((dsdt_addr>>(i*8))&0xFF);
  // X_FIRMWARE_CTRL at 132
  for (int i=0;i<8;++i) fadt_[132+i]=(u8)((facs_addr>>(i*8))&0xFF);
  // PM profile etc leave 0
  fadt_[9] = checksum(fadt_.data(), fadt_.size());

  // MADT
  madt_.clear();
  // header 44 bytes + entries
  // LAPIC entries: type 0, len 8: type(1)+len(1)+acpi_proc_id(1)+apic_id(1)+flags(4)
  // IOAPIC entry: type 1, len 12
  // ISO entries optional
  std::size_t madt_size = 44 + num_cpus * 8 + 12;
  madt_.assign(madt_size, 0);
  madt_[0]='A'; madt_[1]='P'; madt_[2]='I'; madt_[3]='C';
  u32 mlen = (u32)madt_size;
  for (int i=0;i<4;++i) madt_[4+i]=(u8)((mlen>>(i*8))&0xFF);
  madt_[8]=1; // revision? ACPI 1.0 MADT revision 1 (or 3). use 3? keep 1
  // checksum placeholder 9
  char moem[6]={'G','T',' ',' ',' ',' '};
  char mtid[8]={'G','T','M','A','D','T',' ',' '};
  for (int i=0;i<6;++i) madt_[10+i]=(u8)moem[i];
  for (int i=0;i<8;++i) madt_[16+i]=(u8)mtid[i];
  // local apic address at offset 36
  for (int i=0;i<4;++i) madt_[36+i]=(u8)((local_apic_addr>>(i*8))&0xFF);
  // flags at 40 (PCAT_COMPAT) - dual 8259
  madt_[40] = 1;
  // entries start at 44
  std::size_t off = 44;
  for (u32 c = 0; c < num_cpus; ++c) {
    madt_[off+0] = 0; // type 0 LAPIC
    madt_[off+1] = 8; // length
    madt_[off+2] = (u8)c; // acpi processor id
    madt_[off+3] = (u8)c; // apic id
    // flags: enabled
    madt_[off+4] = 1; madt_[off+5]=0; madt_[off+6]=0; madt_[off+7]=0;
    off += 8;
  }
  // IOAPIC entry
  madt_[off+0] = 1; // type 1
  madt_[off+1] = 12; // length
  madt_[off+2] = 0; // ioapic id
  madt_[off+3] = 0; // reserved
  for (int i=0;i<4;++i) madt_[off+4+i]=(u8)((ioapic_addr>>(i*8))&0xFF);
  // global system interrupt base at off+8
  madt_[off+8]=0; madt_[off+9]=0; madt_[off+10]=0; madt_[off+11]=0;
  madt_[9] = checksum(madt_.data(), madt_.size());

  // XSDT: header 36 + 8*3 entries (FADT, MADT, ... maybe just FADT and MADT)
  // entries: FADT addr, MADT addr. (DSDT referenced via FADT)
  const int nent = 2;
  xsdt_.assign(36 + nent * 8, 0);
  xsdt_[0]='X'; xsdt_[1]='S'; xsdt_[2]='D'; xsdt_[3]='T';
  u32 xlen = (u32)xsdt_.size();
  for (int i=0;i<4;++i) xsdt_[4+i]=(u8)((xlen>>(i*8))&0xFF);
  xsdt_[8]=1; // revision
  // OEMID
  for (int i=0;i<6;++i) xsdt_[10+i]=(u8)moem[i];
  for (int i=0;i<8;++i) xsdt_[16+i]=(u8)mtid[i];
  // entries at offset 36
  u64 addrs[2] = { /* FADT addr? need actual install addresses */ 0, 0 };
  // We don't know absolute addresses of fadt/madt yet at build time? 
  // The caller provides rsdp_addr/xsdt_addr etc but not fadt/madt addresses.
  // We'll store fadt/madt relative? ACPI needs absolute physical addresses.
  // Convention: place FADT at xsdt_addr + 0x1000? We'll compute in install instead.
  // For build, leave entries 0; install() will patch them.
  (void)addrs;
  xsdt_[9] = 0; // checksum placeholder

  // RSDP
  rsdp_.assign(36, 0);
  const char rsig[8] = {'R','S','D',' ','P','T','R',' '};
  for (int i=0;i<8;++i) rsdp_[i]=(u8)rsig[i];
  // checksum at 8 (for first 20 bytes)
  // OEMID 9..14
  for (int i=0;i<6;++i) rsdp_[9+i]=(u8)moem[i];
  rsdp_[15] = 2; // revision 2
  // RsdtAddress at 16 (4 bytes) = 0 (use XSDT)
  // Length at 20 (4 bytes) = 36
  for (int i=0;i<4;++i) rsdp_[20+i]=(u8)((36>>(i*8))&0xFF);
  // XsdtAddress at 24 (8 bytes)
  for (int i=0;i<8;++i) rsdp_[24+i]=(u8)((xsdt_addr>>(i*8))&0xFF);
  // extended checksum at 32
  // reserved 33..35 = 0
  // checksum first 20 bytes
  u8 c = 0;
  for (int i=0;i<20;++i) c = (u8)(c + rsdp_[i]);
  rsdp_[8] = (u8)(0 - c);
  // extended checksum all 36
  u8 c2 = 0;
  for (int i=0;i<36;++i) c2 = (u8)(c2 + rsdp_[i]);
  rsdp_[32] = (u8)(0 - c2);
}

u64 AcpiTables::install(Mmu& mmu) const {
  // Place tables at fixed offsets relative to xsdt? We need absolute addresses.
  // We'll install each at the addresses recorded in build() for rsdp/xsdt,
  // and for fadt/madt/dsdt/facs use offsets after xsdt.
  // Since build() didn't receive those, derive: fadt = xsdt_addr + 0x1000, etc.
  const u64 fadt_addr = xsdt_addr_ + 0x1000;
  const u64 madt_addr = xsdt_addr_ + 0x2000;
  const u64 dsdt_addr = xsdt_addr_ + 0x3000;
  const u64 facs_addr = xsdt_addr_ + 0x4000;

  // Patch xsdt entries with absolute fadt/madt addresses
  std::vector<u8> xsdt = xsdt_;
  // entries at 36
  for (int i=0;i<8;++i) xsdt[36+i] = (u8)((fadt_addr>>(i*8))&0xFF);
  for (int i=0;i<8;++i) xsdt[44+i] = (u8)((madt_addr>>(i*8))&0xFF);
  // checksum
  u8 cx = 0;
  for (auto b : xsdt) cx = (u8)(cx + b);
  xsdt[9] = (u8)(0 - cx);

  // Patch fadt addresses
  std::vector<u8> fadt = fadt_;
  for (int i=0;i<4;++i) fadt[36+i]=(u8)((facs_addr>>(i*8))&0xFF);
  for (int i=0;i<4;++i) fadt[40+i]=(u8)((dsdt_addr>>(i*8))&0xFF);
  for (int i=0;i<8;++i) fadt[132+i]=(u8)((facs_addr>>(i*8))&0xFF);
  for (int i=0;i<8;++i) fadt[140+i]=(u8)((dsdt_addr>>(i*8))&0xFF);
  u8 cf = 0;
  for (auto b : fadt) cf = (u8)(cf + b);
  fadt[9] = (u8)(0 - cf);

  // Patch madt local apic addr already set; ioapic addr already.
  std::vector<u8> madt = madt_;
  // ensure local apic addr
  for (int i=0;i<4;++i) madt[36+i]=(u8)((local_apic_addr_>>(i*8))&0xFF);
  // ioapic addr at entry: find ioapic entry offset = 44 + num_cpus*8
  std::size_t iooff = 44 + num_cpus_ * 8;
  for (int i=0;i<4;++i) madt[iooff+4+i]=(u8)((ioapic_addr_>>(i*8))&0xFF);
  u8 cm = 0;
  for (auto b : madt) cm = (u8)(cm + b);
  madt[9] = (u8)(0 - cm);

  // Patch dsdt header checksum (already)

  // Patch facs (length already)

  // RSDP xsdt address
  std::vector<u8> rsdp = rsdp_;
  for (int i=0;i<8;++i) rsdp[24+i]=(u8)((xsdt_addr_>>(i*8))&0xFF);
  u8 cr = 0;
  for (int i=0;i<20;++i) cr = (u8)(cr + rsdp[i]);
  rsdp[8] = (u8)(0 - cr);
  u8 cr2 = 0;
  for (int i=0;i<36;++i) cr2 = (u8)(cr2 + rsdp[i]);
  rsdp[32] = (u8)(0 - cr2);

  // Write all to guest RAM
  mmu.write_phys(rsdp_addr_, rsdp.data(), rsdp.size());
  mmu.write_phys(xsdt_addr_, xsdt.data(), xsdt.size());
  mmu.write_phys(fadt_addr, fadt.data(), fadt.size());
  mmu.write_phys(madt_addr, madt.data(), madt.size());
  mmu.write_phys(dsdt_addr, dsdt_.data(), dsdt_.size());
  mmu.write_phys(facs_addr, facs_.data(), facs_.size());

  return rsdp_addr_;
}

}  // namespace gt::hyper
