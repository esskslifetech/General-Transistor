// General-Transistor - guest VM workload.
//
// The hypervisor module is a real multi-ISA interpreter.  This workload embeds
// a tiny guest image for each supported ISA, runs it inside the fabric's
// instruction budget, and feeds the guest's instruction retirement rate back
// into the fabric scheduler.  Power gating, DVFS throttling and a reduced
// memory/NoC budget all shrink the guest's budget, so the VM slows down exactly
// like any other tenant when the fabric is hot or capped.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gt/core.hpp"

#ifdef GT_HAS_HYPER
#include "gt/hyper.hpp"
#endif

namespace gt {

std::unique_ptr<IWorkload> make_vm_workload();

namespace {

#ifdef GT_HAS_HYPER
constexpr u64 kMiB = 1024ull * 1024ull;
constexpr u64 kBannerOff = 0x200;
constexpr u64 kDataOff = 0x400;
constexpr u64 kResultOff = 0x600;
constexpr int kWords = 64;
constexpr int kRounds = 32;
constexpr u64 kHashSeed = 0x13579BDFull;
constexpr u64 kConsoleCap = 4096;

inline f64 clampd(f64 v, f64 lo, f64 hi) { return v < lo ? lo : (v > hi ? hi : v); }

u64 next_word(u64& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

namespace hyper = gt::hyper;

// ---------------------------------------------------------------------------
// image emitters
// ---------------------------------------------------------------------------
struct RiscvEmitter {
  std::vector<u32> code;

  int pc() const { return (int)code.size(); }
  void emit(u32 v) { code.push_back(v); }
  void auipc(int rd, int imm20) {
    emit(((u32)(imm20 & 0xFFFFF) << 12) | ((u32)rd << 7) | 0x17u);
  }
  void addi(int rd, int rs1, int imm) {
    emit((((u32)imm & 0xFFFu) << 20) | ((u32)rs1 << 15) | ((u32)rd << 7) | 0x13u);
  }
  void ld(int rd, int rs1, int imm) {
    emit((((u32)imm & 0xFFFu) << 20) | ((u32)rs1 << 15) | (3u << 12) |
         ((u32)rd << 7) | 0x03u);
  }
  void sd(int rs2, int rs1, int imm) {
    emit(((((u32)imm >> 5) & 0x7Fu) << 25) | ((u32)rs2 << 20) |
         ((u32)rs1 << 15) | (3u << 12) | (((u32)imm & 0x1Fu) << 7) | 0x23u);
  }
  void mul(int rd, int rs1, int rs2) {
    emit((1u << 25) | ((u32)rs2 << 20) | ((u32)rs1 << 15) | ((u32)rd << 7) |
         0x33u);
  }
  void add(int rd, int rs1, int rs2) {
    emit(((u32)rs2 << 20) | ((u32)rs1 << 15) | ((u32)rd << 7) | 0x33u);
  }
  void bne(int rs1, int rs2, int target) {
    const int off = (target - pc()) * 4;
    const u32 u = (u32)off & 0x1FFFu;
    emit(((u & 0x1000u) << 19) | ((u & 0x07E0u) << 20) |
         ((u & 0x001Eu) << 7) | ((u & 0x0800u) >> 4) | ((u32)rs2 << 20) |
         ((u32)rs1 << 15) | (1u << 12) | 0x63u);
  }
  void ecall() { emit(0x00000073u); }
};

struct ArmEmitter {
  std::vector<u32> code;

  int pc() const { return (int)code.size(); }
  void emit(u32 v) { code.push_back(v); }
  void movz(int rd, u32 imm16, int shift = 0) {
    emit(0xD2800000u | (((u32)(shift / 16) & 3u) << 21) |
         ((imm16 & 0xFFFFu) << 5) | ((u32)rd & 31u));
  }
  void addi(int rd, int rn, u32 imm12) {
    emit(0x91000000u | ((imm12 & 0xFFFu) << 10) | (((u32)rn & 31u) << 5) |
         ((u32)rd & 31u));
  }
  void subs(int rd, int rn, u32 imm12) {
    emit(0xF1000000u | ((imm12 & 0xFFFu) << 10) | (((u32)rn & 31u) << 5) |
         ((u32)rd & 31u));
  }
  void ldr64(int rt, int rn, u32 imm12 = 0) {
    emit(0xF9400000u | ((imm12 & 0xFFFu) << 10) | (((u32)rn & 31u) << 5) |
         ((u32)rt & 31u));
  }
  void str64(int rt, int rn, u32 imm12 = 0) {
    emit(0xF9000000u | ((imm12 & 0xFFFu) << 10) | (((u32)rn & 31u) << 5) |
         ((u32)rt & 31u));
  }
  void madd(int rd, int rn, int rm, int ra) {
    emit(0x9B000000u | (((u32)rm & 31u) << 16) | (((u32)ra & 31u) << 10) |
         (((u32)rn & 31u) << 5) | ((u32)rd & 31u));
  }
  void adr(int rd, int off = 0) {
    const i64 imm = off;
    const u32 immlo = (u32)(imm & 3);
    const u32 immhi = (u32)((imm >> 2) & 0x7FFFF);
    emit(0x10000000u | (immlo << 29) | (immhi << 5) | ((u32)rd & 31u));
  }
  void bne(int target) {
    const int off = (target - pc()) * 4;
    const u32 imm19 = ((u32)(off >> 2)) & 0x7FFFFu;
    emit(0x54000000u | (imm19 << 5) | 1u);  // cond = NE
  }
  void svc() { emit(0xD4000001u); }
};

struct X86Emitter {
  std::vector<u8> code;

  int pc() const { return (int)code.size(); }
  void put8(u8 v) { code.push_back(v); }
  void u32le(u32 v) {
    for (int i = 0; i < 4; ++i) put8((u8)((v >> (8 * i)) & 0xFF));
  }
  void mov_r32_imm(int reg, u32 imm) {
    if (reg >= 8) put8(0x41);  // REX.B
    put8((u8)(0xB8 + (reg & 7)));
    u32le(imm);
  }
  void mov_r32_m32(int reg, int base) {
    put8(0x8B);
    put8((u8)(((reg & 7) << 3) | (base & 7)));
  }
  // MOV m32, r32 with an absolute disp32 memory operand.  In 64-bit mode
  // mod=0/rm=101 without a SIB is RIP-relative, so absolute addressing needs
  // rm=100 (SIB) with a disp32-only base (SIB base=101).
  void mov_m32_disp32_r32(u32 addr, int reg) {
    put8(0x89);
    put8((u8)(0x04 | ((reg & 7) << 3)));  // modrm: mod=00, reg, rm=100 (SIB)
    put8(0x25);                            // SIB: scale=0, index=none, base=disp32
    u32le(addr);
  }
  void add_r32_r32(int dst, int src) {
    put8(0x01);
    put8((u8)(0xC0 | ((src & 7) << 3) | (dst & 7)));
  }
  void add_r32_imm8(int reg, u8 imm) {
    put8(0x83);
    put8((u8)(0xC0 | (reg & 7)));
    put8(imm);
  }
  void sub_r32_imm8(int reg, u8 imm) {
    put8(0x83);
    put8((u8)(0xE8 | (reg & 7)));
    put8(imm);
  }
  void xor_r32_r32(int dst, int src) {
    put8(0x31);
    put8((u8)(0xC0 | ((src & 7) << 3) | (dst & 7)));
  }
  // dst = base * 5, using the SIB scale field (no shift instruction needed)
  void lea_r32_sib5(int dst, int base) {
    put8(0x8D);
    put8((u8)(0x04 | ((dst & 7) << 3)));
    put8((u8)(0x80 | ((base & 7) << 3) | (base & 7)));
  }
  void jnz_rel8(int target) {
    put8(0x75);
    put8((u8)(std::int8_t)(target - (pc() + 1)));
  }
  void syscall() {
    put8(0x0F);
    put8(0x05);
  }
};

// ---------------------------------------------------------------------------
// guest programs
// ---------------------------------------------------------------------------
std::vector<u32> riscv_guest(const std::string& banner, bool nt) {
  RiscvEmitter e;
  const int banner_len = (int)banner.size();

  // x8 = entry, x9 = data, x18 = result, x19 = hash, x20 = word
  e.auipc(8, 0);
  e.addi(11, 8, (int)kBannerOff);
  e.addi(9, 8, (int)kDataOff);
  e.addi(18, 8, (int)kResultOff);

  if (nt) {
    e.addi(10, 0, 1);           // a0 = stdout handle
    e.addi(13, 11, 0);          // a3 = banner
    e.addi(14, 0, banner_len);  // a4 = length
    e.addi(17, 0, 0x08);        // NtWriteFile
    e.ecall();
  } else {
    e.addi(10, 0, 1);           // a0 = fd 1
    e.addi(11, 11, 0);          // a1 = banner (already)
    e.addi(12, 0, banner_len);  // a2 = length
    e.addi(17, 0, 64);          // write
    e.ecall();
  }

  e.addi(19, 0, (int)(kHashSeed & 0x7FF));  // hash seed
  e.addi(21, 0, 5);                         // multiplier
  e.addi(23, 0, kRounds);                   // outer counter

  const int outer = e.pc();
  e.addi(22, 0, kWords);  // inner counter
  const int inner = e.pc();
  e.ld(20, 9, 0);
  e.mul(19, 19, 21);
  e.add(19, 19, 20);
  e.addi(9, 9, 8);
  e.addi(22, 22, -1);
  e.bne(22, 0, inner);
  e.addi(23, 23, -1);
  e.bne(23, 0, outer);

  e.sd(19, 18, 0);
  if (nt) {
    e.addi(11, 0, 0);    // a1 = exit code
    e.addi(17, 0, 0x2C); // NtTerminateProcess
  } else {
    e.addi(10, 0, 0);    // a0 = exit code
    e.addi(17, 0, 93);   // exit
  }
  e.ecall();
  return e.code;
}

std::vector<u32> arm_guest(const std::string& banner, bool nt) {
  ArmEmitter e;
  const int banner_len = (int)banner.size();

  // x12 = entry, x1 = banner, x9 = data, x12 = result
  e.adr(12, 0);
  e.addi(1, 12, (u32)kBannerOff);
  e.addi(9, 12, (u32)kDataOff);
  e.addi(12, 12, (u32)kResultOff);

  if (nt) {
    e.movz(0, 1);                // x0 = stdout handle
    e.addi(3, 1, 0);             // x3 = banner address
    e.movz(4, (u32)banner_len);  // x4 = length
    e.movz(8, 0x08);             // NtWriteFile
    e.svc();
  } else {
    e.movz(0, 1);                // x0 = fd 1
    e.movz(2, (u32)banner_len);  // x2 = length
    e.movz(8, 64);               // write
    e.svc();
  }

  e.movz(5, (u32)(kHashSeed & 0xFFFF));  // hash seed
  e.movz(7, 5);                           // multiplier
  e.movz(11, kRounds);                    // outer counter

  const int outer = e.pc();
  e.movz(10, kWords);  // inner counter
  const int inner = e.pc();
  e.ldr64(6, 9, 0);
  e.madd(5, 5, 7, 6);
  e.addi(9, 9, 8);
  e.subs(10, 10, 1);
  e.bne(inner);
  e.subs(11, 11, 1);
  e.bne(outer);

  e.str64(5, 12, 0);
  if (nt) {
    e.movz(1, 0);   // x1 = exit code
    e.movz(8, 0x2C);  // NtTerminateProcess
  } else {
    e.movz(0, 0);   // x0 = exit code
    e.movz(8, 93);  // exit
  }
  e.svc();
  return e.code;
}

std::vector<u8> x86_guest(const std::string& banner, bool nt, u64 entry,
                          u32 seed) {
  X86Emitter e;
  const u32 banner_addr = (u32)(entry + kBannerOff);
  const u32 data_addr = (u32)(entry + kDataOff);
  const u32 result_addr = (u32)(entry + kResultOff);
  const u32 banner_len = (u32)banner.size();

  if (nt) {
    e.mov_r32_imm(0, 0x08);        // eax = NtWriteFile
    e.mov_r32_imm(1, 1);           // ecx = stdout handle
    e.mov_r32_imm(8, banner_len);  // r8d = length
    e.mov_r32_imm(9, banner_addr); // r9d = buffer
    e.syscall();
  } else {
    e.mov_r32_imm(0, 1);           // eax = write
    e.mov_r32_imm(7, 1);           // edi = fd 1
    e.mov_r32_imm(6, banner_addr); // esi = buffer
    e.mov_r32_imm(2, banner_len);  // edx = length
    e.syscall();
  }

  e.mov_r32_imm(3, seed);         // ebx = hash
  e.mov_r32_imm(6, data_addr);    // esi = data pointer
  e.mov_r32_imm(2, kRounds);      // edx = outer counter

  const int outer = e.pc();
  e.mov_r32_imm(7, kWords);  // edi = inner counter
  const int inner = e.pc();
  e.mov_r32_m32(1, 6);       // ecx = [esi]
  e.lea_r32_sib5(3, 3);      // ebx *= 5
  e.add_r32_r32(3, 1);       // ebx += ecx
  e.add_r32_imm8(6, 8);      // esi += 8
  e.sub_r32_imm8(7, 1);      // edi -= 1
  e.jnz_rel8(inner);
  e.sub_r32_imm8(2, 1);      // edx -= 1
  e.jnz_rel8(outer);

  e.mov_m32_disp32_r32(result_addr, 3);  // [result] = ebx
  if (nt) {
    e.mov_r32_imm(0, 0x2C);  // eax = NtTerminateProcess
    e.mov_r32_imm(2, 0);     // edx = exit code
  } else {
    e.mov_r32_imm(0, 60);    // eax = exit
    e.xor_r32_r32(7, 7);     // edi = 0
  }
  e.syscall();
  return e.code;
}

// ---------------------------------------------------------------------------
std::vector<u8> build_image(const Params& p, hyper::Isa isa,
                            hyper::SyscallAbi abi) {
  const bool nt = abi == hyper::SyscallAbi::WindowsNt;
  char banner[160];
  std::snprintf(banner, sizeof(banner),
                "gt-vm %s/%s: guest alive, %d words x %d rounds\n",
                hyper::isa_name(isa), hyper::abi_name(abi), kWords, kRounds);

  std::vector<u8> code;
  if (isa == hyper::Isa::X86_64) {
    const std::vector<u8> c =
        x86_guest(banner, nt, 0x100000ull, (u32)(p.seed ^ 0x9E3779B9u));
    code = c;
  } else if (isa == hyper::Isa::Arm64) {
    const std::vector<u32> c = arm_guest(banner, nt);
    code.resize(c.size() * 4);
    std::memcpy(code.data(), c.data(), code.size());
  } else {
    const std::vector<u32> c = riscv_guest(banner, nt);
    code.resize(c.size() * 4);
    std::memcpy(code.data(), c.data(), code.size());
  }

  if (code.size() > kBannerOff)
    throw std::runtime_error("guest image code does not fit before the banner");

  std::vector<u8> image((std::size_t)(kResultOff + 8), 0);
  std::memcpy(image.data(), code.data(), code.size());
  std::memcpy(image.data() + kBannerOff, banner, std::strlen(banner));

  u64 s = p.seed ? p.seed : 0x9E3779B97F4A7C15ull;
  for (int i = 0; i < kWords; ++i) {
    const u64 v = next_word(s);
    std::memcpy(image.data() + kDataOff + (std::size_t)i * 8, &v, 8);
  }
  return image;
}

// ---------------------------------------------------------------------------
class VmWorkload final : public IWorkload {
 public:
  Workload kind() const override { return Workload::Vm; }
  const char* name() const override { return "vm"; }

  void configure(const Params& p) override {
    p_ = p;
    isa_ = p.vm_isa == 0 ? hyper::Isa::X86_64
                         : (p.vm_isa == 1 ? hyper::Isa::Arm64
                                          : hyper::Isa::RiscV64);
    abi_ = p.vm_abi == 1 ? hyper::SyscallAbi::WindowsNt
                         : hyper::SyscallAbi::Linux;
    ram_bytes_ = std::max<u64>(kMiB, std::min<u64>(p.vm_ram_bytes, 1ull << 30));

    const std::vector<u8> image = build_image(p_, isa_, abi_);
    hyper::VmConfig cfg;
    cfg.name = "gt-guest";
    cfg.isa = isa_;
    cfg.abi = abi_;
    cfg.ram_bytes = ram_bytes_;

    vm_ = std::make_unique<hyper::Vm>(cfg);
    if (!vm_->load(image))
      throw std::runtime_error("failed to load the guest image");
    vm_->boot();

    total_inst_ = 0;
    last_inst_ = 0;
    boots_ = 1;
    exits_ = 0;
    faults_ = 0;
    last_result_ = 0;
    last_pc_ = vm_->cpu_state().pc;
    last_dt_ = 0.0;
    console_.clear();
  }

  void apply_mask(std::vector<SectorState>& sectors,
                  const SectorWindow& win) const override {
    const int cols = std::max(1, p_.sector_cols);
    const int rows = std::max(1, win.count / cols);
    for (int j = 0; j < win.count; ++j) {
      SectorState& s = sectors[(std::size_t)(win.begin + j)];
      const int x = j % cols;
      const int y = j / cols;
      const bool ring = (x < 2 || x >= cols - 2 || y == 0 || y == rows - 1);
      const int blk = ((x / 4) * 3 + (y / 4) * 5) % 5;
      f64 m;
      u8 tag;
      if (ring) {
        m = 0.34;
        tag = 3;
      } else if (blk == 0 || blk == 3) {
        m = 0.96;
        tag = 2;
      } else {
        m = 0.52;
        tag = 1;
      }
      s.mask = clampd(m * demand(), 0.0, 1.0);
      s.tag = tag;
    }
  }

  void step(const WorkloadContext& ctx) override {
    if (!vm_) return;
    const u64 budget = instruction_budget(ctx);
    u64 ran = 0;
    while (ran < budget) {
      if (vm_->exited() || vm_->cpu_state().halted) {
        ++boots_;
        vm_->reboot();
      }
      const hyper::StepResult r = vm_->step();
      ++ran;
      if (vm_->exited()) ++exits_;
      if (r.trap == hyper::Trap::IllegalInstruction ||
          r.trap == hyper::Trap::PageFault ||
          r.trap == hyper::Trap::ProtectionFault ||
          r.trap == hyper::Trap::Breakpoint) {
        ++faults_;
        vm_->reboot();
      }
    }

    last_inst_ = ran;
    total_inst_ += ran;
    last_dt_ = ctx.dt_s;
    last_pc_ = vm_->cpu_state().pc;

    u64 result = 0;
    if (vm_->mmu().read_phys(vm_->entry() + kResultOff, &result, sizeof(result)))
      last_result_ = result;

    const std::string& raw = vm_->vfs().console();
    if (raw.size() > kConsoleCap) {
      // Keep the newest kConsoleCap bytes, but start on a line boundary so the
      // console never opens with half a banner.
      const std::size_t start = raw.size() - (std::size_t)kConsoleCap;
      const std::size_t nl = raw.find('\n', start);
      if (nl != std::string::npos && nl + 1 < raw.size())
        console_.assign(raw.begin() + (std::ptrdiff_t)(nl + 1), raw.end());
      else
        console_.assign(raw.end() - (std::ptrdiff_t)kConsoleCap, raw.end());
    } else {
      console_ = raw;
    }
  }

  void rasterize(u8* dst, int w, int h) const override {
    std::memset(dst, 0, (std::size_t)w * h);
    const u64 hsh = last_result_ ^ (total_inst_ * 0x9E3779B97F4A7C15ull);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const u64 v = hsh ^ ((u64)(x / 3) * 0x9E3779B1ull) ^
                      ((u64)(y / 3) * 0x85EBCA77ull);
        const int level = (int)(v & 0xFF);
        u8 px = (u8)(level < 30 ? 12 : 36 + (level % 180));
        if (y >= h - 6) {
          // budget bar: how much of the per-frame guest allowance was used
          const u64 cap = std::max<u64>(1, p_.vm_max_inst);
          const int fill = (int)((std::min<u64>(last_inst_, cap) * (u64)w) / cap);
          px = x < fill ? 235 : 24;
        }
        dst[(std::size_t)y * w + x] = px;
      }
    }
  }

  std::vector<std::pair<std::string, f64>> report() const override {
    std::vector<std::pair<std::string, f64>> r;
    r.push_back({"guest_instructions", (f64)total_inst_});
    r.push_back({"guest_ips", achieved_mac_s()});
    r.push_back({"guest_boots", (f64)boots_});
    r.push_back({"guest_faults", (f64)faults_});
    r.push_back({"guest_result", (f64)(last_result_ & 0xFFFFFFFFull)});
    r.push_back({"guest_pc", (f64)last_pc_});
    r.push_back({"console_bytes", (f64)console_.size()});
    r.push_back({"vm_isa", (f64)p_.vm_isa});
    r.push_back({"vm_abi", (f64)p_.vm_abi});
    r.push_back({"vm_ram_mb", (f64)(ram_bytes_ / kMiB)});
    r.push_back({"vm_ipc", p_.vm_ipc});
    r.push_back({"vm_max_inst", (f64)p_.vm_max_inst});
    return r;
  }

  f64 demand() const override { return p_.demand > 0.0 ? p_.demand : 1.0; }
  u64 executed_macs() const override { return total_inst_; }
  f64 achieved_mac_s() const override {
    return last_dt_ > 0.0 ? (f64)last_inst_ / last_dt_ : 0.0;
  }
  u64 signature() const override {
    u64 h = 0xCBF29CE484222325ull;
    h = fnv1a(&total_inst_, sizeof(total_inst_), h);
    h = fnv1a(&boots_, sizeof(boots_), h);
    h = fnv1a(&faults_, sizeof(faults_), h);
    h = fnv1a(&last_result_, sizeof(last_result_), h);
    h = fnv1a(console_.data(), console_.size(), h);
    return h;
  }
  std::string console() const override {
    return p_.vm_console ? console_ : std::string();
  }

 private:
  u64 instruction_budget(const WorkloadContext& ctx) const {
    // One guest instruction per 64 fabric cycles is the nominal rate.  The
    // actual rate is scaled by the fraction of the guest's sectors that are
    // powered (a gated or retained fabric stops retiring instructions) and by
    // how much memory/NoC bandwidth the host package exposes.  DVFS has
    // already reduced ctx.clock_hz, so a hot fabric slows the guest too.
    const f64 power_factor = clampd(ctx.powered_fraction, 0.02, 1.0);
    const f64 mem_factor =
        clampd(std::min(p_.mem_bw_gbs / 1.0e9, p_.noc_bw_gbs / 5.0e8),
               0.05, 1.0);
    const f64 raw =
        ctx.clock_hz * ctx.dt_s * p_.vm_ipc * power_factor * mem_factor / 64.0;
    u64 budget = (u64)std::max<f64>(0.0, raw);
    budget = std::min<u64>(budget, p_.vm_max_inst);
    return budget ? budget : 1;
  }

  Params p_{};
  hyper::Isa isa_ = hyper::Isa::RiscV64;
  hyper::SyscallAbi abi_ = hyper::SyscallAbi::Linux;
  std::unique_ptr<hyper::Vm> vm_;
  u64 ram_bytes_ = 16ull << 20;
  u64 total_inst_ = 0;
  u64 last_inst_ = 0;
  u64 boots_ = 0;
  u64 exits_ = 0;
  u64 faults_ = 0;
  u64 last_result_ = 0;
  u64 last_pc_ = 0;
  f64 last_dt_ = 0.0;
  std::string console_;
};
#else
// ---------------------------------------------------------------------------
// Hypervisor disabled at build time: keep the workload enum and CLI stable, but
// make the reason explicit instead of silently running a different workload.
class VmWorkload final : public IWorkload {
 public:
  Workload kind() const override { return Workload::Vm; }
  const char* name() const override { return "vm"; }
  void configure(const Params&) override {
    throw std::runtime_error(
        "the vm workload requires GT_BUILD_HYPER=ON at build time");
  }
  void apply_mask(std::vector<SectorState>&, const SectorWindow&) const override {}
  void step(const WorkloadContext&) override {}
  void rasterize(u8* dst, int w, int h) const override {
    std::memset(dst, 0, (std::size_t)w * h);
  }
  std::vector<std::pair<std::string, f64>> report() const override { return {}; }
  f64 demand() const override { return 1.0; }
  u64 executed_macs() const override { return 0; }
  u64 signature() const override { return 0; }
};
#endif

}  // namespace

std::unique_ptr<IWorkload> make_vm_workload() {
  return std::unique_ptr<IWorkload>(new VmWorkload());
}

}  // namespace gt
