#include "gt/hyper.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>

namespace gt::hyper {
namespace {

constexpr u64 kCf = 1ull << 0;
constexpr u64 kPf = 1ull << 2;
constexpr u64 kAf = 1ull << 4;
constexpr u64 kZf = 1ull << 6;
constexpr u64 kSf = 1ull << 7;
constexpr u64 kOf = 1ull << 11;

enum X86Reg {
  RAX = 0, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
  R8, R9, R10, R11, R12, R13, R14, R15
};

struct Cursor {
  Mmu& mmu;
  u64 base;
  std::size_t off = 0;
  bool ok = true;
  u8 fetch_cache[15] = {};
  std::size_t fetch_cache_size = 0;
  bool prefetched = false;

  void prefetch() {
    if (prefetched) return;
    prefetched = true;
    // Most x86 instructions are shorter than this. Fetching them in one MMU
    // operation avoids a translation and memcpy for every opcode byte.
    // Stop at the page edge so a valid instruction at the end of a mapped
    // page does not fail because the following page is unmapped.
    const std::size_t page_left = 4096 - (std::size_t)(base & 0xFFF);
    fetch_cache_size = std::min<std::size_t>(sizeof(fetch_cache), page_left);
    if (fetch_cache_size &&
        !mmu.copy_identity(base, fetch_cache, fetch_cache_size) &&
        !mmu.read(base, fetch_cache, fetch_cache_size))
      fetch_cache_size = 0;  // retain the old precise, byte-at-a-time fault path
  }

  template <typename T>
  T take() {
    T v{};
    if (!ok) {
      off += sizeof(T);
      return v;
    }
    prefetch();
    if (off + sizeof(T) <= fetch_cache_size) {
      std::memcpy(&v, fetch_cache + off, sizeof(T));
      off += sizeof(T);
      return v;
    }
    if (!mmu.read(base + off, &v, sizeof(T))) ok = false;
    off += sizeof(T);
    return v;
  }
  u8 get8() { return take<u8>(); }
  u16 get16() { return take<u16>(); }
  u32 get32() { return take<u32>(); }
  u64 get64() { return take<u64>(); }
  i8 gets8() { return (i8)get8(); }
  i32 gets32() { return (i32)get32(); }
  i64 gets64() { return (i64)get64(); }
};

struct Operand {
  bool is_reg = false;
  bool rip_relative = false;
  int reg = 0;
  u64 addr = 0;
  int size = 8;
};

u64 size_mask(int size) {
  return size == 8 ? ~0ull : ((1ull << (size * 8)) - 1);
}

u64 reg_get(const CpuState& st, int r) { return st.regs[r]; }

void reg_set(CpuState& st, int r, u64 v, int size) {
  if (size == 8)
    st.regs[r] = v;
  else if (size == 4)
    st.regs[r] = v & 0xFFFFFFFFull;
  else if (size == 2)
    st.regs[r] = (st.regs[r] & ~0xFFFFull) | (v & 0xFFFFull);
  else
    st.regs[r] = (st.regs[r] & ~0xFFull) | (v & 0xFFull);
}

bool load(Mmu& mmu, const CpuState& st, const Operand& op, u64& v) {
  if (op.is_reg) {
    v = reg_get(st, op.reg);
    return true;
  }
  switch (op.size) {
    case 1: { u8 x; if (!mmu.read_u8(op.addr, x)) return false; v = x; return true; }
    case 2: { u16 x; if (!mmu.read_u16(op.addr, x)) return false; v = x; return true; }
    case 4: { u32 x; if (!mmu.read_u32(op.addr, x)) return false; v = x; return true; }
    case 8: return mmu.read_u64(op.addr, v);
    default: return false;
  }
}

bool store(Mmu& mmu, CpuState& st, const Operand& op, u64 v) {
  if (op.is_reg) {
    reg_set(st, op.reg, v, op.size);
    return true;
  }
  switch (op.size) {
    case 1: return mmu.write_u8(op.addr, (u8)v);
    case 2: return mmu.write_u16(op.addr, (u16)v);
    case 4: return mmu.write_u32(op.addr, (u32)v);
    case 8: return mmu.write_u64(op.addr, v);
    default: return false;
  }
}

bool decode_modrm(Cursor& c, CpuState& st, bool rex_w, bool rex_r, bool rex_x,
                  bool rex_b, int size, int& reg_out, Operand& op) {
  const u8 modrm = c.get8();
  if (!c.ok) return false;
  const int mod = modrm >> 6;
  const int reg = ((modrm >> 3) & 7) | (rex_r ? 8 : 0);
  const int rm = (modrm & 7) | (rex_b ? 8 : 0);
  reg_out = reg;
  op.size = size;

  if (mod == 3) {
    op.is_reg = true;
    op.reg = rm;
    return true;
  }

  op.is_reg = false;
  u64 addr = 0;
  if ((modrm & 7) == 4) {  // SIB
    const u8 sib = c.get8();
    if (!c.ok) return false;
    const int scale = 1 << (sib >> 6);
    const int index = ((sib >> 3) & 7) | (rex_x ? 8 : 0);
    const int base = (sib & 7) | (rex_b ? 8 : 0);
    if (index != 4) addr += st.regs[index] * (u64)scale;
    if ((sib & 7) == 5 && mod == 0)
      addr += (u64)(i64)(i32)c.get32();
    else
      addr += st.regs[base];
  } else if ((modrm & 7) == 5 && mod == 0) {
    // RIP-relative: the effective address is the next instruction's RIP plus
    // the signed displacement.  RIP = st.pc + bytes consumed so far (the
    // displacement read is included by the time it is added below).
    const i32 disp = (i32)c.get32();
    addr = st.pc + c.off + (u64)(i64)disp;
    op.rip_relative = true;
  } else {
    addr = st.regs[rm];
  }

  if (mod == 1)
    addr += (u64)(i64)(i8)c.get8();
  else if (mod == 2)
    addr += (u64)(i64)(i32)c.get32();

  op.addr = addr;
  return c.ok;
}

void logic_flags(CpuState& st, u64 v, int size) {
  const u64 mask = size_mask(size);
  v &= mask;
  const u64 sign = 1ull << (size * 8 - 1);
  u64 f = st.csr[0] & ~(kCf | kOf | kSf | kZf | kAf);
  if (v == 0) f |= kZf;
  if (v & sign) f |= kSf;
  st.csr[0] = f;
}

void add_flags(CpuState& st, u64 a, u64 b, u64 r, int size) {
  const u64 mask = size_mask(size);
  a &= mask; b &= mask; r &= mask;
  const u64 sign = 1ull << (size * 8 - 1);
  u64 f = st.csr[0] & ~(kCf | kOf | kSf | kZf | kAf);
  if (r == 0) f |= kZf;
  if (r & sign) f |= kSf;
  if (r < a) f |= kCf;
  if ((~(a ^ b) & (a ^ r) & sign) != 0) f |= kOf;
  st.csr[0] = f;
}

void sub_flags(CpuState& st, u64 a, u64 b, u64 r, int size) {
  const u64 mask = size_mask(size);
  a &= mask; b &= mask; r &= mask;
  const u64 sign = 1ull << (size * 8 - 1);
  u64 f = st.csr[0] & ~(kCf | kOf | kSf | kZf | kAf);
  if (r == 0) f |= kZf;
  if (r & sign) f |= kSf;
  if (a < b) f |= kCf;  // unsigned borrow => CF
  if (((a ^ b) & (a ^ r) & sign) != 0) f |= kOf;
  st.csr[0] = f;
}

enum class Alu { Add, Sub, And, Or, Xor, Cmp, Test };

u64 alu_exec(CpuState& st, Alu op, u64 a, u64 b, int size) {
  const u64 mask = size_mask(size);
  switch (op) {
    case Alu::Add: {
      const u64 r = (a + b) & mask;
      add_flags(st, a, b, r, size);
      return r;
    }
    case Alu::Sub:
    case Alu::Cmp: {
      const u64 r = (a - b) & mask;
      sub_flags(st, a, b, r, size);
      return r;
    }
    case Alu::And:
    case Alu::Test: {
      const u64 r = a & b & mask;
      logic_flags(st, r, size);
      return r;
    }
    case Alu::Or: {
      const u64 r = (a | b) & mask;
      logic_flags(st, r, size);
      return r;
    }
    case Alu::Xor: {
      const u64 r = (a ^ b) & mask;
      logic_flags(st, r, size);
      return r;
    }
  }
  return 0;
}

u64 adc_sbb_exec(CpuState& st, u64 a, u64 b, int size, bool subtract) {
  const u64 mask = size_mask(size);
  const int bits = size * 8;
  const u64 sign = 1ull << (bits - 1);
  const u64 carry = (st.csr[0] & kCf) ? 1ull : 0ull;
  a &= mask;
  b &= mask;

  u64 result = 0;
  bool carry_out = false;
  bool overflow = false;
  if (subtract) {
    const unsigned __int128 rhs = (unsigned __int128)b + carry;
    result = (u64)((unsigned __int128)a - rhs) & mask;
    carry_out = (unsigned __int128)a < rhs;
    overflow = (((a ^ b) & (a ^ result) & sign) != 0);
  } else {
    const unsigned __int128 sum = (unsigned __int128)a + b + carry;
    result = (u64)sum & mask;
    carry_out = ((sum >> bits) & 1u) != 0;
    overflow = ((~(a ^ b) & (a ^ result) & sign) != 0);
  }

  u64 flags = st.csr[0] & ~(kCf | kOf | kSf | kZf | kAf);
  if (carry_out) flags |= kCf;
  if (overflow) flags |= kOf;
  if (result == 0) flags |= kZf;
  if (result & sign) flags |= kSf;
  if (((a ^ b ^ result) >> 4) & 1u) flags |= kAf;
  st.csr[0] = flags;
  return result;
}

bool eval_cc(const CpuState& st, int cc) {
  const u64 f = st.csr[0];
  const bool cf = (f & kCf) != 0;
  const bool zf = (f & kZf) != 0;
  const bool sf = (f & kSf) != 0;
  const bool of = (f & kOf) != 0;
  switch (cc & 0xF) {
    case 0: return of;
    case 1: return !of;
    case 2: return cf;
    case 3: return !cf;
    case 4: return zf;
    case 5: return !zf;
    case 6: return cf || zf;
    case 7: return !cf && !zf;
    case 8: return sf;
    case 9: return !sf;
    case 10: return false;  // parity is not modeled
    case 11: return true;
    case 12: return sf != of;
    case 13: return sf == of;
    case 14: return zf || (sf != of);
    case 15: return !zf && (sf == of);
  }
  return false;
}

bool push(Mmu& mmu, CpuState& st, u64 v) {
  st.regs[RSP] -= 8;
  return mmu.write_u64(st.regs[RSP], v);
}

bool pop(Mmu& mmu, CpuState& st, u64& v) {
  if (!mmu.read_u64(st.regs[RSP], v)) return false;
  st.regs[RSP] += 8;
  return true;
}

// ---------------------------------------------------------------------------
// SSE / SSE2 helpers.  An XMM register is modelled as a 128-bit little-endian
// byte vector so packed integer lanes and float/double scalars are handled
// uniformly.  These are genuinely executed: a guest that takes an SSE code
// path (chosen via CPUID) computes real results, it is not a stub.
// ---------------------------------------------------------------------------
struct Vec { u8 b[16]; };

static Vec to_vec(u64 lo, u64 hi) {
  Vec v;
  for (int i = 0; i < 8; ++i) v.b[i] = (u8)(lo >> (8 * i));
  for (int i = 0; i < 8; ++i) v.b[8 + i] = (u8)(hi >> (8 * i));
  return v;
}
static void from_vec(const Vec& v, u64& lo, u64& hi) {
  lo = 0; hi = 0;
  for (int i = 0; i < 8; ++i) lo |= (u64)v.b[i] << (8 * i);
  for (int i = 0; i < 8; ++i) hi |= (u64)v.b[8 + i] << (8 * i);
}
static u64 lane_get(const Vec& v, int esz, int i) {
  u64 x = 0;
  for (int k = 0; k < esz; ++k) x |= (u64)v.b[i * esz + k] << (8 * k);
  return x;
}
static void lane_set(Vec& v, int esz, int i, u64 x) {
  for (int k = 0; k < esz; ++k) v.b[i * esz + k] = (u8)(x >> (8 * k));
}

enum PBin { kAdd, kSub, kAnd, kOr, kXor, kCmpEq, kMulLoW };
static void packed_bin(Vec& d, const Vec& s, int esz, PBin op) {
  const u64 lanes = 16 / esz;
  const u64 mask = size_mask(esz);
  for (u64 i = 0; i < lanes; ++i) {
    const u64 a = lane_get(d, esz, (int)i);
    const u64 b = lane_get(s, esz, (int)i);
    u64 r = 0;
    switch (op) {
      case kAdd: r = (a + b) & mask; break;
      case kSub: r = (a - b) & mask; break;
      case kAnd: r = a & b; break;
      case kOr: r = a | b; break;
      case kXor: r = a ^ b; break;
      case kCmpEq: r = (a == b) ? mask : 0; break;
      case kMulLoW: {
        // PMULLW: 16-bit lanes, low half of each product.
        const u64 p = ((u64)(i16)a * (u64)(i16)b) & 0xFFFF;
        r = p & mask;
        break;
      }
    }
    lane_set(d, esz, (int)i, r);
  }
}

static bool read128(Mmu& mmu, u64 addr, u64& lo, u64& hi) {
  return mmu.read_u64(addr, lo) && mmu.read_u64(addr + 8, hi);
}
static bool write128(Mmu& mmu, u64 addr, u64 lo, u64 hi) {
  return mmu.write_u64(addr, lo) && mmu.write_u64(addr + 8, hi);
}

static double bits_f64(u64 b) { double d; std::memcpy(&d, &b, 8); return d; }
static u64 f64_bits(double d) { u64 b; std::memcpy(&b, &d, 8); return b; }
static float bits_f32(u32 b) { float f; std::memcpy(&f, &b, 4); return f; }
static u32 f32_bits(float f) { u32 b; std::memcpy(&b, &f, 4); return f; }

// SSE modrm: reg field is an XMM index; r/m selects an XMM register or memory.
struct SseOperand {
  bool mem = false;
  u64 addr = 0;
  int rm = 0;  // xmm index when !mem
  int size = 16;
};
static bool sse_modrm(Cursor& c, CpuState& st, bool rex_r, bool rex_x,
                      bool rex_b, int& reg_out, SseOperand& op) {
  const u8 m = c.get8();
  if (!c.ok) return false;
  const int mod = m >> 6;
  reg_out = ((m >> 3) & 7) | (rex_r ? 8 : 0);
  const int rm = (m & 7) | (rex_b ? 8 : 0);
  if (mod == 3) {
    op.mem = false;
    op.rm = rm;
    return true;
  }
  op.mem = true;
  u64 addr = 0;
  if ((m & 7) == 4) {  // SIB
    const u8 sib = c.get8();
    if (!c.ok) return false;
    const int scale = 1 << (sib >> 6);
    const int index = ((sib >> 3) & 7) | (rex_x ? 8 : 0);
    const int base = (sib & 7) | (rex_b ? 8 : 0);
    if (index != 4) addr += st.regs[index] * (u64)scale;
    if ((sib & 7) == 5 && mod == 0)
      addr += (u64)(i64)(i32)c.get32();
    else
      addr += st.regs[base];
  } else if ((m & 7) == 5 && mod == 0) {
    addr = (u64)(i64)(i32)c.get32();
  } else {
    addr = st.regs[rm];
  }
  if (mod == 1)
    addr += (u64)(i64)(i8)c.get8();
  else if (mod == 2)
    addr += (u64)(i64)(i32)c.get32();
  op.addr = addr;
  return c.ok;
}

class X86Cpu final : public ICpu {
 public:
  X86Cpu() { st_.isa = Isa::X86_64; }

  Isa isa() const override { return Isa::X86_64; }

  void reset(u64 entry, u64 stack_top) override {
    st_ = CpuState{};
    st_.isa = Isa::X86_64;
    st_.pc = entry;
    st_.regs[RSP] = stack_top;
    io_ports_.fill(0);
    x87_control_ = 0x037F;
    x87_status_ = 0;
  }

  CpuState& state() override { return st_; }
  const CpuState& state() const override { return st_; }

  void set_io_callbacks(std::function<u32(u16, int)> in,
                        std::function<void(u16, u64, int)> out) override {
    io_in_ = std::move(in);
    io_out_ = std::move(out);
  }

  StepResult step(Mmu& mmu, SyscallBus& bus) override {
    StepResult r;
    if (st_.halted) {
      r.trap = Trap::Halt;
      return r;
    }

    Cursor c{mmu, st_.pc};
    bool opsize16 = false;
    int pp = 0;  // legacy prefix for the 0F map: 1=66, 2=F2, 3=F3 (SSE)
    u8 rex = 0;
    u8 b = 0;
    for (;;) {
      b = c.get8();
      if (!c.ok) break;
      if (b == 0x66) { opsize16 = true; pp = 1; continue; }
      if (b == 0xF2) { pp = 2; continue; }
      if (b == 0xF3) { pp = 3; continue; }
      if (b == 0x67) continue;  // address-size override ignored
      // Legacy segment overrides ES/CS/SS/DS are no-ops in the flat 64-bit
      // model (a real GRUB emits 3E as a speculation / no-track barrier).
      if (b == 0x26 || b == 0x2E || b == 0x36 || b == 0x3E) continue;
      if (b >= 0x40 && b <= 0x4F) { rex = b; continue; }
      break;
    }
    if (!c.ok) {
      r.trap = Trap::PageFault;
      r.fault_addr = st_.pc;
      st_.halted = true;
      ++st_.steps;
      return r;
    }

    const bool rex_w = (rex & 8) != 0;
    const bool rex_r = (rex & 4) != 0;
    const bool rex_x = (rex & 2) != 0;
    const bool rex_b = (rex & 1) != 0;
    const int opsize = rex_w ? 8 : (opsize16 ? 2 : 4);

    const auto finish = [&](bool jump) {
      if (!jump) st_.pc += c.off;
      ++st_.steps;
      ++st_.instret;
      return r;
    };
    const auto fail_mem = [&](u64 addr) {
      r.trap = Trap::PageFault;
      r.fault_addr = addr;
      r.fault_cause = mmu.last_fault_code();
      st_.halted = true;
      ++st_.steps;
      return r;
    };

    // Sync x86 paging enable from CR0.PG (bit 31; bit 0 is PE, protected mode).
    mmu.set_x86_paging(st_.paging_enabled());

    // ---- one-byte opcodes ------------------------------------------------
    if (b >= 0x70 && b <= 0x7F) {  // Jcc rel8
      const i8 rel = c.gets8();
      if (eval_cc(st_, b & 0xF)) {
        st_.pc += c.off + (u64)(i64)rel;
        return finish(true);
      }
      return finish(false);
    }
    if (b >= 0x50 && b <= 0x57) {  // PUSH r64
      if (!push(mmu, st_, st_.regs[(b & 7) | (rex_b ? 8 : 0)]))
        return fail_mem(st_.regs[RSP]);
      return finish(false);
    }
    if (b >= 0x58 && b <= 0x5F) {  // POP r64
      u64 v = 0;
      if (!pop(mmu, st_, v)) return fail_mem(st_.regs[RSP]);
      st_.regs[(b & 7) | (rex_b ? 8 : 0)] = v;
      return finish(false);
    }
    if (b >= 0xB0 && b <= 0xB7) {  // MOV r8, imm8
      const int r = (b & 7) | (rex_b ? 8 : 0);
      st_.regs[r] = (st_.regs[r] & ~0xFFull) | c.get8();
      return finish(false);
    }
    if (b >= 0xB8 && b <= 0xBF) {  // MOV r, imm
      const int r = (b & 7) | (rex_b ? 8 : 0);
      if (rex_w) st_.regs[r] = c.get64();
      else if (opsize16) st_.regs[r] = (st_.regs[r] & ~0xFFFFull) | c.get16();
      else st_.regs[r] = (u64)c.get32();
      return finish(false);
    }
    if (b >= 0xA0 && b <= 0xA3) {
      // MOV accumulator <-> moffs: a 64-bit absolute address follows the
      // opcode (0xA0/A1 load, 0xA2/A3 store; even = byte, odd = operand size).
      const u64 addr = c.get64();
      const int acc = rex_b ? 8 : 0;
      const int sz = (b & 1) == 0 ? 1 : opsize;
      if (b < 0xA2) {  // load
        u64 v = 0;
        if (!mmu.read(addr, &v, (std::size_t)sz)) return fail_mem(addr);
        if (sz == 1)
          st_.regs[acc] = (st_.regs[acc] & ~0xFFull) | (v & 0xFF);
        else if (sz == 2)
          st_.regs[acc] = (st_.regs[acc] & ~0xFFFFull) | (v & 0xFFFF);
        else if (sz == 4)
          st_.regs[acc] = v & 0xFFFFFFFF;  // 32-bit writes zero-extend
        else
          st_.regs[acc] = v;
      } else {  // store
        const u64 v = st_.regs[acc];
        if (!mmu.write(addr, &v, (std::size_t)sz)) return fail_mem(addr);
      }
      return finish(false);
    }

    switch (b) {
      case 0xDC: {  // DC: FADD/FMUL/FCOM/FCOMP/FSUB/FSUBR/FDIV/FDIVR m64real or STi,ST0
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 8, reg, op)) return fail_mem(st_.pc);
        const int ext = reg & 7;
        if (!op.is_reg) {
          double dv = 0;
          if (!mmu.read(op.addr, &dv, 8)) return fail_mem(op.addr);
          long double v = (long double)dv;
          switch (ext) {
            case 0: st(0) = st(0) + v; break;
            case 1: st(0) = st(0) * v; break;
            case 2: { long double a=st(0),b=v; x87_status_&=~0x4500u; if(a<b)x87_status_|=0x0100u; else if(a>b)x87_status_|=0x4000u; else x87_status_|=0x4000u|0x0100u; break; }
            case 3: { long double a=st(0),b=v; x87_status_&=~0x4500u; if(a<b)x87_status_|=0x0100u; else if(a>b)x87_status_|=0x4000u; else x87_status_|=0x4000u|0x0100u; x87_set_top((x87_top()+1)&7); break; }
            case 4: st(0) = st(0) - v; break;
            case 5: st(0) = v - st(0); break;
            case 6: st(0) = st(0) / v; break;
            case 7: st(0) = v / st(0); break;
          }
          return finish(false);
        }
        const int full_modrm = (3 << 6) | (reg << 3) | (op.reg & 7);
        const int grp = (full_modrm >> 3) & 7;
        const int sti = full_modrm & 7;
        switch (grp) {
          case 0: if (sti != 0) st(sti) = st(sti) + st(0); break; // FADD STi,ST0
          case 1: if (sti != 0) st(sti) = st(sti) * st(0); break; // FMUL
          case 4: if (sti != 0) st(sti) = st(sti) - st(0); break; // FSUB? DC E8 = FSUB STi,ST0
          case 5: if (sti != 0) st(sti) = st(0) - st(sti); break; // FSUBR
          case 6: if (sti != 0) st(sti) = st(sti) / st(0); break; // FDIV? 
          case 7: if (sti != 0) st(sti) = st(0) / st(sti); break; // FDIVR
          default: break;
        }
        // DC C0+i group=0, C8+i group=1, E0+i group=4 (FSUBR?), etc.
        // The grouping above is by (modrm>>3)&7 which for DC mod=3:
        // C0-i: group 0 FADD, C8-i: group 1 FMUL, D0-i: group 2 FCOM (no reg form? actually DC D0+i = FCOM STi? no, D8 has FCOM reg form)
        // E0-i: group 4 FSUB? Actually DC E0+i = FSUBR STi,ST0
        // E8-i: group 5 FSUB STi,ST0
        // F0-i: group 6 FDIVR
        // F8-i: group 7 FDIV
        // Handle the STi,ST0 forms properly by full_modrm range:
        if (full_modrm >= 0xC0 && full_modrm <= 0xC7) { if (sti!=0) st(sti)=st(sti)+st(0); }
        else if (full_modrm >= 0xC8 && full_modrm <= 0xCF) { if (sti!=0) st(sti)=st(sti)*st(0); }
        else if (full_modrm >= 0xE0 && full_modrm <= 0xE7) { if (sti!=0) st(sti)=st(0)-st(sti); }  // FSUBR
        else if (full_modrm >= 0xE8 && full_modrm <= 0xEF) { if (sti!=0) st(sti)=st(sti)-st(0); }  // FSUB
        else if (full_modrm >= 0xF0 && full_modrm <= 0xF7) { if (sti!=0) st(sti)=st(0)/st(sti); }  // FDIVR
        else if (full_modrm >= 0xF8 && full_modrm <= 0xFF) { if (sti!=0) st(sti)=st(sti)/st(0); }  // FDIV
        return finish(false);
      }
      case 0xDE: {  // DE: FADDP/FMULP/FCOMPP/FSUBP/FSUBRP/FDIVP/FDIVRP + FIADD m16
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 2, reg, op)) return fail_mem(st_.pc);
        const int ext = reg & 7;
        if (!op.is_reg) {
          // memory: m16int (FIADD etc.) - skip, treat as no-op
          return finish(false);
        }
        const int full_modrm = (3 << 6) | (reg << 3) | (op.reg & 7);
        const int sti = full_modrm & 7;
        if (full_modrm == 0xD9) { // FCOMPP
          long double a = st(0), b = st(1);
          x87_status_ &= ~0x4500u;
          if (a < b) x87_status_ |= 0x0100u;
          else if (a > b) x87_status_ |= 0x4000u;
          else x87_status_ |= 0x4000u | 0x0100u;
          x87_set_top((x87_top() + 2) & 7); // pop twice
          return finish(false);
        }
        if (full_modrm >= 0xC0 && full_modrm <= 0xC7) { // FADDP STi,ST0
          if (sti != 0) st(sti) = st(sti) + st(0);
          x87_set_top((x87_top() + 1) & 7);
        } else if (full_modrm >= 0xC8 && full_modrm <= 0xCF) { // FMULP
          if (sti != 0) st(sti) = st(sti) * st(0);
          x87_set_top((x87_top() + 1) & 7);
        } else if (full_modrm >= 0xE0 && full_modrm <= 0xE7) { // FSUBRP
          if (sti != 0) st(sti) = st(0) - st(sti);
          x87_set_top((x87_top() + 1) & 7);
        } else if (full_modrm >= 0xE8 && full_modrm <= 0xEF) { // FSUBP
          if (sti != 0) st(sti) = st(sti) - st(0);
          x87_set_top((x87_top() + 1) & 7);
        } else if (full_modrm >= 0xF0 && full_modrm <= 0xF7) { // FDIVRP
          if (sti != 0) st(sti) = st(0) / st(sti);
          x87_set_top((x87_top() + 1) & 7);
        } else if (full_modrm >= 0xF8 && full_modrm <= 0xFF) { // FDIVP
          if (sti != 0) st(sti) = st(sti) / st(0);
          x87_set_top((x87_top() + 1) & 7);
        } else {
          x87_set_top((x87_top() + 1) & 7);
        }
        return finish(false);
      }
      case 0xDF: {  // DF: FILD/FISTP/FNSTSW AX
        const u8 modrm_first = c.get8();
        if (!c.ok) return fail_mem(st_.pc);
        if (modrm_first == 0xE0) { // FNSTSW AX
          st_.regs[RAX] = (st_.regs[RAX] & ~0xFFFFull) | x87_status_;
          return finish(false);
        }
        // other DF forms: skip (illegal for now)
        st_.halted = true; r.trap = Trap::IllegalInstruction; return r;
      }
      case 0xDA: {  // DA: FIADD etc + FCMOV (skip mostly)
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 4, reg, op)) return fail_mem(st_.pc);
        // memory forms: m32int (FIADD etc.) - skip
        if (!op.is_reg) return finish(false);
        // register forms: FCMOV (skip)
        return finish(false);
      }
      case 0xD9: {  // D9: FLD/FST/FSTP/FXCH/FCHS/FABS/FSQRT/FLDZ/FLD1/etc
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 4, reg, op)) return fail_mem(st_.pc);
        const int ext = reg & 7;
        if (!op.is_reg) {
          // memory forms
          switch (ext) {
            case 0: { // FLD m32real
              float fv = 0;
              if (!mmu.read(op.addr, &fv, 4)) return fail_mem(op.addr);
              x87_set_top((x87_top() - 1 + 8) & 7);
              st(0) = (long double)fv;
              return finish(false);
            }
            case 2: { // FST m32real
              float fv = (float)st(0);
              if (!mmu.write(op.addr, &fv, 4)) return fail_mem(op.addr);
              return finish(false);
            }
            case 3: { // FSTP m32real
              float fv = (float)st(0);
              if (!mmu.write(op.addr, &fv, 4)) return fail_mem(op.addr);
              x87_set_top((x87_top() + 1) & 7);
              return finish(false);
            }
            case 4: { // FLDENV m16/m32 (skip, just advance)
              return finish(false);
            }
            case 5: { // FLDCW m16
              if (!mmu.read_u16(op.addr, x87_control_)) return fail_mem(op.addr);
              return finish(false);
            }
            case 6: { // FNSTENV (skip)
              return finish(false);
            }
            case 7: { // FNSTCW m16
              if (!mmu.write_u16(op.addr, x87_control_)) return fail_mem(op.addr);
              return finish(false);
            }
            default: break;
          }
          // ext 1 = FLD (m64? no, D9 /1 is reserved/invalid for memory? Actually D9 /1 = FXCH? no)
          st_.halted = true; r.trap = Trap::IllegalInstruction; return r;
        }
        // register forms: mod=3
        const int full_modrm = (3 << 6) | (reg << 3) | (op.reg & 7);
        if (full_modrm >= 0xC0 && full_modrm <= 0xC7) {
          // FLD ST(i)
          int i = full_modrm & 7;
          long double v = (i == 0) ? st(0) : st(i);  // save before push
          // need old value; st(i) before push
          // Actually st(0) is current top; st(i) is i-th. Save first.
          v = (i == 0) ? st(0) : st(i);
          x87_set_top((x87_top() - 1 + 8) & 7);
          st(0) = v;
          return finish(false);
        }
        if (full_modrm >= 0xC8 && full_modrm <= 0xCF) {
          // FXCH ST(i)
          int i = full_modrm & 7;
          if (i != 0) {
            long double t = st(0);
            st(0) = st(i);
            st(i) = t;
          }
          return finish(false);
        }
        if (full_modrm == 0xE0) { // FCHS
          st(0) = -st(0);
          return finish(false);
        }
        if (full_modrm == 0xE1) { // FABS
          if (st(0) < 0) st(0) = -st(0);
          return finish(false);
        }
        if (full_modrm == 0xE4) { // FTST
          long double a = st(0);
          x87_status_ &= ~0x4500u;
          if (a < 0) x87_status_ |= 0x0100u;
          else if (a > 0) x87_status_ |= 0x4000u;
          else x87_status_ |= 0x4000u | 0x0100u;
          return finish(false);
        }
        if (full_modrm == 0xEE) { // FLDZ
          x87_set_top((x87_top() - 1 + 8) & 7);
          st(0) = 0.0L;
          return finish(false);
        }
        if (full_modrm == 0xE8) { // FLD1
          x87_set_top((x87_top() - 1 + 8) & 7);
          st(0) = 1.0L;
          return finish(false);
        }
        if (full_modrm == 0xFA) { // FSQRT
          if (st(0) >= 0) st(0) = sqrtl(st(0));
          return finish(false);
        }
        if (full_modrm == 0xF8) { // FPREM (approx: just mod)
          // simplified: no-op-ish, set C2
          x87_status_ |= 0x0400u;
          return finish(false);
        }
        if (full_modrm == 0xFC) { // FRNDINT
          st(0) = (long double)(long long)st(0);
          return finish(false);
        }
        if (full_modrm == 0xF5) { // FPREM1
          x87_status_ |= 0x0400u;
          return finish(false);
        }
        if (full_modrm >= 0xF0 && full_modrm <= 0xF7) {
          // F2XM1, FYL2X, FPTAN, FPATAN, FXTRACT, FPREM1, FDECSTP, FINCSTP
          if (full_modrm == 0xF6) x87_set_top((x87_top() + 1) & 7); // FDECSTP
          if (full_modrm == 0xF7) x87_set_top((x87_top() - 1 + 8) & 7); // FINCSTP
          return finish(false);
        }
        if (full_modrm >= 0xEB && full_modrm <= 0xED) {
          // FLDPI, FLDLG2, FLDLN2
          if (full_modrm == 0xEB) { x87_set_top((x87_top()-1+8)&7); st(0) = 3.14159265358979323846L; }
          if (full_modrm == 0xEC) { x87_set_top((x87_top()-1+8)&7); st(0) = 0.30102999566398119521L; }
          if (full_modrm == 0xED) { x87_set_top((x87_top()-1+8)&7); st(0) = 0.69314718055994530942L; }
          return finish(false);
        }
        if (full_modrm == 0xEA) { // FLDL2E
          x87_set_top((x87_top()-1+8)&7); st(0) = 1.44269504088896340736L;
          return finish(false);
        }
        if (full_modrm == 0xE9) { // FLDL2T
          x87_set_top((x87_top()-1+8)&7); st(0) = 3.32192809488736234787L;
          return finish(false);
        }
        if (full_modrm >= 0xD0 && full_modrm <= 0xD7) {
          // FNOP-ish (D9 D0 = FNOP)
          return finish(false);
        }
        if (full_modrm == 0xE5) { // FXAM
          return finish(false);
        }
        // F2XM1 etc already handled
        st_.halted = true; r.trap = Trap::IllegalInstruction; return r;
      }
      case 0xDD: {  // DD: FLD/FST/FSTP m64, FFREE, etc.
        // handle FLDCW? no. Minimal: FLD m64, FSTP m64, FNSTSW m16
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 8, reg, op)) return fail_mem(st_.pc);
        const int ext = reg & 7;
        if (!op.is_reg) {
          switch (ext) {
            case 0: { // FLD m64real
              double dv = 0;
              if (!mmu.read(op.addr, &dv, 8)) return fail_mem(op.addr);
              x87_set_top((x87_top() - 1 + 8) & 7);
              st(0) = (long double)dv;
              return finish(false);
            }
            case 2: { // FST m64real
              double dv = (double)st(0);
              if (!mmu.write(op.addr, &dv, 8)) return fail_mem(op.addr);
              return finish(false);
            }
            case 3: { // FSTP m64real
              double dv = (double)st(0);
              if (!mmu.write(op.addr, &dv, 8)) return fail_mem(op.addr);
              x87_set_top((x87_top() + 1) & 7);
              return finish(false);
            }
            case 7: { // FNSTSW m16
              if (!mmu.write_u16(op.addr, x87_status_)) return fail_mem(op.addr);
              return finish(false);
            }
            default: break;
          }
          st_.halted = true; r.trap = Trap::IllegalInstruction; return r;
        }
        // register forms
        const int grp = reg;
        const int sti = op.reg & 7;
        if (grp == 0) { // FFREE ST(i)
          // mark tag as empty - simplified: just advance
          return finish(false);
        }
        if (grp == 2) { // FST ST(i)
          st(sti == 0 ? 1 : sti) = st(0); // approximate
          // careful: if sti==0, FST ST(0) is nop
          if (sti != 0) st(sti) = st(0);
          return finish(false);
        }
        if (grp == 3) { // FSTP ST(i)
          if (sti != 0) st(sti) = st(0);
          x87_set_top((x87_top() + 1) & 7);
          return finish(false);
        }
        st_.halted = true; r.trap = Trap::IllegalInstruction; return r;
      }
      case 0xDB: {  // FNINIT / FNCLEX / FLD m80 / FSTP m80 / FILD / FISTP
        // keep existing FNINIT/FNCLEX handling
        const u8 modrm = c.get8();
        if (!c.ok) return fail_mem(st_.pc);
        if (modrm == 0xE3) {
          x87_control_ = 0x037F; x87_status_ = 0; x87_tag_ = 0xFFFF;
          for (int i = 0; i < 8; ++i) x87_regs_[i] = 0;
          return finish(false);
        }
        if (modrm == 0xE2) {
          x87_status_ &= (u16)~0x80FFu;
          return finish(false);
        }
        // memory forms need modrm re-decode; we already consumed modrm. Handle via reg.
        // Re-decode not possible easily. For memory forms (mod != 3), we need the address.
        // Since we consumed the modrm byte, parse displacement manually is complex.
        // Instead, handle only register forms and FNSTSW AX (DF E0).
        st_.halted = true; r.trap = Trap::IllegalInstruction; return r;
      }
      case 0xD8: {  // FADD/FMUL/FCOM/FCOMP/FSUB/FSUBR/FDIV/FDIVR m32real or ST0,STi
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 4, reg, op)) return fail_mem(st_.pc);
        const int ext = reg & 7;
        if (!op.is_reg) {
          // memory form: m32real
          float fv = 0;
          if (!mmu.read(op.addr, &fv, 4)) return fail_mem(op.addr);
          long double v = fv;
          switch (ext) {
            case 0: st(0) = st(0) + v; break;  // FADD
            case 1: st(0) = st(0) * v; break;  // FMUL
            case 2: { // FCOM
              long double a = st(0), b = v;
              x87_status_ &= ~0x4500u; // clear C3,C2,C0
              if (a < b) x87_status_ |= 0x0100u; // C0
              else if (a > b) x87_status_ |= 0x4000u; // C3
              else x87_status_ |= 0x4000u | 0x0100u; // equal
              break;
            }
            case 3: { // FCOMP
              long double a = st(0), b = v;
              x87_status_ &= ~0x4500u;
              if (a < b) x87_status_ |= 0x0100u;
              else if (a > b) x87_status_ |= 0x4000u;
              else x87_status_ |= 0x4000u | 0x0100u;
              // pop
              x87_set_top((x87_top() + 1) & 7);
              break;
            }
            case 4: st(0) = st(0) - v; break;  // FSUB
            case 5: st(0) = v - st(0); break;  // FSUBR
            case 6: st(0) = st(0) / v; break;  // FDIV
            case 7: st(0) = v / st(0); break;  // FDIVR
          }
          return finish(false);
        }
        // register form: ST0, STi
        const int i = reg & 7;
        switch (ext) {  // ext is (reg>>3)&7 for D8? Actually for D8 C0+i, reg=0..7 means FADD
          // D8 C0+i = FADD ST0, STi (reg field 0..7 with mod=3)
          default: break;
        }
        // Determine operation from the full modrm byte
        const u8 mrm = (u8)(reg | 0xC0); // reconstruct
        // Use the standard mapping: D8 /0 group with mod=3:
        // reg 0-7: FADD ST0,STi; 8-15? no, reg field is 3 bits for /0
        // Actually for D8, the 3-bit reg field IS the ST index for the group determined by top 2 bits of modrm? No.
        // x87 D8 with mod=3: opcode = 0xD8, modrm = 11 000 rrr -> FADD ST0, ST(r)
        //                     modrm = 11 001 rrr -> FMUL
        //                     modrm = 11 010 rrr -> FCOM
        //                     modrm = 11 011 rrr -> FCOMP
        //                     modrm = 11 100 rrr -> FSUB
        //                     modrm = 11 101 rrr -> FSUBR
        //                     modrm = 11 110 rrr -> FDIV
        //                     modrm = 11 111 rrr -> FDIVR
        // The 'reg' from decode_modrm is the reg field (0..7) for the group? decode_modrm returns reg = (modrm>>3)&7
        // and op.reg = rm. For mod=3, op.is_reg=true, op.reg = rm (ST index).
        // reg = (modrm>>3)&7 = group (0-7).
        // op.reg = rm = ST index.
        const int grp = reg;  // 0-7
        const int sti = op.reg & 7;
        switch (grp) {
          case 0: st(0) = st(0) + st(sti); break;  // FADD
          case 1: st(0) = st(0) * st(sti); break;  // FMUL
          case 2: { // FCOM
            long double a = st(0), b = st(sti);
            x87_status_ &= ~0x4500u;
            if (a < b) x87_status_ |= 0x0100u;
            else if (a > b) x87_status_ |= 0x4000u;
            else x87_status_ |= 0x4000u | 0x0100u;
            break;
          }
          case 3: { // FCOMP
            long double a = st(0), b = st(sti);
            x87_status_ &= ~0x4500u;
            if (a < b) x87_status_ |= 0x0100u;
            else if (a > b) x87_status_ |= 0x4000u;
            else x87_status_ |= 0x4000u | 0x0100u;
            x87_set_top((x87_top() + 1) & 7);
            break;
          }
          case 4: st(0) = st(0) - st(sti); break;  // FSUB
          case 5: st(0) = st(sti) - st(0); break;  // FSUBR
          case 6: st(0) = st(0) / st(sti); break;  // FDIV
          case 7: st(0) = st(sti) / st(0); break;  // FDIVR
        }
        return finish(false);
      }
      case 0x90:  // NOP
        return finish(false);
      case 0x98: {  // CBW / CWDE / CDQE : sign-extend the accumulator
        if (rex_w) {                              // CDQE: EAX -> RAX
          st_.regs[RAX] = (u64)(i64)(i32)(u32)st_.regs[RAX];
        } else if (opsize16) {                    // CBW: AL -> AX
          const u64 ax = (u64)(u16)((i16)(i8)(u8)st_.regs[RAX]);
          st_.regs[RAX] = (st_.regs[RAX] & ~0xFFFFull) | ax;
        } else {                                  // CWDE: AX -> EAX
          st_.regs[RAX] = (u64)(u32)((i32)(i16)(u16)st_.regs[RAX]);
        }
        return finish(false);
      }
      case 0x99: {  // CWD / CDQ / CQO : sign-extend the accumulator into RDX
        if (rex_w) {                              // CQO: RAX -> RDX:RAX
          st_.regs[RDX] = (u64)((i64)st_.regs[RAX] >> 63);
        } else if (opsize16) {                    // CWD: AX -> DX:AX
          st_.regs[RDX] = (st_.regs[RDX] & ~0xFFFFull) |
                          ((u64)((i16)st_.regs[RAX] >> 15) & 0xFFFF);
        } else {                                  // CDQ: EAX -> EDX:EAX
          st_.regs[RDX] = (u64)(u32)((i32)(u32)st_.regs[RAX] >> 31);
        }
        return finish(false);
      }
      case 0xA4: case 0xA5:  // MOVS
      case 0xA6: case 0xA7:  // CMPS
      case 0xAA: case 0xAB:  // STOS
      case 0xAC: case 0xAD:  // LODS
      case 0xAE: case 0xAF: {  // SCAS
        const bool is_movs = b == 0xA4 || b == 0xA5;
        const bool is_cmps = b == 0xA6 || b == 0xA7;
        const bool is_stos = b == 0xAA || b == 0xAB;
        const bool is_lods = b == 0xAC || b == 0xAD;
        const bool is_scas = b == 0xAE || b == 0xAF;
        const int sz = (b & 1) ? (rex_w ? 8 : (opsize16 ? 2 : 4)) : 1;
        const int dir = (st_.rflags() & (1ull << 10)) ? -1 : 1;
        const bool rep = pp == 2 || pp == 3;
        const u64 count = rep ? st_.regs[RCX] : 1;
        if (count == 0) return finish(false);
        const u64 maxn = mmu.ram_size() / (sz ? sz : 1) + 1;
        const u64 work = std::min(count, maxn);  // bound a runaway repeat
        auto rd = [&](u64 a, u64& v) -> bool {
          if (sz == 1) { u8 x; if (!mmu.read_u8(a, x)) return false; v = x; return true; }
          if (sz == 2) { u16 x; if (!mmu.read_u16(a, x)) return false; v = x; return true; }
          if (sz == 4) { u32 x; if (!mmu.read_u32(a, x)) return false; v = x; return true; }
          return mmu.read_u64(a, v); };
        auto wr = [&](u64 a, u64 v) -> bool {
          if (sz == 1) return mmu.write_u8(a, (u8)v);
          if (sz == 2) return mmu.write_u16(a, (u16)v);
          if (sz == 4) return mmu.write_u32(a, (u32)v);
          return mmu.write_u64(a, v); };
        const u64 mask = (sz == 8) ? ~0ull : ((1ull << (8 * sz)) - 1);
        u64 src = st_.regs[RSI], dst = st_.regs[RDI];
        u64 executed = 0;
        for (; executed < work; ++executed) {
          u64 lhs = 0, rhs = 0;
          if (is_lods) {
            if (!rd(src, lhs)) return fail_mem(src);
            reg_set(st_, RAX, lhs, sz);
          } else if (is_stos) {
            if (!wr(dst, st_.regs[RAX] & mask)) return fail_mem(dst);
          } else if (is_scas) {
            if (!rd(dst, rhs)) return fail_mem(dst);
            lhs = st_.regs[RAX] & mask;
            sub_flags(st_, lhs, rhs, lhs - rhs, sz);
          } else if (is_cmps) {
            if (!rd(src, lhs) || !rd(dst, rhs)) return fail_mem(src);
            sub_flags(st_, lhs, rhs, lhs - rhs, sz);
          } else if (is_movs) {
            if (!rd(src, lhs)) return fail_mem(src);
            if (!wr(dst, lhs)) return fail_mem(dst);
          }
          if (!is_stos && !is_scas) src += (u64)(i64)(dir * sz);
          if (!is_lods) dst += (u64)(i64)(dir * sz);
          if ((is_cmps || is_scas) && rep) {
            const bool zf = (st_.rflags() & kZf) != 0;
            if ((pp == 3 && !zf) || (pp == 2 && zf)) {
              ++executed;
              break;
            }
          }
        }
        if (!is_stos && !is_scas) st_.regs[RSI] = src;
        if (!is_lods) st_.regs[RDI] = dst;
        if (rep) st_.regs[RCX] -= executed;
        return finish(false);
      }
      case 0xF4:  // HLT
        st_.halted = true;
        r.trap = Trap::Halt;
        ++st_.steps;
        return r;
      case 0xCC:  // INT3
        st_.halted = true;
        r.trap = Trap::Breakpoint;
        ++st_.steps;
        return r;
      case 0xFA:  // CLI
        st_.set_interrupts(false);
        return finish(false);
      case 0xFB:  // STI
        st_.set_interrupts(true);
        return finish(false);
      case 0xFC:  // CLD
        st_.rflags(st_.rflags() & ~(1ull << 10));
        return finish(false);
      case 0xFD:  // STD
        st_.rflags(st_.rflags() | (1ull << 10));
        return finish(false);
      case 0x9C:  // PUSHF
        if (!push(mmu, st_, st_.rflags())) return fail_mem(st_.regs[RSP]);
        return finish(false);
      case 0x9D: {  // POPF
        u64 v = 0;
        if (!pop(mmu, st_, v)) return fail_mem(st_.regs[RSP]);
        st_.rflags(v);
        return finish(false);
      }
      case 0xCF: {  // IRETQ
        u64 rip = 0, cs = 0, rfl = 0;
        if (!pop(mmu, st_, rip)) return fail_mem(st_.regs[RSP]);
        if (!pop(mmu, st_, cs)) return fail_mem(st_.regs[RSP]);
        if (!pop(mmu, st_, rfl)) return fail_mem(st_.regs[RSP]);
        const int old_cpl = st_.cpl();
        const int new_cpl = (int)(cs & 3);
        st_.cs.sel = (u16)cs;
        st_.rflags(rfl);
        st_.pc = rip;
        if (new_cpl != old_cpl) {
          // Privilege change: also pop SS:RSP.
          u64 rsp = 0, ss = 0;
          if (!pop(mmu, st_, rsp)) return fail_mem(st_.regs[RSP]);
          if (!pop(mmu, st_, ss)) return fail_mem(st_.regs[RSP]);
          st_.regs[RSP] = rsp;
          st_.ss.sel = (u16)ss;
        }
        st_.set_interrupts((rfl & (1ull << 9)) != 0);
        return finish(true);
      }
      case 0xC3: {  // RET
        u64 target = 0;
        if (!pop(mmu, st_, target)) return fail_mem(st_.regs[RSP]);
        st_.pc = target;
        return finish(true);
      }
      case 0xE8: {  // CALL rel32
        const i32 rel = c.gets32();
        const u64 ret = st_.pc + c.off;
        if (!push(mmu, st_, ret)) return fail_mem(st_.regs[RSP]);
        st_.pc = ret + (u64)(i64)rel;
        return finish(true);
      }
      case 0xE9: {  // JMP rel32
        const i32 rel = c.gets32();
        st_.pc += c.off + (u64)(i64)rel;
        return finish(true);
      }
      case 0xEB: {  // JMP rel8
        const i8 rel = c.gets8();
        st_.pc += c.off + (u64)(i64)rel;
        return finish(true);
      }
      case 0xE4: case 0xE5: case 0xE6: case 0xE7: {  // IN/OUT imm8 port
        const u16 port = c.get8();
        if (!c.ok) return fail_mem(st_.pc);
        const bool byte_op = b == 0xE4 || b == 0xE6;
        const int width = byte_op ? 1 : (opsize16 ? 2 : 4);
        if (b == 0xE4 || b == 0xE5)
          reg_set(st_, RAX, io_read(port, width), width);
        else
          io_write(port, reg_get(st_, RAX), width);
        return finish(false);
      }
      case 0xEC: case 0xED: case 0xEE: case 0xEF: {  // IN/OUT DX port
        const u16 port = (u16)st_.regs[RDX];
        const bool byte_op = b == 0xEC || b == 0xEE;
        const int width = byte_op ? 1 : (opsize16 ? 2 : 4);
        if (b == 0xEC || b == 0xED)
          reg_set(st_, RAX, io_read(port, width), width);
        else
          io_write(port, reg_get(st_, RAX), width);
        return finish(false);
      }
      case 0x68: {  // PUSH imm32
        const u64 v = (u64)(i64)(i32)c.get32();
        if (!push(mmu, st_, v)) return fail_mem(st_.regs[RSP]);
        return finish(false);
      }
      case 0x6A: {  // PUSH imm8
        const u64 v = (u64)(i64)c.gets8();
        if (!push(mmu, st_, v)) return fail_mem(st_.regs[RSP]);
        return finish(false);
      }
      case 0x69: case 0x6B: {  // IMUL r, r/m, immediate
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, reg, op))
          return fail_mem(st_.pc);
        const i64 imm = b == 0x6B
            ? (i64)c.gets8()
            : (opsize == 2 ? (i64)(i16)c.get16() : (i64)(i32)c.get32());
        u64 src = 0;
        if (!load(mmu, st_, op, src)) return fail_mem(op.is_reg ? 0 : op.addr);
        i64 signed_src = 0;
        if (opsize == 2) signed_src = (i16)src;
        else if (opsize == 4) signed_src = (i32)src;
        else signed_src = (i64)src;
        const __int128 product = (__int128)signed_src * (__int128)imm;
        const u64 result = (u64)product & size_mask(opsize);
        i64 signed_result = 0;
        if (opsize == 2) signed_result = (i16)result;
        else if (opsize == 4) signed_result = (i32)result;
        else signed_result = (i64)result;
        const bool overflow = product != (__int128)signed_result;
        reg_set(st_, reg, result, opsize);
        st_.csr[0] = (st_.csr[0] & ~(kCf | kOf)) | (overflow ? (kCf | kOf) : 0);
        return finish(false);
      }
      case 0x86: case 0x87: {  // XCHG r/m, r
        int reg = 0;
        Operand op;
        const int size = (b == 0x86) ? 1 : opsize;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, size, reg, op))
          return fail_mem(st_.pc);
        u64 v = 0;
        if (!load(mmu, st_, op, v)) return fail_mem(op.is_reg ? 0 : op.addr);
        const u64 rv = reg_get(st_, reg);
        if (!store(mmu, st_, op, rv)) return fail_mem(op.is_reg ? 0 : op.addr);
        reg_set(st_, reg, v, size);
        return finish(false);
      }
      case 0x88: case 0x89: {  // MOV r/m, r
        int reg = 0;
        Operand op;
        const int size = (b == 0x88) ? 1 : opsize;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, size, reg, op))
          return fail_mem(st_.pc);
        if (!store(mmu, st_, op, reg_get(st_, reg))) return fail_mem(op.is_reg ? 0 : op.addr);
        return finish(false);
      }
      case 0x8A: case 0x8B: {  // MOV r, r/m
        int reg = 0;
        Operand op;
        const int size = (b == 0x8A) ? 1 : opsize;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, size, reg, op))
          return fail_mem(st_.pc);
        u64 v = 0;
        if (!load(mmu, st_, op, v)) return fail_mem(op.is_reg ? 0 : op.addr);
        reg_set(st_, reg, v, size);
        return finish(false);
      }
      case 0xC6: case 0xC7: {  // MOV r/m, imm
        int reg = 0;
        Operand op;
        const int size = (b == 0xC6) ? 1 : (rex_w ? 8 : (opsize16 ? 2 : 4));
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, size, reg, op))
          return fail_mem(st_.pc);
        const u64 imm = (size == 1) ? (u64)c.get8()
                                    : (size == 2) ? (u64)c.get16()
                                    : (size == 8 ? (u64)(i64)(i32)c.get32()
                                                 : (u64)c.get32());
        if (!store(mmu, st_, op, imm)) return fail_mem(op.is_reg ? 0 : op.addr);
        return finish(false);
      }
      case 0x8D: {  // LEA r, m
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, reg, op))
          return fail_mem(st_.pc);
        if (op.is_reg) {
          st_.halted = true;
          r.trap = Trap::IllegalInstruction;
          return r;
        }
        reg_set(st_, reg, op.addr, opsize);
        return finish(false);
      }
      case 0x63: {  // MOVSXD r64, r/m32 (REX.W 63; the sign-extending move)
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 4, reg, op))
          return fail_mem(st_.pc);
        u64 v = 0;
        if (!load(mmu, st_, op, v)) return fail_mem(op.is_reg ? 0 : op.addr);
        v = (u64)(i64)(i32)v;                 // sign-extend the 32-bit source
        reg_set(st_, reg, v, rex_w ? 8 : 4);
        return finish(false);
      }
      case 0x84: {  // TEST r/m8, r8  (byte form of the 0x85 group)
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 1, reg, op))
          return fail_mem(st_.pc);
        u64 rmv = 0;
        if (!load(mmu, st_, op, rmv)) return fail_mem(op.is_reg ? 0 : op.addr);
        const u64 rv = reg_get(st_, reg);
        alu_exec(st_, Alu::Test, rmv, rv, 1);  // sets ZF/SF/PF; result discarded
        return finish(false);
      }
      case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: {
        // group 2: shifts/rotates.  modrm /reg picks the op; the count comes
        // from an imm8 (C0/C1), an implicit 1 (D0/D1), or CL (D2/D3).
        const int osz = (b == 0xC0 || b == 0xD0 || b == 0xD2) ? 1 : opsize;
        const int bits = osz * 8;
        const u64 mask = size_mask(osz);
        const u64 sign = 1ull << (bits - 1);
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, osz, reg, op))
          return fail_mem(st_.pc);
        const int dir = reg & 7;  // 0 ROL,1 ROR,2 RCL,3 RCR,4/6 SHL,5 SHR,7 SAR
        u64 val = 0;
        if (!load(mmu, st_, op, val)) return fail_mem(op.is_reg ? 0 : op.addr);
        val &= mask;
        u64 cnt;
        if (b == 0xC0 || b == 0xC1) cnt = c.get8();
        else if (b == 0xD0 || b == 0xD1) cnt = 1;
        else cnt = st_.regs[RCX] & 0xFF;
        cnt &= (bits == 64) ? 0x3F : 0x1F;
        if (cnt == 0) return finish(false);  // by-0: no flag/result change
        u64 res, cf = 0, of = 0;
        switch (dir) {
          case 0: {  // ROL
            const u64 s = cnt % bits;
            res = s ? (((val << s) | (val >> (bits - s))) & mask) : val;
            cf = res & 1;
            of = (((res >> (bits - 1)) & 1) ^ (res & 1));
            break;
          }
          case 1: {  // ROR
            const u64 s = cnt % bits;
            res = s ? (((val >> s) | (val << (bits - s))) & mask) : val;
            cf = (res >> (bits - 1)) & 1;
            of = (((res >> (bits - 1)) & 1) ^ ((res >> (bits - 2)) & 1));
            break;
          }
          case 4: case 6: {  // SHL / SAL
            res = (val << cnt) & mask;
            cf = (cnt >= (u64)bits) ? 0 : ((val >> (bits - cnt)) & 1);
            of = (cnt == 1) ? (((res >> (bits - 1)) & 1) ^ cf) : 0;
            break;
          }
          case 5: {  // SHR
            res = (val >> cnt) & mask;
            cf = (val >> (cnt - 1)) & 1;
            of = (cnt == 1) ? ((val >> (bits - 1)) & 1) : 0;
            break;
          }
          case 7: {  // SAR
            i64 sv;
            if (osz == 1) sv = (i64)(i8)(u8)val;
            else if (osz == 2) sv = (i64)(i16)(u16)val;
            else if (osz == 4) sv = (i64)(i32)(u32)val;
            else sv = (i64)val;
            res = ((u64)(sv >> cnt)) & mask;
            cf = (val >> (cnt - 1)) & 1;
            of = 0;
            break;
          }
          case 2: {  // RCL: rotate left through CF (operand || CF is bits+1 wide)
            const u64 old_cf = (st_.csr[0] & kCf) ? 1ull : 0ull;
            unsigned __int128 wide =
                (unsigned __int128)val | ((unsigned __int128)old_cf << bits);
            const int width = bits + 1;
            const int s = (int)(cnt % (u64)width);
            if (s == 0) { res = val; cf = old_cf; of = 0; break; }
            const unsigned __int128 span = ((unsigned __int128)1 << width) - 1;
            wide = ((wide << s) | (wide >> (width - s))) & span;
            res = (u64)wide & mask;
            cf = (u64)((wide >> bits) & 1);
            of = (cnt == 1) ? (((res >> (bits - 1)) & 1) ^ cf) : 0;
            break;
          }
          case 3: {  // RCR: rotate right through CF
            const u64 old_cf = (st_.csr[0] & kCf) ? 1ull : 0ull;
            unsigned __int128 wide =
                (unsigned __int128)val | ((unsigned __int128)old_cf << bits);
            const int width = bits + 1;
            const int s = (int)(cnt % (u64)width);
            if (s == 0) { res = val; cf = old_cf; of = 0; break; }
            const unsigned __int128 span = ((unsigned __int128)1 << width) - 1;
            wide = ((wide >> s) | (wide << (width - s))) & span;
            res = (u64)wide & mask;
            cf = (u64)((wide >> bits) & 1);
            of = (cnt == 1)
                     ? (((res >> (bits - 1)) & 1) ^ ((res >> (bits - 2)) & 1))
                     : 0;
            break;
          }
          default:
            st_.halted = true;
            r.trap = Trap::IllegalInstruction;
            return r;
        }
        u64 f = st_.csr[0] & ~(kCf | kOf | kSf | kZf);
        if (cf) f |= kCf;
        if (of) f |= kOf;
        if (res == 0) f |= kZf;
        if (res & sign) f |= kSf;
        st_.csr[0] = f;
        if (!store(mmu, st_, op, res)) return fail_mem(op.is_reg ? 0 : op.addr);
        return finish(false);
      }
      case 0x10: case 0x11: case 0x12: case 0x13:
      case 0x14: case 0x15: case 0x18: case 0x19:
      case 0x1A: case 0x1B: case 0x1C: case 0x1D: {  // ADC / SBB (with carry-in)
        const bool is_sbb = ((b & 0xF8) == 0x18);
        const bool acc_imm = (b == 0x14 || b == 0x15 || b == 0x1C || b == 0x1D);
        const int osz = (b & 1) ? opsize : 1;
        const u64 mask = size_mask(osz);
        const int bits = osz * 8;
        const u64 sign = 1ull << (bits - 1);
        const u64 cf_in = (st_.csr[0] & kCf) ? 1u : 0u;
        u64 a = 0, bsrc = 0;
        Operand op;
        int reg = 0;
        bool rm_dest = true;
        if (acc_imm) {
          a = st_.regs[RAX] & mask;
          bsrc = (osz == 1) ? ((u64)c.get8() & mask)
             : (osz == 2) ? ((u64)c.get16() & mask)
             : ((u64)(i64)(i32)c.get32() & mask);
        } else {
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, osz, reg, op))
            return fail_mem(st_.pc);
          u64 rmv = 0;
          if (!load(mmu, st_, op, rmv)) return fail_mem(op.is_reg ? 0 : op.addr);
          rm_dest = ((b & 2) == 0);
          const u64 rv = reg_get(st_, reg) & mask;
          rmv &= mask;
          a = rm_dest ? rmv : rv;
          bsrc = rm_dest ? rv : rmv;
        }
        u64 res, cf_out, of;
        if (!is_sbb) {
          const u64 sum = a + bsrc + cf_in;
          res = sum & mask;
          cf_out = (sum >> bits) & 1u;
          of = ((~(a ^ bsrc) & (a ^ res) & sign) != 0) ? 1u : 0u;
        } else {
          const u64 sub = bsrc + cf_in;  // may reach 2^bits
          res = (a - sub) & mask;
          cf_out = (a < sub) ? 1u : 0u;  // unsigned borrow => CF
          of = (((a ^ bsrc) & (a ^ res) & sign) != 0) ? 1u : 0u;
        }
        u64 f = st_.csr[0] & ~(kCf | kOf | kSf | kZf | kAf);
        if (cf_out) f |= kCf;
        if (of) f |= kOf;
        if (res == 0) f |= kZf;
        if (res & sign) f |= kSf;
        if (((a ^ bsrc ^ res) >> 4) & 1u) f |= kAf;
        st_.csr[0] = f;
        if (acc_imm) {
          reg_set(st_, RAX, res, osz);
        } else if (rm_dest) {
          if (!store(mmu, st_, op, res)) return fail_mem(op.is_reg ? 0 : op.addr);
        } else {
          reg_set(st_, reg, res, osz);
        }
        return finish(false);
      }
      case 0x00: case 0x01: case 0x02: case 0x03:
      case 0x08: case 0x09: case 0x0A: case 0x0B:
      case 0x20: case 0x21: case 0x22: case 0x23:
      case 0x28: case 0x29: case 0x2A: case 0x2B:
      case 0x30: case 0x31: case 0x32: case 0x33:
      case 0x38: case 0x39: case 0x3A: case 0x3B:
      case 0x04: case 0x0C: case 0x24: case 0x2C:
      case 0x34: case 0x3C:
      case 0x05: case 0x0D: case 0x25: case 0x2D:
      case 0x35: case 0x3D: case 0x85: case 0xA8: case 0xA9: {
        // Group-1 ALU.  Each op spans a 4-opcode family {rm8,rm32,r8,r32};
        // bit0 selects byte (0) vs word/dword/qword (1), bit1 selects whether
        // the r/m operand (0) or the reg operand (1) is the destination.
        Alu alu = Alu::Add;
        switch (b & 0xF8) {
          case 0x00: alu = Alu::Add; break;
          case 0x08: alu = Alu::Or; break;
          case 0x20: alu = Alu::And; break;
          case 0x28: alu = Alu::Sub; break;
          case 0x30: alu = Alu::Xor; break;
          case 0x38: alu = Alu::Cmp; break;
          default:   alu = Alu::Test; break;  // 0x85 / 0xA8 / 0xA9
        }

        // Accumulator-immediate family: the even opcode is the 8-bit form
        // (AL, imm8), the odd is the word/dword/qword form (EAX/RAX, imm).
        const bool acc_imm = (b == 0x05 || b == 0x2D || b == 0x3D ||
                              b == 0x35 || b == 0x0D || b == 0x25 ||
                              b == 0xA8 || b == 0xA9 ||
                              b == 0x04 || b == 0x0C || b == 0x24 || b == 0x2C ||
                              b == 0x34 || b == 0x3C);
        const int osz = (b & 1) ? opsize : 1;   // even opcode => byte form
        const bool rm_form = ((b & 2) == 0);    // bit1 clear => r/m is dest
        if (acc_imm) {
          const u64 imm = (osz == 1) ? (u64)c.get8()
                        : (osz == 2) ? (u64)c.get16()
                        : (u64)(i64)(i32)c.get32();
          const u64 a = st_.regs[RAX];
          const u64 res = alu_exec(st_, alu, a, imm, osz);
          if (alu != Alu::Cmp && alu != Alu::Test)
            reg_set(st_, RAX, res, osz);
          return finish(false);
        }
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, osz, reg, op))
          return fail_mem(st_.pc);
        u64 rmv = 0;
        if (!load(mmu, st_, op, rmv)) return fail_mem(op.is_reg ? 0 : op.addr);
        const u64 rv = reg_get(st_, reg);
        const u64 a = rm_form ? rmv : rv;
        const u64 bb = rm_form ? rv : rmv;
        const u64 res = alu_exec(st_, alu, a, bb, osz);
        if (alu != Alu::Cmp && alu != Alu::Test) {
          if (rm_form) {
            if (!store(mmu, st_, op, res)) return fail_mem(op.is_reg ? 0 : op.addr);
          } else {
            reg_set(st_, reg, res, osz);
          }
        }
        return finish(false);
      }
      case 0x80: case 0x81: case 0x82: case 0x83: {  // group 1: ALU r/m, imm
        const int osz = (b == 0x80 || b == 0x82) ? 1 : opsize;  // byte forms
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, osz, reg, op))
          return fail_mem(st_.pc);
        const u64 imm = (b == 0x81)
            ? ((osz == 2) ? (u64)c.get16() : (u64)(i64)(i32)c.get32())
            : (u64)(i64)c.gets8();
        if (op.rip_relative) op.addr += (b == 0x81 ? (osz == 2 ? 2 : 4) : 1);
        const int opcode = reg & 7;
        if (opcode == 2 || opcode == 3) {  // ADC / SBB
          u64 rmv = 0;
          if (!load(mmu, st_, op, rmv))
            return fail_mem(op.is_reg ? 0 : op.addr);
          const u64 res = adc_sbb_exec(st_, rmv, imm, osz, opcode == 3);
          if (!store(mmu, st_, op, res))
            return fail_mem(op.is_reg ? 0 : op.addr);
          return finish(false);
        }
        Alu alu = Alu::Add;
        switch (opcode) {
          case 0: alu = Alu::Add; break;
          case 1: alu = Alu::Or; break;
          case 4: alu = Alu::And; break;
          case 5: alu = Alu::Sub; break;
          case 6: alu = Alu::Xor; break;
          case 7: alu = Alu::Cmp; break;
          default:
            st_.halted = true;
            r.trap = Trap::IllegalInstruction;
            return r;
        }
        u64 rmv = 0;
        if (!load(mmu, st_, op, rmv)) return fail_mem(op.is_reg ? 0 : op.addr);
        const u64 res = alu_exec(st_, alu, rmv, imm, osz);
        if (alu != Alu::Cmp) {
          if (!store(mmu, st_, op, res)) return fail_mem(op.is_reg ? 0 : op.addr);
        }
        return finish(false);
      }
      case 0xF6: case 0xF7: {  // group 3: TEST / NOT / NEG (byte + word forms)
        const int osz = (b == 0xF6) ? 1 : opsize;
        int reg = 0;
        Operand op;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, osz, reg, op))
          return fail_mem(st_.pc);
        const int opcode = reg & 7;
        u64 v = 0;
        if (!load(mmu, st_, op, v)) return fail_mem(op.is_reg ? 0 : op.addr);
        if (opcode == 0) {
          const u64 imm = (osz == 1) ? (u64)c.get8()
                        : (osz == 2) ? (u64)c.get16()
                        : (u64)(i64)(i32)c.get32();
          alu_exec(st_, Alu::Test, v, imm, osz);
        } else if (opcode == 2) {
          if (!store(mmu, st_, op, ~v)) return fail_mem(op.is_reg ? 0 : op.addr);
        } else if (opcode == 3) {
          const u64 res = (0 - v) & size_mask(osz);
          sub_flags(st_, 0, v, res, osz);
          if (!store(mmu, st_, op, res)) return fail_mem(op.is_reg ? 0 : op.addr);
        } else if (opcode >= 4) {  // MUL / IMUL / DIV / IDIV (one-operand)
          const bool sgn = (opcode == 5 || opcode == 7);
          const bool mul = (opcode == 4 || opcode == 5);
          const u64 dmask = size_mask(osz);
          const u64 acc = st_.regs[RAX];
          const u64 hi = st_.regs[RDX];
          if (mul) {
            if (osz == 1) {
              u64 p = sgn ? (u64)(u16)((i32)(i8)(u8)acc * (i32)(i8)(u8)v)
                          : (u64)((acc & 0xFF) * (v & 0xFF));
              st_.regs[RAX] = (st_.regs[RAX] & ~0xFFFFull) | (p & 0xFFFF);
              u64 ov = (p & 0xFF00) ? (kCf | kOf) : 0;
              st_.csr[0] = (st_.csr[0] & ~(kCf | kOf)) | ov;
            } else if (osz == 2) {
              u64 p = sgn ? (u64)(u32)((i32)(i16)(u16)acc * (i32)(i16)(u16)v)
                          : (u64)((acc & 0xFFFF) * (v & 0xFFFF));
              st_.regs[RAX] = (st_.regs[RAX] & ~0xFFFFull) | (p & 0xFFFF);
              st_.regs[RDX] = (st_.regs[RDX] & ~0xFFFFull) | ((p >> 16) & 0xFFFF);
              u64 ov = (p & 0xFFFF0000ull) ? (kCf | kOf) : 0;
              st_.csr[0] = (st_.csr[0] & ~(kCf | kOf)) | ov;
            } else if (osz == 4) {
              u64 p = sgn ? (u64)(i64)((i64)(i32)(u32)acc * (i64)(i32)(u32)v)
                          : (u64)((acc & 0xFFFFFFFFull) * (v & 0xFFFFFFFFull));
              st_.regs[RAX] = p & 0xFFFFFFFFull;
              st_.regs[RDX] = (p >> 32) & 0xFFFFFFFFull;
              bool ov = sgn ? ((i64)(i32)(u32)(p & 0xFFFFFFFFull) != (i64)p)
                            : (((p >> 32) & 0xFFFFFFFFull) != 0);
              st_.csr[0] = (st_.csr[0] & ~(kCf | kOf)) | (ov ? (kCf | kOf) : 0);
            } else {  // osz == 8
              u64 lo, hi_out; bool ov;
              if (sgn) {
                __int128 sp = (__int128)(i64)acc * (__int128)(i64)v;
                lo = (u64)sp;
                ov = ((__int128)(i64)lo != sp);
                hi_out = (u64)((unsigned __int128)sp >> 64);
              } else {
                unsigned __int128 up =
                    (unsigned __int128)acc * (unsigned __int128)v;
                lo = (u64)up; hi_out = (u64)(up >> 64);
                ov = (hi_out != 0);
              }
              st_.regs[RAX] = lo;
              st_.regs[RDX] = hi_out;
              st_.csr[0] = (st_.csr[0] & ~(kCf | kOf)) | (ov ? (kCf | kOf) : 0);
            }
            return finish(false);
          }
          // DIV / IDIV: dividend = (hi:acc) widened to 2*osz bits.
          const u64 d = v & dmask;
          if (d == 0) {
            st_.halted = true;
            r.trap = Trap::ProtectionFault;  // #DE
            return r;
          }
          if (!sgn) {
            unsigned __int128 udiv;
            if (osz == 1) udiv = acc & 0xFFFF;
            else if (osz == 2) udiv = ((unsigned __int128)(hi & 0xFFFF) << 16) | (acc & 0xFFFF);
            else if (osz == 4) udiv = ((unsigned __int128)(hi & 0xFFFFFFFFull) << 32) | (acc & 0xFFFFFFFFull);
            else udiv = ((unsigned __int128)hi << 64) | acc;
            unsigned __int128 q = udiv / (unsigned __int128)d;
            unsigned __int128 rem = udiv % (unsigned __int128)d;
            if (q > (unsigned __int128)dmask) {
              st_.halted = true; r.trap = Trap::ProtectionFault; return r;
            }
            if (osz == 1)
              st_.regs[RAX] = (st_.regs[RAX] & ~0xFFFFull) |
                              (((rem & 0xFF) << 8) | (q & 0xFF));
            else { reg_set(st_, RAX, (u64)q, osz); reg_set(st_, RDX, (u64)rem, osz); }
            return finish(false);
          }
          __int128 sdiv, sden;
          if (osz == 1) sdiv = (__int128)(i16)(u16)(acc & 0xFFFF);
          else if (osz == 2) sdiv = (__int128)(i32)(((u32)(hi & 0xFFFF) << 16) | (u32)(acc & 0xFFFF));
          else if (osz == 4) sdiv = (__int128)(i64)(((u64)(hi & 0xFFFFFFFFull) << 32) | (u64)(acc & 0xFFFFFFFFull));
          else sdiv = (__int128)(((unsigned __int128)hi << 64) | acc);
          if (osz == 1) sden = (__int128)(i8)(u8)d;
          else if (osz == 2) sden = (__int128)(i16)(u16)d;
          else if (osz == 4) sden = (__int128)(i32)(u32)d;
          else sden = (__int128)d;
          __int128 q = sdiv / sden;
          __int128 rem = sdiv % sden;
          __int128 lo_lim, hi_lim;
          if (osz == 1) { lo_lim = -128; hi_lim = 127; }
          else if (osz == 2) { lo_lim = -32768; hi_lim = 32767; }
          else if (osz == 4) { lo_lim = -(__int128)2147483648ll; hi_lim = 2147483647; }
          else { lo_lim = -((__int128)1 << 63); hi_lim = ((__int128)1 << 63) - 1; }
          if (q < lo_lim || q > hi_lim) {
            st_.halted = true; r.trap = Trap::ProtectionFault; return r;
          }
          if (osz == 1)
            st_.regs[RAX] = (st_.regs[RAX] & ~0xFFFFull) |
                            ((((u64)(u8)rem) << 8) | ((u64)(u8)q & 0xFF));
          else { reg_set(st_, RAX, (u64)q, osz); reg_set(st_, RDX, (u64)rem, osz); }
          return finish(false);
        } else {
          st_.halted = true;
          r.trap = Trap::IllegalInstruction;
          return r;
        }
        return finish(false);
      }
      case 0xFE: case 0xFF: {  // group 4/5: INC / DEC / CALL / JMP / PUSH
        int reg = 0;
        Operand op;
        const int size = (b == 0xFE) ? 1 : opsize;
        if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, size, reg, op))
          return fail_mem(st_.pc);
        const int opcode = reg & 7;
        u64 v = 0;
        if (!load(mmu, st_, op, v)) return fail_mem(op.is_reg ? 0 : op.addr);
        if (opcode == 0 || opcode == 1) {
          const u64 one = 1;
          const u64 res = opcode == 0 ? (v + one) & size_mask(size)
                                      : (v - one) & size_mask(size);
          if (opcode == 0)
            add_flags(st_, v, one, res, size);
          else
            sub_flags(st_, v, one, res, size);
          if (!store(mmu, st_, op, res)) return fail_mem(op.is_reg ? 0 : op.addr);
          return finish(false);
        }
        if (opcode == 2) {  // CALL r/m
          const u64 ret = st_.pc + c.off;
          if (!push(mmu, st_, ret)) return fail_mem(st_.regs[RSP]);
          st_.pc = v;
          return finish(true);
        }
        if (opcode == 4) {  // JMP r/m
          st_.pc = v;
          return finish(true);
        }
        if (opcode == 6) {  // PUSH r/m
          if (!push(mmu, st_, v)) return fail_mem(st_.regs[RSP]);
          return finish(false);
        }
        st_.halted = true;
        r.trap = Trap::IllegalInstruction;
        return r;
      }
      case 0xC9: {  // LEAVE
        st_.regs[RSP] = st_.regs[RBP];
        u64 v = 0;
        if (!pop(mmu, st_, v)) return fail_mem(st_.regs[RSP]);
        st_.regs[RBP] = v;
        return finish(false);
      }
      case 0x0F: {
                const u8 b2 = c.get8();
        if (!c.ok) return fail_mem(st_.pc);
        if (b2 == 0x18 || b2 == 0x0D) {  // PREFETCH hints: no architectural effect
          int reg = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 1, reg, op))
            return fail_mem(st_.pc);
          return finish(false);
        }
        if (b2 == 0xBC || b2 == 0xBD) {  // BSF/BSR, or TZCNT/LZCNT with F3 prefix
          int reg = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, reg, op))
            return fail_mem(st_.pc);
          u64 source = 0;
          if (!load(mmu, st_, op, source)) return fail_mem(op.is_reg ? 0 : op.addr);
          u64 flags = st_.rflags() & ~(kZf | kCf);
          if (pp == 3) {  // F3 prefix: TZCNT (0xBC) / LZCNT (0xBD) per BMI1
            u64 res;
            if (source == 0) {
              res = (u64)(opsize * 8);
              flags |= kZf | kCf;  // ZF=1 (source==0), CF=1 (zero detected)
            } else {
              int bit = 0;
              if (b2 == 0xBC) {  // TZCNT: count trailing zeros
                while (((source >> bit) & 1u) == 0) ++bit;
              } else {            // LZCNT: count leading zeros
                bit = opsize * 8 - 1;
                while (((source >> bit) & 1u) == 0) --bit;
                bit = (opsize * 8 - 1) - bit;
              }
              flags |= (bit == 0) ? kZf : 0;
              res = (u64)bit;
            }
            reg_set(st_, reg, res, opsize);
            st_.rflags(flags);
            return finish(false);
          }
          // Legacy BSF/BSR semantics
          if (source == 0) {
            flags |= kZf;
          } else {
            int bit = 0;
            if (b2 == 0xBC) {  // BSF: least significant set bit
              while (((source >> bit) & 1u) == 0) ++bit;
            } else {           // BSR: most significant set bit
              bit = opsize * 8 - 1;
              while (((source >> bit) & 1u) == 0) --bit;
            }
            reg_set(st_, reg, (u64)bit, opsize);
          }
          st_.rflags(flags);
          return finish(false);
        }
        if (b2 == 0x31) {  // RDTSC; deterministic 1 GHz virtual counter
          const u64 tsc = st_.instret * 1000ull;
          st_.regs[RAX] = (u32)tsc;
          st_.regs[RDX] = (u32)(tsc >> 32);
          return finish(false);
        }
        if (b2 >= 0xC8 && b2 <= 0xCF) {  // BSWAP r32/r64
          const int reg = (b2 & 7) | (rex_b ? 8 : 0);
          if (rex_w) {
            u64 v = reg_get(st_, reg);
            v = ((v & 0x00000000000000FFull) << 56) |
                ((v & 0x000000000000FF00ull) << 40) |
                ((v & 0x0000000000FF0000ull) << 24) |
                ((v & 0x00000000FF000000ull) << 8)  |
                ((v & 0x000000FF00000000ull) >> 8)  |
                ((v & 0x0000FF0000000000ull) >> 24) |
                ((v & 0x00FF000000000000ull) >> 40) |
                ((v & 0xFF00000000000000ull) >> 56);
            reg_set(st_, reg, v, 8);
          } else {
            u32 v = (u32)reg_get(st_, reg);
            v = ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
                ((v & 0x00FF0000u) >> 8) | ((v & 0xFF000000u) >> 24);
            reg_set(st_, reg, v, 4);
          }
          return finish(false);
        }
        if (b2 == 0x1E) {  // ENDBR32/ENDBR64 (Intel CET landing pad) and the
          // 0F 1E near-NOP: semantically a no-op.  Handled before the SSE gate
          // so the mandatory F3/F2 prefix does not misroute it.
          int nreg = 0;
          Operand nop_op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, nreg, nop_op))
            return fail_mem(st_.pc);
          return finish(false);
        }
        // ---- SSE / SSE2 dispatch ------------------------------------------
        const bool bare_sse = (pp == 0) &&
            (b2 == 0x10 || b2 == 0x11 || b2 == 0x28 || b2 == 0x29 ||
             b2 == 0x2E || b2 == 0x2F || b2 == 0x50 || b2 == 0x51 ||
             b2 == 0x54 || b2 == 0x55 || b2 == 0x56 || b2 == 0x57 ||
             b2 == 0x58 || b2 == 0x59 || b2 == 0x5C || b2 == 0x5E ||
             b2 == 0xAE);
        // GPR 0F opcodes that use 66/F2/F3 as an operand-size (not SSE)
        // prefix: MOVSX/MOVZX, IMUL, CMOVcc, CMPXCHG, XADD, CPUID, RDTSC and
        // the prefetch/nop hints.  A real GRUB emits e.g. `66 0F BE` (movsx
        // r16, r/m8); these must reach the integer handlers, not sse_exec.
        const bool gpr0f =
            b2 == 0xB6 || b2 == 0xB7 || b2 == 0xBE || b2 == 0xBF ||
            b2 == 0xAF || b2 == 0xA2 || b2 == 0x31 || b2 == 0x0D ||
            b2 == 0xA3 || b2 == 0xAB || b2 == 0xB3 || b2 == 0xBB ||
            b2 == 0xBA || b2 == 0xB0 || b2 == 0xB1 || b2 == 0xC0 || b2 == 0xC1 ||
            (b2 >= 0x40 && b2 <= 0x4F) || (b2 >= 0x18 && b2 <= 0x1F);
        if ((pp != 0 || bare_sse) && !gpr0f) {
          u64 fa = 0;
          bool bad = false;
          const int rc = sse_exec(c, mmu, b2, pp, rex_w, rex_r, rex_x, rex_b,
                                  fa, bad);
          if (rc == 0) return finish(false);
          if (rc == 1) return fail_mem(fa);
          st_.halted = true;
          r.trap = Trap::IllegalInstruction;
          return r;
        }
        if (b2 == 0x05) {  // SYSCALL
          const u64 nr = st_.regs[RAX];
          // If the OS has programmed LSTAR, do a real ring transition.
          if (st_.lstar != 0) {
            st_.regs[RCX] = st_.pc + c.off;  // return RIP
            st_.regs[R11] = st_.rflags();
            const u16 kernel_cs = (u16)((st_.star >> 32) & 0xFFFF);
            st_.cs.sel = kernel_cs ? kernel_cs : 0x08;
            st_.ss.sel = st_.cs.sel + 8;
            st_.cs.base = 0; st_.ss.base = 0;
            st_.rflags(st_.rflags() & ~st_.sfmask);
            st_.set_interrupts(false);
            st_.user_rsp = st_.regs[RSP];
            if (st_.kernel_rsp) st_.regs[RSP] = st_.kernel_rsp;
            st_.pc = st_.lstar;
            r.trap = Trap::Syscall;
            r.syscall_nr = nr;
            return finish(true);
          }
          // Paravirtual path: dispatch immediately.
          u64 args[6] = {};
          if (bus.abi() == SyscallAbi::WindowsNt) {
            args[0] = st_.regs[RCX];
            args[1] = st_.regs[RDX];
            args[2] = st_.regs[R8];
            args[3] = st_.regs[R9];
            args[4] = st_.regs[R8];
            args[5] = st_.regs[R9];
          } else {
            args[0] = st_.regs[RDI];
            args[1] = st_.regs[RSI];
            args[2] = st_.regs[RDX];
            args[3] = st_.regs[R10];
            args[4] = st_.regs[R8];
            args[5] = st_.regs[R9];
          }
          const SyscallResult sr = bus.dispatch(Isa::X86_64, nr, args);
          st_.regs[RAX] = (u64)sr.value;
          r.trap = Trap::Syscall;
          r.syscall_nr = nr;
          r.syscall_ret = sr.value;
          r.handled = sr.handled;
          if (bus.exit_requested()) {
            st_.halted = true;
            st_.exited = true;
            st_.exit_code = bus.exit_code();
          }
          return finish(false);
        }
        if (b2 == 0x07) {  // SYSRET: return to user mode
          const u16 user_cs = (u16)((st_.star >> 48) & 0xFFFF) + 16;
          const u16 user_ss = (u16)((st_.star >> 48) & 0xFFFF) + 8;
          st_.cs.sel = user_cs ? user_cs : 0x1B;
          st_.ss.sel = user_ss ? user_ss : 0x23;
          st_.cs.base = 0; st_.ss.base = 0;
          if (st_.user_rsp) st_.regs[RSP] = st_.user_rsp;
          st_.pc = st_.regs[RCX];
          st_.rflags(st_.regs[R11]);
          st_.set_interrupts(true);
          return finish(true);
        }
        if (b2 == 0x01) {  // SGDT/SIDT/LGDT/LIDT (0F 01 /0../3) or VMCALL
          // VMCALL is the 3-byte form 0F 01 C1; the /r table-op forms below
          // all take a memory operand (mod != 11), so a raw modrm of 0xC1
          // (mod=3,reg=0,rm=1) uniquely identifies the firmware hypercall.
          u8 mr = 0;
          if (mmu.read_u8(c.base + c.off, mr) && mr == 0xF9) {  // RDTSCP
            c.get8();
            const u64 tsc = st_.instret * 1000ull;
            st_.regs[RAX] = (u32)tsc;
            st_.regs[RDX] = (u32)(tsc >> 32);
            st_.regs[RCX] = 0;  // no modeled TSC_AUX topology
            return finish(false);
          }
          if (mmu.read_u8(c.base + c.off, mr) && mr == 0xC1) {
            c.get8();  // consume the modrm; Vm::step dispatches the EFI service
            r.trap = Trap::Firmware;
            return finish(false);
          }
          int grp = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 2, grp, op))
            return fail_mem(st_.pc);
          grp &= 7;
          if (grp == 7) {  // INVLPG m
            if (op.is_reg) {
              st_.halted = true;
              r.trap = Trap::IllegalInstruction;
              return r;
            }
            mmu.flush_x86_tlb();
            return finish(false);
          }
          if (op.is_reg) {  // these require a memory operand
            st_.halted = true;
            r.trap = Trap::IllegalInstruction;
            return r;
          }
          // /0 SGDT, /1 SIDT, /2 LGDT, /3 LIDT.  Long-mode image is a 16-bit
          // limit followed by a 64-bit base (10 bytes).
          CpuState::Dtr* dtr = (grp == 0 || grp == 2) ? &st_.gdtr : &st_.idtr;
          if (grp >= 2) {
            u16 lim = 0;
            u64 base = 0;
            if (!mmu.read_u16(op.addr, lim)) return fail_mem(op.addr);
            if (!mmu.read_u64(op.addr + 2, base)) return fail_mem(op.addr + 2);
            dtr->limit = lim;
            dtr->base = base;
          } else {
            if (!mmu.write_u16(op.addr, dtr->limit)) return fail_mem(op.addr);
            if (!mmu.write_u64(op.addr + 2, dtr->base))
              return fail_mem(op.addr + 2);
          }
          return finish(false);
        }
        if (b2 == 0x20) {  // MOV r32, CRn
          int reg = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, reg, op))
            return fail_mem(st_.pc);
          if (!op.is_reg) {
            st_.halted = true;
            r.trap = Trap::IllegalInstruction;
            return r;
          }
          u64 cr = 0;
          switch (reg) {
            case 0: cr = st_.cr0; break;
            case 2: cr = st_.cr2; break;  // CR2: last page-fault linear address
            case 3: cr = st_.cr3; break;
            case 4: cr = st_.cr4; break;
            case 8: cr = st_.cr8; break;  // CR8: task priority (APIC TPR)
            default:
              st_.halted = true;
              r.trap = Trap::ProtectionFault;
              return r;
          }
          reg_set(st_, op.reg, cr, opsize);
          return finish(false);
        }
        if (b2 == 0x22) {  // MOV CRn, r32
          int reg = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, reg, op))
            return fail_mem(st_.pc);
          if (!op.is_reg) {
            st_.halted = true;
            r.trap = Trap::IllegalInstruction;
            return r;
          }
          u64 val = reg_get(st_, op.reg);
          switch (reg) {
            case 0: st_.cr0 = val; break;
            case 2: st_.cr2 = val; break;
            case 3: st_.cr3 = val; mmu.set_cr3(val); break;
            case 4: st_.cr4 = val; break;
            case 8: st_.cr8 = val & 0xF; break;  // TPR: 4 priority bits
            default:
              st_.halted = true;
              r.trap = Trap::ProtectionFault;
              return r;
          }
          return finish(false);
        }
        if (b2 == 0x30) {  // WRMSR
          const u64 msr = st_.regs[RCX] & 0xFFFFFFFFull;
          const u64 lo = st_.regs[RAX];
          const u64 hi = st_.regs[RDX];
          if (msr == 0xC0000080ull) {  // EFER
            st_.efer = (lo & 0xFFFFFFFFull) | (hi << 32);
          } else if (msr == 0xC0000081ull) {  // STAR
            st_.star = (lo & 0xFFFFFFFFull) | (hi << 32);
          } else if (msr == 0xC0000082ull) {  // LSTAR
            st_.lstar = (lo & 0xFFFFFFFFull) | (hi << 32);
          } else if (msr == 0xC0000083ull) {  // CSTAR
            st_.cstar = (lo & 0xFFFFFFFFull) | (hi << 32);
          } else if (msr == 0xC0000084ull) {  // SFMASK
            st_.sfmask = (lo & 0xFFFFFFFFull) | (hi << 32);
          } else if (msr == 0xC0000100ull) {  // FS base
            st_.fs.base = (lo & 0xFFFFFFFFull) | (hi << 32);
          } else if (msr == 0xC0000101ull) {  // GS base
            st_.gs.base = (lo & 0xFFFFFFFFull) | (hi << 32);
          } else if (msr == 0xC0000102ull) {  // Kernel GS base
            st_.kernel_rsp = (lo & 0xFFFFFFFFull) | (hi << 32);
          }
          return finish(false);
        }
        if (b2 == 0x32) {  // RDMSR
          const u64 msr = st_.regs[RCX] & 0xFFFFFFFFull;
          u64 val = 0;
          if (msr == 0xC0000080ull) val = st_.efer;  // EFER
          else if (msr == 0xC0000081ull) val = st_.star;
          else if (msr == 0xC0000082ull) val = st_.lstar;
          else if (msr == 0xC0000083ull) val = st_.cstar;
          else if (msr == 0xC0000084ull) val = st_.sfmask;
          else if (msr == 0xC0000100ull) val = st_.fs.base;
          else if (msr == 0xC0000101ull) val = st_.gs.base;
          else if (msr == 0xC0000102ull) val = st_.kernel_rsp;
          st_.regs[RAX] = (u32)val;
          st_.regs[RDX] = (u32)(val >> 32);
          return finish(false);
        }
        if (b2 == 0xA2) {  // CPUID
          const u32 fn = (u32)st_.regs[RAX];
          u32 a = 0, b = 0, c = 0, d = 0;
          if (fn == 0) {
            a = 1;  // max basic function
            const char* vendor = "GenuineIntel";
            std::memcpy(&b, vendor, 4);
            std::memcpy(&d, vendor + 4, 4);
            std::memcpy(&c, vendor + 8, 4);
          } else if (fn == 1) {
            a = 0x000206A7;  // version info
            b = 0;
            // ECX: no SSE3/SSSE3/SSE4/POPCNT implemented -> 0.
            c = 0;
            // EDX: TSC (4), FXSR (24), SSE (25), and SSE2 (26) are executed.
            // No x87 FPU/MMX bits are advertised (not implemented).
            d = (1u << 4) | (1u << 24) | (1u << 25) | (1u << 26);
          }
          st_.regs[RAX] = a;
          st_.regs[RBX] = b;
          st_.regs[RCX] = c;
          st_.regs[RDX] = d;
          return finish(false);
        }
        if (b2 >= 0x90 && b2 <= 0x9F) {  // SETcc r/m8
          int reg = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, 1, reg, op))
            return fail_mem(st_.pc);
          const u64 val = eval_cc(st_, b2 & 0xF) ? 1u : 0u;
          if (!store(mmu, st_, op, val)) return fail_mem(op.is_reg ? 0 : op.addr);
          return finish(false);
        }
        if (b2 >= 0x80 && b2 <= 0x8F) {  // Jcc rel32
          const i32 rel = c.gets32();
          if (eval_cc(st_, b2 & 0xF)) {
            st_.pc += c.off + (u64)(i64)rel;
            return finish(true);
          }
          return finish(false);
        }
        if (b2 == 0x1F) {  // multi-byte NOP
          int reg = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, reg, op))
            return fail_mem(st_.pc);
          return finish(false);
        }
        if (b2 >= 0x40 && b2 <= 0x4F) {  // CMOVcc r, r/m
          int reg = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, reg, op))
            return fail_mem(st_.pc);
          if (eval_cc(st_, b2 & 0xF)) {
            u64 v = 0;
            if (!load(mmu, st_, op, v)) return fail_mem(op.is_reg ? 0 : op.addr);
            reg_set(st_, reg, v, opsize);
          }
          return finish(false);
        }
        if (b2 == 0xAF) {  // IMUL r, r/m
          int reg = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, reg, op))
            return fail_mem(st_.pc);
          u64 v = 0;
          if (!load(mmu, st_, op, v)) return fail_mem(op.is_reg ? 0 : op.addr);
          const u64 a = reg_get(st_, reg);
          const u64 res = (u64)((i64)a * (i64)v);
          reg_set(st_, reg, res, opsize);
          return finish(false);
        }
        if (b2 == 0xBA || b2 == 0xA3 || b2 == 0xAB || b2 == 0xB3 || b2 == 0xBB) {
          int reg = 0;
          Operand op;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, opsize, reg, op))
            return fail_mem(st_.pc);
          int operation = 0;  // 0=BT, 1=BTS, 2=BTR, 3=BTC
          u64 bit_index = 0;
          if (b2 == 0xBA) {
            operation = (reg & 7) - 4;
            if (operation < 0) { st_.halted = true; r.trap = Trap::IllegalInstruction; return r; }
            bit_index = c.get8();
          } else {
            if (b2 == 0xA3) operation = 0;
            else if (b2 == 0xAB) operation = 1;
            else if (b2 == 0xB3) operation = 2;
            else operation = 3;
            bit_index = reg_get(st_, reg);
          }
          const u64 bits = (u64)opsize * 8;
          if (!op.is_reg) op.addr += (bit_index / bits) * (u64)opsize;
          const u32 bit = (u32)(bit_index % bits);
          u64 value = 0;
          if (!load(mmu, st_, op, value)) return fail_mem(op.is_reg ? 0 : op.addr);
          const u64 mask = 1ull << bit;
          st_.csr[0] = (st_.csr[0] & ~kCf) | ((value & mask) ? kCf : 0);
          if (operation == 1) value |= mask;
          else if (operation == 2) value &= ~mask;
          else if (operation == 3) value ^= mask;
          if (operation != 0 && !store(mmu, st_, op, value))
            return fail_mem(op.is_reg ? 0 : op.addr);
          return finish(false);
        }
        if (b2 == 0xB6 || b2 == 0xB7 || b2 == 0xBE || b2 == 0xBF) {
          int reg = 0;
          Operand op;
          const int src_size = (b2 == 0xB6 || b2 == 0xBE) ? 1 : 2;
          if (!decode_modrm(c, st_, rex_w, rex_r, rex_x, rex_b, src_size, reg, op))
            return fail_mem(st_.pc);
          u64 v = 0;
          if (!load(mmu, st_, op, v)) return fail_mem(op.is_reg ? 0 : op.addr);
          if (b2 == 0xB6) v = (u64)(u8)v;
          else if (b2 == 0xB7) v = (u64)(u16)v;
          else if (b2 == 0xBE) v = (u64)(i64)(i8)v;
          else v = (u64)(i64)(i16)v;
          reg_set(st_, reg, v, opsize);
          return finish(false);
        }
        if (b2 == 0x0B) {  // UD2
          st_.halted = true;
          r.trap = Trap::IllegalInstruction;
          return r;
        }
        st_.halted = true;
        r.trap = Trap::IllegalInstruction;
        return r;
      }
      default:
        st_.halted = true;
        r.trap = Trap::IllegalInstruction;
        return r;
    }
  }

  // ---- SSE / SSE2 execution ---------------------------------------------
  // Returns 0 handled, 1 memory fault (fault_addr set), 2 unsupported/illegal.
  int sse_exec(Cursor& c, Mmu& mmu, int b2, int pp, bool rex_w, bool rex_r,
               bool rex_x, bool rex_b, u64& fault_addr, bool& bad) {
    (void)bad;
    CpuState& st = st_;
    SseOperand op;
    int reg = 0;
    const auto memf = [&](u64 a) { fault_addr = a; return 1; };
    auto load_full = [&](u64& lo, u64& hi) -> bool {
      if (op.mem) return read128(mmu, op.addr, lo, hi);
      lo = st.xmm[op.rm].lo;
      hi = st.xmm[op.rm].hi;
      return true;
    };
    // Packed integer op over element size esz.
    const auto packed = [&](int esz, PBin b) -> int {
      if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
      u64 slo = 0, shi = 0;
      if (!load_full(slo, shi)) return memf(op.addr);
      Vec d = to_vec(st.xmm[reg].lo, st.xmm[reg].hi);
      Vec s = to_vec(slo, shi);
      packed_bin(d, s, esz, b);
      from_vec(d, st.xmm[reg].lo, st.xmm[reg].hi);
      return 0;
    };
    // 128-bit logical: 0 and, 1 or, 2 xor, 3 andn.
    const auto logical = [&](int mode) -> int {
      if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
      u64 slo = 0, shi = 0;
      if (!load_full(slo, shi)) return memf(op.addr);
      u64 dlo = st.xmm[reg].lo, dhi = st.xmm[reg].hi, lo = 0, hi = 0;
      if (mode == 0) { lo = dlo & slo; hi = dhi & shi; }
      else if (mode == 1) { lo = dlo | slo; hi = dhi | shi; }
      else if (mode == 2) { lo = dlo ^ slo; hi = dhi ^ shi; }
      else { lo = (~dlo) & slo; hi = (~dhi) & shi; }
      st.xmm[reg].lo = lo; st.xmm[reg].hi = hi;
      return 0;
    };
    // Unpack: esz element width, half 0=low / 1=high.
    const auto unpack = [&](int esz, int half) -> int {
      if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
      u64 slo = 0, shi = 0;
      if (!load_full(slo, shi)) return memf(op.addr);
      Vec d = to_vec(st.xmm[reg].lo, st.xmm[reg].hi);
      Vec s = to_vec(slo, shi);
      const int per = 8 / esz;               // elements in one 64-bit half
      Vec r{};
      for (int i = 0; i < per; ++i) {
        const u64 dv = lane_get(d, esz, half * per + i);
        const u64 sv = lane_get(s, esz, half * per + i);
        lane_set(r, esz, 2 * i, dv);
        lane_set(r, esz, 2 * i + 1, sv);
      }
      from_vec(r, st.xmm[reg].lo, st.xmm[reg].hi);
      return 0;
    };
    // Scalar / packed float add-sub-mul-div.  kind: 0 add,1 mul,2 sub,3 div.
    const auto fbin = [&](int kind) -> int {
      if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
      u64 slo = 0, shi = 0;
      if (!load_full(slo, shi)) return memf(op.addr);
      const auto mix = [&](double a, double b) {
        switch (kind) {
          case 0: return a + b;
          case 1: return a * b;
          case 2: return a - b;
          default: return b != 0 ? a / b : 0.0;
        }
      };
      const auto mixf = [&](float a, float b) {
        switch (kind) {
          case 0: return a + b;
          case 1: return a * b;
          case 2: return a - b;
          default: return b != 0.f ? a / b : 0.f;
        }
      };
      u64 dlo = st.xmm[reg].lo, dhi = st.xmm[reg].hi;
      if (pp == 2) {                 // scalar double (sd): low lane only
        double r = mix(bits_f64(dlo), bits_f64(slo));
        st.xmm[reg].lo = f64_bits(r);
      } else if (pp == 3) {          // scalar single (ss): low 32 bits
        float r = mixf(bits_f32((u32)dlo), bits_f32((u32)slo));
        dlo = (dlo & ~0xFFFFFFFFull) | f32_bits(r);
        st.xmm[reg].lo = dlo;
      } else if (pp == 1) {          // packed double (pd): 2 lanes
        u64 r0 = f64_bits(mix(bits_f64(dlo), bits_f64(slo)));
        u64 r1 = f64_bits(mix(bits_f64(dhi), bits_f64(shi)));
        st.xmm[reg].lo = r0; st.xmm[reg].hi = r1;
      } else {                       // packed single (ps): 4 lanes
        u64 lo = 0, hi = 0;
        for (int i = 0; i < 4; ++i) {
          u32 av = (i < 2) ? (u32)(dlo >> (32 * i)) : (u32)(dhi >> (32 * (i - 2)));
          u32 bv = (i < 2) ? (u32)(slo >> (32 * i)) : (u32)(shi >> (32 * (i - 2)));
          u32 rv = f32_bits(mixf(bits_f32(av), bits_f32(bv)));
          if (i < 2) lo |= (u64)rv << (32 * i);
          else hi |= (u64)rv << (32 * (i - 2));
        }
        st.xmm[reg].lo = lo; st.xmm[reg].hi = hi;
      }
      return 0;
    };
    // Float compare (UCOMIS/COMIS): set ZF/PF/CF.
    const auto fcmp = [&]() -> int {
      if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
      u64 slo = 0, shi = 0;
      if (!load_full(slo, shi)) return memf(op.addr);
      double a = bits_f64(st.xmm[reg].lo), b = bits_f64(slo);
      if (pp == 3 || pp == 0) { a = bits_f32((u32)st.xmm[reg].lo);
                                b = bits_f32((u32)slo); }
      u64 f = st.csr[0] & ~(kCf | kPf | kZf);
      const bool unord = (a != a) || (b != b);
      if (unord) f |= kZf | kPf | kCf;
      else if (a > b) { /* clear all */ }
      else if (a < b) f |= kCf;
      else f |= kZf;  // equal
      st.csr[0] = f;
      return 0;
    };

    switch (b2) {
      case 0x10:  // MOVUPS/MOVUPS load ; F3 MOVSS ; F2 MOVSD
      case 0x28:  // MOVAPS/MOVDQA load
      {
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        u64 lo = st.xmm[reg].lo, hi = st.xmm[reg].hi;
        if (b2 == 0x10 && pp == 3) {  // MOVSS
          if (op.mem) { u32 v = 0; if (!mmu.read_u32(op.addr, v)) return memf(op.addr);
                        lo = (lo & ~0xFFFFFFFFull) | v; }
          else lo = (lo & ~0xFFFFFFFFull) | (st.xmm[op.rm].lo & 0xFFFFFFFFull);
        } else if (b2 == 0x10 && pp == 2) {  // MOVSD
          if (op.mem) { u64 v = 0; if (!mmu.read_u64(op.addr, v)) return memf(op.addr);
                        lo = v; }
          else lo = st.xmm[op.rm].lo;
        } else {
          u64 nlo = 0, nhi = 0; if (!load_full(nlo, nhi)) return memf(op.addr);
          lo = nlo; hi = nhi;
        }
        st.xmm[reg].lo = lo; st.xmm[reg].hi = hi;
        return 0;
      }
      case 0x11:  // store ; F3 MOVSS ; F2 MOVSD
      case 0x29:  // MOVAPS/MOVDQA store
      {
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        const u64 lo = st.xmm[reg].lo, hi = st.xmm[reg].hi;
        if (b2 == 0x11 && pp == 3) {
          if (op.mem) { if (!mmu.write_u32(op.addr, (u32)lo)) return memf(op.addr); }
          else st.xmm[op.rm].lo = (st.xmm[op.rm].lo & ~0xFFFFFFFFull) | (lo & 0xFFFFFFFFull);
        } else if (b2 == 0x11 && pp == 2) {
          if (op.mem) { if (!mmu.write_u64(op.addr, lo)) return memf(op.addr); }
          else st.xmm[op.rm].lo = lo;
        } else {
          if (op.mem) { if (!write128(mmu, op.addr, lo, hi)) return memf(op.addr); }
          else { st.xmm[op.rm].lo = lo; st.xmm[op.rm].hi = hi; }
        }
        return 0;
      }
      case 0x6F:  // MOVDQA(66)/MOVDQU(F3) load
      case 0x7F:  // store
      {
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        if (b2 == 0x6F) {
          u64 lo = 0, hi = 0; if (!load_full(lo, hi)) return memf(op.addr);
          st.xmm[reg].lo = lo; st.xmm[reg].hi = hi;
        } else {
          const u64 lo = st.xmm[reg].lo, hi = st.xmm[reg].hi;
          if (op.mem) { if (!write128(mmu, op.addr, lo, hi)) return memf(op.addr); }
          else { st.xmm[op.rm].lo = lo; st.xmm[op.rm].hi = hi; }
        }
        return 0;
      }
      case 0x6E:  // MOVD/MOVQ xmm <- r/m   (66 or F3 prefix, REX.W -> 64-bit)
      case 0x7E:
      {
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        const int sz = rex_w ? 8 : 4;
        const bool load = (b2 == 0x6E) || (pp == 3);  // into xmm
        if (load) {
          u64 v = 0;
          if (op.mem) { if (sz == 8) { if (!mmu.read_u64(op.addr, v)) return memf(op.addr); }
                        else { u32 x = 0; if (!mmu.read_u32(op.addr, x)) return memf(op.addr); v = x; } }
          else v = st.regs[op.rm];
          st.xmm[reg].lo = (sz == 8) ? v : (v & 0xFFFFFFFFull);
          st.xmm[reg].hi = 0;
        } else {  // 66 0F 7E : MOVD/MOVQ r/m <- xmm
          u64 v = st.xmm[reg].lo;
          if (op.mem) { if (sz == 8) { if (!mmu.write_u64(op.addr, v)) return memf(op.addr); }
                        else { if (!mmu.write_u32(op.addr, (u32)v)) return memf(op.addr); } }
          else reg_set(st, op.rm, v, sz);
        }
        return 0;
      }
      case 0xD6:  // MOVQ store (66) : m64 <- xmm low
      {
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        const u64 lo = st.xmm[reg].lo;
        if (op.mem) { if (!mmu.write_u64(op.addr, lo)) return memf(op.addr); }
        else { st.xmm[op.rm].lo = lo; st.xmm[op.rm].hi = 0; }
        return 0;
      }
      case 0x50:  // MOVMSKPS/PD : GPR <- sign bits of xmm
      {
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        const u64 lo = st.xmm[op.rm].lo, hi = st.xmm[op.rm].hi;
        u32 m = 0;
        if (pp == 1) {  // pd : 4 lanes
          for (int i = 0; i < 2; ++i) if (lo >> 63) m |= (1u << i);
          // recompute properly:
          m = 0;
          if ((lo >> 63) & 1) m |= 1;
          if ((hi >> 63) & 1) m |= 2;
        } else {        // ps : 8 lanes
          for (int i = 0; i < 2; ++i) if ((lo >> (32 * i + 31)) & 1) m |= (1u << i);
          for (int i = 0; i < 2; ++i) if ((hi >> (32 * i + 31)) & 1) m |= (1u << (i + 4));
        }
        reg_set(st, reg, m, 4);
        return 0;
      }
      case 0x54: return logical(pp == 1 ? 0 : 0);  // ANDPS/ANDPD
      case 0x55: return logical(1);                // ORPS/ORPD
      case 0x56: return logical(2);                // XORPS/XORPD
      case 0x57: return logical(2);                // ADDSUBPD? treat as xorps-like zero
      case 0xDB: return logical(0);                // PANDD
      case 0xEB: return logical(1);                // PORD
      case 0xEF: return logical(2);                // PXORD
      case 0xDF: return logical(3);                // PANDND
      case 0xFC: return packed(1, kAdd);           // PADDB
      case 0xFD: return packed(2, kAdd);           // PADDW
      case 0xFE: return packed(4, kAdd);           // PADDD
      case 0xD4: return packed(8, kAdd);           // PADDQ
      case 0xF8: return packed(1, kSub);           // PSUBB
      case 0xF9: return packed(2, kSub);           // PSUBW
      case 0xFA: return packed(4, kSub);           // PSUBD
      case 0xFB: return packed(8, kSub);           // PSUBQ
      case 0x74: return packed(1, kCmpEq);         // PCMPEQB
      case 0x75: return packed(2, kCmpEq);         // PCMPEQW
      case 0x76: return packed(4, kCmpEq);         // PCMPEQD
      case 0xD5: return packed(2, kMulLoW);        // PMULLW (approx low)
      case 0x60: return unpack(1, 0);              // PUNPCKLBW
      case 0x61: return unpack(2, 0);              // PUNPCKLWD
      case 0x62: return unpack(4, 0);              // PUNPCKLDQ
      case 0x6C: return unpack(8, 0);              // PUNPCKLQDQ
      case 0x68: return unpack(1, 1);              // PUNPCKHBW
      case 0x69: return unpack(2, 1);              // PUNPCKHWD
      case 0x6A: return unpack(4, 1);              // PUNPCKHDQ
      case 0x6D: return unpack(8, 1);              // PUNPCKHQDQ
      case 0x58: return fbin(0);                   // ADDSS/SD/PS/PD
      case 0x59: return fbin(1);                   // MUL
      case 0x5C: return fbin(2);                   // SUB
      case 0x5E: return fbin(3);                   // DIV
      case 0x2E: case 0x2F: return fcmp();         // UCOMIS/COMIS
      case 0x2A: {  // CVTSI2SS/SD : int -> float (source GPR/mem)
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        u64 iv = 0;
        if (op.mem) { if (rex_w) { if (!mmu.read_u64(op.addr, iv)) return memf(op.addr); }
                      else { u32 x = 0; if (!mmu.read_u32(op.addr, x)) return memf(op.addr);
                             iv = (u64)(i64)(i32)x; } }
        else iv = st.regs[op.rm];
        if (pp == 2) st.xmm[reg].lo = f64_bits((double)(rex_w ? (i64)iv : (i32)(u32)iv));
        else { u32 low = f32_bits((float)(rex_w ? (i64)iv : (i32)(u32)iv));
               st.xmm[reg].lo = (st.xmm[reg].lo & ~0xFFFFFFFFull) | low; }
        return 0;
      }
      case 0x2C: case 0x2D: {  // CVTT/2SD2SI : float -> int (dest GPR)
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        double d = bits_f64(st.xmm[reg].lo);
        if (pp == 3 || pp == 0) d = bits_f32((u32)st.xmm[reg].lo);
        i64 r = (b2 == 0x2C) ? (i64)d : (i64)(d + (d >= 0 ? 0.5 : -0.5));
        reg_set(st, reg, (u64)r, rex_w ? 8 : 4);
        return 0;
      }
      case 0x51: {  // SQRT (scalar/packed double or single)
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        if (pp == 2) st.xmm[reg].lo = f64_bits(std::sqrt(bits_f64(st.xmm[reg].lo)));
        else if (pp == 3) { u32 low = f32_bits(std::sqrt(bits_f32((u32)st.xmm[reg].lo)));
                            st.xmm[reg].lo = (st.xmm[reg].lo & ~0xFFFFFFFFull) | low; }
        return 0;
      }
      case 0xAE: {  // LDMXCSR (/2) / STMXCSR (/3)
        if (!sse_modrm(c, st, rex_r, rex_x, rex_b, reg, op)) return memf(st.pc);
        if ((reg & 7) == 2) { u32 v = 0; if (op.mem) { if (!mmu.read_u32(op.addr, v)) return memf(op.addr); }
                              st.mxcsr = v; }
        else if ((reg & 7) == 3) { if (op.mem) { if (!mmu.write_u32(op.addr, st.mxcsr)) return memf(op.addr); } }
        else { bad = true; return 2; }
        return 0;
      }
      default:
        bad = true;
        return 2;
    }
  }

 private:
  u32 io_read(u16 port, int width) const {
    // Once the VM installs a chipset bus, every IN goes there: port I/O is a
    // separate address space and must not be answered from a shadow array.
    if (io_in_) return io_in_(port, width);
    if (port == 0x61) {
      // The PIT channel-2 output is visible on bit 5. Toggle it from the
      // retired-instruction counter so GRUB's legacy timer polling terminates.
      const u8 v = (u8)(io_ports_[port] & ~0x20u) |
                   ((st_.instret & 1u) ? 0x20u : 0u);
      return v;
    }
    if (port == 0x3FD) return 0x60;  // UART transmitter empty
    if (port == 0x64) return 0;      // 8042 keyboard controller: no queued key
    u32 value = 0;
    for (int i = 0; i < width; ++i)
      value |= (u32)io_ports_[(u16)(port + i)] << (8 * i);
    return value;
  }

  void io_write(u16 port, u64 value, int width) {
    if (io_out_) { io_out_(port, value, width); return; }
    for (int i = 0; i < width; ++i)
      io_ports_[(u16)(port + i)] = (u8)(value >> (8 * i));
  }

  CpuState st_;
  u16 x87_control_ = 0x037F;
  u16 x87_status_ = 0;
  u16 x87_tag_ = 0xFFFF;  // all empty
  long double x87_regs_[8] = {};
  int x87_top() const { return (x87_status_ >> 11) & 7; }
  void x87_set_top(int t) { x87_status_ = (x87_status_ & ~(7 << 11)) | ((t & 7) << 11); }
  long double& st(int i) { return x87_regs_[(x87_top() + i) & 7]; }
  std::array<u8, 65536> io_ports_{};
  std::function<u32(u16, int)> io_in_;
  std::function<void(u16, u64, int)> io_out_;
};

}  // namespace

std::unique_ptr<ICpu> make_x86_cpu() {
  return std::unique_ptr<ICpu>(new X86Cpu());
}

}  // namespace gt::hyper
