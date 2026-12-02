#include "gt/hyper.hpp"

#include <algorithm>
#include <cstring>

namespace gt::hyper {
namespace {

// NZCV lives in csr[0].
constexpr u64 kN = 1ull << 3;
constexpr u64 kZ = 1ull << 2;
constexpr u64 kC = 1ull << 1;
constexpr u64 kV = 1ull << 0;

inline u64 sign_extend(u64 v, unsigned bits) {
  const u64 m = 1ull << (bits - 1);
  v &= (1ull << bits) - 1;
  return (u64)((i64)((v ^ m) - m));
}

inline u64 width_mask(int bits) {
  return bits == 64 ? ~0ull : ((1ull << bits) - 1);
}

class Arm64Cpu final : public ICpu {
 public:
  Arm64Cpu() { st_.isa = Isa::Arm64; }

  Isa isa() const override { return Isa::Arm64; }

  void reset(u64 entry, u64 stack_top) override {
    st_ = CpuState{};
    st_.isa = Isa::Arm64;
    st_.pc = entry;
    st_.regs[31] = stack_top;  // SP
  }

  CpuState& state() override { return st_; }
  const CpuState& state() const override { return st_; }

  StepResult step(Mmu& mmu, SyscallBus& bus) override {
    StepResult r;
    if (st_.halted) {
      r.trap = Trap::Halt;
      return r;
    }

    u64 pa = 0;
    u32 inst = 0;
    if (!mmu.translate(st_.pc, Access::Execute, pa) ||
        !mmu.read_phys_u32(pa, inst)) {
      return fault(r, st_.pc);
    }

    const u64 pc = st_.pc;
    u64 next = pc + 4;
    bool illegal = false;

    const auto wr = [&](int rd, u64 v) {
      if (rd != 31) st_.regs[rd] = v;
    };
    const auto xr = [&](int rn) -> u64 { return rn == 31 ? 0 : st_.regs[rn]; };
    const auto sp = [&](int rn) -> u64 {
      return rn == 31 ? st_.regs[31] : st_.regs[rn];
    };
    const auto set_sp = [&](int rn, u64 v) {
      if (rn == 31)
        st_.regs[31] = v;
      else
        st_.regs[rn] = v;
    };

    // ---- move wide (MOVN / MOVZ / MOVK) ---------------------------------
    if ((inst & 0x1F800000u) == 0x12800000u) {
      const bool sf = (inst >> 31) != 0;
      const int bits = sf ? 64 : 32;
      const u32 opc = (inst >> 29) & 3;
      const int hw = (inst >> 21) & 3;
      const u16 imm16 = (u16)((inst >> 5) & 0xFFFF);
      const int rd = inst & 31;
      const u64 shifted = (u64)imm16 << (hw * 16);
      u64 v = 0;
      if (opc == 2) {
        v = shifted;
      } else if (opc == 0) {
        v = ~shifted;
      } else if (opc == 3) {
        const u64 base = sf ? st_.regs[rd] : (st_.regs[rd] & 0xFFFFFFFFull);
        v = (base & ~(0xFFFFull << (hw * 16))) | shifted;
      } else {
        illegal = true;
      }
      if (!illegal) wr(rd, v & width_mask(bits));
    }
    // ---- add/subtract immediate -----------------------------------------
    else if ((inst & 0x1F000000u) == 0x11000000u) {
      const bool sf = (inst >> 31) != 0;
      const int bits = sf ? 64 : 32;
      const bool sub = ((inst >> 30) & 1) != 0;
      const bool setf = ((inst >> 29) & 1) != 0;
      const bool sh = ((inst >> 22) & 1) != 0;
      u64 imm = (inst >> 10) & 0xFFF;
      if (sh) imm <<= 12;
      const int rn = (inst >> 5) & 31;
      const int rd = inst & 31;
      const u64 mask = width_mask(bits);
      const u64 a = sp(rn) & mask;
      const u64 b = imm & mask;
      const u64 res = (sub ? a - b : a + b) & mask;
      if (setf) set_flags(res, bits, sub ? (a >= b) : (res < a), alu_overflow(a, b, res, bits, sub));
      if (rd == 31 && !setf)
        st_.regs[31] = res;
      else
        wr(rd, res);
    }
    // ---- add/subtract shifted register ----------------------------------
    else if ((inst & 0x1F200000u) == 0x0B000000u) {
      const bool sf = (inst >> 31) != 0;
      const int bits = sf ? 64 : 32;
      const bool sub = ((inst >> 30) & 1) != 0;
      const bool setf = ((inst >> 29) & 1) != 0;
      const int shift_type = (inst >> 22) & 3;
      const int rm = (inst >> 16) & 31;
      const int imm6 = (inst >> 10) & 0x3F;
      const int rn = (inst >> 5) & 31;
      const int rd = inst & 31;
      const u64 mask = width_mask(bits);
      const int sh = imm6 & (bits - 1);
      const u64 a = xr(rn) & mask;
      const u64 b = shift_reg(xr(rm) & mask, shift_type, sh, bits) & mask;
      const u64 res = (sub ? a - b : a + b) & mask;
      if (setf) set_flags(res, bits, sub ? (a >= b) : (res < a), alu_overflow(a, b, res, bits, sub));
      wr(rd, res);
    }
    // ---- logical shifted register ---------------------------------------
    else if ((inst & 0x1F200000u) == 0x0A000000u) {
      const bool sf = (inst >> 31) != 0;
      const int bits = sf ? 64 : 32;
      const u32 opc = (inst >> 29) & 3;
      const int shift_type = (inst >> 22) & 3;
      const int rm = (inst >> 16) & 31;
      const int imm6 = (inst >> 10) & 0x3F;
      const int rn = (inst >> 5) & 31;
      const int rd = inst & 31;
      const u64 mask = width_mask(bits);
      const int sh = imm6 & (bits - 1);
      const u64 a = xr(rn) & mask;
      const u64 b = shift_reg(xr(rm) & mask, shift_type, sh, bits) & mask;
      u64 res = 0;
      if (opc == 0)
        res = a & b;
      else if (opc == 1)
        res = a | b;
      else if (opc == 2)
        res = a ^ b;
      else
        res = a & b;
      res &= mask;
      if (opc == 3) set_logic_flags(res, bits);
      wr(rd, res);
    }
    // ---- load/store, unsigned immediate ---------------------------------
    else if (is_load_store_imm(inst)) {
      const int size = (inst >> 30) & 3;
      const u32 opc = (inst >> 22) & 3;
      const u64 imm12 = (inst >> 10) & 0xFFF;
      const int rn = (inst >> 5) & 31;
      const int rt = inst & 31;
      const u64 addr = sp(rn) + (imm12 << size);
      if (opc == 0) {  // store
        const u64 v = xr(rt);
        bool ok = false;
        switch (size) {
          case 0: ok = mmu.write_u8(addr, (u8)v); break;
          case 1: ok = mmu.write_u16(addr, (u16)v); break;
          case 2: ok = mmu.write_u32(addr, (u32)v); break;
          default: ok = mmu.write_u64(addr, v); break;
        }
        if (!ok) return fault(r, addr);
      } else if (opc == 1) {  // zero-extending load
        u64 v = 0;
        bool ok = false;
        switch (size) {
          case 0: { u8 x; ok = mmu.read_u8(addr, x); v = x; break; }
          case 1: { u16 x; ok = mmu.read_u16(addr, x); v = x; break; }
          case 2: { u32 x; ok = mmu.read_u32(addr, x); v = x; break; }
          default: ok = mmu.read_u64(addr, v); break;
        }
        if (!ok) return fault(r, addr);
        wr(rt, v);
      } else if (opc == 2 && size == 2) {  // LDRSW
        u32 x = 0;
        if (!mmu.read_u32(addr, x)) return fault(r, addr);
        wr(rt, (u64)(i64)(i32)x);
      } else {
        // PRFM and reserved encodings are treated as no-ops.
      }
    }
    // ---- load/store pair -------------------------------------------------
    else if (is_load_store_pair(inst)) {
      const u32 top = inst & 0xFFC00000u;
      int bits = 0;
      bool load = false;
      bool pre = false;
      bool post = false;
      switch (top) {
        case 0xA9000000u: bits = 64; break;
        case 0xA9800000u: bits = 64; pre = true; break;
        case 0xA8800000u: bits = 64; post = true; break;
        case 0xA9400000u: bits = 64; load = true; break;
        case 0xA9C00000u: bits = 64; load = true; pre = true; break;
        case 0xA8C00000u: bits = 64; load = true; post = true; break;
        case 0x29000000u: bits = 32; break;
        case 0x29800000u: bits = 32; pre = true; break;
        case 0x28800000u: bits = 32; post = true; break;
        case 0x29400000u: bits = 32; load = true; break;
        case 0x29C00000u: bits = 32; load = true; pre = true; break;
        case 0x28C00000u: bits = 32; load = true; post = true; break;
        default: illegal = true; break;
      }
      if (!illegal) {
        i64 imm7 = (i64)((inst >> 15) & 0x7F);
        if (imm7 & 0x40) imm7 -= 0x80;
        const u64 step = (u64)(bits / 8);
        const u64 off = (u64)(imm7 * (i64)step);
        const int rn = (inst >> 5) & 31;
        const int rt = inst & 31;
        const int rt2 = (inst >> 10) & 31;
        const u64 base = sp(rn);
        const u64 addr = pre ? base + off : base;
        if (load) {
          u64 v1 = 0, v2 = 0;
          bool ok = false;
          if (bits == 64) {
            ok = mmu.read_u64(addr, v1) && mmu.read_u64(addr + step, v2);
          } else {
            u32 w1 = 0, w2 = 0;
            ok = mmu.read_u32(addr, w1) && mmu.read_u32(addr + step, w2);
            v1 = w1;
            v2 = w2;
          }
          if (!ok) return fault(r, addr);
          wr(rt, v1);
          wr(rt2, v2);
        } else {
          bool ok = bits == 64 ? (mmu.write_u64(addr, xr(rt)) &&
                                  mmu.write_u64(addr + step, xr(rt2)))
                               : (mmu.write_u32(addr, (u32)xr(rt)) &&
                                  mmu.write_u32(addr + step, (u32)xr(rt2)));
          if (!ok) return fault(r, addr);
        }
        if (pre || post) set_sp(rn, base + off);
      }
    }
    // ---- PC-relative address --------------------------------------------
    else if ((inst & 0x1F000000u) == 0x10000000u) {
      const bool page = (inst & 0x80000000u) != 0;
      i64 imm = (i64)(((inst >> 5) & 0x7FFFF) << 2) | (i64)((inst >> 29) & 3);
      if (imm & (1 << 20)) imm -= (1 << 21);
      const u64 base = page ? (pc & ~0xFFFull) : pc;
      wr(inst & 31, base + (u64)(imm << (page ? 12 : 0)));
    }
    // ---- bitfield (LSL/LSR/ASR immediate aliases) ------------------------
    else if ((inst & 0x7F800000u) == 0x53000000u ||
             (inst & 0x7F800000u) == 0x13000000u) {
      const bool sf = (inst >> 31) != 0;
      const int bits = sf ? 64 : 32;
      const bool sbfm = (inst & 0x40000000u) == 0;
      const int immr = ((inst >> 16) & 0x3F) & (bits - 1);
      const int imms = ((inst >> 10) & 0x3F) & (bits - 1);
      const int rn = (inst >> 5) & 31;
      const int rd = inst & 31;
      const u64 src = xr(rn) & width_mask(bits);
      u64 res = 0;
      if (imms >= immr) {
        const int len = imms - immr + 1;
        const u64 mask = len >= 64 ? ~0ull : ((1ull << len) - 1);
        res = (src >> immr) & mask;
        if (sbfm && len < 64 && (res & (1ull << (len - 1))))
          res |= ~mask;
      } else {
        const int shift = bits - immr;
        const u64 mask = imms >= 63 ? ~0ull : ((1ull << (imms + 1)) - 1);
        res = (src << shift) & mask;
      }
      wr(rd, res & width_mask(bits));
    }
    // ---- conditional select ---------------------------------------------
    else if ((inst & 0x7FE00000u) == 0x1A800000u) {
      const bool sf = (inst >> 31) != 0;
      const int bits = sf ? 64 : 32;
      const int rm = (inst >> 16) & 31;
      const u32 cond = (inst >> 12) & 0xF;
      const int rn = (inst >> 5) & 31;
      const int rd = inst & 31;
      const bool invert = (inst & 0x40000000u) != 0;
      const bool increment = (inst & 0x00000400u) != 0;
      const u64 a = xr(rn) & width_mask(bits);
      const u64 b = xr(rm) & width_mask(bits);
      u64 res = cond_true(cond) ? a : (invert ? ~b : b);
      if (increment) res += 1;
      wr(rd, res & width_mask(bits));
    }
    // ---- divide / variable shift ----------------------------------------
    else if ((inst & 0xFFE0FC00u) == 0x9AC00800u ||
             (inst & 0xFFE0FC00u) == 0x9AC00C00u ||
             (inst & 0xFFE0FC00u) == 0x9AC02000u ||
             (inst & 0xFFE0FC00u) == 0x9AC02400u ||
             (inst & 0xFFE0FC00u) == 0x9AC02800u ||
             (inst & 0xFFE0FC00u) == 0x1AC00800u ||
             (inst & 0xFFE0FC00u) == 0x1AC00C00u ||
             (inst & 0xFFE0FC00u) == 0x1AC02000u ||
             (inst & 0xFFE0FC00u) == 0x1AC02400u ||
             (inst & 0xFFE0FC00u) == 0x1AC02800u) {
      const bool sf = (inst >> 31) != 0;
      const int bits = sf ? 64 : 32;
      const u32 base = inst & 0xFFE0FC00u;
      const int rm = (inst >> 16) & 31;
      const int rn = (inst >> 5) & 31;
      const int rd = inst & 31;
      const u64 mask = width_mask(bits);
      const u64 a = xr(rn) & mask;
      const u64 b = xr(rm) & mask;
      u64 res = 0;
      if (base == 0x9AC00800u || base == 0x1AC00800u) {  // UDIV
        res = b == 0 ? 0 : a / b;
      } else if (base == 0x9AC00C00u || base == 0x1AC00C00u) {  // SDIV
        const i64 sa = (i64)(a << (64 - bits)) >> (64 - bits);
        const i64 sb = (i64)(b << (64 - bits)) >> (64 - bits);
        if (sb == 0)
          res = 0;
        else if (sa == (i64)(1ull << (bits - 1)) && sb == -1)
          res = (u64)sa;
        else
          res = (u64)(sa / sb);
      } else if (base == 0x9AC02000u || base == 0x1AC02000u) {  // LSLV
        res = (a << (b & (bits - 1))) & mask;
      } else if (base == 0x9AC02400u || base == 0x1AC02400u) {  // LSRV
        res = (a >> (b & (bits - 1))) & mask;
      } else {  // ASRV
        const i64 sa = (i64)(a << (64 - bits)) >> (64 - bits);
        res = (u64)(sa >> (b & (bits - 1))) & mask;
      }
      wr(rd, res);
    }
    // ---- multiply-add / multiply-subtract --------------------------------
    else if ((inst & 0x7FE00000u) == 0x1B000000u) {
      const bool sf = (inst >> 31) != 0;
      const int bits = sf ? 64 : 32;
      const bool sub = ((inst >> 15) & 1) != 0;
      const int rm = (inst >> 16) & 31;
      const int ra = (inst >> 10) & 31;
      const int rn = (inst >> 5) & 31;
      const int rd = inst & 31;
      const u64 mask = width_mask(bits);
      const u64 a = xr(rn) & mask;
      const u64 b = xr(rm) & mask;
      const u64 c = xr(ra) & mask;
      const u64 res = (sub ? a * b - c : a * b + c) & mask;
      wr(rd, res);
    }
    // ---- B / BL ----------------------------------------------------------
    else if ((inst & 0x7C000000u) == 0x14000000u) {
      const i64 imm = (i64)sign_extend(inst & 0x03FFFFFFu, 26);
      if ((inst & 0x80000000u) != 0) st_.regs[30] = pc + 4;
      next = pc + (u64)(imm << 2);
    }
    // ---- B.cond ----------------------------------------------------------
    else if ((inst & 0xFF000010u) == 0x54000000u) {
      const u32 cond = inst & 0xF;
      const i64 imm = (i64)sign_extend((inst >> 5) & 0x7FFFFu, 19);
      if (cond_true(cond)) next = pc + (u64)(imm << 2);
    }
    // ---- CBZ / CBNZ ------------------------------------------------------
    else if ((inst & 0x7E000000u) == 0x34000000u) {
      const bool sf = (inst >> 31) != 0;
      const bool nz = ((inst >> 24) & 1) != 0;
      const int rt = inst & 31;
      const i64 imm = (i64)sign_extend((inst >> 5) & 0x7FFFFu, 19);
      u64 v = xr(rt);
      if (!sf) v &= 0xFFFFFFFFull;
      if ((v == 0) != nz) next = pc + (u64)(imm << 2);
    }
    // ---- TBZ / TBNZ ------------------------------------------------------
    else if ((inst & 0x7E000000u) == 0x36000000u) {
      const bool nz = ((inst >> 24) & 1) != 0;
      const int rt = inst & 31;
      const int bit = (int)((((inst >> 31) & 1) << 5) | ((inst >> 19) & 0x1F));
      const i64 imm = (i64)sign_extend((inst >> 5) & 0x3FFFu, 14);
      const bool set = ((xr(rt) >> bit) & 1) != 0;
      if (set == nz) next = pc + (u64)(imm << 2);
    }
    // ---- BR / BLR / RET --------------------------------------------------
    else if ((inst & 0xFFFFFC1Fu) == 0xD61F0000u) {  // BR
      next = st_.regs[(inst >> 5) & 31];
    } else if ((inst & 0xFFFFFC1Fu) == 0xD63F0000u) {  // BLR
      st_.regs[30] = pc + 4;
      next = st_.regs[(inst >> 5) & 31];
    } else if ((inst & 0xFFFFFC1Fu) == 0xD65F0000u) {  // RET
      next = st_.regs[(inst >> 5) & 31];
    }
    // ---- NOP / HLT / SVC -------------------------------------------------
    else if (inst == 0xD503201Fu) {  // NOP
      // nothing
    } else if ((inst & 0xFFE0001Fu) == 0xD4400000u) {  // HLT
      st_.halted = true;
      r.trap = Trap::Halt;
      ++st_.steps;
      return r;
    } else if ((inst & 0xFFE0001Fu) == 0xD4000001u) {  // SVC #0
      const u64 nr = st_.regs[8];
      const u64 args[6] = {st_.regs[0], st_.regs[1], st_.regs[2],
                           st_.regs[3], st_.regs[4], st_.regs[5]};
      const SyscallResult sr = bus.dispatch(Isa::Arm64, nr, args);
      st_.regs[0] = (u64)sr.value;
      r.trap = Trap::Syscall;
      r.syscall_nr = nr;
      r.syscall_ret = sr.value;
      r.handled = sr.handled;
      if (bus.exit_requested()) {
        st_.halted = true;
        st_.exited = true;
        st_.exit_code = bus.exit_code();
      }
    } else {
      illegal = true;
    }

    if (illegal) {
      st_.halted = true;
      r.trap = Trap::IllegalInstruction;
      r.fault_cause = inst;
      ++st_.steps;
      return r;
    }

    st_.pc = next;
    ++st_.steps;
    ++st_.instret;
    return r;
  }

 private:
  static bool is_load_store_imm(u32 inst) {
    switch (inst & 0xFFC00000u) {
      case 0x39000000u:  // STRB
      case 0x39400000u:  // LDRB
      case 0x79000000u:  // STRH
      case 0x79400000u:  // LDRH
      case 0xB9000000u:  // STR W
      case 0xB9400000u:  // LDR W
      case 0xB9800000u:  // LDRSW
      case 0xF9000000u:  // STR X
      case 0xF9400000u:  // LDR X
      case 0xF9800000u:  // PRFM
        return true;
      default:
        return false;
    }
  }

  static bool is_load_store_pair(u32 inst) {
    switch (inst & 0xFFC00000u) {
      case 0xA9000000u:
      case 0xA9800000u:
      case 0xA8800000u:
      case 0xA9400000u:
      case 0xA9C00000u:
      case 0xA8C00000u:
      case 0x29000000u:
      case 0x29800000u:
      case 0x28800000u:
      case 0x29400000u:
      case 0x29C00000u:
      case 0x28C00000u:
        return true;
      default:
        return false;
    }
  }

  static u64 shift_reg(u64 v, int type, int sh, int bits) {
    const u64 mask = width_mask(bits);
    switch (type) {
      case 0: return (v << sh) & mask;
      case 1: return (v & mask) >> sh;
      case 2: {
        const i64 sv = (i64)(v << (64 - bits)) >> (64 - bits);
        return (u64)(sv >> sh) & mask;
      }
      default: {
        const int r = sh & (bits - 1);
        if (r == 0) return v & mask;
        return ((v >> r) | (v << (bits - r))) & mask;
      }
    }
  }

  static bool alu_overflow(u64 a, u64 b, u64 res, int bits, bool sub) {
    const u64 sign = 1ull << (bits - 1);
    if (sub)
      return ((a ^ b) & (a ^ res) & sign) != 0;
    return ((a ^ res) & (b ^ res) & sign) != 0;
  }

  void set_flags(u64 res, int bits, bool carry, bool overflow) {
    u64 f = 0;
    if (res & (1ull << (bits - 1))) f |= kN;
    if (res == 0) f |= kZ;
    if (carry) f |= kC;
    if (overflow) f |= kV;
    st_.csr[0] = f;
  }

  void set_logic_flags(u64 res, int bits) {
    u64 f = 0;
    if (res & (1ull << (bits - 1))) f |= kN;
    if (res == 0) f |= kZ;
    st_.csr[0] = f;
  }

  bool cond_true(u32 cond) const {
    const bool n = (st_.csr[0] & kN) != 0;
    const bool z = (st_.csr[0] & kZ) != 0;
    const bool c = (st_.csr[0] & kC) != 0;
    const bool v = (st_.csr[0] & kV) != 0;
    switch (cond) {
      case 0: return z;             // EQ
      case 1: return !z;            // NE
      case 2: return c;             // CS/HS
      case 3: return !c;            // CC/LO
      case 4: return n;             // MI
      case 5: return !n;            // PL
      case 6: return v;             // VS
      case 7: return !v;            // VC
      case 8: return c && !z;       // HI
      case 9: return !c || z;       // LS
      case 10: return n == v;       // GE
      case 11: return n != v;       // LT
      case 12: return !z && n == v; // GT
      case 13: return z || n != v;  // LE
      case 14: return true;         // AL
      default: return true;         // NV behaves as AL
    }
  }

  StepResult fault(StepResult& r, u64 addr) {
    r.trap = Trap::PageFault;
    r.fault_addr = addr;
    st_.halted = true;
    ++st_.steps;
    return r;
  }

  CpuState st_;
};

}  // namespace

std::unique_ptr<ICpu> make_arm64_cpu() {
  return std::unique_ptr<ICpu>(new Arm64Cpu());
}

}  // namespace gt::hyper
