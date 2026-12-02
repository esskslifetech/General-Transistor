#include "gt/hyper.hpp"

#include <algorithm>
#include <cstring>

namespace gt::hyper {
namespace {

constexpr u32 kOpcodeLui = 0x37;
constexpr u32 kOpcodeAuipc = 0x17;
constexpr u32 kOpcodeJal = 0x6F;
constexpr u32 kOpcodeJalr = 0x67;
constexpr u32 kOpcodeBranch = 0x63;
constexpr u32 kOpcodeLoad = 0x03;
constexpr u32 kOpcodeStore = 0x23;
constexpr u32 kOpcodeOpImm = 0x13;
constexpr u32 kOpcodeOpImm32 = 0x1B;
constexpr u32 kOpcodeOp = 0x33;
constexpr u32 kOpcodeOp32 = 0x3B;
constexpr u32 kOpcodeFence = 0x0F;
constexpr u32 kOpcodeSystem = 0x73;

inline i64 sext(u64 v, unsigned bits) {
  const u64 m = 1ull << (bits - 1);
  v &= (1ull << bits) - 1;
  return (i64)((v ^ m) - m);
}

inline u64 shamt64(u32 inst) { return (inst >> 20) & 0x3F; }

class RiscVCpu final : public ICpu {
 public:
  RiscVCpu() { st_.isa = Isa::RiscV64; }

  Isa isa() const override { return Isa::RiscV64; }

  void reset(u64 entry, u64 stack_top) override {
    st_ = CpuState{};
    st_.isa = Isa::RiscV64;
    st_.pc = entry;
    st_.regs[2] = stack_top;  // sp
  }

  CpuState& state() override { return st_; }
  const CpuState& state() const override { return st_; }

  StepResult step(Mmu& mmu, SyscallBus& bus) override {
    StepResult r;
    if (st_.halted) {
      r.trap = Trap::Halt;
      return r;
    }

    u32 inst = 0;
    if (!fetch32(mmu, st_.pc, inst)) {
      r.trap = Trap::PageFault;
      r.fault_addr = st_.pc;
      deliver_trap(mmu, 12, st_.pc, r);
      ++st_.steps;
      return r;
    }

    const u32 opcode = inst & 0x7F;
    const u32 rd = (inst >> 7) & 0x1F;
    const u32 funct3 = (inst >> 12) & 0x7;
    const u32 rs1 = (inst >> 15) & 0x1F;
    const u32 rs2 = (inst >> 20) & 0x1F;
    const u32 funct7 = (inst >> 25) & 0x7F;

    // Decode the immediate fields lazily: each opcode uses at most one, so we
    // avoid computing all five sign-extensions on every step (hot-path win).
    const auto imm_i = [&]() -> i64 { return sext(inst >> 20, 12); };
    const auto imm_s = [&]() -> i64 {
      return sext(((inst >> 25) << 5) | ((inst >> 7) & 0x1F), 12);
    };
    const auto imm_b = [&]() -> i64 {
      return sext((((inst >> 31) & 1) << 12) |
                      (((inst >> 7) & 1) << 11) |
                      (((inst >> 25) & 0x3F) << 5) |
                      (((inst >> 8) & 0xF) << 1),
                  13);
    };
    const auto imm_u = [&]() -> i64 { return sext(inst & 0xFFFFF000u, 32); };
    const auto imm_j = [&]() -> i64 {
      return sext((((inst >> 31) & 1) << 20) |
                      (((inst >> 12) & 0xFF) << 12) |
                      (((inst >> 20) & 1) << 11) |
                      (((inst >> 21) & 0x3FF) << 1),
                  21);
    };

    u64& R0 = st_.regs[0];
    R0 = 0;
    u64 next_pc = st_.pc + 4;
    const auto wr = [&](u32 r, u64 v) {
      if (r != 0) st_.regs[r] = v;
    };
    const auto rd_reg = [&](u32 r) -> u64 { return r == 0 ? 0 : st_.regs[r]; };

    bool illegal = false;

    switch (opcode) {
      case kOpcodeLui:
        wr(rd, (u64)imm_u());
        break;
      case kOpcodeAuipc:
        wr(rd, st_.pc + (u64)imm_u());
        break;
      case kOpcodeJal:
        wr(rd, st_.pc + 4);
        next_pc = st_.pc + (u64)imm_j();
        break;
      case kOpcodeJalr:
        if (funct3 != 0) {
          illegal = true;
          break;
        }
        {
          const u64 target = (rd_reg(rs1) + (u64)imm_i()) & ~1ull;
          wr(rd, st_.pc + 4);
          next_pc = target;
        }
        break;
      case kOpcodeBranch: {
        const u64 a = rd_reg(rs1), b = rd_reg(rs2);
        bool take = false;
        switch (funct3) {
          case 0: take = a == b; break;
          case 1: take = a != b; break;
          case 4: take = (i64)a < (i64)b; break;
          case 5: take = (i64)a >= (i64)b; break;
          case 6: take = a < b; break;
          case 7: take = a >= b; break;
          default: illegal = true; break;
        }
        if (!illegal && take) next_pc = st_.pc + (u64)imm_b();
        break;
      }
      case kOpcodeLoad: {
        const u64 addr = rd_reg(rs1) + (u64)imm_i();
        u64 value = 0;
        bool ok = false;
        switch (funct3) {
          case 0: { u8 v; ok = mmu.read_u8(addr, v); value = (u64)(i64)(i8)v; break; }
          case 1: { u16 v; ok = mmu.read_u16(addr, v); value = (u64)(i64)(i16)v; break; }
          case 2: { u32 v; ok = mmu.read_u32(addr, v); value = (u64)(i64)(i32)v; break; }
          case 3: { u64 v; ok = mmu.read_u64(addr, v); value = v; break; }
          case 4: { u8 v; ok = mmu.read_u8(addr, v); value = v; break; }
          case 5: { u16 v; ok = mmu.read_u16(addr, v); value = v; break; }
          case 6: { u32 v; ok = mmu.read_u32(addr, v); value = v; break; }
          default: illegal = true; break;
        }
        if (!ok && !illegal) {
          r.trap = Trap::PageFault;
          r.fault_addr = addr;
          deliver_trap(mmu, 13, addr, r);
          ++st_.steps;
          return r;
        }
        if (!illegal) wr(rd, value);
        break;
      }
      case kOpcodeStore: {
        const u64 addr = rd_reg(rs1) + (u64)imm_s();
        const u64 value = rd_reg(rs2);
        bool ok = false;
        switch (funct3) {
          case 0: ok = mmu.write_u8(addr, (u8)value); break;
          case 1: ok = mmu.write_u16(addr, (u16)value); break;
          case 2: ok = mmu.write_u32(addr, (u32)value); break;
          case 3: ok = mmu.write_u64(addr, value); break;
          default: illegal = true; break;
        }
        if (!ok && !illegal) {
          r.trap = Trap::PageFault;
          r.fault_addr = addr;
          deliver_trap(mmu, 15, addr, r);
          ++st_.steps;
          return r;
        }
        break;
      }
      case kOpcodeOpImm: {
        const u64 a = rd_reg(rs1);
        u64 v = 0;
        switch (funct3) {
          case 0: v = a + (u64)imm_i(); break;
          case 1: v = a << shamt64(inst); break;
          case 2: v = (i64)a < imm_i() ? 1 : 0; break;
          case 3: v = a < (u64)imm_i() ? 1 : 0; break;
          case 4: v = a ^ (u64)imm_i(); break;
          case 5:
            if (inst & 0x40000000u)
              v = (u64)((i64)a >> shamt64(inst));
            else
              v = a >> shamt64(inst);
            break;
          case 6: v = a | (u64)imm_i(); break;
          case 7: v = a & (u64)imm_i(); break;
          default: illegal = true; break;
        }
        if (!illegal) wr(rd, v);
        break;
      }
      case kOpcodeOpImm32: {
        const u64 a = rd_reg(rs1);
        u64 v = 0;
        switch (funct3) {
          case 0: v = (u64)(i64)(i32)(a + (u64)imm_i()); break;
          case 1: v = (u64)(i64)(i32)((u32)a << (shamt64(inst) & 0x1F)); break;
          case 5:
            if (inst & 0x40000000u)
              v = (u64)(i64)(i32)((i32)a >> (shamt64(inst) & 0x1F));
            else
              v = (u64)(i64)(i32)((u32)a >> (shamt64(inst) & 0x1F));
            break;
          default: illegal = true; break;
        }
        if (!illegal) wr(rd, v);
        break;
      }
      case kOpcodeOp: {
        const u64 a = rd_reg(rs1), b = rd_reg(rs2);
        u64 v = 0;
        if (funct7 == 0x00) {
          switch (funct3) {
            case 0: v = a + b; break;
            case 1: v = a << (b & 0x3F); break;
            case 2: v = (i64)a < (i64)b ? 1 : 0; break;
            case 3: v = a < b ? 1 : 0; break;
            case 4: v = a ^ b; break;
            case 5: v = a >> (b & 0x3F); break;
            case 6: v = a | b; break;
            case 7: v = a & b; break;
          }
        } else if (funct7 == 0x20) {
          switch (funct3) {
            case 0: v = a - b; break;
            case 5: v = (u64)((i64)a >> (b & 0x3F)); break;
            default: illegal = true; break;
          }
        } else if (funct7 == 0x01) {
          switch (funct3) {
            case 0: v = a * b; break;
            case 1: {
              const __int128 p = (__int128)(i64)a * (__int128)(i64)b;
              v = (u64)(p >> 64);
              break;
            }
            case 2: {
              const __int128 p = (__int128)(i64)a * (__int128)b;
              v = (u64)(p >> 64);
              break;
            }
            case 3: {
              const unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
              v = (u64)(p >> 64);
              break;
            }
            case 4:
              if (b == 0)
                v = ~0ull;
              else if (a == 0x8000000000000000ull && b == ~0ull)
                v = a;
              else
                v = (u64)((i64)a / (i64)b);
              break;
            case 5:
              v = b == 0 ? ~0ull : a / b;
              break;
            case 6:
              if (b == 0)
                v = a;
              else if (a == 0x8000000000000000ull && b == ~0ull)
                v = 0;
              else
                v = (u64)((i64)a % (i64)b);
              break;
            case 7:
              v = b == 0 ? a : a % b;
              break;
          }
        } else {
          illegal = true;
        }
        if (!illegal) wr(rd, v);
        break;
      }
      case kOpcodeOp32: {
        const u64 a = rd_reg(rs1), b = rd_reg(rs2);
        u64 v = 0;
        if (funct7 == 0x00) {
          switch (funct3) {
            case 0: v = (u64)(i64)(i32)(a + b); break;
            case 1: v = (u64)(i64)(i32)((u32)a << (b & 0x1F)); break;
            case 5: v = (u64)(i64)(i32)((u32)a >> (b & 0x1F)); break;
            default: illegal = true; break;
          }
        } else if (funct7 == 0x20) {
          switch (funct3) {
            case 0: v = (u64)(i64)(i32)(a - b); break;
            case 5: v = (u64)(i64)(i32)((i32)a >> (b & 0x1F)); break;
            default: illegal = true; break;
          }
        } else {
          illegal = true;
        }
        if (!illegal) wr(rd, v);
        break;
      }
      case kOpcodeFence:
        break;  // fence / fence.i are no-ops in this model
      case kOpcodeSystem: {
        if ((inst & 0xFE007FFFu) == 0x12000073u) {  // SFENCE.VMA
          mmu.flush_tlb();
          break;
        }
        if (inst == 0x00000073u) {  // ECALL
          const u64 nr = rd_reg(17);  // a7
          const u64 args[6] = {rd_reg(10), rd_reg(11), rd_reg(12),
                               rd_reg(13), rd_reg(14), rd_reg(15)};
          const SyscallResult sr = bus.dispatch(Isa::RiscV64, nr, args);
          wr(10, (u64)sr.value);
          r.trap = Trap::Syscall;
          r.syscall_nr = nr;
          r.syscall_ret = sr.value;
          r.handled = sr.handled;
          if (bus.exit_requested()) {
            st_.halted = true;
            st_.exited = true;
            st_.exit_code = bus.exit_code();
          }
          next_pc = st_.pc + 4;
          break;
        }
        if (inst == 0x00100073u) {  // EBREAK
          r.trap = Trap::Breakpoint;
          deliver_trap(mmu, 3, st_.pc, r);
          ++st_.steps;
          return r;
        }
        const u32 csr = (inst >> 20) & 0xFFF;
        const u64 old = read_csr(csr, mmu);
        const u64 src = (funct3 & 4) ? (u64)rs1 : rd_reg(rs1);
        bool wrote = true;
        switch (funct3 & 3) {
          case 1: wrote = write_csr(csr, src, mmu); break;
          case 2: wrote = write_csr(csr, old | src, mmu); break;
          case 3: wrote = write_csr(csr, old & ~src, mmu); break;
          default: illegal = true; break;
        }
        if (!wrote) illegal = true;
        if (!illegal) wr(rd, old);
        break;
      }
      default:
        illegal = true;
        break;
    }

    if (illegal) {
      r.trap = Trap::IllegalInstruction;
      r.fault_cause = inst;
      deliver_trap(mmu, 2, inst, r);
      ++st_.steps;
      return r;
    }

    st_.pc = next_pc;
    st_.regs[0] = 0;
    ++st_.steps;
    ++st_.instret;
    return r;
  }

 private:
  bool fetch32(Mmu& mmu, u64 va, u32& out) const {
    u64 pa = 0;
    if (!mmu.translate(va, Access::Execute, pa)) return false;
    return mmu.read_phys_u32(pa, out);
  }

  u64 read_csr(u32 addr, Mmu& mmu) const {
    switch (addr) {
      case 0x300: return st_.csr[0];  // mstatus
      case 0x341: return st_.csr[1];  // mepc
      case 0x342: return st_.csr[2];  // mcause
      case 0x343: return st_.csr[3];  // mtval
      case 0x305: return st_.csr[4];  // mtvec
      case 0x304: return st_.csr[5];  // mie
      case 0x344: return st_.csr[6];  // mip
      case 0x340: return st_.csr[7];  // mscratch
      case 0x180: return mmu.satp();  // satp
      case 0xF14: return 0;           // mhartid
      case 0xC00: return st_.instret; // cycle
      case 0xC01: return st_.instret; // time
      case 0xC02: return st_.instret; // instret
      case 0x301: return (1ull << 62) | (1ull << 8);  // misa: RV64I
      default: return 0;
    }
  }

  bool write_csr(u32 addr, u64 v, Mmu& mmu) {
    switch (addr) {
      case 0x300: st_.csr[0] = v; return true;
      case 0x341: st_.csr[1] = v; return true;
      case 0x342: st_.csr[2] = v; return true;
      case 0x343: st_.csr[3] = v; return true;
      case 0x305: st_.csr[4] = v; return true;
      case 0x304: st_.csr[5] = v; return true;
      case 0x344: st_.csr[6] = v; return true;
      case 0x340: st_.csr[7] = v; return true;
      case 0x180: mmu.set_satp(v); return true;
      default: return false;
    }
  }

  void deliver_trap(Mmu& mmu, u64 cause, u64 tval, StepResult& r) {
    st_.csr[1] = st_.pc;  // mepc
    st_.csr[2] = cause;   // mcause
    st_.csr[3] = tval;    // mtval
    const u64 mtvec = st_.csr[4];
    if (mtvec != 0) {
      st_.pc = mtvec & ~3ull;
      r.handled = true;
    } else {
      st_.halted = true;
    }
  }

  CpuState st_;
};

}  // namespace

std::unique_ptr<ICpu> make_riscv_cpu() {
  return std::unique_ptr<ICpu>(new RiscVCpu());
}

}  // namespace gt::hyper
