// Standalone tests for the General-Transistor hypervisor foundation.
//
// No external test framework: the executable prints failures and returns a
// non-zero status, which makes it usable from CTest and from a shell.
#include "gt/hyper.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace gt::hyper;

namespace {

int g_checks = 0;
int g_failures = 0;

void check_eq(const char* file, int line, const char* expr, long long got,
              long long want) {
  ++g_checks;
  if (got != want) {
    ++g_failures;
    std::printf("FAIL %s:%d: %s (got %lld, want %lld)\n", file, line, expr,
                got, want);
  }
}

#define CHECK(cond)                                                     \
  do {                                                                  \
    ++g_checks;                                                         \
    if (!(cond)) {                                                      \
      ++g_failures;                                                     \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
    }                                                                   \
  } while (0)

#define CHECK_EQ(a, b) \
  check_eq(__FILE__, __LINE__, #a " == " #b, (long long)(a), (long long)(b))

// ---------------------------------------------------------------------------
// RISC-V assembler helpers (RV64I + M)
// ---------------------------------------------------------------------------
u32 rv_r(u32 f7, u32 rs2, u32 rs1, u32 f3, u32 rd, u32 op) {
  return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
u32 rv_i(i32 imm, u32 rs1, u32 f3, u32 rd, u32 op) {
  return (((u32)imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
u32 rv_s(i32 imm, u32 rs2, u32 rs1, u32 f3, u32 op) {
  return ((((u32)imm >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) |
         (f3 << 12) | (((u32)imm & 0x1F) << 7) | op;
}
u32 rv_b(i32 imm, u32 rs1, u32 rs2, u32 f3, u32 op) {
  const u32 u = (u32)imm;
  return (((u >> 12) & 1) << 31) | (((u >> 5) & 0x3F) << 25) | (rs2 << 20) |
         (rs1 << 15) | (f3 << 12) | (((u >> 1) & 0xF) << 8) |
         (((u >> 11) & 1) << 7) | op;
}
u32 rv_u(u32 imm20, u32 rd, u32 op) { return (imm20 << 12) | (rd << 7) | op; }

u32 rv_addi(u32 rd, u32 rs1, i32 imm) { return rv_i(imm, rs1, 0, rd, 0x13); }
u32 rv_add(u32 rd, u32 rs1, u32 rs2) { return rv_r(0, rs2, rs1, 0, rd, 0x33); }
u32 rv_sub(u32 rd, u32 rs1, u32 rs2) { return rv_r(0x20, rs2, rs1, 0, rd, 0x33); }
u32 rv_slli(u32 rd, u32 rs1, u32 sh) { return rv_i((i32)sh, rs1, 1, rd, 0x13); }
u32 rv_mul(u32 rd, u32 rs1, u32 rs2) { return rv_r(1, rs2, rs1, 0, rd, 0x33); }
u32 rv_div(u32 rd, u32 rs1, u32 rs2) { return rv_r(1, rs2, rs1, 4, rd, 0x33); }
u32 rv_rem(u32 rd, u32 rs1, u32 rs2) { return rv_r(1, rs2, rs1, 6, rd, 0x33); }
u32 rv_ld(u32 rd, u32 rs1, i32 imm) { return rv_i(imm, rs1, 3, rd, 0x03); }
u32 rv_sd(u32 rs2, u32 rs1, i32 imm) { return rv_s(imm, rs2, rs1, 3, 0x23); }
u32 rv_bne(u32 rs1, u32 rs2, i32 imm) { return rv_b(imm, rs1, rs2, 1, 0x63); }
u32 rv_lui(u32 rd, u32 imm20) { return rv_u(imm20, rd, 0x37); }
u32 rv_auipc(u32 rd, u32 imm20) { return rv_u(imm20, rd, 0x17); }

std::vector<u8> words_le(const std::vector<u32>& words) {
  std::vector<u8> out;
  out.reserve(words.size() * 4);
  for (u32 w : words) {
    out.push_back((u8)(w & 0xFF));
    out.push_back((u8)((w >> 8) & 0xFF));
    out.push_back((u8)((w >> 16) & 0xFF));
    out.push_back((u8)((w >> 24) & 0xFF));
  }
  return out;
}

std::vector<u8> bytes(std::initializer_list<u8> init) {
  return std::vector<u8>(init);
}

// ---------------------------------------------------------------------------
// AArch64 assembler helpers
// ---------------------------------------------------------------------------
u32 arm_movz(int rd, u16 imm, int shift = 0) {
  return 0xD2800000u | ((u32)((shift / 16) & 3) << 21) | ((u32)imm << 5) | (u32)rd;
}
u32 arm_movk(int rd, u16 imm, int shift = 0) {
  return 0xF2800000u | ((u32)((shift / 16) & 3) << 21) | ((u32)imm << 5) | (u32)rd;
}
u32 arm_add_imm(int rd, int rn, u32 imm) {
  return 0x91000000u | ((imm & 0xFFF) << 10) | ((u32)rn << 5) | (u32)rd;
}
u32 arm_add_reg(int rd, int rn, int rm) {
  return 0x8B000000u | ((u32)rm << 16) | ((u32)rn << 5) | (u32)rd;
}
u32 arm_subs_reg(int rd, int rn, int rm) {
  return 0xEB000000u | ((u32)rm << 16) | ((u32)rn << 5) | (u32)rd;
}
u32 arm_orr_reg(int rd, int rn, int rm) {
  return 0xAA000000u | ((u32)rm << 16) | ((u32)rn << 5) | (u32)rd;
}
u32 arm_madd(int rd, int rn, int rm, int ra) {
  return 0x9B000000u | ((u32)rm << 16) | ((u32)ra << 10) | ((u32)rn << 5) |
         (u32)rd;
}
u32 arm_ldr(int rt, int rn, u32 off) {
  return 0xF9400000u | ((off / 8) << 10) | ((u32)rn << 5) | (u32)rt;
}
u32 arm_str(int rt, int rn, u32 off) {
  return 0xF9000000u | ((off / 8) << 10) | ((u32)rn << 5) | (u32)rt;
}
u32 arm_stp(int rt, int rt2, int rn, i32 off) {
  const u32 imm7 = (u32)(off / 8) & 0x7F;
  return 0xA9000000u | (imm7 << 15) | ((u32)rt2 << 10) | ((u32)rn << 5) | (u32)rt;
}
u32 arm_ldp(int rt, int rt2, int rn, i32 off) {
  const u32 imm7 = (u32)(off / 8) & 0x7F;
  return 0xA9400000u | (imm7 << 15) | ((u32)rt2 << 10) | ((u32)rn << 5) | (u32)rt;
}
u32 arm_b(i32 off) { return 0x14000000u | (((u32)(off / 4)) & 0x03FFFFFFu); }
u32 arm_bl(i32 off) { return 0x94000000u | (((u32)(off / 4)) & 0x03FFFFFFu); }
u32 arm_bcond(int cond, i32 off) {
  return 0x54000000u | ((((u32)(off / 4)) & 0x7FFFFu) << 5) | (u32)cond;
}
u32 arm_cbz(int rt, i32 off) {
  return 0xB4000000u | ((((u32)(off / 4)) & 0x7FFFFu) << 5) | (u32)rt;
}
u32 arm_svc() { return 0xD4000001u; }
u32 arm_ret() { return 0xD65F03C0u; }

// ---------------------------------------------------------------------------
void test_riscv_alu() {
  VmConfig cfg;
  cfg.isa = Isa::RiscV64;
  cfg.abi = SyscallAbi::Linux;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      rv_addi(1, 0, 5),      rv_addi(2, 0, 7),   rv_add(3, 1, 2),
      rv_addi(4, 0, -1),     rv_slli(5, 3, 2),   rv_addi(17, 0, 93),
      rv_addi(10, 0, 0),     0x00000073u,
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(100);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);
  CHECK_EQ(vm.cpu_state().regs[1], 5);
  CHECK_EQ(vm.cpu_state().regs[2], 7);
  CHECK_EQ(vm.cpu_state().regs[3], 12);
  CHECK_EQ(vm.cpu_state().regs[4], (u64)-1);
  CHECK_EQ(vm.cpu_state().regs[5], 48);
  CHECK_EQ(r.steps, 8);
}

void test_riscv_loop() {
  VmConfig cfg;
  cfg.isa = Isa::RiscV64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      rv_addi(1, 0, 0),   rv_addi(2, 0, 10), rv_addi(3, 0, 0),
      rv_addi(3, 3, 1),   rv_add(1, 1, 3),   rv_bne(3, 2, -8),
      rv_addi(17, 0, 93), rv_addi(10, 0, 0), 0x00000073u,
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(1000);
  CHECK(r.exited);
  CHECK_EQ(vm.cpu_state().regs[1], 55);
}

void test_riscv_muldiv() {
  VmConfig cfg;
  cfg.isa = Isa::RiscV64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      rv_addi(1, 0, 6),   rv_addi(2, 0, 7),   rv_mul(3, 1, 2),
      rv_div(4, 2, 1),    rv_rem(5, 2, 1),    rv_sub(6, 1, 2),
      rv_addi(17, 0, 93), rv_addi(10, 0, 0),  0x00000073u,
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(100).exited);
  CHECK_EQ(vm.cpu_state().regs[3], 42);
  CHECK_EQ(vm.cpu_state().regs[4], 1);
  CHECK_EQ(vm.cpu_state().regs[5], 1);
  CHECK_EQ(vm.cpu_state().regs[6], (u64)-1);
}

void test_riscv_write_syscall() {
  VmConfig cfg;
  cfg.isa = Isa::RiscV64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      rv_auipc(11, 0),         // a1 = pc (0x80000000)
      rv_lui(12, 1),           // x12 = 0x1000
      rv_add(11, 11, 12),      // a1 = 0x80001000
      rv_addi(10, 0, 1),       // a0 = stdout
      rv_addi(12, 0, 6),       // a2 = 6
      rv_addi(17, 0, 64),      // a7 = write
      0x00000073u,
      rv_addi(17, 0, 93),      // exit
      rv_addi(10, 0, 0),
      0x00000073u,
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  const char* text = "hello\n";
  CHECK(vm.load(text, 6, 0x80001000ull));
  vm.boot();
  const VmRunResult r = vm.run(100);
  CHECK(r.exited);
  CHECK_EQ(r.console.size(), 6);
  CHECK(r.console == "hello\n");
}

void test_riscv_paging() {
  VmConfig cfg;
  cfg.isa = Isa::RiscV64;
  cfg.ram_bytes = 4u << 20;
  cfg.entry = 0x80100000ull;  // base + 1 MiB, clear of page tables
  Vm vm(cfg);
  const std::vector<u32> code = {
      rv_auipc(5, 0),          // x5 = 0x80100000
      rv_lui(6, 1),            // x6 = 0x1000
      rv_add(5, 5, 6),         // x5 = 0x80101000
      rv_addi(6, 0, 0x123),
      rv_sd(6, 5, 0),
      rv_ld(7, 5, 0),
      rv_addi(17, 0, 93),
      rv_addi(10, 0, 0),
      0x00000073u,
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.mmu().identity_map_sv39(cfg.ram_bytes);
  CHECK_EQ(vm.mmu().satp() >> 60, 8);
  vm.boot();
  const VmRunResult r = vm.run(100);
  CHECK(r.exited);
  CHECK_EQ(vm.cpu_state().regs[7], 0x123);
  u64 mem = 0;
  CHECK(vm.mmu().read_u64(0x80101000ull, mem));
  CHECK_EQ(mem, 0x123);
  u64 pa = 0;
  CHECK(!vm.mmu().translate(0x90000000ull, Access::Read, pa));
}

// ---------------------------------------------------------------------------
void test_x86_exit() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      0xB8, 0x3C, 0x00, 0x00, 0x00,  // mov eax, 60
      0x31, 0xFF,                    // xor edi, edi
      0x0F, 0x05,                    // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(100);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);
  CHECK_EQ(r.steps, 3);
}

void test_x86_loop() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      0xB8, 0x00, 0x00, 0x00, 0x00,  // mov eax, 0
      0xB9, 0x0A, 0x00, 0x00, 0x00,  // mov ecx, 10
      0x01, 0xC8,                    // add eax, ecx
      0xFF, 0xC9,                    // dec ecx
      0x75, 0xFA,                    // jnz -6
      0x89, 0xC7,                    // mov edi, eax
      0xB8, 0x3C, 0x00, 0x00, 0x00,  // mov eax, 60
      0x0F, 0x05,                    // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(1000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 55);
}

void test_x86_rcl() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  // eax = 0x11; shr eax,1 -> eax=8 CF=1; rcl eax,1 -> eax=17 CF=0
  const std::vector<u8> code = bytes({
      0xB8, 0x11, 0x00, 0x00, 0x00,
      0xC1, 0xE8, 0x01,
      0xC1, 0xD0, 0x01,
      0x89, 0xC7,
      0xB8, 0x3C, 0x00, 0x00, 0x00,
      0x0F, 0x05,
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(20);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 17);
}

void test_x86_nt_exit() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.abi = SyscallAbi::WindowsNt;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      0xB8, 0x2C, 0x00, 0x00, 0x00,  // mov eax, NtTerminateProcess
      0x31, 0xC9,                    // xor ecx, ecx
      0xBA, 0x07, 0x00, 0x00, 0x00,  // mov edx, 7
      0x0F, 0x05,                    // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(100);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 7);
}

// ---------------------------------------------------------------------------
void test_arm_basic() {
  VmConfig cfg;
  cfg.isa = Isa::Arm64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      arm_movz(0, 42),
      arm_movz(1, 7),
      arm_add_reg(2, 0, 1),
      arm_movz(8, 93),
      arm_svc(),
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(100);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 42);
  CHECK_EQ(vm.cpu_state().regs[2], 49);
}

void test_arm_loop() {
  VmConfig cfg;
  cfg.isa = Isa::Arm64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      arm_movz(1, 0),
      arm_movz(2, 10),
      arm_movz(3, 0),
      arm_add_imm(3, 3, 1),
      arm_add_reg(1, 1, 3),
      arm_subs_reg(31, 3, 2),  // cmp x3, x2
      arm_bcond(1, -12),       // b.ne loop
      arm_orr_reg(0, 31, 1),   // mov x0, x1
      arm_movz(8, 93),
      arm_svc(),
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(1000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 55);
  CHECK_EQ(vm.cpu_state().regs[1], 55);
}

void test_arm_memory() {
  VmConfig cfg;
  cfg.isa = Isa::Arm64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      arm_movz(0, 0x4000, 16),  // x0 = 0x40000000
      arm_movk(0, 0x1000, 0),   // x0 = 0x40001000
      arm_movz(1, 0x1234),
      arm_str(1, 0, 0),
      arm_ldr(2, 0, 0),
      arm_movz(0, 0),
      arm_movz(8, 93),
      arm_svc(),
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(100).exited);
  CHECK_EQ(vm.cpu_state().regs[2], 0x1234);
}

void test_arm_madd() {
  VmConfig cfg;
  cfg.isa = Isa::Arm64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      arm_movz(1, 6),
      arm_movz(2, 7),
      arm_madd(3, 1, 2, 31),  // mul x3, x1, x2
      arm_movz(0, 0),
      arm_movz(8, 93),
      arm_svc(),
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(100).exited);
  CHECK_EQ(vm.cpu_state().regs[3], 42);
}

void test_arm_pair() {
  VmConfig cfg;
  cfg.isa = Isa::Arm64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      arm_movz(0, 0x4000, 16),
      arm_movk(0, 0x2000, 0),  // x0 = 0x40002000
      arm_movz(1, 1),
      arm_movz(2, 2),
      arm_stp(1, 2, 0, 0),
      arm_ldp(3, 4, 0, 0),
      arm_movz(0, 0),
      arm_movz(8, 93),
      arm_svc(),
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(100).exited);
  CHECK_EQ(vm.cpu_state().regs[3], 1);
  CHECK_EQ(vm.cpu_state().regs[4], 2);
}

void test_arm_branch() {
  VmConfig cfg;
  cfg.isa = Isa::Arm64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      arm_movz(1, 0),
      arm_b(8),        // jump over the next instruction
      arm_movz(2, 1),  // skipped
      arm_movz(3, 2),
      arm_movz(0, 0),
      arm_movz(8, 93),
      arm_svc(),
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(100).exited);
  CHECK_EQ(vm.cpu_state().regs[2], 0);
  CHECK_EQ(vm.cpu_state().regs[3], 2);
}

void test_arm_cbz() {
  VmConfig cfg;
  cfg.isa = Isa::Arm64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      arm_movz(1, 0),
      arm_cbz(1, 8),   // skip the next instruction
      arm_movz(2, 1),  // skipped
      arm_movz(3, 2),
      arm_movz(0, 0),
      arm_movz(8, 93),
      arm_svc(),
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(100).exited);
  CHECK_EQ(vm.cpu_state().regs[2], 0);
  CHECK_EQ(vm.cpu_state().regs[3], 2);
}

void test_arm_call_return() {
  VmConfig cfg;
  cfg.isa = Isa::Arm64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  const std::vector<u32> code = {
      arm_movz(0, 0),
      arm_bl(12),       // call the subroutine at index 4
      arm_movz(8, 93),
      arm_svc(),
      arm_movz(1, 42),  // subroutine
      arm_ret(),
  };
  const std::vector<u8> image = words_le(code);
  CHECK(vm.load(image.data(), image.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(100);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);
  CHECK_EQ(vm.cpu_state().regs[1], 42);
}

// ---------------------------------------------------------------------------
void test_vfs() {
  Vfs v;
  CHECK(v.exists("/"));
  CHECK(v.mkdir("/tmp"));
  CHECK(!v.mkdir("/tmp"));
  CHECK(v.write_file("/tmp/a.txt", "hello"));
  std::string text;
  CHECK(v.read_file("/tmp/a.txt", text));
  CHECK(text == "hello");

  FileStat st;
  CHECK(v.stat("/tmp/a.txt", st));
  CHECK_EQ(st.size, 5);
  CHECK(!st.is_dir);

  const int fd = v.open("/tmp/a.txt", Vfs::kO_RdOnly);
  CHECK(fd >= 3);
  char buf[8] = {};
  CHECK_EQ(v.read(fd, buf, 3), 3);
  CHECK(std::memcmp(buf, "hel", 3) == 0);
  CHECK_EQ(v.seek(fd, 0, 0), 0);
  CHECK_EQ(v.read(fd, buf, 8), 5);
  CHECK(v.close(fd));
  CHECK(!v.close(fd));

  const int fd2 = v.open("/tmp/b.bin", Vfs::kO_RdWr | Vfs::kO_Creat);
  CHECK(fd2 >= 3);
  CHECK_EQ(v.write(fd2, "abc", 3), 3);
  CHECK(v.close(fd2));
  const int fd3 = v.open("/tmp/b.bin", Vfs::kO_WrOnly | Vfs::kO_Append);
  CHECK(fd3 >= 3);
  CHECK_EQ(v.write(fd3, "de", 2), 2);
  CHECK(v.close(fd3));
  CHECK(v.read_file("/tmp/b.bin", text));
  CHECK(text == "abcde");

  v.console_write("log");
  CHECK(v.console() == "log");
  v.clear_console();
  CHECK(v.console().empty());

  CHECK(v.unlink("/tmp/a.txt"));
  CHECK(!v.exists("/tmp/a.txt"));
  CHECK(!v.unlink("/tmp/a.txt"));
}

void test_mmu() {
  Mmu m(4u << 20, 0x80000000ull);
  CHECK_EQ(m.phys_base(), 0x80000000ull);
  u64 pa = 0;
  CHECK(m.translate(0x80000000ull, Access::Read, pa));
  CHECK_EQ(pa, 0x80000000ull);
  CHECK(!m.translate(0x7FFFFFFFull, Access::Read, pa));

  CHECK(m.write_u8(0x80000100ull, 0xAB));
  u8 byte = 0;
  CHECK(m.read_u8(0x80000100ull, byte));
  CHECK_EQ(byte, 0xAB);

  m.identity_map_sv39(4u << 20);
  CHECK_EQ(m.satp() >> 60, 8);
  CHECK(m.translate(0x80000100ull, Access::Read, pa));
  CHECK_EQ(pa, 0x80000100ull);
  CHECK(!m.translate(0x90000000ull, Access::Read, pa));

  const u64 page = m.alloc_page();
  CHECK(page >= 0x80000000ull);
  CHECK(m.map_page_sv39(0x10000000ull, page, 0xCF));
  CHECK(m.write_u64(0x10000000ull, 0x1122334455667788ull));
  u64 value = 0;
  CHECK(m.read_u64(0x10000000ull, value));
  CHECK_EQ(value, 0x1122334455667788ull);

  const u64 ro = m.alloc_page();
  CHECK(m.map_page_sv39(0x10001000ull, ro, 0xCB));  // read/exec, no write
  CHECK(!m.write_u64(0x10001000ull, 1));
  CHECK(m.read_u64(0x10001000ull, value));
  CHECK_EQ(value, 0);
}

void test_mmu_auto_root() {
  Mmu m(1u << 20, 0x80000000ull);
  CHECK_EQ(m.satp(), 0);
  const u64 page = m.alloc_page();
  CHECK(m.map_page_sv39(0x10000000ull, page, 0xCF));
  CHECK_EQ(m.satp() >> 60, 8);
  CHECK(m.write_u64(0x10000000ull, 0x42));
  u64 v = 0;
  CHECK(m.read_u64(0x10000000ull, v));
  CHECK_EQ(v, 0x42);
  CHECK(!m.map_page_sv39(0x10000001ull, page, 0xCF));
  CHECK(!m.map_page_sv39(0x10002000ull, page + 1, 0xCF));
}

void test_mmu_overcommit() {
  // 1 MiB guest RAM on the sparse paged backing.
  Mmu m(1u << 20, 0x80000000ull);
  CHECK_EQ(m.ram_size(), 1u << 20);
  // Nothing is committed until a guest writes.
  CHECK_EQ(m.committed_bytes(), 0);
  CHECK_EQ(m.resident_pages(), 0);
  CHECK_EQ(m.compressed_pages(), 0);

  // Reading an untouched page returns zeros and commits nothing.
  u8 buf[16] = {0xFF};
  CHECK(m.read_phys(0x80000000ull + 0x50000, buf, sizeof(buf)));
  bool allz = true;
  for (u8 b : buf) if (b != 0) allz = false;
  CHECK(allz);
  CHECK_EQ(m.committed_bytes(), 0);
  CHECK_EQ(m.resident_pages(), 0);

  // A single byte write materialises exactly one 4 KiB page.
  CHECK(m.write_phys_u8(0x80000000ull + 0x50000, 0xAB));
  CHECK_EQ(m.resident_pages(), 1);
  CHECK_EQ(m.committed_bytes(), 4096);
  u8 v = 0;
  CHECK(m.read_phys_u8(0x80000000ull + 0x50000, v));
  CHECK_EQ(v, 0xAB);

  // Zeroing the page does not shrink it while compression is off.
  const std::vector<u8> zeros(4096, 0);
  CHECK(m.write_phys(0x80000000ull + 0x50000, zeros.data(), zeros.size()));
  CHECK_EQ(m.committed_bytes(), 4096);

  // Enable compression and reclaim: an all-zero page becomes implicit zero.
  m.set_compression_enabled(true);
  CHECK(m.compression_enabled());
  m.compress_idle_pages();
  CHECK_EQ(m.compressed_pages(), 0);
  CHECK_EQ(m.resident_pages(), 0);
  CHECK_EQ(m.committed_bytes(), 0);
  CHECK(m.read_phys_u8(0x80000000ull + 0x50000, v));
  CHECK_EQ(v, 0);

  // Compressible (repeating) data shrinks and round-trips losslessly.
  std::vector<u8> pat(4096);
  for (int i = 0; i < 4096; ++i) pat[(std::size_t)i] = (u8)(i % 4);
  CHECK(m.write_phys(0x80000000ull + 0x60000, pat.data(), pat.size()));
  CHECK_EQ(m.resident_pages(), 1);
  const u64 before = m.committed_bytes();
  m.compress_idle_pages();
  CHECK(m.compressed_pages() >= 1);
  CHECK(m.committed_bytes() < before);
  std::vector<u8> out(4096, 0);
  CHECK(m.read_phys(0x80000000ull + 0x60000, out.data(), out.size()));
  CHECK(out == pat);

  // Writing into a compressed page decompresses it transparently.
  CHECK(m.write_phys_u8(0x80000000ull + 0x60000, 0xEE));
  std::vector<u8> out2(4096, 0);
  CHECK(m.read_phys(0x80000000ull + 0x60000, out2.data(), out2.size()));
  CHECK_EQ(out2[0], 0xEE);
  CHECK_EQ(out2[1], 1);  // the rest of the pattern is preserved

  // Incompressible (pseudo-random) data stays Raw and round-trips exactly.
  std::vector<u8> rnd(4096);
  u32 s = 12345;
  for (int i = 0; i < 4096; ++i) {
    s = s * 1103515245u + 12345u;
    rnd[(std::size_t)i] = (u8)(s >> 16);
  }
  CHECK(m.write_phys(0x80000000ull + 0x70000, rnd.data(), rnd.size()));
  m.compress_idle_pages();
  std::vector<u8> out3(4096, 0);
  CHECK(m.read_phys(0x80000000ull + 0x70000, out3.data(), out3.size()));
  CHECK(out3 == rnd);

  // decompress_all restores every page to Raw with data intact.
  m.decompress_all();
  CHECK_EQ(m.compressed_pages(), 0);
  std::vector<u8> out4(4096, 0);
  CHECK(m.read_phys(0x80000000ull + 0x60000, out4.data(), out4.size()));
  CHECK_EQ(out4[0], 0xEE);
}

void test_mmu_dedup() {
  // Two VMs with identical page content should share one backing page after
  // dedup, and a write to one must not affect the other (copy-on-write).
  Mmu a(1u << 20, 0x80000000ull), b(1u << 20, 0x80000000ull);
  a.set_dedup_enabled(true);
  b.set_dedup_enabled(true);

  // Identical 4 KiB pattern written to the same offset in both VMs.
  std::vector<u8> pat(4096);
  for (int i = 0; i < 4096; ++i) pat[(std::size_t)i] = (u8)(i * 7 + 3);
  CHECK(a.write_phys(0x80000000ull + 0x1000, pat.data(), pat.size()));
  CHECK(b.write_phys(0x80000000ull + 0x1000, pat.data(), pat.size()));
  // A distinct page in each VM (should NOT be shared).
  std::vector<u8> pa2(4096, 0x11), pb2(4096, 0x22);
  CHECK(a.write_phys(0x80000000ull + 0x2000, pa2.data(), pa2.size()));
  CHECK(b.write_phys(0x80000000ull + 0x2000, pb2.data(), pb2.size()));

  const u64 store_before = Mmu::page_store().unique_pages();
  a.dedup_idle_pages();
  b.dedup_idle_pages();

  CHECK_EQ(a.shared_pages(), 2);
  CHECK_EQ(b.shared_pages(), 2);
  // 3 unique contents total (shared pat, a-only 0x11, b-only 0x22) — but the
  // shared `pat` is one store entry serving both VMs.
  const u64 store_after = Mmu::page_store().unique_pages();
  CHECK(store_after - store_before <= 3);

  // Reads still return the right data through the shared backing.
  std::vector<u8> ra(4096, 0), rb(4096, 0);
  CHECK(a.read_phys(0x80000000ull + 0x1000, ra.data(), ra.size()));
  CHECK(b.read_phys(0x80000000ull + 0x1000, rb.data(), rb.size()));
  CHECK(ra == pat);
  CHECK(rb == pat);

  // Copy-on-write: overwrite one byte in VM A's shared page; VM B unchanged.
  CHECK(a.write_phys_u8(0x80000000ull + 0x1000, 0xEE));
  std::vector<u8> rb2(4096, 0), ra2(4096, 0);
  CHECK(b.read_phys(0x80000000ull + 0x1000, rb2.data(), rb2.size()));
  CHECK(a.read_phys(0x80000000ull + 0x1000, ra2.data(), ra2.size()));
  CHECK_EQ(rb2[0], pat[0]);      // B still sees the original
  CHECK_EQ(ra2[0], 0xEE);        // A sees its private write
  // A's page is no longer shared (COW materialised a private Raw page).
  CHECK_EQ(a.shared_pages(), 1); // only the 0x11 page remains shared
  CHECK_EQ(b.shared_pages(), 2);
}

void test_x86_mmu_tlb() {
  Mmu m(4u << 20);
  const u64 pml4 = m.alloc_page();
  const u64 pdpt = m.alloc_page();
  const u64 pd = m.alloc_page();
  const u64 pt = m.alloc_page();
  const u64 first = m.alloc_page();
  const u64 second = m.alloc_page();
  CHECK(pml4 && pdpt && pd && pt && first && second);
  CHECK(m.write_phys_u64(pml4, pdpt | 3));
  CHECK(m.write_phys_u64(pdpt, pd | 3));
  CHECK(m.write_phys_u64(pd, pt | 3));
  CHECK(m.write_phys_u64(pt + 4 * 8, first | 3));  // VA 0x4000
  CHECK(m.write_phys_u64(first, 0x1111222233334444ull));
  CHECK(m.write_phys_u64(second, 0xAAAABBBBCCCCDDDDull));
  m.set_cr3(pml4);
  m.set_x86_paging(true);

  u64 value = 0;
  CHECK(m.read_u64(0x4000, value));
  CHECK_EQ((long long)value, (long long)0x1111222233334444ull);
  // A cached mapping stays valid until CR3 reload or INVLPG, as on x86.
  CHECK(m.write_phys_u64(pt + 4 * 8, second | 3));
  CHECK(m.read_u64(0x4000, value));
  CHECK_EQ((long long)value, (long long)0x1111222233334444ull);
  m.flush_x86_tlb();
  CHECK(m.read_u64(0x4000, value));
  CHECK_EQ((long long)value, (long long)0xAAAABBBBCCCCDDDDull);
}

void test_devices() {
  BlockDevice bd(8, 512);
  CHECK_EQ(bd.sectors(), 8);
  CHECK_EQ(bd.sector_size(), 512);
  u8 in[512];
  std::memset(in, 0x5A, sizeof(in));
  CHECK(bd.write(1, in, 1));
  u8 out[512] = {};
  CHECK(bd.read(1, out, 1));
  CHECK_EQ(out[0], 0x5A);
  CHECK_EQ(bd.reads(), 1);
  CHECK_EQ(bd.writes(), 1);
  CHECK(!bd.read(8, out, 1));
  CHECK(!bd.write(7, in, 2));

  NetworkDevice nd;
  CHECK(nd.send("abc", 3));
  CHECK(nd.send("def", 3));
  char net[8] = {};
  CHECK_EQ(nd.recv(net, 2), 2);
  CHECK(std::memcmp(net, "ab", 2) == 0);
  CHECK_EQ(nd.recv(net, 8), 4);
  CHECK(std::memcmp(net, "cdef", 4) == 0);
  CHECK_EQ(nd.tx_packets(), 2);
  CHECK_EQ(nd.rx_packets(), 2);

  GpuDevice gpu(8, 4);
  gpu.clear(0xFF000000);
  CHECK_EQ(gpu.framebuffer()[0], 0xFF000000u);
  gpu.fill_rect(1, 1, 2, 2, 0xFFFF0000);
  CHECK_EQ(gpu.framebuffer()[1 * 8 + 1], 0xFFFF0000u);
  CHECK_EQ(gpu.framebuffer()[2 * 8 + 2], 0xFFFF0000u);
  CHECK_EQ(gpu.framebuffer()[0 * 8 + 0], 0xFF000000u);
  CHECK_EQ(gpu.commands(), 2);
}

// Append one command packet (header + payload words) to the VRAM ring and
// publish the new tail.  Returns the VRAM offset the packet was written to.
static u32 gpu_cmd(GpuDevice& g, u32 base_off, u32 opcode,
                   std::initializer_list<u32> words) {
  u32 off = base_off;
  g.vram_write(off, opcode, 4);
  off += 4;
  for (u32 w : words) {
    g.vram_write(off, w, 4);
    off += 4;
  }
  return off;  // caller sets cmd_tail to this
}

void test_gpu_vram_commands_scanout() {
  // 16x16 mode, 32bpp, 1 MiB of real VRAM.
  GpuDevice gpu(16, 16, 1u << 20);
  CHECK_EQ(gpu.vram_size(), 1u << 20);
  CHECK_EQ(gpu.mode_width(), 16);
  CHECK_EQ(gpu.mode_height(), 16);
  CHECK_EQ(gpu.bpp(), 4);
  CHECK_EQ(gpu.stride(), 64);          // 16 px * 4 B, auto
  CHECK_EQ(gpu.fb_offset(), 0);
  CHECK(gpu.mode_valid());

  // ---- VRAM is real, byte-addressable memory ---------------------------
  u64 v = 0;
  CHECK(gpu.vram_write(0x100, 0xDEADBEEFCAFEBABEull, 8));
  CHECK(gpu.vram_read(0x100, v, 8));
  CHECK_EQ(v, 0xDEADBEEFCAFEBABEull);
  CHECK(gpu.vram_write(0x200, 0x1234, 2));
  CHECK(gpu.vram_read(0x200, v, 2));
  CHECK_EQ(v, 0x1234);
  CHECK(gpu.vram_write(0x300, 0xA5, 1));
  CHECK(gpu.vram_read(0x300, v, 1));
  CHECK_EQ(v, 0xA5);
  // out-of-bounds and bad sizes are rejected, not truncated silently
  CHECK(!gpu.vram_write((1u << 20) - 1, 0, 8));
  CHECK(!gpu.vram_read((1u << 20), v, 4));
  CHECK(!gpu.vram_write(0, 0, 3));

  // ---- mode registers ---------------------------------------------------
  gpu.set_mode_w(8); gpu.set_mode_h(8); gpu.set_bpp(2); gpu.set_stride(0);
  gpu.set_fb_off(0x1000);
  CHECK_EQ(gpu.mode_width(), 8);
  CHECK_EQ(gpu.mode_height(), 8);
  CHECK_EQ(gpu.bpp(), 2);
  CHECK_EQ(gpu.stride(), 16);          // 8 px * 2 B, auto
  CHECK_EQ(gpu.fb_offset(), 0x1000);
  gpu.set_bpp(4); gpu.set_stride(0);   // back to 32bpp, 16x16, fb_off 0
  gpu.set_mode_w(16); gpu.set_mode_h(16); gpu.set_fb_off(0);
  CHECK(gpu.mode_valid());

  // ---- command ring: CLEAR ----------------------------------------------
  const u32 RING = 0x10000;
  gpu.set_cmd_base(RING);
  CHECK_EQ(gpu.cmd_head(), RING);
  CHECK_EQ(gpu.cmd_tail(), RING);
  u32 end = gpu_cmd(gpu, RING, 0x01, {0xFF336699u, 0, 0, 0});  // CLEAR a0=color
  gpu.set_cmd_tail(end);
  CHECK_EQ(gpu.cmd_tail(), RING + 20);
  gpu.doorbell();
  CHECK_EQ(gpu.cmd_head(), RING + 20);   // consumed the packet
  CHECK_EQ(gpu.cmd_error(), false);
  CHECK_EQ(gpu.framebuffer()[0], 0xFF336699u);
  CHECK_EQ(gpu.framebuffer()[255], 0xFF336699u);
  CHECK((gpu.status() & 8u) == 0);       // scanout no longer dirty

  // ---- command ring: FILL_RECT -------------------------------------------
  gpu.set_cmd_base(RING);
  end = gpu_cmd(gpu, RING, 0x02, {2, 3, 4, 5, 0xFFFF0000u});  // x,y,w,h,color
  gpu.set_cmd_tail(end);
  gpu.doorbell();
  CHECK_EQ(gpu.framebuffer()[3 * 16 + 2], 0xFFFF0000u);   // (2,3)
  CHECK_EQ(gpu.framebuffer()[7 * 16 + 5], 0xFFFF0000u);   // (5,7) in rect
  CHECK_EQ(gpu.framebuffer()[8 * 16 + 2], 0xFF336699u);   // (2,8) outside
  CHECK_EQ(gpu.framebuffer()[0], 0xFF336699u);

  // ---- command ring: COPY (VRAM-to-VRAM blit) ----------------------------
  // Copy the 4x5 red rect's first row (4 px = 16 B) to a scratch VRAM area and
  // read it back byte-for-byte.  Source row starts at mode offset of (2,3).
  gpu.set_cmd_base(RING);
  end = gpu_cmd(gpu, RING, 0x03, {200, 0x2000, 4, 1, 4, 64, 64});  // src,dst,w,h,bpp,sp,dp
  gpu.set_cmd_tail(end);
  gpu.doorbell();
  CHECK_EQ(gpu.cmd_error(), false);
  CHECK(gpu.vram_read(0x2000, v, 4));
  CHECK_EQ(v, 0xFFFF0000ull);   // first copied pixel

  // ---- command ring: LINE -------------------------------------------------
  gpu.set_cmd_base(RING);
  end = gpu_cmd(gpu, RING, 0x04, {0, 0, 15, 0, 0xFF00FF00u, 1u});  // x0,y0,x1,y1,color,thick
  gpu.set_cmd_tail(end);
  gpu.doorbell();
  CHECK_EQ(gpu.framebuffer()[5], 0xFF00FF00u);    // (5,0) on the line
  CHECK_EQ(gpu.framebuffer()[16 + 5], 0xFF336699u);  // (5,1) below, untouched

  // ---- command ring: SET_MODE + PRESENT -----------------------------------
  gpu.set_cmd_base(RING);
  // SET_MODE: 8x8, 16bpp, stride 0 (auto), fb_off 0
  end = gpu_cmd(gpu, RING, 0x06, {8, 8, 2, 0, 0x0000u});
  gpu.set_cmd_tail(end);
  gpu.doorbell();
  CHECK_EQ(gpu.mode_width(), 8);
  CHECK_EQ(gpu.mode_height(), 8);
  CHECK_EQ(gpu.bpp(), 2);
  CHECK_EQ(gpu.fb_offset(), 0);
  CHECK_EQ(gpu.framebuffer().size(), 64u);   // 8*8 composed pixels

  // ---- cursor --------------------------------------------------------------
  gpu.set_cursor(1, 1, 0xFFFFFFFFu, true);
  gpu.compose();
  CHECK_EQ(gpu.framebuffer()[1 * 8 + 1], 0xFFFFFFFFu);
  CHECK_EQ(gpu.cursor_x(), 1);
  CHECK(gpu.cursor_enabled());

  // ---- status bits ----------------------------------------------------------
  u32 st = gpu.status();
  CHECK((st & 1u) == 0);   // not busy
  CHECK((st & 2u) != 0);   // vblank
  CHECK((st & 4u) == 0);   // no error
  CHECK((st & 8u) == 0);   // clean after compose

  // ---- truncated / unknown command sets the error bit ----------------------
  gpu.set_cmd_base(RING);
  u32 bad = gpu_cmd(gpu, RING, 0x7F, {});   // unknown opcode, 5-word header
  gpu.set_cmd_tail(bad);
  gpu.doorbell();
  CHECK(gpu.cmd_error());
  gpu.clear_cmd_error();
  CHECK(!gpu.cmd_error());
}

void test_gpu_mmio_roundtrip() {
  // Drive the real MMIO register file + VRAM aperture through the VM's MMU.
  VmConfig cfg;
  cfg.isa = Isa::RiscV64;
  cfg.gpu_vram_bytes = 1u << 20;
  Vm vm(cfg);
  Mmu& mmu = vm.mmu();
  const u64 BASE = 0xFF000000ull;

  u64 val = 0;
  CHECK(mmu.mmio_read(BASE + 0x00, val, 4));
  CHECK_EQ(val, GpuDevice::kMagic);
  CHECK(mmu.mmio_read(BASE + 0x08, val, 8));
  CHECK_EQ(val, 1ull << 20);

  // set mode 16x16 32bpp through the registers
  CHECK(mmu.mmio_write(BASE + 0x0C, 16, 4));
  CHECK(mmu.mmio_write(BASE + 0x10, 16, 4));
  CHECK(mmu.mmio_write(BASE + 0x14, 4, 4));
  CHECK(mmu.mmio_write(BASE + 0x18, 0, 4));   // auto stride
  CHECK(mmu.mmio_write(BASE + 0x1C, 0, 8));   // fb_off 0
  CHECK(mmu.mmio_read(BASE + 0x0C, val, 4));
  CHECK_EQ(val, 16);

  // write a CLEAR command packet into VRAM via the aperture, then doorbell.
  const u64 RING = 0x10000;
  CHECK(mmu.mmio_write(BASE + 0x44, (u64)RING, 4));       // CMD_BASE
  u64 p = BASE + 0x1000 + RING;
  CHECK(mmu.mmio_write(p + 0, 0x01, 4));                  // opcode CLEAR
  CHECK(mmu.mmio_write(p + 4, 0xFF112233, 4));            // color
  CHECK(mmu.mmio_write(p + 8, 0, 4));
  CHECK(mmu.mmio_write(p + 12, 0, 4));
  CHECK(mmu.mmio_write(p + 16, 0, 4));
  CHECK(mmu.mmio_write(BASE + 0x20, RING + 20, 4));       // CMD_TAIL
  CHECK(mmu.mmio_write(BASE + 0x28, 0, 4));               // DOORBELL

  // scanout now shows the clear colour
  CHECK_EQ(vm.gpu().framebuffer()[0], 0xFF112233u);
  CHECK_EQ(vm.gpu().framebuffer()[255], 0xFF112233u);
  CHECK(vm.gpu().commands() >= 1);
  CHECK_EQ(vm.gpu_mmio_writes() > 0, true);

  // read a VRAM pixel back through the aperture
  CHECK(mmu.mmio_read(BASE + 0x1000 + 0, val, 4));
  CHECK_EQ(val, 0xFF112233ull);
}

void test_vacc_accelerator() {
  // Drive the virtual accelerator through its real MMIO register file, with
  // data living in guest RAM — exactly like a guest driver would.
  VmConfig cfg;
  cfg.isa = Isa::RiscV64;
  cfg.ram_bytes = 4u << 20;
  cfg.gpu_vram_bytes = 1u << 20;
  Vm vm(cfg);
  Mmu& mmu = vm.mmu();
  const u64 BASE = VaccDevice::kMmioBase;
  const u64 PB = mmu.phys_base();  // 0x80000000 for riscv64

  auto arg = [&](int i, u64 v) { CHECK(mmu.mmio_write(BASE + 0x10 + i * 4, v, 8)); };
  auto submit = [&](u64 op) { CHECK(mmu.mmio_write(BASE + 0x0C, op, 8)); };
  auto rd = [&](u64 off, u64& v) { return mmu.mmio_read(BASE + off, v, 8); };
  u64 val = 0;

  // magic / version
  CHECK(mmu.mmio_read(BASE + 0x00, val, 4));
  CHECK_EQ(val, VaccDevice::kMagic);
  CHECK(mmu.mmio_read(BASE + 0x38, val, 8));
  CHECK_EQ(val, 0);  // no commands yet

  // ---- VEC_ADD: [1,2,3] + [4,5,6] = [5,7,9] -------------------------------
  const u64 A = PB + 0x10000, B = PB + 0x11000, C = PB + 0x12000;
  const float av[3] = {1.f, 2.f, 3.f}, bv[3] = {4.f, 5.f, 6.f};
  CHECK(mmu.write_phys(A, av, sizeof(av)));
  CHECK(mmu.write_phys(B, bv, sizeof(bv)));
  arg(0, 3); arg(1, A); arg(2, B); arg(3, C);
  submit(VaccDevice::OP_VEC_ADD);
  float cv[3] = {};
  CHECK(mmu.read_phys(C, cv, sizeof(cv)));
  CHECK(cv[0] == 5.f && cv[1] == 7.f && cv[2] == 9.f);
  CHECK_EQ(vm.vacc().commands(), 1);

  // ---- VEC_DOT: [1,2,3] . [4,5,6] = 32.0 ----------------------------------
  arg(0, 3); arg(1, A); arg(2, B);
  submit(VaccDevice::OP_VEC_DOT);
  CHECK(rd(0x30, val));
  float d = 0; std::memcpy(&d, &val, 4);
  CHECK(d == 32.0f);

  // ---- GEMM: [[1,2],[3,4]] * [[5,6],[7,8]] = [[19,22],[43,50]] ------------
  const u64 GA = PB + 0x20000, GB = PB + 0x21000, GC = PB + 0x22000;
  const float Am[4] = {1,2,3,4}, Bm[4] = {5,6,7,8};
  CHECK(mmu.write_phys(GA, Am, sizeof(Am)));
  CHECK(mmu.write_phys(GB, Bm, sizeof(Bm)));
  arg(0, 2); arg(1, 2); arg(2, 2); arg(3, GA); arg(4, GB); arg(5, GC);
  submit(VaccDevice::OP_GEMM);
  float Cm[4] = {};
  CHECK(mmu.read_phys(GC, Cm, sizeof(Cm)));
  const float expect[4] = {19,22,43,50};
  for (int i = 0; i < 4; ++i) CHECK(Cm[i] == expect[i]);

  // ---- SHA256("abc") ------------------------------------------------------
  const u64 DP = PB + 0x30000, OP = PB + 0x31000;
  const char msg[3] = {'a','b','c'};
  CHECK(mmu.write_phys(DP, msg, 3));
  const u8 sha_exp[32] = {
    0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
    0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad};
  arg(0, DP); arg(1, 3); arg(2, OP);
  submit(VaccDevice::OP_SHA256);
  u8 digest[32] = {};
  CHECK(mmu.read_phys(OP, digest, 32));
  if (std::memcmp(digest, sha_exp, 32) != 0) {
    std::printf("  sha256 got: ");
    for (int i = 0; i < 32; ++i) std::printf("%02x", digest[i]);
    std::printf("\n  sha256 exp: ");
    for (int i = 0; i < 32; ++i) std::printf("%02x", sha_exp[i]);
    std::printf("\n");
  }
  CHECK(std::memcmp(digest, sha_exp, 32) == 0);

  // ---- AES-128-ECB FIPS-197 vector ---------------------------------------
  const u64 KP = PB + 0x32000, IP = PB + 0x33000, OUTP = PB + 0x34000;
  const u8 aes_key[16] = {0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,
                          0x08,0x09,0x0a,0x0b,0x0c,0x0d,0x0e,0x0f};
  const u8 aes_pt[16] = {0x00,0x11,0x22,0x33,0x44,0x55,0x66,0x77,
                         0x88,0x99,0xaa,0xbb,0xcc,0xdd,0xee,0xff};
  const u8 aes_ct[16] = {0x69,0xc4,0xe0,0xd8,0x6a,0x7b,0x04,0x30,
                         0xd8,0xcd,0xb7,0x80,0x70,0xb4,0xc5,0x5a};
  CHECK(mmu.write_phys(KP, aes_key, 16));
  CHECK(mmu.write_phys(IP, aes_pt, 16));
  arg(0, KP); arg(1, IP); arg(2, 16); arg(3, OUTP);
  submit(VaccDevice::OP_AES128_ENC);
  u8 enc[16] = {};
  CHECK(mmu.read_phys(OUTP, enc, 16));
  CHECK(std::memcmp(enc, aes_ct, 16) == 0);
  // and back again: decrypt the ciphertext now sitting in OUTP, write to IP
  arg(0, KP); arg(1, OUTP); arg(2, 16); arg(3, IP);
  submit(VaccDevice::OP_AES128_DEC);
  u8 dec[16] = {};
  CHECK(mmu.read_phys(IP, dec, 16));
  CHECK(std::memcmp(dec, aes_pt, 16) == 0);

  // ---- DMA: RAM -> VRAM ---------------------------------------------------
  const u64 SP = PB + 0x35000;
  const u64 dsrc[2] = {0xdeadbeef, 0x12345678};
  CHECK(mmu.write_phys(SP, dsrc, sizeof(dsrc)));
  arg(0, SP); arg(1, 0x800); arg(2, 16); arg(3, VaccDevice::SP_RAM); arg(4, VaccDevice::SP_VRAM);
  submit(VaccDevice::OP_DMA);
  u64 vv = 0;
  CHECK(vm.gpu().vram_read(0x800, vv, 8));
  CHECK_EQ(vv, 0xdeadbeefull);
  CHECK(vm.gpu().vram_read(0x808, vv, 8));
  CHECK_EQ(vv, 0x12345678ull);
  // VRAM -> RAM back
  const u64 RP = PB + 0x36000;
  arg(0, 0x800); arg(1, RP); arg(2, 16); arg(3, VaccDevice::SP_VRAM); arg(4, VaccDevice::SP_RAM);
  submit(VaccDevice::OP_DMA);
  u64 rr[2] = {};
  CHECK(mmu.read_phys(RP, rr, sizeof(rr)));
  CHECK_EQ(rr[0], 0xdeadbeefull);
  CHECK_EQ(rr[1], 0x12345678ull);

  // cycles accounting: GEMM reported m*k*n MACs
  arg(0, 2); arg(1, 2); arg(2, 2); arg(3, GA); arg(4, GB); arg(5, GC);
  submit(VaccDevice::OP_GEMM);
  CHECK(rd(0x34, val));
  CHECK_EQ(val, 8ull);  // 2*2*2
}

void test_syscall_bus() {
  Mmu m(16u << 20, 0);
  Vfs v;
  SyscallBus nt(v, m, SyscallAbi::WindowsNt);

  CHECK(m.write_u64(0x1008, 0x2000));
  u64 args[6] = {0, 0x1000, 0, 0x1008, 0x3000, 0x04};
  SyscallResult r = nt.dispatch(Isa::X86_64, 0x18, args);
  CHECK(r.handled);
  CHECK_EQ(r.value, 0);
  u64 base = 0, size = 0;
  CHECK(m.read_u64(0x1000, base));
  CHECK(m.read_u64(0x1008, size));
  CHECK_EQ(base, 12u << 20);
  CHECK_EQ(size, 0x2000);

  CHECK(m.write_u64(0x1020, 0x1000));
  u64 args2[6] = {0, 0x1010, 0, 0x1020, 0x3000, 0x04};
  r = nt.dispatch(Isa::X86_64, 0x18, args2);
  CHECK(r.handled);
  CHECK(m.read_u64(0x1010, base));
  CHECK_EQ(base, (12u << 20) + 0x2000);

  SyscallBus linux(v, m, SyscallAbi::Linux);
  u64 mmap_args[6] = {0, 0x1000, 3, 0x22, ~0ull, 0};
  r = linux.dispatch(Isa::RiscV64, 222, mmap_args);
  CHECK(r.handled);
  CHECK_EQ(r.value, 12u << 20);

  u64 brk_args[6] = {0, 0, 0, 0, 0, 0};
  r = linux.dispatch(Isa::RiscV64, 214, brk_args);
  CHECK(r.handled);
  CHECK_EQ(r.value, 8u << 20);

  u64 exit_args[6] = {5, 0, 0, 0, 0, 0};
  r = linux.dispatch(Isa::RiscV64, 93, exit_args);
  CHECK(r.handled);
  CHECK(linux.exit_requested());
  CHECK_EQ(linux.exit_code(), 5);
}

void test_scheduler_and_isolation() {
  Hypervisor hv;
  VmConfig c1;
  c1.name = "vm-a";
  c1.isa = Isa::RiscV64;
  c1.ram_bytes = 1u << 20;
  VmConfig c2 = c1;
  c2.name = "vm-b";

  const int a = hv.create_vm(c1);
  const int b = hv.create_vm(c2);
  CHECK_EQ(a, 0);
  CHECK_EQ(b, 1);
  CHECK_EQ(hv.vm_count(), 2);

  const std::vector<u32> prog_a = {rv_addi(17, 0, 93), rv_addi(10, 0, 3),
                                   0x00000073u};
  const std::vector<u32> prog_b = {rv_addi(17, 0, 93), rv_addi(10, 0, 4),
                                   0x00000073u};
  const std::vector<u8> ia = words_le(prog_a);
  const std::vector<u8> ib = words_le(prog_b);
  CHECK(hv.vm(a).load(ia.data(), ia.size(), hv.vm(a).entry()));
  CHECK(hv.vm(b).load(ib.data(), ib.size(), hv.vm(b).entry()));
  hv.vm(a).boot();
  hv.vm(b).boot();
  hv.run_round_robin(100);
  CHECK(hv.vm(a).exited());
  CHECK(hv.vm(b).exited());
  CHECK_EQ(hv.vm(a).exit_code(), 3);
  CHECK_EQ(hv.vm(b).exit_code(), 4);

  CHECK(&hv.vm(a).mmu() != &hv.vm(b).mmu());
  CHECK(hv.vm(a).mmu().write_u64(0x80000200ull, 0xAAAA));
  CHECK(hv.vm(b).mmu().write_u64(0x80000200ull, 0xBBBB));
  u64 va = 0, vb = 0;
  CHECK(hv.vm(a).mmu().read_u64(0x80000200ull, va));
  CHECK(hv.vm(b).mmu().read_u64(0x80000200ull, vb));
  CHECK_EQ(va, 0xAAAA);
  CHECK_EQ(vb, 0xBBBB);
}

void test_names() {
  CHECK(std::strcmp(isa_name(Isa::X86_64), "x86_64") == 0);
  CHECK(std::strcmp(isa_name(Isa::Arm64), "aarch64") == 0);
  CHECK(std::strcmp(isa_name(Isa::RiscV64), "riscv64") == 0);
  CHECK(std::strcmp(abi_name(SyscallAbi::Linux), "linux") == 0);
  CHECK(std::strcmp(abi_name(SyscallAbi::WindowsNt), "windows-nt") == 0);
  CHECK(hex64(0x1234) == "0000000000001234");
}

// ---------------------------------------------------------------------------
// SSE / SSE2: the emulator carries a real 128-bit register file and executes
// packed-integer, scalar-double and integer<->float conversions for real.  Each
// test runs hand-assembled machine bytes and inspects XMM / GPR state, so the
// vector path is genuinely exercised (not a canned result).
void test_x86_cpuid_sse() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      0xB8, 0x01, 0x00, 0x00, 0x00,  // mov eax, 1
      0x0F, 0xA2,                    // cpuid
      0x49, 0x89, 0xD4,              // mov r12, rdx (feature bits)
      0x0F, 0x31,                    // rdtsc
      0x49, 0x89, 0xC3,              // mov r11, rax
      0x0F, 0x01, 0xF9,              // rdtscp
      0x49, 0x89, 0xC2,              // mov r10, rax
      0xB8, 0x3C, 0x00, 0x00, 0x00,  // mov eax, 60
      0x31, 0xFF,                    // xor edi, edi
      0x0F, 0x05,                    // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(100).exited);
  const u64 feats = vm.cpu_state().regs[12]; // saved CPUID.RDX
  CHECK((feats & (1ull << 4)) != 0);          // TSC is advertised and implemented
  CHECK((feats & (1ull << 24)) != 0);         // FXSR
  CHECK((feats & (1ull << 25)) != 0);         // SSE
  CHECK((feats & (1ull << 26)) != 0);         // SSE2
  CHECK((feats & (1ull << 23)) == 0);         // MMX not advertised (not impl)
  CHECK(vm.cpu_state().regs[11] > 0);         // RDTSC returned a timestamp
  CHECK(vm.cpu_state().regs[10] > vm.cpu_state().regs[11]); // RDTSCP advanced
  CHECK_EQ(vm.cpu_state().regs[1], 0);         // TSC_AUX is zero
}

void test_x86_port_io() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      0x31, 0xC0,                    // xor eax,eax
      0xB0, 0x5A,                    // mov al,0x5a
      0xE6, 0x80,                    // out 0x80,al
      0x31, 0xC0,                    // xor eax,eax
      0xE4, 0x80,                    // in al,0x80
      0x49, 0x89, 0xC2,              // mov r10,rax
      0xB8, 0x3C, 0x00, 0x00, 0x00, // mov eax,60
      0x31, 0xFF,                    // xor edi,edi
      0x0F, 0x05,                    // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(100).exited);
  CHECK_EQ(vm.cpu_state().regs[10] & 0xFF, 0x5A);
}

// MOV accumulator <-> moffs64: 0xA0/A1 load, 0xA2/A3 store.  GRUB's EFI
// startup uses the store form to publish grub_modbase, so a decoder that maps
// the store opcodes onto the load path silently breaks module loading.
void test_x86_moffs_store_load() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const u64 data = 0x2000;
  const std::vector<u8> code = bytes({
      0x48, 0xB8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,  // movabs rax,0x1122334455667788
      0x48, 0xA3, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // movabs [0x2000],rax
      0x31, 0xC0,                                                     // xor eax,eax
      0x48, 0xA1, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // movabs rax,[0x2000]
      0x49, 0x89, 0xC1,                                               // mov r9,rax
      0xB0, 0xAB,                                                     // mov al,0xab
      0xA2, 0x08, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,        // movabs [0x2008],al
      0x31, 0xC0,                                                     // xor eax,eax
      0xA0, 0x08, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,        // movabs al,[0x2008]
      0x49, 0x89, 0xC2,                                               // mov r10,rax
      0xB8, 0x3C, 0x00, 0x00, 0x00,                                   // mov eax,60
      0x31, 0xFF,                                                     // xor edi,edi
      0x0F, 0x05,                                                     // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(200).exited);
  u64 word = 0;
  u8 byte = 0;
  CHECK(vm.mmu().read_u64(data, word));
  CHECK(vm.mmu().read_u8(data + 8, byte));
  CHECK_EQ(word, 0x1122334455667788ull);
  CHECK_EQ(byte, 0xAB);
  CHECK_EQ(vm.cpu_state().regs[9], 0x1122334455667788ull);
  CHECK_EQ(vm.cpu_state().regs[10], 0xAB);
}

// CWD/CDQ/CQO feed the sign of the accumulator into DX/RDX before IDIV.
void test_x86_cdq_cqo() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF,  // mov rax,-1
      0x99,                                            // cdq  (eax=-1 -> edx=0xffffffff)
      0x49, 0x89, 0xD1,                                // mov r9,rdx
      0x48, 0x99,                                      // cqo  (rax=-1 -> rdx=~0)
      0x49, 0x89, 0xD2,                                // mov r10,rdx
      0x31, 0xD2,                                      // xor edx,edx
      0x66, 0xB8, 0x00, 0x80,                          // mov ax,0x8000
      0x66, 0x99,                                      // cwd  (ax<0 -> dx=0xffff)
      0x49, 0x89, 0xD3,                                // mov r11,rdx
      0x48, 0xB8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,  // movabs rax,...7788
      0x66, 0xB8, 0x00, 0x80,                          // mov ax,0x8000 (keep upper bits)
      0x49, 0x89, 0xC4,                                // mov r12,rax
      0x48, 0xC7, 0xC0, 0x11, 0x00, 0x00, 0x00,        // mov rax,0x11
      0x48, 0xC7, 0xC3, 0x22, 0x00, 0x00, 0x00,        // mov rbx,0x22
      0x48, 0x87, 0xD8,                                // xchg rax,rbx
      0x49, 0x89, 0xC5,                                // mov r13,rax
      0x49, 0x89, 0xDE,                                // mov r14,rbx
      0xB8, 0x3C, 0x00, 0x00, 0x00,                    // mov eax,60
      0x31, 0xFF,                                      // xor edi,edi
      0x0F, 0x05,                                      // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(200).exited);
  CHECK_EQ(vm.cpu_state().regs[9], 0xFFFFFFFFull);
  CHECK_EQ(vm.cpu_state().regs[10], ~0ull);
  CHECK_EQ(vm.cpu_state().regs[11], 0xFFFFull);
  CHECK_EQ(vm.cpu_state().regs[12], 0x1122334455668000ull);
  CHECK_EQ(vm.cpu_state().regs[13], 0x22ull);
  CHECK_EQ(vm.cpu_state().regs[14], 0x11ull);
}

void test_x86_sse_packed_int() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const u64 data = 0x2000;
  u8 buf[32];
  const u32 a[4] = {1, 2, 3, 4}, b[4] = {10, 20, 30, 40};
  std::memcpy(buf, a, 16);
  std::memcpy(buf + 16, b, 16);
  CHECK(vm.load(buf, 32, data));
  const std::vector<u8> code = bytes({
      0x48, 0xB8, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // movabs rax,data
      0x66, 0x0F, 0x6F, 0x00,                 // movdqa xmm0, [rax]
      0x66, 0x0F, 0x6F, 0x48, 0x10,           // movdqa xmm1, [rax+0x10]
      0x66, 0x0F, 0xFE, 0xC1,                 // paddd  xmm0, xmm1
      0x66, 0x0F, 0xEF, 0xC9,                 // pxor   xmm1, xmm1
      0xB8, 0x3C, 0x00, 0x00, 0x00,           // mov eax, 60
      0x31, 0xFF,                             // xor edi, edi
      0x0F, 0x05,                             // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(200).exited);
  // dword lanes: 1+10=11(0x0B), 2+20=22(0x16), 3+30=33(0x21), 4+40=44(0x2C)
  CHECK_EQ(vm.cpu_state().xmm[0].lo, 0x160000000Bull);   // [11,22]
  CHECK_EQ(vm.cpu_state().xmm[0].hi, 0x2C00000021ull);   // [33,44]
  CHECK_EQ(vm.cpu_state().xmm[1].lo, 0);
  CHECK_EQ(vm.cpu_state().xmm[1].hi, 0);
}

void test_x86_sse_scalar_double() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const u64 data = 0x2000;
  double d3 = 3.0, d4 = 4.0;
  u8 buf[16];
  std::memcpy(buf, &d3, 8);
  std::memcpy(buf + 8, &d4, 8);
  CHECK(vm.load(buf, 16, data));
  const std::vector<u8> code = bytes({
      0x48, 0xB8, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // movabs rax,data
      0xF2, 0x0F, 0x10, 0x00,                 // movsd xmm0, [rax]
      0xF2, 0x0F, 0x10, 0x48, 0x08,           // movsd xmm1, [rax+8]
      0xF2, 0x0F, 0x58, 0xC1,                 // addsd xmm0, xmm1
      0xB8, 0x3C, 0x00, 0x00, 0x00,
      0x31, 0xFF,
      0x0F, 0x05,
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(200).exited);
  double got = 0;
  u64 bits = vm.cpu_state().xmm[0].lo;
  std::memcpy(&got, &bits, 8);
  CHECK(got == 7.0);
}

void test_x86_sse_cvt() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      0xBF, 0x39, 0x30, 0x00, 0x00,           // mov edi, 12345
      0xF2, 0x0F, 0x2A, 0xC7,                 // cvtsi2sd xmm0, edi
      0xF2, 0x0F, 0x2C, 0xC0,                 // cvttsd2si eax, xmm0
      0x89, 0xC3,                             // mov ebx, eax  (preserve result)
      0xB8, 0x3C, 0x00, 0x00, 0x00,
      0x31, 0xFF,
      0x0F, 0x05,
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(200);
  CHECK(r.exited);
  // round-trip int -> double -> int must be exact (kept in ebx)
  CHECK_EQ(vm.cpu_state().regs[3], 12345);    // RBX
  double d = 0;
  u64 bits = vm.cpu_state().xmm[0].lo;
  std::memcpy(&d, &bits, 8);
  CHECK(d == 12345.0);
}

// STI / CLI toggle RFLAGS.IF; PUSHF/POPF move the whole flag word through a
// GPR, so the interrupt-enable path is directly observable.
void test_x86_sti_cli() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      0xFB,                              // sti        (IF=1)
      0x9C,                              // pushfq
      0x41, 0x58,                        // pop r8     (r8 = rflags)
      0xFA,                              // cli        (IF=0)
      0x9C,                              // pushfq
      0x41, 0x59,                        // pop r9     (r9 = rflags)
      0xBF, 0x00, 0x00, 0x00, 0x00,      // mov edi, 0
      0xB8, 0x3C, 0x00, 0x00, 0x00,      // mov eax, 60
      0x0F, 0x05,                        // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(200).exited);
  CHECK((vm.cpu_state().regs[8] & (1ull << 9)) != 0);  // IF set after sti
  CHECK((vm.cpu_state().regs[9] & (1ull << 9)) == 0);  // IF clear after cli
}

// Full long-mode exception path: enable 4-level paging, LIDT a real IDT, take
// a #PF, run the guest handler through the pushed frame, and IRET back to the
// instruction after the fault.  Exercises CR0.PG/CR4.PAE/EFER, LIDT, MOV CR2,
// IDT gate fetch, stack-frame push/pop and IRET -- for real.
void test_x86_longmode_idt_pf() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);

  // Real 4-level page table: PML4 -> PDPT with one 1 GiB identity huge page.
  const u64 pml4 = vm.mmu().alloc_page();
  const u64 pdpt = vm.mmu().alloc_page();
  CHECK(vm.mmu().write_phys_u64(pml4, pdpt | 0x3ull));
  CHECK(vm.mmu().write_phys_u64(pdpt, 0x83ull));  // P | RW | PS (1 GiB)

  const u64 idt = 0x200000ull;
  const u64 idtr = 0x201000ull;
  const u64 handler = 0x202000ull;
  const u64 bad = 0x1000000ull;  // 16 MiB: inside the 1 GiB map, past RAM -> #PF

  // IDT gate for vector 14 (#PF): 16-byte 64-bit interrupt gate -> handler.
  const u8 gate[16] = {
      0x00, 0x20,             // offset[15:0]   = 0x2000
      0x08, 0x00,             // selector       = 0x08
      0x00,                   // reserved
      0x8E,                   // type/attr      = present, 64-bit int gate
      0x20, 0x00,             // offset[31:16]  = 0x0020
      0x00, 0x00, 0x00, 0x00,  // offset[63:32]  = 0
      0x00, 0x00, 0x00, 0x00,  // reserved
  };
  CHECK(vm.load(gate, 16, idt + 14 * 16));
  const u8 idtr_desc[10] = {0xFF, 0x0F, 0x00, 0x00, 0x20,
                            0x00, 0x00, 0x00, 0x00, 0x00};
  CHECK(vm.load(idtr_desc, 10, idtr));

  // Handler: patch saved RIP (+7 to skip the faulting mov), drop the error
  // code, set a marker register, then IRET.
  const std::vector<u8> h = bytes({
      0x48, 0x83, 0x44, 0x24, 0x08, 0x07,         // add qword [rsp+8], 7
      0x48, 0x83, 0xC4, 0x08,                     // add rsp, 8   (skip errcode)
      0x49, 0xC7, 0xC7, 0x5A, 0x00, 0x00, 0x00,   // mov r15, 0x5A
      0x48, 0xCF,                                 // iret
  });
  CHECK(vm.load(h.data(), h.size(), handler));

  std::vector<u8> code;
  const auto put = [&](std::initializer_list<u8> b) {
    for (u8 x : b) code.push_back(x);
  };
  const auto put32 = [&](u32 v) {
    code.push_back((u8)(v & 0xFF));
    code.push_back((u8)((v >> 8) & 0xFF));
    code.push_back((u8)((v >> 16) & 0xFF));
    code.push_back((u8)((v >> 24) & 0xFF));
  };
  put({0xB8}); put32(0x20u);            // mov eax, CR4.PAE
  put({0x0F, 0x22, 0xE0});              // mov cr4, eax
  put({0xB9}); put32(0xC0000080u);      // mov ecx, MSR_EFER
  put({0xB8}); put32(0x100u);           // mov eax, EFER.LMA
  put({0xBA}); put32(0u);               // mov edx, 0
  put({0x0F, 0x30});                    // wrmsr
  put({0xB8}); put32((u32)pml4);        // mov eax, PML4 base
  put({0x0F, 0x22, 0xD8});              // mov cr3, eax
  put({0xB8}); put32(0x80000001u);      // mov eax, CR0.PG|CR0.PE
  put({0x0F, 0x22, 0xC0});              // mov cr0, eax
  // lidt / mov use real RIP-relative encoding: disp = target - next-rip,
  // and next-rip = entry + bytes emitted so far + the 4 disp bytes themselves.
  put({0x0F, 0x01, 0x1D}); put32((u32)(idtr - (vm.entry() + code.size() + 4)));
  put({0x48, 0x8B, 0x05}); put32((u32)(bad - (vm.entry() + code.size() + 4)));
  put({0xBF}); put32(0u);               // mov edi, 0
  put({0xB8}); put32(60u);              // mov eax, 60
  put({0x0F, 0x05});                    // syscall

  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(100000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);
  // The guest genuinely entered long mode and serviced the fault:
  CHECK(vm.cpu_state().long_mode());
  CHECK_EQ(vm.cpu_state().cr2, (long long)bad);       // CR2 = fault address
  CHECK_EQ(vm.cpu_state().regs[15], 0x5A);            // handler ran
}

// Local APIC register model: SVR enable, TPR priority masking, IRR->ISR on ack,
// EOI retirement, and the countdown timer raising its LVT vector.
void test_apic_logic() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 1u << 20;
  Vm vm(cfg);
  LocalApic& a = vm.apic();
  CHECK(!a.enabled());
  CHECK_EQ(a.read(LocalApic::kVersion), 0x00050014);
  a.write(LocalApic::kSvr, 0x1FF);  // global enable + spurious vector 0xFF
  CHECK(a.enabled());

  a.submit(0x31);
  a.write(LocalApic::kTpr, 0x40);   // priority 4 masks vector 0x31 (prio 3)
  CHECK_EQ(a.ack(), -1);
  // vector 0x31 = word 1, bit 17: still pending in the IRR
  CHECK_EQ(a.read(LocalApic::kIrr + 0x10), 1u << 17);
  a.write(LocalApic::kTpr, 0x20);   // priority 2 now lets it through
  CHECK_EQ(a.ack(), 0x31);
  CHECK_EQ(a.in_service(), 0x31);   // moved into ISR
  a.eoi();
  CHECK_EQ(a.in_service(), -1);     // retired

  a.write(LocalApic::kLvtTimer, 0x40);  // timer vector 0x40, one-shot
  a.write(LocalApic::kTimerInit, 3);
  CHECK(a.timer_armed());
  a.tick();  a.tick();
  CHECK_EQ(a.ack(), -1);            // not expired yet
  a.tick();                          // count hits zero -> raises 0x40
  CHECK_EQ(a.ack(), 0x40);
  a.eoi();

  a.submit(0x50);
  a.submit(0x70);                   // higher priority must win
  CHECK_EQ(a.ack(), 0x70);
}

// Full APIC interrupt path in long mode: the guest arms the timer, enables
// interrupts and spins; the timer expires, the vector is delivered through the
// guest's own IDT, the handler runs and issues an EOI before exiting.
void test_x86_apic_timer_idt() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);

  const u64 pml4 = vm.mmu().alloc_page();
  const u64 pdpt = vm.mmu().alloc_page();
  CHECK(vm.mmu().write_phys_u64(pml4, pdpt | 0x3ull));
  CHECK(vm.mmu().write_phys_u64(pdpt, 0x83ull));  // 1 GiB identity
  // The APIC MMIO page 0xFEE00000 sits in PDPT slot 3: identity-map the
  // 0xC0000000-0xFFFFFFFF GiB as well so the guest can reach it.
  CHECK(vm.mmu().write_phys_u64(pdpt + 3 * 8, 0xC0000083ull));

  const u64 idt = 0x200000ull;
  const u64 idtr = 0x201000ull;
  const u64 handler = 0x202000ull;
  const int timer_vec = 0x40;

  const u8 gate[16] = {
      0x00, 0x20, 0x08, 0x00, 0x00, 0x8E, 0x20, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  };
  CHECK(vm.load(gate, 16, idt + timer_vec * 16));
  const u8 idtr_desc[10] = {0xFF, 0x0F, 0x00, 0x00, 0x20,
                            0x00, 0x00, 0x00, 0x00, 0x00};
  CHECK(vm.load(idtr_desc, 10, idtr));

  // Handler: r14=0x77 marker, MMIO EOI to the local APIC, then exit(0).
  const std::vector<u8> h = bytes({
      0x49, 0xC7, 0xC6, 0x77, 0x00, 0x00, 0x00,  // mov r14, 0x77
      0x48, 0xB8, 0xB0, 0x00, 0xE0, 0xFE, 0x00, 0x00, 0x00, 0x00,  // movabs rax,0xFEE000B0
      0xC7, 0x00, 0x00, 0x00, 0x00, 0x00,         // mov dword [rax], 0 (EOI)
      0xB8, 0x3C, 0x00, 0x00, 0x00,               // mov eax, 60
      0x31, 0xFF,                                 // xor edi, edi
      0x0F, 0x05,                                 // syscall
  });
  CHECK(vm.load(h.data(), h.size(), handler));

  std::vector<u8> code;
  const auto put = [&](std::initializer_list<u8> b) {
    for (u8 x : b) code.push_back(x);
  };
  const auto put32 = [&](u32 v) {
    for (int i = 0; i < 4; ++i) code.push_back((u8)((v >> (8 * i)) & 0xFF));
  };
  const auto movabs = [&](int reg, u64 v) {
    code.push_back(0x48);
    code.push_back((u8)(0xB8 + reg));
    for (int i = 0; i < 8; ++i) code.push_back((u8)((v >> (8 * i)) & 0xFF));
  };
  const auto mov_ptr_rax_imm = [&](u32 imm) {
    code.push_back(0xC7);
    code.push_back(0x00);
    put32(imm);
  };

  put({0xB8}); put32(0x20u);            // mov eax, CR4.PAE
  put({0x0F, 0x22, 0xE0});              // mov cr4, eax
  put({0xB9}); put32(0xC0000080u);      // mov ecx, MSR_EFER
  put({0xB8}); put32(0x100u);           // mov eax, EFER.LMA
  put({0xBA}); put32(0u);               // mov edx, 0
  put({0x0F, 0x30});                    // wrmsr
  put({0xB8}); put32((u32)pml4);        // mov eax, PML4 base
  put({0x0F, 0x22, 0xD8});              // mov cr3, eax
  put({0xB8}); put32(0x80000001u);      // mov eax, CR0.PG|PE
  put({0x0F, 0x22, 0xC0});              // mov cr0, eax
  put({0x0F, 0x01, 0x1D});  // lidt [rip+idtr] -- RIP-relative, as real CPUs decode it
  put32((u32)(idtr - (vm.entry() + code.size() + 4)));
  movabs(0, 0xFEE000F0ull); mov_ptr_rax_imm(0x1FFu);  // SVR: enable
  movabs(0, 0xFEE00320ull); mov_ptr_rax_imm((u32)timer_vec);  // LVT timer
  movabs(0, 0xFEE00380ull); mov_ptr_rax_imm(3u);      // initial count = 3
  put({0xFB});                          // sti
  put({0xEB, 0xFE});                    // 1: jmp 1b (spin until interrupted)

  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(100000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);
  CHECK_EQ(vm.cpu_state().regs[14], 0x77);   // handler genuinely ran
  CHECK_EQ(vm.apic().in_service(), -1);       // handler's EOI retired the vector
}

// ---------------------------------------------------------------------------
// PCI bus
// ---------------------------------------------------------------------------

// The configuration surfaces a real teaser: mechanism #1 through the legacy
// port space, the ECAM aperture, BAR sizing, and a guest-programmed base.
void test_pci_bus_api() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  PciBus& pci = vm.pci();

  // A topology exists with the expected functions.
  const PciFunction* vacc = pci.function(4, 0);
  CHECK(vacc != nullptr);
  CHECK_EQ(vacc->vendor_id, (u16)0x4754);   // "GT"
  CHECK_EQ(vacc->device_id, (u16)0x1001);   // tensor/crypto engine
  CHECK_EQ(vacc->bars[0].size, (u64)VaccPciFunction::kBarSize);
  CHECK_EQ(vacc->bars[0].base, (u64)VaccPciFunction::kBarBase);
  CHECK(vacc->msi_capable);

  // Mechanism #1: OUT 0xCF8 selects, reads on 0xCFC.. return the fields.
  const u32 dev_addr = 0x80000000u | (4u << 11);
  CHECK_EQ(pci.config_read(dev_addr | 0x00, 4) & 0xFFFF, (u32)0x4754);
  CHECK_EQ(pci.config_read(dev_addr | 0x00, 4) >> 16, (u32)0x1001);
  CHECK_EQ(pci.config_read(dev_addr | 0x10, 4), (u32)VaccPciFunction::kBarBase);
  // Size probe: writing all-ones to a BAR must read back the mask.
  pci.config_write(dev_addr | 0x10, 0xFFFFFFFFu, 4);
  CHECK_EQ(pci.config_read(dev_addr | 0x10, 4),
           0xFFFF0000u & ~(u32)(VaccPciFunction::kBarSize - 1));
  // Reprogramming the base must be visible to BAR dispatch.
  pci.config_write(dev_addr | 0x10, (u32)VaccPciFunction::kBarBase, 4);
  CHECK_EQ(pci.config_read(dev_addr | 0x10, 4), (u32)VaccPciFunction::kBarBase);

  // The host bridge answers as bus 0 / device 0.
  const PciFunction* bridge = pci.function(0, 0);
  CHECK(bridge != nullptr);
  CHECK_EQ(bridge->vendor_id, (u16)0x8086);
  CHECK_EQ(bridge->device_id, (u16)0x1237);

  // ECAM view of device 4: the same 256-byte space through 0xE0000000.
  u64 v = 0;
  const u64 ecam = PciBus::kEcamBase + (4ull << 15);
  CHECK(pci.ecam_read(ecam + 0x00, v, 4));
  CHECK_EQ(v, 0x10014754u);
  CHECK(pci.ecam_read(ecam + 0x10, v, 4));
  CHECK_EQ(v, (u64)VaccPciFunction::kBarBase);
}

// A guest that enumerates through the legacy port space sees the same values.
void test_x86_pci_probe_guest() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const u32 dev4 = 0x80000000u | (4u << 11);

  std::vector<u8> code;
  const auto put = [&](std::initializer_list<u8> b) {
    for (u8 x : b) code.push_back(x);
  };
  const auto put32 = [&](u32 v) {
    for (int i = 0; i < 4; ++i) code.push_back((u8)((v >> (8 * i)) & 0xFF));
  };
  const auto mvi = [&](u32 v) { put({0xB8}); put32(v); };
  const auto mvd = [&](u32 v) { put({0xBA}); put32(v); };
  const auto outp = [&]() { put({0xEE}); };
  const auto inp = [&]() { put({0xED}); };

  // Read vendor/device of device 4 (dev 4, offset 0) via mechanism #1:
  //   mov eax, 0x80000004 ; mov edx, 0xCF8 ; out dx,eax
  //   mov edx, 0xCFC ; in eax, dx ; mov r11, rax
  mvi(dev4); mvd(0xCF8); outp();
  mvd(0xCFC); inp();
  put({0x49, 0x89, 0xC3});
  put({0xB8, 0x3C, 0x00, 0x00, 0x00, 0x31, 0xFF, 0x0F, 0x05});  // exit(0)

  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  CHECK(vm.run(100).exited);
  CHECK_EQ(vm.cpu_state().regs[11] & 0xFFFFFFFFull, 0x10014754ull);
  CHECK_EQ(vm.pci().config_read(dev4, 4) & 0xFFFF, (u32)0x4754);
  CHECK_EQ(vm.pci().config_read(dev4, 4) >> 16, (u32)0x1001);
}

// Full device path: an x86 guest enables PCI memory + bus master through the
// port space, programs the MSI capability of the GT accelerator, issues a
// VEC_ADD macro-op through the BAR, and receives its interrupt as a real IDT
// vector on the local APIC.
void test_x86_pci_msi_accelerator() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);

  const u64 pml4 = vm.mmu().alloc_page();
  const u64 pdpt = vm.mmu().alloc_page();
  CHECK(vm.mmu().write_phys_u64(pml4, pdpt | 0x3ull));
  CHECK(vm.mmu().write_phys_u64(pdpt, 0x83ull));
  CHECK(vm.mmu().write_phys_u64(pdpt + 3 * 8, 0xC0000083ull));

  const u64 idt = 0x200000ull;
  const u64 idtr = 0x201000ull;
  const u64 handler = 0x202000ull;
  const u32 timer_vec = 0x41;

  const u8 gate[16] = {
      0x00, 0x20, 0x08, 0x00, 0x00, 0x8E, 0x20, 0x00,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  };
  CHECK(vm.load(gate, 16, idt + timer_vec * 16));
  const u8 idtr_desc[10] = {0xFF, 0x0F, 0x00, 0x00, 0x20,
                            0x00, 0x00, 0x00, 0x00, 0x00};
  CHECK(vm.load(idtr_desc, 10, idtr));

  const std::vector<u8> h = bytes({
      0x49, 0xC7, 0xC5, 0xA5, 0x00, 0x00, 0x00,         // mov r13, 0xA5
      0x48, 0xB8, 0xB0, 0x00, 0xE0, 0xFE, 0x00, 0x00, 0x00, 0x00,  // movabs rax,0xFEE000B0
      0xC7, 0x00, 0x00, 0x00, 0x00, 0x00,                // mov dword [rax], 0 (EOI)
      0xB8, 0x3C, 0x00, 0x00, 0x00,                      // mov eax, 60
      0x31, 0xFF,                                        // xor edi, edi
      0x0F, 0x05,                                        // syscall
  });
  CHECK(vm.load(h.data(), h.size(), handler));

  std::vector<u8> code;
  const auto put = [&](std::initializer_list<u8> b) {
    for (u8 x : b) code.push_back(x);
  };
  const auto put32 = [&](u32 v) {
    for (int i = 0; i < 4; ++i) code.push_back((u8)((v >> (8 * i)) & 0xFF));
  };
  // OUT dx,eax / IN eax,dx -- the two legacy port encodings we exercise.
  const auto mvi = [&](u32 v) { put({0xB8}); put32(v); };
  const auto mvd = [&](u32 v) { put({0xBA}); put32(v); };
  const auto outp = [&]() { put({0xEF}); };  // OUT DX, EAX (dword writes)
  const auto inp = [&]() { put({0xED}); };   // IN  EAX, DX (dword read)

  const u32 dev4 = 0x80000000u | (4u << 11);

  // --- long mode bring-up (same recipe as the APIC timer tests) ---
  put({0xB8}); put32(0x20u);                   // mov eax, CR4.PAE
  put({0x0F, 0x22, 0xE0});                     // mov cr4, eax
  put({0xB9}); put32(0xC0000080u);             // mov ecx, MSR_EFER
  put({0xB8}); put32(0x100u);                  // mov eax, EFER.LMA
  put({0xBA}); put32(0u);                      // mov edx, 0
  put({0x0F, 0x30});                           // wrmsr
  put({0xB8}); put32((u32)pml4);               // mov eax, pml4
  put({0x0F, 0x22, 0xD8});                     // mov cr3, eax
  put({0xB8}); put32(0x80000001u);             // mov eax, CR0.PE|PG
  put({0x0F, 0x22, 0xC0});                     // mov cr0, eax
  put({0x0F, 0x01, 0x1D}); put32((u32)(idtr - (vm.entry() + code.size() + 4)));

  // --- enable memory space + bus master through mechanism #1 ---
  mvi(dev4 | 0x04); mvd(0xCF8); outp();        // select command register
  mvi(0x0006);      mvd(0xCFC); outp();        // command = 0x0006

  // --- read vendor/device through the data port ---
  mvi(dev4); mvd(0xCF8); outp();
  mvd(0xCFC); inp();                           // eax = vendor | device<<16
  put({0x49, 0x89, 0xC3});                     // mov r11, rax

  // --- program the MSI capability of the GT accelerator ---
  mvi(dev4 | PciBus::kMsiCtl);    mvd(0xCF8); outp();
  mvi(0x00000001);                mvd(0xCFC); outp();  // enable
  mvi(dev4 | PciBus::kMsiAddrLo); mvd(0xCF8); outp();
  mvi(0xFEE00000u);               mvd(0xCFC); outp();  // message window
  mvi(dev4 | PciBus::kMsiData);   mvd(0xCF8); outp();
  mvi(timer_vec);                 mvd(0xCFC); outp();  // vector 0x41

  // Enable the local APIC / MSI and spin for the device's interrupt.
  put({0x48, 0xB8, 0xF0, 0x00, 0xE0, 0xFE, 0x00, 0x00, 0x00, 0x00});  // movabs rax,0xFEE000F0
  put({0xC7, 0x00, 0xFF, 0x01, 0x00, 0x00});    // mov dword [rax], 0x1FF (SVR enable)
  put({0xFB});                                 // sti
  put({0xEB, 0xFE});                           // 1: jmp 1b

  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();

  // Let the guest program the PCI command and MSI registers, then park in its
  // interrupt wait loop.  This run stops on the step budget, not on exit.
  const VmRunResult setup = vm.run(2000);
  CHECK(!setup.exited);

  // The guest has run far enough to have programmed everything; now fire the
  // device op from the host through its real PCI BAR, exactly as a guest
  // driver would.  (Memory space must be on for BAR dispatch; the guest did
  // that via mechanism #1 already.)
  CHECK(vm.pci().function(4, 0)->mem_space());
  const u64 BASE = VaccPciFunction::kBarBase;
  auto arg = [&](int i, u64 v) { CHECK(vm.mmu().mmio_write(BASE + 0x10 + i * 4, v, 8)); };
  arg(0, 64);                    // n
  arg(1, 0x400000);              // a
  arg(2, 0x110000);              // b
  arg(3, 0x120000);              // c
  CHECK(vm.mmu().mmio_write(BASE + 0x0C, VaccDevice::OP_VEC_ADD, 8));

  const VmRunResult r = vm.run(200000);

  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);
  CHECK_EQ(vm.cpu_state().regs[13], 0xA5ull);        // handler ran
  CHECK_EQ(vm.cpu_state().regs[11] & 0xFFFFFFFFull, 0x10014754ull);
  CHECK_EQ(vm.apic().in_service(), -1);              // EOI retired the vector
  CHECK(vm.pci().function(4, 0) != nullptr);
  CHECK(vm.pci().function(4, 0)->mem_space());
  CHECK(vm.pci().function(4, 0)->bus_master());
  CHECK(vm.pci().function(4, 0)->msi_enabled());
  CHECK_EQ(vm.vacc().commands(), 1u);
}

// ---------------------------------------------------------------------------
// virtio-mmio block
// ---------------------------------------------------------------------------

// Device-level: publish a split virtqueue in guest RAM, ring the doorbell
// through the register file, and check the request genuinely lands on the
// backing disk (and comes back on a read).
void test_virtio_queue_logic() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);

  const u64 ring = vm.mmu().alloc_page();       // desc + avail (legacy layout)
  vm.mmu().alloc_page();                        // reserved: the used ring the
                                                //   device derives sits here
  const u64 hdr = vm.mmu().alloc_page();        // request header
  const u64 buf = vm.mmu().alloc_page();        // 512-byte payload
  const u64 st = vm.mmu().alloc_page();         // in-use status byte

  auto& vt = vm.virtio();
  vt.write_reg(VirtioMmioBlock::kStatus, 7);    // ACK|DRIVER|DRIVER_OK
  CHECK(!vt.ready());                           // no queue yet
  vt.write_reg(VirtioMmioBlock::kQueueNum, 4);
  vt.write_reg(VirtioMmioBlock::kQueuePfn, (u32)(ring / 4096u));
  CHECK(vt.ready());
  // Ask the device where it expects the rings, exactly as a legacy driver's
  // layout places them.
  const u64 desc = vt.desc_addr();
  const u64 avail = vt.avail_addr();
  const u64 used = vt.used_addr();

  u64 cap = 0;
  vt.read_config(VirtioMmioBlock::kCfg, cap, 8);
  CHECK_EQ(cap, vm.block().sectors());          // capacity from the real disk

  // Chain: 0 = header (readable), 1 = data, 2 = status (writable).
  // Descriptor layout: addr(8) | len(4) | flags(2) | next(2), so the flags
  // word written at +12 carries the next index in its upper 16 bits.
  vm.mmu().write_phys_u64(desc + 0, hdr);
  vm.mmu().write_phys_u32(desc + 8, 16);
  vm.mmu().write_phys_u32(desc + 12,
                          VirtioMmioBlock::kDescNext | (1u << 16));
  vm.mmu().write_phys_u64(desc + 16, buf);
  vm.mmu().write_phys_u32(desc + 16 + 8, 512);
  vm.mmu().write_phys_u32(desc + 16 + 12,
                          (VirtioMmioBlock::kDescNext |
                           VirtioMmioBlock::kDescWrite) |
                          (2u << 16));
  vm.mmu().write_phys_u64(desc + 32, st);
  vm.mmu().write_phys_u32(desc + 32 + 8, 1);
  vm.mmu().write_phys_u32(desc + 32 + 12, VirtioMmioBlock::kDescWrite);

  // Request header + payload must be staged *before* publishing the ring:
  // in the legacy layout the used ring lands at the start of the page right
  // after desc, which is exactly the page `buf` was allocated from, so a
  // buffer write would otherwise clobber the just-published avail index.
  u8 h[16] = {};
  h[0] = (u8)VirtioMmioBlock::kOut;             // type = OUT (write)
  h[8] = 7;                                     // sector 7
  CHECK(vm.mmu().write_phys(hdr, h, 16));
  std::vector<u8> pattern(512, 0);
  for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = (u8)i;
  CHECK(vm.mmu().write_phys(buf, pattern.data(), 512));

  vm.mmu().write_phys_u16(avail + 4, 0);        // ring[0] = head 0
  vm.mmu().write_phys_u16(avail + 2, 1);        // avail->idx = 1 (publish)

  CHECK(vt.process(vm.mmu(), vm.block()));
  CHECK_EQ(vt.requests(), 1);                   // exactly one serviced request
  u8 status = 0xFF;
  CHECK(vm.mmu().read_phys_u8(st, status));
  CHECK_EQ(status, VirtioMmioBlock::kOk);
  u16 used_idx = 0;
  CHECK(vm.mmu().read_phys_u16(used + 2, used_idx));
  CHECK_EQ(used_idx, 1);
  u32 used_head = 0;
  CHECK(vm.mmu().read_phys_u32(used + 4, used_head));
  CHECK_EQ(used_head, 0);                      // retired chain id = head 0
  CHECK_EQ(vt.interrupt_status() & 1, 1);       // VRING interrupt raised
  u8 disk_bytes[512] = {};
  CHECK(vm.block().read(7, disk_bytes, 1));
  CHECK(std::memcmp(disk_bytes, pattern.data(), 512) == 0);

  // Now read sector 8 back into the buffer via an IN request.  Stage every
  // buffer write first (buf == the used ring page), publish last, then ring.
  h[0] = (u8)VirtioMmioBlock::kIn;
  h[8] = 8;                                     // sector 8
  CHECK(vm.mmu().write_phys(hdr, h, 16));
  std::memset(disk_bytes, 0, 512);
  CHECK(vm.block().write(8, pattern.data(), 1));  // seed sector 8 on the disk
  CHECK(vm.mmu().write_phys(buf, disk_bytes, 512));  // clear the read buffer
  vm.mmu().write_phys_u16(avail + 4 + 2, 0);    // ring[1] = head 0
  vm.mmu().write_phys_u16(avail + 2, 2);        // avail->idx = 2 (publish)
  CHECK(vt.process(vm.mmu(), vm.block()));
  CHECK_EQ(vt.requests(), 2);
  CHECK(vm.mmu().read_phys(buf, disk_bytes, 512));
  CHECK(std::memcmp(disk_bytes, pattern.data(), 512) == 0);

  // Out-of-capacity sector: genuine I/O error reported through the status.
  h[0] = (u8)VirtioMmioBlock::kIn;
  h[8] = 0xFF; h[9] = 0xFF; h[10] = 0xFF;       // sector way past the disk
  CHECK(vm.mmu().write_phys(hdr, h, 16));
  vm.mmu().write_phys_u16(avail + 4 + 4, 0);    // ring[2] = head 0
  vm.mmu().write_phys_u16(avail + 2, 3);        // avail->idx = 3 (publish)
  vt.process(vm.mmu(), vm.block());
  CHECK_EQ(vt.requests(), 3);
  CHECK(vm.mmu().read_phys_u8(st, status));
  CHECK_EQ(status, VirtioMmioBlock::kIoErr);
}

// Full guest driver: real long-mode code negotiates with the virtio-mmio
// device over MMIO, publishes a split virtqueue in its own memory, rings the
// doorbell twice (write then read-back) and exits with the status bytes the
// device wrote -- the disk round-trip is verified byte-for-byte afterwards.
void test_x86_virtio_block_roundtrip() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);

  const u64 pml4 = vm.mmu().alloc_page();
  const u64 pdpt = vm.mmu().alloc_page();
  CHECK(vm.mmu().write_phys_u64(pml4, pdpt | 0x3ull));
  CHECK(vm.mmu().write_phys_u64(pdpt, 0x83ull));            // 1 GiB identity (0-1 GiB)
  CHECK(vm.mmu().write_phys_u64(pdpt + 1 * 8, 0x40000083ull));  // 1 GiB identity (1-2 GiB), covers the virtio MMIO window at 0x70000000
  CHECK(vm.mmu().write_phys_u64(pdpt + 3 * 8, 0xC0000083ull));  // APIC/virtio (3-4 GiB)

  const u64 V = VirtioMmioBlock::mmio_base();
  const u64 desc = 0x300000ull, avail = 0x300040ull, used = 0x301000ull;
  const u64 shdr = 0x302000ull, sbuf = 0x302020ull, sstat = 0x302800ull;
  const u64 ihdr = 0x303000ull, ibuf = 0x303020ull, istat = 0x303800ull;

  std::vector<u8> code;
  const auto put = [&](std::initializer_list<u8> b) {
    for (u8 x : b) code.push_back(x);
  };
  const auto put32 = [&](u32 v) {
    for (int i = 0; i < 4; ++i) code.push_back((u8)((v >> (8 * i)) & 0xFF));
  };
  const auto movabs = [&](int reg, u64 v) {
    code.push_back(0x48);
    code.push_back((u8)(0xB8 + reg));
    for (int i = 0; i < 8; ++i) code.push_back((u8)((v >> (8 * i)) & 0xFF));
  };
  // Store helpers emit  movabs rcx, value;  movabs rax, addr;  mov [rax], rcx.
  const auto store64 = [&](u64 addr, u64 value) {
    movabs(1, value);
    movabs(0, addr);
    put({0x48, 0x89, 0x08});
  };
  // MMIO doorbell/register writes:  movabs rax, V+reg;  mov dword [rax], imm.
  const auto mmio_w = [&](u32 reg, u32 value) {
    movabs(0, V + reg);
    put({0xC7, 0x00});
    put32(value);
  };

  // ---- long mode bring-up (same recipe as the APIC/IDT tests) -----
  put({0xB8}); put32(0x20u); put({0x0F, 0x22, 0xE0});          // mov eax,PAE; cr4
  put({0xB9}); put32(0xC0000080u);                            // wrmsr setup
  put({0xB8}); put32(0x100u);                                 // eax = EFER.LMA
  put({0xBA}); put32(0u); put({0x0F, 0x30});                  // edx = 0; wrmsr
  put({0xB8}); put32((u32)pml4); put({0x0F, 0x22, 0xD8});      // cr3 = PML4
  put({0xB8}); put32(0x80000001u); put({0x0F, 0x22, 0xC0});    // cr0 = PG|PE

  // ---- enumerate the device over MMIO: the magic must read back "virt" -----
  movabs(0, V);
  put({0x8B, 0x00});                                           // mov eax, [rax]
  put({0x3D}); put32(VirtioMmioBlock::magic());               // cmp eax, magic
  put({0x74, 0x07});                                           // je  +7 (skip
  put({0xB8}); put32(1);                                       //   mov eax,1 +
  put({0xCD, 0x03});                                           //   int3)

  // ---- negotiate: status ACK|DRIVER|DRIVER_OK, publish the queue -----
  mmio_w(VirtioMmioBlock::kStatus, 7);
  mmio_w(VirtioMmioBlock::kGuestFeatures, 0);
  mmio_w(VirtioMmioBlock::kQueueSel, 0);
  mmio_w(VirtioMmioBlock::kQueueNum, 4);
  mmio_w(VirtioMmioBlock::kQueueAlign, 4096);
  mmio_w(VirtioMmioBlock::kQueuePfn, (u32)(desc / 4096u));

  // ---- fill the source sector with a recognisable pattern -----
  store64(sbuf + 0, 0x0102030405060708ull);
  store64(sbuf + 15 * 8, 0xdeadbeefcafebabeull);

  // ---- chain 0: header(OUT sector 7) -> data -> status, all in guest RAM ---
  store64(desc + 0, shdr);
  store64(desc + 8, 16 | ((u64)(VirtioMmioBlock::kDescNext | (1u << 16)) << 32));
  store64(desc + 16, sbuf);
  store64(desc + 24, 512 | ((u64)((VirtioMmioBlock::kDescNext |
                                    VirtioMmioBlock::kDescWrite) |
                                   (2u << 16)) << 32));
  store64(desc + 32, sstat);
  store64(desc + 40, 1 | ((u64)VirtioMmioBlock::kDescWrite << 32));
  store64(shdr + 0, VirtioMmioBlock::kOut);  // type=OUT, ioprio=0
  store64(shdr + 8, 7);                        // sector 7
  store64(avail + 2, 1);  // avail->idx=1 and ring[0]=head 0 in one store

  mmio_w(VirtioMmioBlock::kQueueNotify, 0);   // doorbell -> device writes disk

  // ---- chain 1: same ring slot shape, an IN read-back into a fresh buffer --
  store64(desc + 0, ihdr);
  store64(ihdr + 0, VirtioMmioBlock::kIn);    // type=IN
  store64(ihdr + 8, 7);                        // sector 7 (written above)
  store64(desc + 16, ibuf);                    // writable payload
  store64(desc + 32, istat);                   // writable status byte
  store64(avail + 2, 1 | (1ull << 16));        // idx=1, ring[0]=0, ring[1]=1
  store64(avail + 2, 2);                       // idx=2
  store64(avail + 6, 0);                       // ring[1] = head 0

  mmio_w(VirtioMmioBlock::kQueueNotify, 0);   // doorbell -> device reads disk

  // ---- acknowledge the vring interrupt, then exit with the device status ---
  mmio_w(VirtioMmioBlock::kInterruptAck, 1);
  movabs(0, istat);
  put({0x0F, 0xB6, 0x00});                     // movzx eax, byte [rax]
  put({0x89, 0xC7});                           // mov edi, eax
  put({0xB8}); put32(60);                      // __NR_exit
  put({0x0F, 0x05});                           // syscall

  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(300000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);                   // IN status byte was OK
  CHECK_EQ(vm.block().writes(), 1);           // one genuine disk write
  CHECK_EQ(vm.block().reads(), 1);            // one genuine disk read
  CHECK_EQ(vm.virtio().requests(), 2);        // two requests serviced
  u8 sstat_v = 0xFF, istat_v = 0xFF;
  vm.mmu().read(sstat, &sstat_v, 1);
  vm.mmu().read(istat, &istat_v, 1);
  CHECK_EQ(sstat_v, VirtioMmioBlock::kOk);    // device wrote OK into guest RAM
  CHECK_EQ(istat_v, VirtioMmioBlock::kOk);
  u16 used_idx = 0xFFFF;
  vm.mmu().read(used + 2, &used_idx, 2);
  CHECK_EQ(used_idx, 2);                      // both chains retired
  u8 sector[512] = {};
  CHECK(vm.block().read(7, sector, 1));       // the disk really holds the data
  u64 q0 = 0, q15 = 0;
  vm.mmu().read(ibuf, &q0, 8);                // IN DMA landed in guest memory
  vm.mmu().read(ibuf + 15 * 8, &q15, 8);
  CHECK_EQ(q0, 0x0102030405060708ull);
  CHECK_EQ(q15, 0xdeadbeefcafebabeull);
  CHECK_EQ(*(const u64*)sector, q0);
  CHECK_EQ(*(const u64*)(sector + 15 * 8), q15);
  CHECK_EQ(vm.virtio().interrupt_status() & 1, 0);  // guest acked the vring irq
}

// ---------------------------------------------------------------------------
// UEFI firmware: PE/COFF loader + EFI system table + vmcall boot services
// ---------------------------------------------------------------------------

// Assemble a minimal-but-valid PE32+ / x86-64 EFI application whose single
// .text section (RVA 0x1000) holds `code`.  ImageBase is a parameter so the
// loader's entry-point computation (ImageBase + AddressOfEntryPoint) is
// genuinely exercised rather than assumed.
static std::vector<u8> build_pe32plus(const std::vector<u8>& code,
                                       u64 image_base) {
  std::vector<u8> f(0x200, 0);  // headers, then raw code at file offset 0x200
  auto p16 = [&](u64 off, u32 v) {
    f[(std::size_t)off] = (u8)(v & 0xFF);
    f[(std::size_t)off + 1] = (u8)((v >> 8) & 0xFF);
  };
  auto p32 = [&](u64 off, u64 v) {
    for (int i = 0; i < 4; ++i)
      f[(std::size_t)off + i] = (u8)((v >> (8 * i)) & 0xFF);
  };
  auto p64 = [&](u64 off, u64 v) {
    for (int i = 0; i < 8; ++i)
      f[(std::size_t)off + i] = (u8)((v >> (8 * i)) & 0xFF);
  };
  p16(0, 0x5A4D);              // "MZ"
  p32(0x3C, 0x80);            // e_lfanew -> PE header at 0x80
  p32(0x80, 0x00004550);      // "PE\0\0"
  p16(0x84, 0x8664);          // Machine = AMD64
  p16(0x86, 1);               // NumberOfSections
  p16(0x94, 0x00F0);          // SizeOfOptionalHeader (PE32+)
  p16(0x96, 0x0002);          // Characteristics = EXECUTABLE_IMAGE
  const u64 opt = 0x80 + 4 + 20;
  p16(opt, 0x020B);           // Magic = PE32+
  p32(opt + 16, 0x1000);      // AddressOfEntryPoint (section RVA)
  p64(opt + 24, image_base);  // ImageBase
  p32(opt + 32, 0x1000);      // SectionAlignment
  p32(opt + 36, 0x200);       // FileAlignment
  p32(opt + 48, 0);            // Win32VersionValue (unused)
  p32(opt + 56, 0x5000);       // SizeOfImage
  const u64 sec = opt + 0x00F0;  // section table follows the 0xF0-byte optional header
  for (int i = 0; i < 6; ++i) f[(std::size_t)sec + i] = (u8)".text"[i];
  p32(sec + 8, 0x1000);       // VirtualSize
  p32(sec + 12, 0x1000);      // VirtualAddress
  p32(sec + 16, (u32)code.size());   // SizeOfRawData
  p32(sec + 20, 0x200);       // PointerToRawData
  p32(sec + 36, 0x60000020);  // CODE | EXECUTE | READ
  f.insert(f.end(), code.begin(), code.end());
  return f;
}

// Device-level: the loader parses a real PE/COFF image and the boot services
// compute genuine results (CRC32 over guest bytes, a bump allocator, a memory
// map, protocol lookup, ExitBootServices latch).
void test_uefi_pe_and_services() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  auto& fw = vm.firmware();

  EfiFirmware::PeInfo info;
  CHECK(!EfiFirmware::parse_pe(std::vector<u8>(64, 0), info));  // junk rejected

  const u64 base = 0x400000ull;
  const std::vector<u8> pe = build_pe32plus(std::vector<u8>(8, 0x90), base);
  CHECK(EfiFirmware::parse_pe(pe, info));
  CHECK(info.is_pe);
  CHECK_EQ(info.machine, 0x8664);
  CHECK_EQ(info.nsections, 1);
  CHECK_EQ(info.image_base, (long long)base);
  CHECK_EQ(info.entry, (long long)base + 0x1000);

  const u64 entry = fw.load_image(vm.mmu(), pe);
  CHECK_EQ(entry, (long long)base + 0x1000);          // genuine RVA computation
  CHECK(fw.system_table() != 0);
  u64 sig = 0;
  CHECK(vm.mmu().read_phys_u64(fw.system_table() + EfiFirmware::kStHdrSig, sig));
  CHECK_EQ(sig, (long long)EfiFirmware::kSystemTableSig);
  u64 bs_ptr = 0;
  CHECK(vm.mmu().read_phys_u64(fw.system_table() + EfiFirmware::kStBs, bs_ptr));
  CHECK_EQ(bs_ptr, (long long)fw.boot_services());     // ST->BootServices wired

  // CRC32 over the guest's own bytes: "123456789" -> the standard check value.
  const u64 data = vm.mmu().alloc_page();
  const u64 out = vm.mmu().alloc_page();
  CHECK(vm.mmu().write_phys_u64(data, 0x3837363534333231ull));  // "12345678"
  CHECK(vm.mmu().write_phys_u8(data + 8, 0x39));                // "9"
  auto crc = fw.service(vm.mmu(), EfiFirmware::svcCrc32, data, 9, out, 0);
  CHECK_EQ(crc.status, (long long)EfiFirmware::kSuccess);
  CHECK_EQ(crc.out, 0xCBF43926ll);
  u32 stored = 0;
  CHECK(vm.mmu().read_phys_u32(out, stored));
  CHECK_EQ(stored, 0xCBF43926u);                       // written into guest RAM

  // AllocatePool hands back zeroed guest memory from a real bump allocator.
  auto alloc = fw.service(vm.mmu(), EfiFirmware::svcAllocatePool, 64, 0, 0, 0);
  CHECK_EQ(alloc.status, (long long)EfiFirmware::kSuccess);
  CHECK(alloc.out != 0);
  CHECK_EQ(fw.pool_allocated(), 64);

  // Unknown selector: EFI_UNSUPPORTED, never a canned success.
  auto bogus = fw.service(vm.mmu(), 999, 0, 0, 0, 0);
  CHECK_EQ(bogus.status, (long long)EfiFirmware::kUnsupported);

  // ExitBootServices raises the observed latch the hypervisor acts on.
  auto ebs = fw.service(vm.mmu(), EfiFirmware::svcExitBootServices, 0, 0, 0, 0);
  CHECK_EQ(ebs.status, (long long)EfiFirmware::kSuccess);
  CHECK(fw.exited_boot());
}

// Full UEFI boot: the firmware loads a PE/COFF EFI application, transfers
// control to its entry with the EFIAPI arguments (RCX = ImageHandle, RDX =
// SystemTable), and the image -- real x86-64 machine code -- dereferences the
// system table through its own page tables and issues boot-service vmcalls
// before exiting via the syscall ABI.
void test_x86_uefi_efiapi_boot() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 8u << 20;
  Vm vm(cfg);

  const u64 IMG = 0x400000ull;
  const u64 CODE = IMG + 0x1000, PML4 = IMG + 0x3000, PDPT = IMG + 0x4000;
  const u64 CRCOUT = IMG + 0x2000, MAPBUF = IMG + 0x2010, PROTOST = IMG + 0x2038;

  std::vector<u8> code;
  auto put = [&](std::initializer_list<u8> b) {
    for (u8 x : b) code.push_back(x);
  };
  auto put32 = [&](u32 v) {
    for (int i = 0; i < 4; ++i) code.push_back((u8)((v >> (8 * i)) & 0xFF));
  };
  auto movabs = [&](int reg, u64 v) {
    u8 rex = 0x48;                       // REX.W for a 64-bit immediate move
    if (reg >= 8) rex |= 0x01;           // REX.B extends to r8..r15
    code.push_back(rex);
    code.push_back((u8)(0xB8 + (reg & 7)));
    for (int i = 0; i < 8; ++i) code.push_back((u8)((v >> (8 * i)) & 0xFF));
  };
  auto store64 = [&](u64 addr, u64 value) {   // movabs rcx,val; movabs rax,addr; mov [rax],rcx
    movabs(1, value); movabs(0, addr); put({0x48, 0x89, 0x08});
  };
  auto store_reg = [&](u64 addr, int reg) {   // movabs rax,addr; mov [rax],reg (preserves reg)
    movabs(0, addr); put({0x48, 0x89, (u8)(reg << 3)});
  };
  auto efi_call = [&]() {                      // vmcall: 0F 01 C1
    put({0x0F, 0x01, 0xC1});
  };

  // ---- long-mode bring-up (page tables live in the image's .text) ----
  // The bring-up's wrmsr and store64 helpers clobber RCX/RDX/RAX, so stash the
  // EFIAPI handoff registers (RCX=ImageHandle, RDX=SystemTable) to memory and
  // keep the SystemTable pointer live in RSI across the paging setup.
  put({0x48, 0xC7, 0xC6}); put32((u32)(MAPBUF + 0x40));        // movabs rsi, MAPBUF+0x40
  put({0x48, 0x89, 0x16});                                     // mov [rsi], rdx
  put({0x48, 0x89, 0x4e, 0x08});                               // mov [rsi+8], rcx
  put({0xB8}); put32(0x20u); put({0x0F, 0x22, 0xE0});           // cr4.PAE
  put({0xB9}); put32(0xC0000080u); put({0xB8}); put32(0x100u);  // EFER.LMA
  put({0xBA}); put32(0u); put({0x0F, 0x30});                   // wrmsr
  put({0xB8}); put32((u32)PML4); put({0x0F, 0x22, 0xD8});       // cr3 = PML4
  store64(PML4, PDPT | 0x3);                                   // PML4[0] -> PDPT
  store64(PDPT + 0, 0x83ull);                                  // 1 GiB identity
  store64(PDPT + 24, 0xC0000083ull);                           // APIC/virtio GiB
  put({0xB8}); put32(0x80000001u); put({0x0F, 0x22, 0xC0});     // cr0.PG|PE

  // ---- read EFI_SYSTEM_TABLE signature through RDX (genuine ST walk) ----
  put({0x48, 0x8B, 0x16});                                     // mov rdx,[rsi] (ST ptr)
  put({0x48, 0x8B, 0x4E, 0x08});                               // mov rcx,[rsi+8] (ImageHandle)
  store_reg(MAPBUF + 0x20, 1);                                 // stash ImageHandle (RCX)
  store_reg(MAPBUF + 0x28, 2);                                 // stash SystemTable (RDX)
  put({0x48, 0x8B, 0x12});                                     // mov rdx,[rdx] (ST sig)
  movabs(0, EfiFirmware::kSystemTableSig);                     // expect EFI_64_SIG
  put({0x48, 0x39, 0xC2});                                     // cmp rdx, rax
  put({0x74, 0x07});                                           // je  +7 (skip
  put({0xB8}); put32(1); put({0xCD, 0x03});                    //   mov eax,1 + int3)
  store64(MAPBUF + 0x30, 0);                                   // mark: sig check passed
  movabs(7, MAPBUF);                                           // rdi = scratch

  // ---- CRC32 over the image's own embedded "123456789" ----
  const u64 DATA = CODE + 0x1E0;
  movabs(1, DATA);                                             // rcx = data
  put({0xBA}); put32(9);                                       // rdx = length
  movabs(8, CRCOUT);                                           // r8  = &crc out
  movabs(0, EfiFirmware::svcCrc32); efi_call();                // -> RAX=0,RDX=crc

  // ---- AllocatePool(64) ----
  put({0xB9}); put32(64);                                      // rcx = size
  movabs(0, EfiFirmware::svcAllocatePool); efi_call();         // rdx = buffer VA
  put({0x48, 0x89, 0x17});                                     // mov [rdi], rdx

  // ---- GetMemoryMap ----
  movabs(0, MAPBUF);                                           // rax = ptr array
  put({0x48, 0x89, 0x08});                                     // [rax]=Size ptr
  put({0x48, 0x89, 0x50, 0x08});                               // [rax+8]=Map ptr
  put({0x48, 0x89, 0x50, 0x10});                               // [rax+16]=Key
  put({0x48, 0x89, 0x50, 0x18});                               // [rax+24]=DescSize
  movabs(1, MAPBUF);                                           // rcx = &Size
  movabs(2, MAPBUF + 8);                                       // rdx = &Map
  movabs(8, MAPBUF + 16);                                      // r8  = &Key
  movabs(9, MAPBUF + 24);                                      // r9  = &DescSize
  movabs(0, EfiFirmware::svcGetMemoryMap); efi_call();
  put({0x48, 0x8B, 0x4F, 0x08});                               // rcx = *Map ptr
  put({0x0F, 0xB6, 0x01});                                     // movzx eax,[rcx]
  put({0x89, 0xC7});                                           // mov edi, eax

  // ---- LocateProtocol(supported) ----
  movabs(1, 0x09576e9106f35ae4ull);                            // rcx = guid.lo
  movabs(2, 0x06f37f4e4a3a5bfcull);                            // rdx = guid.hi
  movabs(0, EfiFirmware::svcLocateProtocol); efi_call();
  put({0x48, 0x89, 0x07});                                     // mov [rdi], rax

  // ---- Stall(5) ----
  put({0xB9}); put32(5);                                       // rcx = 5 us
  movabs(0, EfiFirmware::svcStall); efi_call();

  // ---- exit(0) ----
  put({0x48, 0xC7, 0xC7, 0x00, 0x00, 0x00, 0x00});             // mov rdi, 0
  put({0xB8}); put32(60);                                      // __NR_exit
  put({0x0F, 0x05});                                           // syscall

  while (code.size() < 0x1E0) code.push_back(0x90);             // pad to the data
  const char* s = "123456789";
  for (int i = 0; i < 9; ++i) code.push_back((u8)s[i]);         // embedded bytes

  const std::vector<u8> pe = build_pe32plus(code, IMG);
  CHECK(vm.load_efi_app(pe));
  CHECK_EQ(vm.firmware().image_entry(), (long long)CODE);       // loader parsed PE
  CHECK_EQ(vm.firmware().image_handle(), (long long)IMG);
  vm.boot();                                                    // EFIAPI handoff

  const VmRunResult r = vm.run(300000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);
  u64 st_img = 0, st_st = 0, st_sigok = 0xFFFF;
  vm.mmu().read(MAPBUF + 0x20, &st_img, 8);
  vm.mmu().read(MAPBUF + 0x28, &st_st, 8);
  vm.mmu().read(MAPBUF + 0x30, &st_sigok, 8);
  CHECK_EQ(st_img, (long long)IMG);                           // EFIAPI RCX handoff
  CHECK_EQ(st_st, (long long)vm.firmware().system_table());   // EFIAPI RDX handoff
  CHECK_EQ(st_sigok, 0);                                      // ST sig matched (no int3)

  u32 guest_crc = 0;
  vm.mmu().read(CRCOUT, &guest_crc, 4);
  CHECK_EQ(guest_crc, 0xCBF43926u);                            // service wrote CRC
  u64 map_size = 0;
  vm.mmu().read(MAPBUF, &map_size, 8);
  CHECK_EQ(map_size, 80);                                      // two 40-byte descriptors

  // ---- GetMemoryMap descriptor semantics (machine-code written, host-read) --
  // The firmware must expose a real in-use region tracking its own bump
  // allocator plus one contiguous free region for the guest -- never hand back
  // memory it is already using (page tables / EFI tables / loaded image).
  u64 map_ptr = 0;
  vm.mmu().read(MAPBUF + 8, &map_ptr, 8);
  CHECK(map_ptr != 0);
  auto dq = [&](u64 a) { u64 v = 0; vm.mmu().read(a, &v, 8); return v; };
  auto dw = [&](u64 a) { u32 v = 0; vm.mmu().read(a, &v, 4); return v; };
  const u32 t0 = dw(map_ptr + 0);
  const u64 pa0 = dq(map_ptr + 8), np0 = dq(map_ptr + 24);
  const u32 t1 = dw(map_ptr + 40);
  const u64 pa1 = dq(map_ptr + 48), np1 = dq(map_ptr + 64);
  CHECK_EQ((int)t0, 1);   // descriptor 0: EfiLoaderCode (in-use)
  CHECK_EQ((int)t1, 7);   // descriptor 1: EfiConventionalMemory (free)
  CHECK(np0 > 0);         // firmware reserved real pages
  CHECK_EQ((long long)pa0, (long long)vm.mmu().phys_base());   // in-use starts at RAM base
  CHECK_EQ((long long)pa1, (long long)(pa0 + np0 * 4096ull));  // regions are contiguous
  CHECK(pa1 >= vm.mmu().alloc_high());  // free memory begins above all in-use RAM
  CHECK_EQ((long long)(pa0 + (np0 + np1) * 4096ull),
           (long long)(vm.mmu().phys_base() + vm.mmu().ram_size()));  // covers all RAM
  CHECK_EQ(vm.firmware().stall_microseconds(), 5);             // Stall(5) recorded
  CHECK_EQ(vm.firmware().pool_allocated(), 64);               // AllocatePool ran
  CHECK_EQ((int)r.last_trap, (int)Trap::Syscall);  // exited via syscall
}

// The real UEFI path: a genuine PE loader (position-independent image with a
// DIR64 base relocation), firmware-driven IA32e entry, and a spec-correct
// BootServices / ConOut table whose slots are executable dispatch stubs.  The
// guest is real x86-64 machine code that calls EFI services the way a real
// bootloader does -- by dereferencing a function pointer and calling it under
// the Microsoft x64 ABI -- not by ringing a synthetic selector.
void test_x86_uefi_real_efi_boot() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 32u << 20;
  Vm vm(cfg);

  // ---- guest machine code (loaded at load_base + 0x1000) ----
  std::vector<u8> code;
  auto put = [&](std::initializer_list<u8> b) {
    for (u8 x : b) code.push_back(x);
  };
  auto put32 = [&](u32 v) {
    for (int i = 0; i < 4; ++i) code.push_back((u8)(v >> (8 * i)));
  };
  const int QUAD = 0x300;   // relocation target (RVA 0x1300)
  const int MSG = 0x320;    // UCS-2 message (RVA 0x1320)
  const int MAPSZ = 0x380, MAPBUF = 0x388, MAPKEY = 0x3D8;
  const int DESCSZ = 0x3E0, MAPVER = 0x3E8;

  // SetWatchdogTimer(0) through BootServices->fn ptr (24-byte table header,
  // index 29 -> off 24 + 29*8 = 0x100).
  put({0x48, 0x8B, 0x82, 0x60, 0x00, 0x00, 0x00});  // mov rax,[rdx+96] BS ptr
  put({0x48, 0x89, 0xC3});                          // save BS in rbx
  put({0x49, 0x89, 0xCC});                          // save ImageHandle in r12
  put({0x48, 0xC7, 0xC1, 0x00, 0x00, 0x00, 0x00});  // mov rcx,0
  put({0xFF, 0x90, 0x00, 0x01, 0x00, 0x00});        // call [rax+0x100]
  // ConOut->OutputString(msg) (ConOut at ST+64, OutputString slot 8).
  put({0x48, 0x8B, 0x82, 0x40, 0x00, 0x00, 0x00});  // mov rax,[rdx+64] ConOut
  const i32 disp = (i32)(MSG - ((int)code.size() + 7));
  put({0x48, 0x8D, 0x15}); put32((u32)disp);        // lea rdx,[rip+msg]
  put({0x48, 0x89, 0xC1});                          // mov rcx,rax  (This)
  put({0xFF, 0x50, 0x08});                           // call [rax+8] OutputString
  // GetMemoryMap(&size, buffer, &key, &descriptor_size, &version) uses the
  // real UEFI direct-buffer ABI. Size begins at zero to exercise
  // EFI_BUFFER_TOO_SMALL, then the firmware fills the caller's 80-byte map.
  auto lea_rip = [&](std::initializer_list<u8> op, int target) {
    for (u8 b : op) code.push_back(b);
    const i32 d = (i32)(target - ((int)code.size() + 4));
    put32((u32)d);
  };
  auto get_memory_map_call = [&]() {
    lea_rip({0x48, 0x8D, 0x0D}, MAPSZ);                 // lea rcx,[rip+size]
    lea_rip({0x48, 0x8D, 0x15}, MAPBUF);                // lea rdx,[rip+buffer]
    lea_rip({0x4C, 0x8D, 0x05}, MAPKEY);                // lea r8,[rip+key]
    lea_rip({0x4C, 0x8D, 0x0D}, DESCSZ);                // lea r9,[rip+desc size]
    put({0x48, 0x83, 0xEC, 0x38});                      // sub rsp,0x38
    lea_rip({0x48, 0x8D, 0x05}, MAPVER);                // lea rax,[rip+version]
    put({0x48, 0x89, 0x44, 0x24, 0x20});              // mov [rsp+0x20],rax
    put({0xFF, 0x53, 0x38});                            // call [rbx+BS.GetMemoryMap]
    put({0x48, 0x83, 0xC4, 0x38});                      // add rsp,0x38
  };
  get_memory_map_call();                                // expected BUFFER_TOO_SMALL
  // The first call updated MAPSZ to 80; call again with the same buffer.
  get_memory_map_call();                                // expected success
  // ExitBootServices ends firmware services but returns to this image. Keep
  // executing and record a marker before the final syscall exit.
  put({0x48, 0x89, 0xD8});                           // mov rax,rbx (BootServices)
  put({0x4C, 0x89, 0xE1});                           // mov rcx,r12 (ImageHandle)
  put({0x48, 0xC7, 0xC2, 0, 0, 0, 0});              // mov rdx,0 (MapKey)
  put({0xFF, 0x90, 0xE8, 0x00, 0x00, 0x00});        // call [rax+0xE8] EBS
  put({0x41, 0xBA, 0x78, 0x56, 0x34, 0x12});        // marker: mov r10d,0x12345678
  // exit(0) via the Linux syscall ABI the Vm runs under.
  put({0x48, 0xC7, 0xC7, 0x00, 0x00, 0x00, 0x00});  // mov rdi,0
  put({0x48, 0xC7, 0xC0, 0x3C, 0x00, 0x00, 0x00});  // mov rax,60
  put({0x0F, 0x05});                                 // syscall

  while ((int)code.size() < QUAD) code.push_back(0x90);
  for (int i = 0; i < 8; ++i) code.push_back(0x00);  // quad: DIR64 reloc target
  while ((int)code.size() < MSG) code.push_back(0x90);
  const char* m = "GT EFI OK";
  for (const char* p = m; *p; ++p) { code.push_back((u8)*p); code.push_back(0); }
  code.push_back(0); code.push_back(0);             // UCS-2 NUL
  while ((int)code.size() < MAPVER + 8) code.push_back(0);

  // ---- assemble a PE32+ image (ImageBase 0 => position-independent) ----
  const u32 text_rva = 0x1000, reloc_rva = 0x2000;
  const u32 reloc_sz = 10;  // one block: header + a single DIR64 entry
  const std::size_t text_off = 0x200;
  const std::size_t reloc_off = text_off + code.size();
  std::vector<u8> f(reloc_off + reloc_sz, 0);
  auto p16 = [&](std::size_t o, u32 v) { f[o] = (u8)v; f[o + 1] = (u8)(v >> 8); };
  auto p32 = [&](std::size_t o, u32 v) {
    for (int i = 0; i < 4; ++i) f[o + i] = (u8)(v >> (8 * i)); };
  auto p64 = [&](std::size_t o, u64 v) {
    for (int i = 0; i < 8; ++i) f[o + i] = (u8)(v >> (8 * i)); };
  p16(0, 0x5A4D); p32(0x3C, 0x80); p32(0x80, 0x00004550);   // MZ, e_lfanew, PE
  p16(0x84, 0x8664); p16(0x86, 2); p16(0x94, 0xF0); p16(0x96, 0x0002);
  const std::size_t opt = 0x80 + 4 + 20;  // PE sig + 20-byte COFF header
  p16(opt, 0x020B); p32(opt + 16, text_rva); p64(opt + 24, 0);   // magic, entry, ImageBase=0
  p32(opt + 32, 0x1000); p32(opt + 36, 0x200); p32(opt + 56, 0x4000);  // SizeOfImage
  p32(opt + 108, 16);                                              // NumRvaAndSizes
  p32(opt + 112 + 5 * 8, reloc_rva); p32(opt + 112 + 5 * 8 + 4, reloc_sz);
  const std::size_t st = opt + 0xF0;                              // section table
  for (int i = 0; i < 5; ++i) f[st + i] = (u8)".text"[i];
  p32(st + 8, (u32)code.size()); p32(st + 12, text_rva);
  p32(st + 16, (u32)code.size()); p32(st + 20, (u32)text_off); p32(st + 36, 0x60000020);
  const std::size_t sr = st + 40;
  for (int i = 0; i < 6; ++i) f[sr + i] = (u8)".reloc"[i];
  p32(sr + 8, reloc_sz); p32(sr + 12, reloc_rva);
  p32(sr + 16, reloc_sz); p32(sr + 20, (u32)reloc_off); p32(sr + 36, 0x40000040);
  for (std::size_t i = 0; i < code.size(); ++i) f[text_off + i] = code[i];
  // base-relocation block: page 0x1000, one IMAGE_REL_BASED_DIR64 at 0x100.
  p32(reloc_off + 0, text_rva); p32(reloc_off + 4, reloc_sz);
  p16(reloc_off + 8, (0xAu << 12) | QUAD);                         // DIR64 relocation

  CHECK(vm.load_real_efi_app(f));
  CHECK(vm.firmware().real_mode());
  CHECK(vm.firmware().load_base() != 0);   // image relocated into reserved RAM
  vm.boot();

  // Firmware put the CPU in IA32e (paging) mode before entering the image.
  CHECK(vm.cpu_state().paging_enabled());
  CHECK(vm.cpu_state().long_mode());

  const VmRunResult r = vm.run(200000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);

  // The DIR64 base relocation was applied: the zero quad now holds the base.
  u64 relocated = 0xDEAD;
  vm.mmu().read(vm.firmware().load_base() + text_rva + QUAD, &relocated, 8);
  CHECK_EQ((long long)relocated, (long long)vm.firmware().load_base());

  // The direct EFI memory-map call wrote two real descriptors into the
  // caller-owned buffer, and used the 5th Microsoft-ABI argument for version.
  u8 map[80] = {};
  CHECK(vm.mmu().read(vm.firmware().load_base() + text_rva + MAPBUF,
                      map, sizeof map));
  auto map_u32 = [&](int off) -> u32 {
    return (u32)map[off] | ((u32)map[off + 1] << 8) |
           ((u32)map[off + 2] << 16) | ((u32)map[off + 3] << 24);
  };
  auto map_u64 = [&](int off) -> u64 {
    u64 v = 0;
    for (int i = 0; i < 8; ++i) v |= (u64)map[off + i] << (8 * i);
    return v;
  };
  CHECK_EQ(map_u32(0), 1);                              // EfiLoaderCode
  CHECK(map_u64(24) > 0);                                // loader page count
  CHECK_EQ(map_u32(40), 7);                              // EfiConventionalMemory
  CHECK(map_u64(64) > 0);                                // available pages

  // The image really called EFI services through the function-pointer table.
  bool saw_watchdog = false, saw_output = false, saw_exit_boot = false;
  int map_calls = 0;
  for (const auto& c : vm.firmware().efi_trace()) {
    if (c.selector == (EfiFirmware::kClsBs + EfiFirmware::bsSetWatchdogTimer)) {
      saw_watchdog = true;
      CHECK_EQ(c.status, (long long)EfiFirmware::kSuccess);
    }
    if (c.selector == (EfiFirmware::kClsConOut + EfiFirmware::coOutputString)) {
      saw_output = true;
      CHECK_EQ(c.status, (long long)EfiFirmware::kSuccess);
    }
    if (c.selector == (EfiFirmware::kClsBs + EfiFirmware::bsExitBootServices)) {
      saw_exit_boot = true;
      CHECK_EQ(c.status, (long long)EfiFirmware::kSuccess);
    }
    if (c.selector == (EfiFirmware::kClsBs + EfiFirmware::bsGetMemoryMap)) {
      if (map_calls++ == 0)
        CHECK_EQ((long long)c.status, (long long)EfiFirmware::kBufferTooSmall);
      else
        CHECK_EQ(c.status, (long long)EfiFirmware::kSuccess);
    }
  }
  CHECK(saw_watchdog);                                     // BS call via ptr
  CHECK(saw_output);                                       // ConOut call via ptr
  CHECK(saw_exit_boot);
  CHECK_EQ(map_calls, 2);
  CHECK(vm.firmware().exited_boot());
  CHECK_EQ((long long)vm.cpu_state().regs[10], 0x12345678); // continued after EBS
  CHECK(vm.firmware().efi_console() == "GT EFI OK");         // OutputString ran
}

// The EFI device layer, end to end in genuine machine code: the firmware
// publishes a BlockIo handle backed by a real host file, and the guest --
// relocated, paging, calling through function pointers under the EFI calling
// convention -- does LocateProtocol(EFI_BLOCK_IO) -> ReadBlocks(LBA 0) and
// pulls the actual FAT12 boot sector off the "disk".  WriteBlocks must come
// back EFI_WRITE_PROTECTED (the media is published read-only) and
// HandleProtocol(EFI_LOADED_IMAGE) must answer on the image handle.
void test_x86_uefi_real_blockio() {
  // ---- a synthetic host-file "disk": FAT12 boot sector, 2 MiB ------------
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string diskfile =
      (std::filesystem::temp_directory_path() /
       ("gt_fat12_" + std::to_string((long long)stamp) + ".bin"))
          .string();
  std::vector<u8> esp(2u << 20, 0);
  esp[0] = 0xEB; esp[1] = 0x3C; esp[2] = 0x90;             // jmp short + nop
  const char* oem = "MSWIN4.1";
  for (int i = 0; i < 9; ++i) esp[3 + i] = (u8)oem[i];
  esp[11] = 0x00; esp[12] = 0x02;                          // BytsPerSec 512 LE
  esp[15] = 0xF8;                                          // fixed media
  esp[54] = 'F'; esp[55] = 'A'; esp[56] = 'T'; esp[57] = '1';
  esp[58] = '2';                                           // SysId "FAT12"
  esp[510] = 0x55; esp[511] = 0xAA;                        // boot signature
  {
    std::ofstream wf(diskfile, std::ios::binary | std::ios::trunc);
    wf.write((const char*)esp.data(), (std::streamsize)esp.size());
    if (!wf) { CHECK(false); return; }
  }

  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 32u << 20;
  Vm vm(cfg);
  CHECK(vm.firmware().attach_disk(diskfile, 0));
  CHECK_EQ(vm.firmware().disk_sectors(), 4096);
  vm.firmware().set_image_name("EFI\\TEST\\BLOCKIO.EFI");

  // ---- guest machine code (section .text at RVA 0x1000) ----
  // Data map (section-relative): BS-pointer quad @0x250, DIR64-patched quad
  // holding load_base @0x258, GUIDs, out slots, a 512-byte read buffer and a
  // pair of LocateHandle probes (count IN/OUT + handle buffer + status slots).
  const int BSQ = 0x250, LBQ = 0x258;
  const int GUID_BIO = 0x260, GUID_LIMG = 0x280;
  const int ST_LOC = 0x2A0, ST_HP = 0x2A8, ST_RD = 0x2B0, ST_WR = 0x2B8;
  const int IFACE = 0x2C0, LI = 0x2C8, BUF = 0x400;
  const int GUID_BOGUS = 0x2E0, LH_COUNT = 0x2F0, LH_COUNT2 = 0x2F8;
  const int LH_BUF = 0x300, ST_LH_OK = 0x340, ST_LH_NF = 0x348;
  std::vector<u8> code;
  auto put = [&](std::initializer_list<int> b) {
    for (int x : b) code.push_back((u8)x);
  };
  auto put32 = [&](u32 v) {
    for (int i = 0; i < 4; ++i) code.push_back((u8)(v >> (8 * i)));
  };
  auto riprel = [&](int opc1, int opc2, int modrm, int target) {
    put({opc1, opc2, modrm});
    put32((u32)(target - ((int)code.size() + 4)));          // true RIP-relative
  };

  // r12 = load_base + 0x1000 (section base) via the relocated LBQ quad, then
  // the BootServices pointer (entry RDX = SystemTable) is parked at [r12+BSQ]
  // so every later service call reloads `rax = BS` RIP-relative and free.
  riprel(0x48, 0x8B, 0x05, LBQ);                            // mov rax,[rip+LBQ]
  put({0x49, 0x89, 0xC4});                                  // mov r12,rax
  put({0x49, 0x81, 0xC4}); put32(0x1000);                   // add r12,0x1000
  put({0x48, 0x8B, 0x92, 0x60, 0x00, 0x00, 0x00});          // mov rdx,[rdx+96] BS
  put({0x49, 0x89, 0x94, 0x24}); put32(BSQ);                // mov [r12+BSQ],rdx
  // LocateProtocol(&BlockIo, 0, &iface): BS idx 37, +24-byte header -> [BS+0x140]
  riprel(0x48, 0x8D, 0x0D, GUID_BIO);                       // lea rcx,[rip+g]
  put({0x48, 0x31, 0xD2});                                  // xor rdx,rdx
  riprel(0x4C, 0x8D, 0x05, IFACE);                          // lea r8,[rip+IFACE]
  riprel(0x48, 0x8B, 0x05, BSQ);                            // mov rax,[rip+BSQ]
  put({0xFF, 0x90}); put32(0x140);                          // call [rax+0x140]
  put({0x49, 0x89, 0x84, 0x24}); put32(ST_LOC);             // mov [r12+ST_LOC],rax
  put({0x49, 0x8B, 0xAC, 0x24}); put32(IFACE);              // mov rbp,[r12+IFACE]
  // ReadBlocks(This=rbp, MediaId, LBA 0, 512, Buffer@rsp+0x20): +0x18
  put({0x48, 0x89, 0xE9});                                  // mov rcx,rbp
  put({0x48, 0x8B, 0x85}); put32(8);                        // mov rax,[rbp+8] Media
  put({0x8B, 0x10});                                        // mov edx,[rax] MediaId
  put({0x49, 0xC7, 0xC0}); put32(0);                        // mov r8,0
  put({0x49, 0xC7, 0xC1}); put32(512);                      // mov r9,512
  riprel(0x48, 0x8D, 0x05, BUF);                            // lea rax,[rip+buf]
  put({0x48, 0x83, 0xEC, 0x28});                            // reserve shadow + arg5
  put({0x48, 0x89, 0x44, 0x24, 0x20});                     // mov [rsp+0x20],rax (5th arg)
  put({0x48, 0x89, 0xE8});                                  // mov rax,rbp
  put({0xFF, 0x90}); put32(0x18);                            // call [rax+0x18]
  put({0x48, 0x83, 0xC4, 0x28});                            // release stack args
  put({0x49, 0x89, 0x84, 0x24}); put32(ST_RD);              // mov [r12+ST_RD],rax
  // WriteBlocks(same args) -> EFI_WRITE_PROTECTED: +0x20
  put({0x48, 0x89, 0xE9});                                  // mov rcx,rbp
  put({0x48, 0x8B, 0x85}); put32(8);                        // mov rax,[rbp+8]
  put({0x8B, 0x10});                                        // mov edx,[rax]
  put({0x49, 0xC7, 0xC0}); put32(0);                        // mov r8,0
  put({0x49, 0xC7, 0xC1}); put32(512);                      // mov r9,512
  riprel(0x48, 0x8D, 0x05, BUF);                            // lea rax,[rip+buf]
  put({0x48, 0x83, 0xEC, 0x28});                            // reserve shadow + arg5
  put({0x48, 0x89, 0x44, 0x24, 0x20});                     // mov [rsp+0x20],rax (5th arg)
  put({0x48, 0x89, 0xE8});                                  // mov rax,rbp
  put({0xFF, 0x90}); put32(0x20);                            // call [rax+0x20]
  put({0x48, 0x83, 0xC4, 0x28});                            // release stack args
  put({0x49, 0x89, 0x84, 0x24}); put32(ST_WR);              // mov [r12+ST_WR],rax
  // HandleProtocol(image_handle = load_base, &LoadedImage, &li): idx 16 -> [BS+0x98]
  put({0x49, 0x8B, 0x8C, 0x24}); put32(LBQ);                // mov rcx,[r12+LBQ]
  riprel(0x48, 0x8D, 0x15, GUID_LIMG);                       // lea rdx,[rip+g]
  riprel(0x4C, 0x8D, 0x05, LI);                             // lea r8,[rip+LI]
  riprel(0x48, 0x8B, 0x05, BSQ);                            // mov rax,[rip+BSQ]
  put({0xFF, 0x90}); put32(0x98);                           // call [rax+0x98]
  put({0x49, 0x89, 0x84, 0x24}); put32(ST_HP);              // mov [r12+ST_HP],rax
  // ---- LocateHandle(ByProtocol, guid, 0, &count, buffer): BS idx 19 -> +0xB0
  // rcx=2, rdx=&guid, r8=Notification 0, r9=&NumberOfHandles (IN/OUT),
  // 5th arg (Buffer) parked in the Microsoft-ABI home area at [rsp+0x20].
  auto locate_handle = [&](int guid_off, int count_off, int status_off) {
    put({0x48, 0xC7, 0xC1, 0x02, 0x00, 0x00, 0x00});         // mov rcx,2 (ByProtocol)
    riprel(0x48, 0x8D, 0x15, guid_off);                      // lea rdx,[rip+guid]
    put({0x45, 0x31, 0xC0});                                 // xor r8d,r8d (Notification)
    riprel(0x4C, 0x8D, 0x0D, count_off);                     // lea r9,[rip+count]
    riprel(0x48, 0x8D, 0x1D, LH_BUF);                        // lea rbx,[rip+buffer]
    put({0x48, 0x83, 0xEC, 0x28});                           // reserve shadow + arg5
    put({0x48, 0x89, 0x5C, 0x24, 0x20});                    // mov [rsp+0x20],rbx
    riprel(0x48, 0x8B, 0x05, BSQ);                           // mov rax,[rip+BSQ]
    put({0xFF, 0x90}); put32(0xB0);                          // call [rax+0xB0]
    put({0x48, 0x83, 0xC4, 0x28});                           // release stack args
    put({0x49, 0x89, 0x84, 0x24}); put32(status_off);        // mov [r12+status],rax
  };
  // Installed protocol -> EFI_SUCCESS with exactly the disk handle enumerated;
  // a protocol we never install -> EFI_NOT_FOUND (the real-GRUB crash root
  // cause: an empty enumeration must NOT return success with count 0).
  locate_handle(GUID_BIO, LH_COUNT, ST_LH_OK);
  locate_handle(GUID_BOGUS, LH_COUNT2, ST_LH_NF);
  // exit(0)
  put({0x48, 0xC7, 0xC7, 0, 0, 0, 0});
  put({0x48, 0xC7, 0xC0, 0x3C, 0, 0, 0});
  put({0x0F, 0x05});

  // ---- data block: quads + GUIDs, section-relative at their RVAs ----
  // Grow the section to cover the whole data map first, so every in-place
  // write below lands inside the vector (not a size-0 out-of-range store).
  CHECK((int)code.size() < BSQ);                 // instructions stay clear of data
  while ((int)code.size() < BUF + 512) code.push_back(0x90);
  auto putquad = [&](std::size_t at, u64 v) {
    for (int i = 0; i < 8; ++i) code[at + i] = (u8)(v >> (8 * i)); };
  putquad(BSQ, 0);            // guest parks the BS pointer here at runtime
  putquad(LBQ, 0);            // DIR64-patched by delta => becomes load_base
  // EFI_BLOCK_IO_PROTOCOL GUID {964E5B21-6459-11D2-8E39-00A0C969723B}
  {
    const u8 g[] = {0x21, 0x5b, 0x4e, 0x96, 0x59, 0x64, 0xd2, 0x11,
                    0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b};
    for (int i = 0; i < 16; ++i) code[GUID_BIO + i] = g[i];
  }
  // EFI_LOADED_IMAGE_PROTOCOL GUID {5B1B31A1-9562-11D2-8E3F-00A0C969723B}
  {
    const u8 g[] = {0xa1, 0x31, 0x1b, 0x5b, 0x62, 0x95, 0xd2, 0x11,
                    0x8e, 0x3f, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b};
    for (int i = 0; i < 16; ++i) code[GUID_LIMG + i] = g[i];
  }
  // A GUID for a protocol we never install -> LocateHandle must NOT succeed.
  {
    const u8 g[] = {0xde, 0xad, 0xbe, 0xef, 0x00, 0x01, 0x02, 0x03,
                    0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x77};
    for (int i = 0; i < 16; ++i) code[GUID_BOGUS + i] = g[i];
  }
  putquad(LH_COUNT, 8);       // buffer capacity IN for the BlockIo probe
  putquad(LH_COUNT2, 8);      // buffer capacity IN for the bogus probe

  // ---- assemble a PE32+ image (position-independent, one DIR64 reloc) ----
  const u32 text_rva = 0x1000, reloc_rva = 0x2000;
  const u32 reloc_sz = 8 + 1 * 2;               // one block, one DIR64 entry
  const std::size_t text_off = 0x200;
  const std::size_t reloc_off = text_off + code.size();
  std::vector<u8> f(reloc_off + reloc_sz, 0);
  auto p16 = [&](std::size_t o, u32 v) { f[o] = (u8)v; f[o + 1] = (u8)(v >> 8); };
  auto p32 = [&](std::size_t o, u32 v) {
    for (int i = 0; i < 4; ++i) f[o + i] = (u8)(v >> (8 * i)); };
  p16(0, 0x5A4D); p32(0x3C, 0x80); p32(0x80, 0x00004550);   // MZ, e_lfanew, PE
  p16(0x84, 0x8664); p16(0x86, 2); p16(0x94, 0xF0); p16(0x96, 0x0002);
  const std::size_t opt = 0x80 + 4 + 20;
  p16(opt, 0x020B); p32(opt + 16, text_rva);   // magic, entry
  for (int i = 0; i < 8; ++i) f[opt + 24 + i] = 0;   // ImageBase = 0 (PIC)
  p32(opt + 32, 0x1000); p32(opt + 36, 0x200);
  p32(opt + 56, 0x4000);                                     // SizeOfImage
  p32(opt + 108, 16);                                        // NumRvaAndSizes
  p32(opt + 112 + 5 * 8, reloc_rva); p32(opt + 112 + 5 * 8 + 4, reloc_sz);
  const std::size_t st = opt + 0xF0;                         // section table
  for (int i = 0; i < 5; ++i) f[st + i] = (u8)".text"[i];
  p32(st + 8, (u32)code.size()); p32(st + 12, text_rva);
  p32(st + 16, (u32)code.size()); p32(st + 20, (u32)text_off); p32(st + 36, 0x60000020);
  const std::size_t sr = st + 40;
  for (int i = 0; i < 6; ++i) f[sr + i] = (u8)".reloc"[i];
  p32(sr + 8, reloc_sz); p32(sr + 12, reloc_rva);
  p32(sr + 16, reloc_sz); p32(sr + 20, (u32)reloc_off); p32(sr + 36, 0x40000040);
  for (std::size_t i = 0; i < code.size(); ++i) f[text_off + i] = code[i];
  // base-relocation block: page 0x1000, DIR64 at 0x158 (the load_base quad).
  p32(reloc_off + 0, text_rva); p32(reloc_off + 4, reloc_sz);
  p16(reloc_off + 8, (u32)(0xAu << 12) | LBQ);

  CHECK(vm.load_real_efi_app(f));
  CHECK(vm.firmware().devices_published());
  CHECK(vm.firmware().disk_handle() != 0);
  CHECK(vm.firmware().load_base() != 0);
  vm.boot();
  const VmRunResult r = vm.run(200000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);

  // ---- host-side truth checks against the guest's recorded statuses ----
  const u64 sec = vm.firmware().load_base() + 0x1000;
  auto gq = [&](int off) { u64 v = 0; vm.mmu().read(sec + off, &v, 8); return v; };
  const u64 st_loc = gq(ST_LOC), st_rd = gq(ST_RD), st_wr = gq(ST_WR),
            st_hp = gq(ST_HP);
  CHECK_EQ(st_loc, (long long)EfiFirmware::kSuccess);        // LocateProtocol
  CHECK_EQ(st_rd, (long long)EfiFirmware::kSuccess);         // ReadBlocks
  CHECK_EQ(st_wr, (long long)EfiFirmware::kWriteProtected);  // media is RO
  CHECK_EQ(st_hp, (long long)EfiFirmware::kSuccess);         // HandleProtocol

  // The buffer holds the real FAT12 boot sector that lives in the host file.
  std::vector<u8> got(512, 0);
  vm.mmu().read(sec + BUF, got.data(), 512);
  CHECK(got[54] == 'F' && got[55] == 'A' && got[56] == 'T' &&
        got[57] == '1' && got[58] == '2');                   // SysId "FAT12"
  CHECK(got[510] == 0x55 && got[511] == 0xAA);               // 0x55AA marker
  CHECK(got[3] == 'M' && got[4] == 'S' && got[5] == 'W' &&
        got[6] == 'I' && got[7] == 'N');                     // OEM "MSWIN4.1"
  for (std::size_t i = 0; i < 512; ++i)
    if (got[i] != esp[i]) { CHECK_EQ((int)got[i], (int)esp[i]); break; }

  // LoadedImage published on the image handle: DeviceHandle is the disk
  // handle, ImageBase is the real load base, FilePath is a live pointer.
  const u64 li = gq(LI);
  u64 dev = 0, ib = 0, fp = 0;
  vm.mmu().read(li + 0x18, &dev, 8);
  vm.mmu().read(li + 0x40, &ib, 8);
  vm.mmu().read(li + 0x20, &fp, 8);
  CHECK_EQ((long long)dev, (long long)vm.firmware().disk_handle());
  CHECK_EQ((long long)ib, (long long)vm.firmware().load_base());
  CHECK(fp != 0);

  // ---- LocateHandle: the empty-enumeration regression (real-GRUB crash) ----
  // ByProtocol(BlockIo) enumerates exactly the one disk handle and returns
  // EFI_SUCCESS; ByProtocol(bogus) has no match and MUST return EFI_NOT_FOUND
  // (a stale success with count 0 is what made GRUB `call [0]` and fault).
  const u64 st_lh_ok = gq(ST_LH_OK), st_lh_nf = gq(ST_LH_NF);
  CHECK_EQ((long long)st_lh_ok, (long long)EfiFirmware::kSuccess);
  CHECK_EQ((long long)st_lh_nf, (long long)EfiFirmware::kNotFound);
  CHECK_EQ((long long)gq(LH_COUNT), 1);   // one BlockIo handle enumerated
  CHECK_EQ((long long)gq(LH_COUNT2), 0);  // bogus probe reports zero handles
  u64 lh_first = 0;
  vm.mmu().read(sec + LH_BUF, &lh_first, 8);
  CHECK_EQ((long long)lh_first, (long long)vm.firmware().disk_handle());

  // The trace records genuine BlockIo traffic through the dispatch stubs.
  bool saw_read = false, saw_hp = false;
  for (const auto& c : vm.firmware().efi_trace()) {
    if (c.selector == (EfiFirmware::kClsBlockIo + EfiFirmware::biReadBlocks))
      saw_read = true;
    if (c.selector == (EfiFirmware::kClsBs + EfiFirmware::bsHandleProtocol))
      saw_hp = true;
  }
  CHECK(saw_read);
  CHECK(saw_hp);
  std::remove(diskfile.c_str());
}

// Machine-code regression for the x86-64 decoder gaps closed while booting a
// real shim/GRUB .efi: CDQE (48 98), MOVSXD (4C 63 /r), the 16-bit-immediate
// C7 /0 (66 prefix) form, CMOVcc (0F 42 / b), the byte accumulator-immediate
// CMP AL,imm8 (3C ib) family, and CMOVNE (0F 45 /r).  Each result lands in a
// non-scratch register so the host can assert the exact 64-bit value.
void test_x86_real_grub_opcodes() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      // CDQE: EAX = 0xFFFFFFFF -> RAX = 0xFFFFFFFFFFFFFFFF
      0xB8, 0xFF, 0xFF, 0xFF, 0xFF,                       // mov eax, 0xFFFFFFFF
      0x48, 0x98,                                         // cdqe
      0x48, 0x8B, 0xD8,                                   // mov rbx, rax
      // MOVSXD: sign-extend 0x80000000 (ECX) -> 0xFFFFFFFF80000000 (R12)
      0xB9, 0x00, 0x00, 0x00, 0x80,                       // mov ecx, 0x80000000
      0x4C, 0x63, 0xE1,                                   // movsxd r12, rcx
      // 16-bit-immediate C7 /0: ax = 0x1234 leaves eax = 0xFFFF1234
      0xB8, 0xFF, 0xFF, 0xFF, 0xFF,                       // mov eax, 0xFFFFFFFF
      0x66, 0xC7, 0xC0, 0x34, 0x12,                       // mov ax, 0x1234
      0x4C, 0x8B, 0xF0,                                   // mov r14, rax
      // CMOVB: CF set (5 - 7) -> r13 = rdx = 7
      0xBA, 0x07, 0x00, 0x00, 0x00,                       // mov edx, 7
      0xB9, 0x05, 0x00, 0x00, 0x00,                       // mov ecx, 5
      0x39, 0xD1,                                         // cmp ecx, edx
      0x49, 0xC7, 0xC5, 0x00, 0x00, 0x00, 0x00,           // mov r13, 0
      0x4C, 0x0F, 0x42, 0xEA,                             // cmovb r13, rdx
      // CMP AL,imm8 (ZF set) + CMOVNE (not taken) -> r15 stays 1
      0xB0, 0x7F,                                         // mov al, 0x7F
      0x3C, 0x7F,                                         // cmp al, 0x7F
      0x41, 0xBF, 0x01, 0x00, 0x00, 0x00,                 // mov r15d, 1
      0x41, 0xB8, 0x63, 0x00, 0x00, 0x00,                 // mov r8d, 99
      0x4D, 0x0F, 0x45, 0xF8,                             // cmovne r15, r8
      // BSWAP handles the REX.B register extension and both result widths.
      0x41, 0xBA, 0x78, 0x56, 0x34, 0x12,                 // mov r10d, 0x12345678
      0x41, 0x0F, 0xCA,                                   // bswap r10d
      0x49, 0xB8, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
      0x07, 0x08,                                         // mov r8, 0x0807060504030201
      0x49, 0x0F, 0xC8,                                   // bswap r8
      0x48, 0xC7, 0xC0, 0x07, 0x00, 0x00, 0x00,           // mov rax, 7
      0x48, 0x6B, 0xC8, 0x28,                             // imul rcx, rax, 40
      0x48, 0xBA, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00,
      0x00, 0x00,                                         // mov rdx, 0x20
      0x48, 0x0F, 0xBA, 0xE2, 0x05,                       // bt rdx, 5
      0x41, 0x0F, 0x92, 0xC3,                             // setb r11b
      // exit(0)
      0x31, 0xFF,                                         // xor edi, edi
      0xB8, 0x3C, 0x00, 0x00, 0x00,                       // mov eax, 60
      0x0F, 0x05,                                         // syscall
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(1000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);
  const auto& gpr = vm.cpu_state().regs;
  CHECK_EQ((long long)gpr[3],  (long long)0xFFFFFFFFFFFFFFFFull);  // rbx: cdqe
  CHECK_EQ((long long)gpr[12], (long long)0xFFFFFFFF80000000ull);   // r12: movsxd
  CHECK_EQ((long long)gpr[14], (long long)0x00000000FFFF1234ull);   // r14: mov ax,imm16
  CHECK_EQ((long long)gpr[13], (long long)7);                       // r13: cmovb taken
  CHECK_EQ((long long)gpr[15], (long long)1);                       // r15: cmovne skipped
  CHECK_EQ((long long)gpr[10], (long long)0x78563412);              // r10: bswap r32
  CHECK_EQ((long long)gpr[8],  (long long)0x0102030405060708ull);   // r8: bswap r64
  CHECK_EQ((long long)gpr[1],  (long long)0x118);                   // rcx: imul r64, imm8
  CHECK_EQ((long long)gpr[11], 1);                                // BT sets CF; SETB captures it
}

void test_x86_adc_sbb_immediate() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  const std::vector<u8> code = bytes({
      0xB8, 0, 0, 0, 0,                 // mov eax, 0
      0xB9, 1, 0, 0, 0,                 // mov ecx, 1
      0x39, 0xC8,                       // cmp eax, ecx: CF=1
      0x83, 0xD0, 0,                    // adc eax, 0 -> 1, CF=0
      0x41, 0x89, 0xC0,                 // mov r8d, eax
      0x41, 0x0F, 0x92, 0xC1,           // setb r9b -> 0
      0xBA, 0, 0, 0, 0,                 // mov edx, 0
      0x39, 0xCA,                       // cmp edx, ecx: CF=1
      0x83, 0xDA, 0,                    // sbb edx, 0 -> 0xFFFFFFFF, CF=1
      0x89, 0xD6,                       // mov esi, edx
      0xB9, 0, 0, 0, 0,                 // mov ecx, 0
      0x0F, 0x92, 0xC1,                 // setb cl -> 1
      0xB0, 0x80,                       // mov al, 0x80
      0xA8, 0x80,                       // test al, 0x80
      0x0F, 0x95, 0xC2,                 // setne dl -> 1
      0x31, 0xFF,                       // exit(0)
      0xB8, 0x3C, 0, 0, 0,
      0x0F, 0x05,
  });
  CHECK(vm.load(code.data(), code.size(), vm.entry()));
  vm.boot();
  const VmRunResult r = vm.run(1000);
  CHECK(r.exited);
  CHECK_EQ(r.exit_code, 0);
  const auto& gpr = vm.cpu_state().regs;
  CHECK_EQ((long long)gpr[8], 1);             // ADC result
  CHECK_EQ((long long)(gpr[9] & 0xFF), 0);    // ADC carry flag
  CHECK_EQ((long long)gpr[6], 0xFFFFFFFFll); // SBB result
  CHECK_EQ((long long)(gpr[1] & 0xFF), 1);   // SBB carry flag
  CHECK_EQ((long long)(gpr[2] & 0xFF), 1);   // TEST AL,imm8 result
}


}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("== start\n");
  test_names();
  test_riscv_alu();
  test_riscv_loop();
  test_riscv_muldiv();
  test_riscv_write_syscall();
  test_riscv_paging();
  test_x86_exit();
  test_x86_loop();
  test_x86_rcl();
  test_x86_nt_exit();
  test_arm_basic();
  test_arm_loop();
  test_arm_memory();
  test_arm_madd();
  test_arm_pair();
  test_arm_branch();
  test_arm_cbz();
  test_arm_call_return();
  test_vfs();
  test_mmu();
  test_mmu_auto_root();
  test_mmu_overcommit();
  test_mmu_dedup();
  test_x86_mmu_tlb();
  test_devices();
  test_gpu_vram_commands_scanout();
  test_gpu_mmio_roundtrip();
  test_vacc_accelerator();
  test_syscall_bus();
  test_scheduler_and_isolation();
  test_x86_cpuid_sse();
  test_x86_port_io();
  test_x86_moffs_store_load();
  test_x86_cdq_cqo();
  test_x86_sse_packed_int();
  test_x86_sse_scalar_double();
  test_x86_sse_cvt();
  test_x86_sti_cli();
  test_x86_longmode_idt_pf();
  test_apic_logic();
  test_x86_apic_timer_idt();
  std::printf("== pci_bus_api\n");
  test_pci_bus_api();
  std::printf("== x86_pci_probe_guest\n");
  test_x86_pci_probe_guest();
  std::printf("== x86_pci_msi_accelerator\n");
  test_x86_pci_msi_accelerator();
  std::printf("== virtio_queue_logic\n");
  test_virtio_queue_logic();
  test_x86_virtio_block_roundtrip();
    test_uefi_pe_and_services();
    test_x86_uefi_efiapi_boot();
    test_x86_uefi_real_efi_boot();
    test_x86_uefi_real_blockio();
    test_x86_real_grub_opcodes();
    test_x86_adc_sbb_immediate();

  std::printf("gt_hyper_test: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
