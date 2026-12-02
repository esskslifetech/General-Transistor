// x86_probe - batch instruction probe used by tools/x86fuzz.py.
//
// Reads one test per line:
//   <code-hex> <r0> ... <r15> <rflags> <mem-hex>
// Loads the code at 0x1000 and the memory image at 0x2000 in a 1 MiB x86-64
// VM with paging off, sets the register file, executes exactly one guest
// instruction, then prints the resulting architectural state:
//   O <r0> ... <r15> <rflags> <mem-hex> <xmm0-lo> <xmm0-hi> ... <xmm15-hi>
// or:
//   F <trap>
// This exists so the emulator's integer semantics can be checked against a
// real x86 implementation instruction by instruction.
#include "gt/hyper.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace gt::hyper;

namespace {

bool hex_bytes(const std::string& s, std::vector<u8>& out) {
  if (s.size() % 2 != 0) return false;
  out.clear();
  out.reserve(s.size() / 2);
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  for (std::size_t i = 0; i < s.size(); i += 2) {
    const int hi = nib(s[i]), lo = nib(s[i + 1]);
    if (hi < 0 || lo < 0) return false;
    out.push_back((u8)((hi << 4) | lo));
  }
  return true;
}

bool parse_u64(const std::string& s, u64& v) {
  if (s.empty()) return false;
  char* end = nullptr;
  const unsigned long long x = std::strtoull(s.c_str(), &end, 16);
  if (!end || *end) return false;
  v = (u64)x;
  return true;
}

std::string hex_bytes_str(const u8* p, std::size_t n) {
  static const char* d = "0123456789abcdef";
  std::string s;
  s.resize(n * 2);
  for (std::size_t i = 0; i < n; ++i) {
    s[2 * i] = d[p[i] >> 4];
    s[2 * i + 1] = d[p[i] & 15];
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: x86_probe <cases.txt>\n");
    return 1;
  }
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.abi = SyscallAbi::Linux;
  cfg.ram_bytes = 1ull << 20;
  cfg.entry = 0x1000;
  Vm vm(cfg);
  vm.boot();

  std::ifstream in(argv[1]);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", argv[1]);
    return 1;
  }
  std::string line;
  while (std::getline(in, line)) {
    // Split into whitespace-separated tokens.
    std::vector<std::string> tok;
    std::size_t i = 0;
    while (i < line.size()) {
      while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
      const std::size_t b = i;
      while (i < line.size() && line[i] != ' ' && line[i] != '\t') ++i;
      if (i > b) tok.push_back(line.substr(b, i - b));
    }
    if (tok.empty()) continue;
    if (tok.size() != 19) {
      std::printf("E bad-token-count %zu\n", tok.size());
      continue;
    }
    std::vector<u8> code, mem;
    u64 regs[16] = {};
    u64 flags = 0;
    // Token layout: 0=code, 1..16=regs, 17=flags, 18=memory image.
    bool ok = hex_bytes(tok[0], code) && code.size() <= 15;
    for (int r = 0; r < 16 && ok; ++r) ok = parse_u64(tok[1 + r], regs[r]);
    ok = ok && parse_u64(tok[17], flags) && hex_bytes(tok[18], mem);
    if (!ok) {
      std::printf("E bad-line\n");
      continue;
    }
    mem.resize(64, 0);

    u8 page[4096] = {};
    std::memcpy(page, code.data(), code.size());
    for (std::size_t k = code.size(); k < sizeof page; ++k) page[k] = 0x90;
    vm.mmu().write(0x1000, page, sizeof page);
    vm.mmu().write(0x2000, mem.data(), mem.size());

    CpuState st{};
    st.isa = Isa::X86_64;
    st.pc = 0x1000;
    for (int r = 0; r < 16; ++r) st.regs[r] = regs[r];
    st.csr[0] = flags;
    st.cr0 = 0;  // paging off
    st.efer = 0;
    st.halted = false;
    st.exited = false;
    st.steps = 0;
    st.instret = 0;
    vm.cpu().state() = st;

    const StepResult sr = vm.step();
    if (vm.cpu().state().halted) {
      std::printf("F %s\n", trap_name(sr.trap));
      continue;
    }
    const CpuState& o = vm.cpu().state();
    u8 outmem[64] = {};
    vm.mmu().read(0x2000, outmem, sizeof outmem);
    std::string s = "O";
    for (int r = 0; r < 16; ++r) { s += ' '; s += hex64(o.regs[r]); }
    s += ' '; s += hex64(o.csr[0]);
    s += ' '; s += hex_bytes_str(outmem, sizeof outmem);
    for (int x = 0; x < 16; ++x) {
      s += ' '; s += hex64(o.xmm[x].lo);
      s += ' '; s += hex64(o.xmm[x].hi);
    }
    std::printf("%s\n", s.c_str());
  }
  return 0;
}
