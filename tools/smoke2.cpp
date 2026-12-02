#include <cstdio>
#include <vector>
#include "gt/hyper.hpp"
using namespace gt::hyper;
int main() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.abi = SyscallAbi::Linux;
  cfg.ram_bytes = 4u << 20;
  Vm vm(cfg);
  printf("VM created OK\n");
  return 0;
}
