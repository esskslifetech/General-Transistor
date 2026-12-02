#include <cstdio>
#include <vector>
#include "gt/hyper.hpp"
using namespace gt::hyper;
int main() {
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.abi = SyscallAbi::Linux;
  cfg.ram_bytes = 4u << 20;
  cfg.num_cpus = 4;
  Vm vm(cfg);
  printf("cpus: %zu\n", vm.cpu_count());
  // reset not needed; boot
  std::vector<u8> img(4, 0); img[0]=0xF4;
  vm.load(img.data(), img.size(), vm.entry());
  vm.boot();
  printf("booted %zu cpus\n", vm.cpu_count());
  for (std::size_t i = 0; i < vm.cpu_count(); ++i) {
    printf("cpu%zu pc=0x%llx\n", i, (unsigned long long)vm.cpu(i).state().pc);
  }
  return 0;
}
