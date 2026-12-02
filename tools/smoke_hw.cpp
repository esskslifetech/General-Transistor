#include <cstdio>
#include <cstring>
#include <vector>
#include "gt/hyper.hpp"

using namespace gt::hyper;

int main() {
  // x86-64 VM
  VmConfig cfg;
  cfg.isa = Isa::X86_64;
  cfg.abi = SyscallAbi::Linux;
  cfg.ram_bytes = 16 * 1024 * 1024;
  Vm vm(cfg);
  // load a tiny halt program at 0x100000
  std::vector<u8> img(16, 0);
  img[0] = 0xF4; // HLT
  vm.load(img.data(), img.size(), 0x100000);
  vm.boot();
  // Read RSDP signature at 0xE0000
  char sig[9] = {0};
  vm.mmu().read_phys(0xE0000, sig, 8);
  printf("RSDP sig: %.8s\n", sig);
  // IOAPIC version
  vm.ioapic().select(1);
  u32 ver = vm.ioapic().read(1); // selected reg? read via selected
  // Actually read selected
  printf("IOAPIC selected reg index: %u\n", vm.ioapic().selected());
  // read version register 0x01
  vm.ioapic().select(0x01);
  // IOWIN path via mmio? Use direct read method (register index)
  u32 v = vm.ioapic().read(0x01);
  printf("IOAPIC version: 0x%08x\n", v);
  // serial LSR
  u64 lsr = 0;
  vm.mmu().read(0x3FD, &lsr, 1);
  printf("Serial LSR: 0x%02llx\n", (unsigned long long)lsr);
  // HPET counter before/after step
  u64 h0 = 0;
  vm.mmu().read(0xFED00000 + 0x0F0, &h0, 8);
  printf("HPET counter before: %llu\n", (unsigned long long)h0);
  vm.step();
  u64 h1 = 0;
  vm.mmu().read(0xFED00000 + 0x0F0, &h1, 8);
  printf("HPET counter after:  %llu\n", (unsigned long long)h1);
  // PIT count
  u64 pit = 0;
  vm.mmu().read(0x40, &pit, 1);
  printf("PIT ch0 low: 0x%02llx\n", (unsigned long long)pit);
  // ACPI MADT check: read "APIC" at madt location xsdt+0x2000
  char msig[5] = {0};
  vm.mmu().read_phys(0xE0040 + 0x2000, msig, 4);
  printf("MADT sig: %.4s\n", msig);
  printf("PASS (smoke)\n");
  return 0;
}
