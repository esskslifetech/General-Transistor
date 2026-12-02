// General-Transistor - host system probe and automatic spec selection.
//
// The fabric simulator is analytic, so the only real host limits are the ones
// the process actually consumes: worker threads, the exact-device slice, and
// the guest VM's RAM.  This module probes those limits once at start-up and
// turns them into a conservative, deterministic parameter set.
#pragma once

#include <cstdint>
#include <string>

namespace gt {

using u64 = std::uint64_t;

struct SystemSpecs {
  std::string cpu_name = "unknown";
  std::string os = "unknown";
  std::string arch = "unknown";
  int logical_cores = 1;
  int physical_cores = 1;
  u64 total_ram_bytes = 0;
  u64 available_ram_bytes = 0;
  u64 page_size = 4096;
  u64 l1_cache_bytes = 0;
  u64 l2_cache_bytes = 0;
  u64 l3_cache_bytes = 0;
};

enum class AutoMode : int { Safe = 0, Auto = 1, Max = 2 };

struct AutoSpecs {
  AutoMode mode = AutoMode::Auto;
  int cores = 256;
  int exact_tiles = 64;
  int pattern_size = 64;
  u64 vm_ram_bytes = 256ull << 20;
  double vm_ipc = 2.0;
  u64 vm_max_inst = 400000;
};

// Probe the host without throwing.  Every field has a safe fallback.
SystemSpecs probe_system();

// Pick the largest settings the host can sustain.  Safe is deliberately
// conservative, Auto leaves headroom for the rest of the desktop, and Max is
// for a dedicated benchmark box.
AutoSpecs auto_specs(const SystemSpecs& specs, AutoMode mode);
AutoSpecs auto_specs(AutoMode mode);

const char* auto_mode_name(AutoMode mode);

std::string system_json(const SystemSpecs& specs);
std::string auto_specs_json(const AutoSpecs& specs);

}  // namespace gt
