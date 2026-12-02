// General-Transistor - native runner / benchmark harness
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "gt/core.hpp"
#include "gt/system.hpp"

namespace {

void banner() {
  std::printf("General-Transistor %d.%d.%d | ESS KS Life Tech\n", gt::kMajor, gt::kMinor,
              gt::kPatch);
  std::printf("hierarchical transistor fabric simulator\n\n");
}

void usage() {
  std::puts(
      "usage: gt_core [options]\n"
      "  --frames N        frames to simulate (default 60)\n"
      "  --workload NAME   ai | robot | super | pattern | vm | pop-os (default ai)\n"
      "  --pattern NAME    wave | diffusion | graph | tensor | cellular | fft\n"
      "  --pattern-size N  pattern domain edge 8..256 (default auto)\n"
      "  --cores N         scheduling / latency parallelism (default auto)\n"
      "  --mem-bw GBPS     aggregate memory bandwidth (default 1e9)\n"
      "  --noc-bw GBPS     aggregate mesh network bandwidth (default 5e8)\n"
      "  --latency NS      memory latency in ns (default 80)\n"
      "  --ipc N           MACs retired per core-cycle (default 4)\n"
      "  --transistors N   fabric size (default 2^52)\n"
      "  --power W         power budget in watts (default 12e6)\n"
      "  --cooling W       cooling capacity W/cm2 (default 120)\n"
      "  --tiles N         exact device tiles per frame (default auto)\n"
      "  --auto-spec MODE  safe | auto | max | off (default auto)\n"
      "  --specs           probe the host and print the automatic settings\n"
      "  --vm-isa NAME     x86-64 | aarch64 | riscv64 (default riscv64)\n"
      "  --vm-abi NAME     linux | nt (default linux)\n"
      "  --vm-ram MB       guest RAM in MiB (default auto)\n"
      "  --vm-ipc N        guest instructions per fabric cycle (default auto)\n"
      "  --vm-max-inst N   hard guest instruction cap per frame\n"
      "  --vm-console      print the guest serial console\n"
      "  --no-vm-console   hide the guest serial console\n"
      "  --json            print the full metrics json of the last frame\n"
      "  --frames-out DIR  dump raw RGBA frames into DIR\n"
      "  --bench           report wall clock time per frame\n");
}

gt::AutoMode parse_auto_mode(const std::string& m) {
  if (m == "safe") return gt::AutoMode::Safe;
  if (m == "max") return gt::AutoMode::Max;
  return gt::AutoMode::Auto;
}

void print_specs() {
  const gt::SystemSpecs s = gt::probe_system();
  std::printf("host system\n");
  std::printf("  cpu       : %s\n", s.cpu_name.c_str());
  std::printf("  os / arch : %s / %s\n", s.os.c_str(), s.arch.c_str());
  std::printf("  cores     : %d physical, %d logical\n", s.physical_cores,
              s.logical_cores);
  std::printf("  memory    : %.2f GiB total, %.2f GiB available\n",
              (double)s.total_ram_bytes / (double)(1ull << 30),
              (double)s.available_ram_bytes / (double)(1ull << 30));
  std::printf("  cache     : L1 %.2f MiB, L2 %.2f MiB, L3 %.2f MiB\n",
              (double)s.l1_cache_bytes / (double)(1ull << 20),
              (double)s.l2_cache_bytes / (double)(1ull << 20),
              (double)s.l3_cache_bytes / (double)(1ull << 20));
  std::printf("  page size : %llu bytes\n\n",
              (unsigned long long)s.page_size);
  std::printf("%-6s %7s %6s %8s %11s %7s %12s\n", "mode", "cores", "tiles",
              "pattern", "guest RAM", "vm ipc", "inst/frame");
  for (int i = 0; i < 3; ++i) {
    const gt::AutoSpecs a = gt::auto_specs(s, (gt::AutoMode)i);
    std::printf("%-6s %7d %6d %8d %8.2f GiB %7.1f %12llu\n",
                gt::auto_mode_name(a.mode), a.cores, a.exact_tiles,
                a.pattern_size, (double)a.vm_ram_bytes / (double)(1ull << 30),
                a.vm_ipc, (unsigned long long)a.vm_max_inst);
  }
}

}  // namespace

int run_main(int argc, char** argv) {
  gt::Params p;
  int frames = 60;
  bool json = false;
  bool bench = false;
  bool want_specs = false;
  const char* dump = nullptr;
  const char* dump_popos = nullptr;

  // explicit overrides win over the host-derived defaults
  bool set_cores = false, set_tiles = false, set_pattern_size = false;
  bool set_vm_isa = false, set_vm_abi = false, set_vm_ram = false;
  bool set_vm_ipc = false, set_vm_max_inst = false, set_vm_console = false;
  std::string auto_spec = "auto";
  int vm_isa = 2, vm_abi = 0;
  bool vm_console = true;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* what) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", what);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      usage();
      return 0;
    } else if (a == "--frames") {
      frames = std::atoi(next("--frames"));
    } else if (a == "--workload") {
      const std::string w = next("--workload");
      if (w == "robot")
        p.workload = gt::Workload::Robot;
      else if (w == "super")
        p.workload = gt::Workload::Super;
      else if (w == "pattern")
        p.workload = gt::Workload::Pattern;
      else if (w == "vm")
        p.workload = gt::Workload::Vm;
      else if (w == "pop-os" || w == "popos" || w == "pop")
        p.workload = gt::Workload::PopOs;
      else
        p.workload = gt::Workload::Ai;
    } else if (a == "--pattern") {
      const std::string w = next("--pattern");
      if (w == "diffusion")
        p.pattern = (int)gt::PatternKind::Diffusion;
      else if (w == "graph")
        p.pattern = (int)gt::PatternKind::Graph;
      else if (w == "tensor")
        p.pattern = (int)gt::PatternKind::Tensor;
      else if (w == "cellular")
        p.pattern = (int)gt::PatternKind::Cellular;
      else if (w == "fft")
        p.pattern = (int)gt::PatternKind::Fft;
      else
        p.pattern = (int)gt::PatternKind::Wave;
    } else if (a == "--pattern-size") {
      p.pattern_size = std::atoi(next("--pattern-size"));
      set_pattern_size = true;
    } else if (a == "--cores") {
      p.cores = std::atoi(next("--cores"));
      set_cores = true;
    } else if (a == "--mem-bw") {
      p.mem_bw_gbs = std::atof(next("--mem-bw"));
    } else if (a == "--noc-bw") {
      p.noc_bw_gbs = std::atof(next("--noc-bw"));
    } else if (a == "--latency") {
      p.mem_latency_ns = std::atof(next("--latency"));
    } else if (a == "--ipc") {
      p.ipc = std::atof(next("--ipc"));
    } else if (a == "--transistors") {
      p.total_transistors = std::strtoull(next("--transistors"), nullptr, 0);
    } else if (a == "--power") {
      p.power_budget_w = std::atof(next("--power"));
    } else if (a == "--cooling") {
      p.cooling_w_cm2 = std::atof(next("--cooling"));
    } else if (a == "--tiles") {
      p.exact_tiles = std::atoi(next("--tiles"));
      set_tiles = true;
    } else if (a == "--auto-spec") {
      auto_spec = next("--auto-spec");
    } else if (a == "--specs") {
      want_specs = true;
    } else if (a == "--vm-isa") {
      const std::string v = next("--vm-isa");
      if (v == "x86-64" || v == "x86_64" || v == "x86")
        vm_isa = 0;
      else if (v == "aarch64" || v == "arm64")
        vm_isa = 1;
      else
        vm_isa = 2;
      set_vm_isa = true;
    } else if (a == "--vm-abi") {
      vm_abi = std::string(next("--vm-abi")) == "nt" ? 1 : 0;
      set_vm_abi = true;
    } else if (a == "--vm-ram") {
      const unsigned long long mb =
          std::strtoull(next("--vm-ram"), nullptr, 0);
      p.vm_ram_bytes = mb * (1ull << 20);
      set_vm_ram = true;
    } else if (a == "--vm-ipc") {
      p.vm_ipc = std::atof(next("--vm-ipc"));
      set_vm_ipc = true;
    } else if (a == "--vm-max-inst") {
      p.vm_max_inst = std::strtoull(next("--vm-max-inst"), nullptr, 0);
      set_vm_max_inst = true;
    } else if (a == "--vm-console") {
      vm_console = true;
      set_vm_console = true;
    } else if (a == "--no-vm-console") {
      vm_console = false;
      set_vm_console = true;
    } else if (a == "--json") {
      json = true;
    } else if (a == "--bench") {
      bench = true;
    } else if (a == "--frames-out") {
      dump = next("--frames-out");
    } else if (a == "--dump-popos") {
      dump_popos = next("--dump-popos");
    } else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      usage();
      return 2;
    }
  }

  if (auto_spec != "off") {
    const gt::AutoSpecs a = gt::auto_specs(parse_auto_mode(auto_spec));
    if (!set_cores) p.cores = a.cores;
    if (!set_tiles) p.exact_tiles = a.exact_tiles;
    if (!set_pattern_size) p.pattern_size = a.pattern_size;
    if (!set_vm_ram) p.vm_ram_bytes = a.vm_ram_bytes;
    if (!set_vm_ipc) p.vm_ipc = a.vm_ipc;
    if (!set_vm_max_inst) p.vm_max_inst = a.vm_max_inst;
  }
  if (set_vm_isa) p.vm_isa = vm_isa;
  if (set_vm_abi) p.vm_abi = vm_abi;
  if (set_vm_console) p.vm_console = vm_console;

  if (want_specs) {
    print_specs();
    return 0;
  }

  if (dump_popos) {
    // Emit the one-shot Pop!_OS guest image so the standalone hypervisor CLI
    // (gt_hyper_cli --isa riscv64 --abi linux) can boot it directly.
    const std::vector<gt::u8> bin = gt::make_popos_guest_bin();
    if (bin.empty()) {
      std::fprintf(stderr,
                   "gt_core: no Pop!_OS guest image (built without the "
                   "hypervisor module, GT_BUILD_HYPER=OFF)\n");
      return 1;
    }
    if (FILE* fp = std::fopen(dump_popos, "wb")) {
      std::fwrite(bin.data(), 1, bin.size(), fp);
      std::fclose(fp);
      std::printf("wrote %zu-byte Pop!_OS guest image to %s\n", bin.size(),
                  dump_popos);
      return 0;
    }
    std::fprintf(stderr, "gt_core: cannot open %s for writing\n", dump_popos);
    return 1;
  }

  banner();
  gt::Engine eng(p);

  const auto t0 = std::chrono::steady_clock::now();
  for (int f = 0; f < frames; ++f) {
    eng.step();
    if (dump) {
      const gt::Frame& fr = eng.render();
      char name[512];
      std::snprintf(name, sizeof(name), "%s/frame_%04d.rgba", dump, f);
      if (FILE* fp = std::fopen(name, "wb")) {
        std::fwrite(fr.rgba.data(), 1, fr.rgba.size(), fp);
        std::fclose(fp);
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / (double)frames;

  const gt::FabricState& fb = eng.fabric();
  std::printf("fabric      : %s transistors, %zu sectors, %s per sector\n",
              gt::format_eng((double)fb.total, 3).c_str(), fb.sectors.size(),
              gt::format_eng((double)fb.stride, 3).c_str());
  std::printf("lattice     : %s (bits=%.0f) remainder=%llu\n",
              fb.lattice_aligned ? "PERFECTLY ALIGNED" : "MISALIGNED",
              std::log2((double)fb.total), (unsigned long long)fb.lattice_remainder);
  std::printf("active      : %s transistors (%.4f%% of fabric)\n",
              gt::format_eng((double)fb.active, 3).c_str(),
              100.0 * (double)fb.active / (double)fb.total);
  std::printf("power       : %.3f MW dynamic+leakage (budget %.3f MW)\n", fb.power_w / 1e6,
              p.power_budget_w / 1e6);
  std::printf("thermal     : max %.1f C, avg %.1f C, clock %.3f GHz, vdd %.3f V\n",
              fb.temp_max, fb.temp_avg, fb.clock_hz * 1e-9, fb.vdd_v);
  std::printf("device slice: %llu devices, %llu evaluations, %.2f ps delay\n",
              (unsigned long long)eng.slice().devices,
              (unsigned long long)eng.slice().evaluations,
              eng.slice().mean_delay_s * 1e12);
  std::printf("throughput  : %s MAC/s (%s FLOPS), %s MAC/J\n",
              gt::format_eng(eng.throughput_mac_s(), 3).c_str(),
              gt::format_eng(eng.throughput_mac_s() * 2.0, 3).c_str(),
              gt::format_eng(eng.efficiency_mac_j(), 3).c_str());
  std::printf("switches    : %s per frame, hash 0x%016llx\n",
              gt::format_eng((double)fb.switches, 3).c_str(),
              (unsigned long long)eng.state_hash());
  if (p.workload == gt::Workload::Vm || p.workload == gt::Workload::PopOs) {
    const std::string guest = eng.workload().console();
    std::printf("guest       : %s/%s, %llu MiB RAM, console %zu bytes\n",
                p.workload == gt::Workload::PopOs
                    ? "pop-os-riscv64"
                    : (p.vm_isa == 0 ? "x86-64"
                                     : (p.vm_isa == 1 ? "aarch64" : "riscv64")),
                p.vm_abi == 1 ? "windows-nt" : "linux",
                (unsigned long long)(p.vm_ram_bytes >> 20), guest.size());
    if (!guest.empty()) {
      std::printf("\n--- guest console ---\n%s", guest.c_str());
      if (guest.back() != '\n') std::printf("\n");
    }
  }
  if (bench) std::printf("perf        : %.2f ms/frame\n", ms);
  if (json) std::printf("\n%s\n", eng.metrics_json().c_str());
  return 0;
}

int main(int argc, char** argv) {
  try {
    return run_main(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gt_core: %s\n", e.what());
    return 1;
  }
}
