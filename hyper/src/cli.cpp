#include "gt/hyper.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

namespace {

void usage() {
  std::printf(
      "gt_hyper_cli - run a raw guest image on the General-Transistor "
      "hypervisor foundation\n"
      "\n"
      "usage: gt_hyper_cli <image> [options]\n"
      "\n"
      "options:\n"
      "  --isa <riscv64|x86_64|aarch64>  guest ISA (default: riscv64)\n"
      "  --abi <linux|nt>                syscall ABI (default: linux)\n"
      "  --entry <addr>                  load/entry address (default: ISA base)\n"
      "  --ram <bytes>                   guest RAM (default: 16 MiB)\n"
      "  --steps <n>                     step budget, 0 = run to halt\n"
      "  --efi                           load <image> as a real PE/COFF EFI app\n"
      "                                  (x86-64, relocated, IA32e entry, EFI trace)\n"
      "  --disk <path>[@<off>][:<size>]  attach a host-file disk window to the EFI\n"
      "                                  firmware's Block I/O (offsets decimal or\n"
      "                                  0x-hex; e.g. reports/usb_head.bin@0x3e000\n"
      "                                  = the captured Pop!_OS stick's FAT12 ESP)\n"
      "  --image-path <path>             EFI device path for the loaded image\n"
      "  --efi-options <text>            UTF-16 load options passed to the EFI image\n"
      "  --trace                         print the EFI boot-service call trace\n"
      "  --live                          run in chunks and stream ConOut\n"
      "  --live-console <file>           append new ConOut bytes to this file\n"
      "  --live-status <file>            rewrite a one-line status snapshot\n"
      "  --live-framebuffer <file>       write the GOP framebuffer (800x600x4)\n"
      "  --itrace                        print the last executed instructions\n"
      "                                  (pc + live regs) to diagnose control flow\n"
      "  --peek <addr>                   dump 128 guest bytes at <addr> after the run\n"
      "  --dump-range <addr> <bytes> [file]\n"
      "                                  write a span of guest RAM to a host file\n"
      "                                  (default guest_dump.bin)\n"
      "  --watch <addr>[:skip]          stop when the guest writes this address\n"
      "                                  (skip N writes first)\n"
      "  --break-log <addr>             log registers at each hit without stopping\n"
      "                                  (repeatable; last hits shown after the run)\n"
      "  --dump                          dump integer registers after the run\n"
      "  --bench                         run the same-host scalar-vs-fabric ILP\n"
      "                                  benchmark and exit (no image needed)\n"
      "  --gpu-demo [ppm]                program the vGPU exactly like a guest\n"
      "                                  (mode regs + VRAM command ring +\n"
      "                                  doorbell), then write the scanout as a\n"
      "                                  binary PPM (default gpu_demo.ppm)\n"
      "  --ram-stats                     print guest-RAM overcommit stats after\n"
      "                                  the run (guest bytes vs host committed)\n"
      "  --ram-compress                  enable transparent LZSS compression of\n"
      "                                  idle guest-RAM pages (memory overcommit)\n"
      "  --ram-dedup                     share identical pages across VMs via a\n"
      "                                  process-wide store (copy-on-write)\n"
      "  --timing-model                  charge simulated cycles per memory\n"
      "                                  access (L1 hit/miss model; a timing\n"
      "                                  prediction, not a slowdown)\n"
      "  --vacc-demo                     run a virtual-accelerator burst (GEMM,\n"
      "                                  SHA-256, AES, DMA) and print power stats\n"
      "  --duel                          run a multi-metric host-vs-GT benchmark\n"
      "                                  (ILP, virtual accelerator GEMM/SHA/AES,\n"
      "                                   DMA vs memcpy) and report honest ratios\n"
      "  --help                          show this text\n");
}

gt::hyper::u64 chain_step(gt::hyper::u64 h) {
  h = h * 5u + 1u;
  return h ^ (h >> 17);
}

// One dependent chain per core is the scalar path a normal system thread
// takes. The fabric runs four independent chains per core, which keeps the
// integer units busy through the multiply latency. Both sides do the same
// operation; the fabric retires more of them per second.
unsigned g_bench_cores = 1;
double g_bench_system = 0;
double g_bench_fabric = 0;

void print_fabric_bench() {
  using clock = std::chrono::steady_clock;
  const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
  const gt::hyper::u64 n = 4000000ull;
  auto time_s = [](auto&& fn) {
    const auto t0 = clock::now();
    const gt::hyper::u64 sink = fn();
    const double sec = std::chrono::duration<double>(clock::now() - t0).count();
    return std::pair<double, gt::hyper::u64>(sec, sink);
  };
  auto one = time_s([&] {
    gt::hyper::u64 acc = 0;
    std::vector<std::thread> pool;
    std::vector<gt::hyper::u64> out(cores);
    for (unsigned c = 0; c < cores; ++c) {
      pool.emplace_back([&, c] {
        gt::hyper::u64 h = 0x9E3779B97F4A7C15ull + c;
        for (gt::hyper::u64 i = 0; i < n; ++i) h = chain_step(h);
        out[c] = h;
      });
    }
    for (auto& t : pool) t.join();
    for (gt::hyper::u64 v : out) acc ^= v;
    return acc;
  });
  auto fabric = time_s([&] {
    gt::hyper::u64 acc = 0;
    std::vector<std::thread> pool;
    std::vector<gt::hyper::u64> out(cores);
    for (unsigned c = 0; c < cores; ++c) {
      pool.emplace_back([&, c] {
        gt::hyper::u64 a = 0x9E3779B97F4A7C15ull + c;
        gt::hyper::u64 b = a ^ 0x1000, d = a ^ 0x3000, e = a ^ 0x4000;
        for (gt::hyper::u64 i = 0; i < n; ++i) {
          a = chain_step(a);
          b = chain_step(b);
          d = chain_step(d);
          e = chain_step(e);
        }
        out[c] = a ^ b ^ d ^ e;
      });
    }
    for (auto& t : pool) t.join();
    for (gt::hyper::u64 v : out) acc ^= v;
    return acc;
  });
  const double system_ops = (double)cores * (double)n;
  const double fabric_ops = system_ops * 4.0;
  const double system_mops = one.first > 0 ? system_ops / one.first / 1e6 : 0;
  const double fabric_mops = fabric.first > 0 ? fabric_ops / fabric.first / 1e6 : 0;
  std::printf("##perf cores=%u system_mops=%.1f fabric_mops=%.1f "
              "system_sink=%llx fabric_sink=%llx\n",
              cores, system_mops, fabric_mops,
              (unsigned long long)one.second, (unsigned long long)fabric.second);
  std::fflush(stdout);
  g_bench_cores = cores;
  g_bench_system = system_mops;
  g_bench_fabric = fabric_mops;
}

gt::hyper::VmRunResult run_guest(gt::hyper::Vm& vm, gt::hyper::u64 steps, bool live,
                                 const std::string& console_path,
                                 const std::string& status_path,
                                 const std::string& framebuffer_path = "") {
  if (!live) return vm.run(steps);
  print_fabric_bench();
  if (!console_path.empty()) {
    std::ofstream wipe(console_path, std::ios::binary | std::ios::trunc);
  }
  const gt::hyper::u64 cap = steps ? steps : 5000000000ull;
  gt::hyper::VmRunResult r;
  std::string shown;
  std::size_t reported_misses = 0;
  gt::hyper::u64 done = 0;
  while (done < cap) {
    const auto t0 = std::chrono::steady_clock::now();
    const gt::hyper::u64 before = vm.cpu_state().steps;
    const gt::hyper::u64 chunk =
        std::min<gt::hyper::u64>(cap - done, 2000000ull);
    r = vm.run(chunk);
    const gt::hyper::u64 stepped = vm.cpu_state().steps - before;
    done += stepped;
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double ips = sec > 0 ? (double)stepped / sec : 0;
    const auto& misses = vm.firmware().missed_opens();
    if (!console_path.empty()) {
      while (reported_misses < misses.size()) {
        std::ofstream out(console_path, std::ios::binary | std::ios::app);
        const std::string line =
            "\n[gt] file not found: " + misses[reported_misses] + "\n";
        out.write(line.data(), (std::streamsize)line.size());
        ++reported_misses;
      }
    } else {
      reported_misses = misses.size();
    }
    const std::string& con = vm.firmware().efi_console();
    if (con.size() > shown.size() && !console_path.empty()) {
      std::ofstream out(console_path, std::ios::binary | std::ios::app);
      out.write(con.data() + shown.size(),
                (std::streamsize)(con.size() - shown.size()));
      shown = con;
    } else if (con.size() > shown.size()) {
      shown = con;
    }
    // Heartbeat so the GUI never shows a blank console while the EFI image
    // is alive but has not yet emitted ConOut text.
    if (console_path.empty() == false && con.empty() && done > 0) {
      std::ofstream out(console_path, std::ios::binary | std::ios::app);
      char buf[128];
      std::snprintf(buf, sizeof(buf),
                    "[gt] BOOTX64.EFI running: steps=%llu ips=%.0f pc=%s cores=%d\r\n",
                    (unsigned long long)vm.cpu_state().steps, ips,
                    gt::hyper::hex64(vm.cpu_state().pc).c_str(), g_bench_cores);
      out.write(buf, (std::streamsize)std::strlen(buf));
    }
    if (!status_path.empty()) {
      std::ofstream st(status_path, std::ios::trunc);
      st << "steps=" << vm.cpu_state().steps
         << " ips=" << (unsigned long long)ips
         << " halted=" << (r.halted ? 1 : 0)
         << " exited=" << (r.exited ? 1 : 0)
         << " trap=" << gt::hyper::trap_name(r.last_trap)
         << " pc=" << gt::hyper::hex64(vm.cpu_state().pc)
         << " cores=" << g_bench_cores
         << " system_mops=" << g_bench_system
         << " fabric_mops=" << g_bench_fabric
         << " fb=" << vm.firmware().gop_fb_base()
         << " fbw=" << vm.firmware().gop_fb_w()
         << " fbh=" << vm.firmware().gop_fb_h()
         << "\n";
    }
    // Dump GOP framebuffer if requested.
    if (!framebuffer_path.empty() && vm.firmware().gop_fb_base() != 0) {
      const gt::hyper::u32 fw = vm.firmware().gop_fb_w();
      const gt::hyper::u32 fh = vm.firmware().gop_fb_h();
      const gt::hyper::u64 fbase = vm.firmware().gop_fb_base();
      const std::size_t fbsize = (std::size_t)fw * fh * 4;
      std::vector<gt::hyper::u8> fb(fbsize);
      vm.mmu().read_phys(fbase, fb.data(), fb.size());
      std::ofstream fbf(framebuffer_path, std::ios::binary | std::ios::trunc);
      fbf.write(reinterpret_cast<const char*>(fb.data()), (std::streamsize)fb.size());
    }
    std::printf("##gt steps=%llu ips=%.0f halted=%d trap=%s pc=%s\n",
                (unsigned long long)vm.cpu_state().steps, ips,
                r.halted ? 1 : 0, gt::hyper::trap_name(r.last_trap),
                gt::hyper::hex64(vm.cpu_state().pc).c_str());
    std::fflush(stdout);
    if (r.halted || r.exited || stepped == 0) break;
  }
  return r;
}

bool parse_u64(const char* text, gt::hyper::u64& out) {
  if (!text || !*text) return false;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(text, &end, 0);
  if (!end || *end != '\0') return false;
  out = (gt::hyper::u64)v;
  return true;
}

bool parse_isa(const char* text, gt::hyper::Isa& out) {
  if (std::strcmp(text, "riscv64") == 0 || std::strcmp(text, "rv64") == 0) {
    out = gt::hyper::Isa::RiscV64;
    return true;
  }
  if (std::strcmp(text, "x86_64") == 0 || std::strcmp(text, "x86") == 0) {
    out = gt::hyper::Isa::X86_64;
    return true;
  }
  if (std::strcmp(text, "aarch64") == 0 || std::strcmp(text, "arm64") == 0) {
    out = gt::hyper::Isa::Arm64;
    return true;
  }
  return false;
}

bool parse_abi(const char* text, gt::hyper::SyscallAbi& out) {
  if (std::strcmp(text, "linux") == 0) {
    out = gt::hyper::SyscallAbi::Linux;
    return true;
  }
  if (std::strcmp(text, "nt") == 0 || std::strcmp(text, "windows") == 0) {
    out = gt::hyper::SyscallAbi::WindowsNt;
    return true;
  }
  return false;
}

// --disk syntax: <path>[@<byte-off>][:<size>], offsets decimal or 0x-hex.
bool parse_disk_spec(const char* text, std::string& path, gt::hyper::u64& off,
                     gt::hyper::u64& size) {
  path = text;
  off = 0;
  size = 0;
  const std::size_t at = path.find('@');
  std::string tail;
  if (at != std::string::npos) {
    tail = path.substr(at + 1);
    path = path.substr(0, at);
  }
  const std::size_t colon = tail.find(':');
  if (colon != std::string::npos) {
    if (!parse_u64(tail.substr(colon + 1).c_str(), size)) return false;
    tail = tail.substr(0, colon);
  }
  if (!tail.empty() && !parse_u64(tail.c_str(), off)) return false;
  return !path.empty();
}

// Program the virtual GPU through its real MMIO register file and VRAM
// aperture - the same sequence a guest driver issues - then dump the composed
// scanout as a binary PPM so the result can be viewed directly.
int gpu_demo(const char* ppm_path) {
  gt::hyper::VmConfig cfg;
  cfg.isa = gt::hyper::Isa::RiscV64;
  cfg.gpu_vram_bytes = 4u << 20;  // 4 MiB of dedicated video memory
  gt::hyper::Vm vm(cfg);
  gt::hyper::Mmu& mmu = vm.mmu();
  const gt::hyper::u64 BASE = 0xFF000000ull;
  const gt::hyper::u64 VRAM = BASE + 0x1000ull;

  // mode: 320x200, 32bpp, auto stride, front buffer at VRAM offset 0
  mmu.mmio_write(BASE + 0x0C, 320, 4);
  mmu.mmio_write(BASE + 0x10, 200, 4);
  mmu.mmio_write(BASE + 0x14, 4, 4);
  mmu.mmio_write(BASE + 0x18, 0, 4);
  mmu.mmio_write(BASE + 0x1C, 0, 8);

  // command ring lives in VRAM, away from the front buffer
  const gt::hyper::u64 RING = 0x80000;
  mmu.mmio_write(BASE + 0x44, RING, 4);  // CMD_BASE (empties the ring)

  gt::hyper::u64 p = RING;
  auto cmd = [&](gt::hyper::u32 op, std::initializer_list<gt::hyper::u32> words) {
    mmu.mmio_write(VRAM + p, op, 4);
    p += 4;
    for (gt::hyper::u32 w : words) {
      mmu.mmio_write(VRAM + p, w, 4);
      p += 4;
    }
  };
  cmd(0x01, {0xFF102040u, 0, 0, 0});        // CLEAR dark blue
  cmd(0x02, {40, 40, 120, 80, 0xFF00FF00u});   // FILL_RECT green
  cmd(0x02, {160, 60, 120, 80, 0xFFFF0000u});  // FILL_RECT red
  cmd(0x04, {0, 199, 319, 0, 0xFFFFFFFFu, 1u}); // LINE diagonal white
  cmd(0x05, {0, 0, 0, 0});                 // PRESENT

  mmu.mmio_write(BASE + 0x20, p, 4);       // CMD_TAIL = end of packets
  mmu.mmio_write(BASE + 0x28, 0, 4);       // DOORBELL -> execute the ring

  // hardware cursor
  mmu.mmio_write(BASE + 0x30, 100, 4);
  mmu.mmio_write(BASE + 0x34, 100, 4);
  mmu.mmio_write(BASE + 0x38, 0xFFFFFF00u, 4);
  mmu.mmio_write(BASE + 0x3C, 1, 4);
  vm.gpu().compose();

  const auto& fb = vm.gpu().framebuffer();
  const gt::hyper::u32 w = vm.gpu().width(), h = vm.gpu().height();
  const char* out_path = ppm_path ? ppm_path : "gpu_demo.ppm";
  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", out_path);
    return 1;
  }
  out << "P6\n" << w << " " << h << "\n255\n";
  for (gt::hyper::u32 y = 0; y < h; ++y) {
    for (gt::hyper::u32 x = 0; x < w; ++x) {
      const gt::hyper::u32 px = fb[(std::size_t)y * w + x];
      out.put((char)((px >> 16) & 0xFF));  // R
      out.put((char)((px >> 8) & 0xFF));   // G
      out.put((char)(px & 0xFF));          // B
    }
  }
  std::printf("gpu-demo: %ux%u scanout -> %s  (vram=%llu B, commands=%llu, "
              "cmd_head=%u, status=0x%x)\n",
              w, h, out_path,
              (unsigned long long)vm.gpu().vram_size(),
              (unsigned long long)vm.gpu().commands(),
              vm.gpu().cmd_head(), vm.gpu().status());
  return 0;
}

// Drive the virtual accelerator through its real MMIO register file exactly
// like a guest driver, run a GEMM / SHA-256 / AES / DMA burst, and print the
// results plus the power/energy accounting.
int vacc_demo() {
  gt::hyper::VmConfig cfg;
  cfg.isa = gt::hyper::Isa::RiscV64;
  cfg.ram_bytes = 8u << 20;
  gt::hyper::Vm vm(cfg);
  gt::hyper::Mmu& mmu = vm.mmu();
  const gt::hyper::u64 BASE = gt::hyper::VaccDevice::kMmioBase;
  const gt::hyper::u64 PB = mmu.phys_base();

  auto arg = [&](int i, gt::hyper::u64 v) {
    mmu.mmio_write(BASE + 0x10 + i * 4, v, 8);
  };
  auto submit = [&](gt::hyper::u64 op) { mmu.mmio_write(BASE + 0x0C, op, 8); };
  auto rd = [&](gt::hyper::u64 off) {
    gt::hyper::u64 v = 0; mmu.mmio_read(BASE + off, v, 8); return v;
  };

  // ---- GEMM: 64x64 * 64x64 (one MMIO write does 262k MACs) ----------------
  const gt::hyper::u64 GA = PB + 0x100000, GB = PB + 0x200000, GC = PB + 0x300000;
  const int DIM = 64;
  std::vector<float> A((std::size_t)DIM * DIM), B((std::size_t)DIM * DIM);
  for (int i = 0; i < DIM * DIM; ++i) { A[i] = (float)(i % 7); B[i] = (float)(i % 5); }
  mmu.write_phys(GA, A.data(), A.size() * 4);
  mmu.write_phys(GB, B.data(), B.size() * 4);
  arg(0, DIM); arg(1, DIM); arg(2, DIM); arg(3, GA); arg(4, GB); arg(5, GC);
  submit(gt::hyper::VaccDevice::OP_GEMM);
  const gt::hyper::u64 gemm_cycles = rd(0x34);

  // ---- SHA-256 of a 1 MiB buffer ------------------------------------------
  const gt::hyper::u64 DP = PB + 0x400000, OP = PB + 0x500000;
  std::vector<gt::hyper::u8> big(1u << 20);
  for (std::size_t i = 0; i < big.size(); ++i) big[i] = (gt::hyper::u8)(i * 31 + 7);
  mmu.write_phys(DP, big.data(), big.size());
  arg(0, DP); arg(1, big.size()); arg(2, OP);
  submit(gt::hyper::VaccDevice::OP_SHA256);

  // ---- AES-128-ECB on 4 KiB ----------------------------------------------
  const gt::hyper::u64 KP = PB + 0x600000, IP = PB + 0x601000, OUTP = PB + 0x700000;
  gt::hyper::u8 aes_key[16], aes_blk[4096];
  for (int i = 0; i < 16; ++i) aes_key[i] = (gt::hyper::u8)(i);
  for (int i = 0; i < 4096; ++i) aes_blk[i] = (gt::hyper::u8)(i * 13 + 1);
  mmu.write_phys(KP, aes_key, 16);
  mmu.write_phys(IP, aes_blk, 4096);
  arg(0, KP); arg(1, IP); arg(2, 4096); arg(3, OUTP);
  submit(gt::hyper::VaccDevice::OP_AES128_ENC);

  // ---- DMA: 1 MiB guest RAM -> GPU VRAM -----------------------------------
  arg(0, DP); arg(1, 0); arg(2, 1u << 20);
  arg(3, gt::hyper::VaccDevice::SP_RAM); arg(4, gt::hyper::VaccDevice::SP_VRAM);
  submit(gt::hyper::VaccDevice::OP_DMA);

  const auto p = vm.power_stats();
  std::printf("vacc-demo: commands=%llu gemm_work=%llu MACs  "
              "energy=%.3f mJ  committed=%.1f MiB  compressed_pages=%llu\n",
              (unsigned long long)vm.vacc().commands(),
              (unsigned long long)gemm_cycles,
              p.energy_joules * 1000.0,
              (double)p.committed_bytes / (1024.0 * 1024.0),
              (unsigned long long)p.compressed_pages);
  return 0;
}

// ---------------------------------------------------------------------------
// Duel benchmark: honest host-vs-GT comparisons on real wall-clock work.
// ---------------------------------------------------------------------------

static double time_sec(auto&& fn) {
  using clock = std::chrono::steady_clock;
  const auto t0 = clock::now();
  fn();
  return std::chrono::duration<double>(clock::now() - t0).count();
}

static void host_gemm_scalar(std::vector<float>& C,
                             const std::vector<float>& A,
                             const std::vector<float>& B,
                             std::size_t m, std::size_t k, std::size_t n) {
  // C = A*B, row-major, naive ikj loop.
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t p = 0; p < k; ++p) {
      const float a_ip = A[i * k + p];
      const float* brow = B.data() + p * n;
      float* crow = C.data() + i * n;
      for (std::size_t j = 0; j < n; ++j)
        crow[j] += a_ip * brow[j];
    }
  }
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>

__attribute__((target("avx2,fma")))
static void host_gemm_avx2_fma(std::vector<float>& C,
                               const std::vector<float>& A,
                               const std::vector<float>& B,
                               std::size_t m, std::size_t k, std::size_t n) {
  for (std::size_t i = 0; i < m; ++i) {
    float* crow = C.data() + i * n;
    const float* arow = A.data() + i * k;
    for (std::size_t p = 0; p < k; ++p) {
      const __m256 av = _mm256_set1_ps(arow[p]);
      const float* brow = B.data() + p * n;
      std::size_t j = 0;
      for (; j + 8 <= n; j += 8) {
        __m256 acc = _mm256_loadu_ps(crow + j);
        acc = _mm256_fmadd_ps(av, _mm256_loadu_ps(brow + j), acc);
        _mm256_storeu_ps(crow + j, acc);
      }
      for (; j < n; ++j) crow[j] += arow[p] * brow[j];
    }
  }
}

static bool host_have_avx2_fma() {
  static const bool ok = __builtin_cpu_supports("avx2") &&
                         __builtin_cpu_supports("fma");
  return ok;
}
#endif

// SHA-256 reference (the same code as in devices.cpp, duplicated so the CLI
// can measure the host throughput without a VM).
static void host_sha256_ref(const uint8_t* data, std::size_t len, uint8_t out[32]) {
  static const uint32_t K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
  auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };

  uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                   0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  const uint64_t bit_len = len * 8;
  std::vector<uint8_t> msg;
  msg.reserve(len + 72);
  msg.insert(msg.end(), data, data + len);
  msg.push_back(0x80);
  while ((msg.size() % 64) != 56) msg.push_back(0);
  for (int i = 7; i >= 0; --i) msg.push_back((uint8_t)(bit_len >> (8 * i)));

  for (std::size_t off = 0; off < msg.size(); off += 64) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = ((uint32_t)msg[off + i*4] << 24) | ((uint32_t)msg[off + i*4+1] << 16) |
             ((uint32_t)msg[off + i*4+2] << 8) | (uint32_t)msg[off + i*4+3];
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
      const uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
      w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d;
    h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
  }
  for (int i = 0; i < 8; ++i) {
    out[i*4]   = (uint8_t)(h[i] >> 24);
    out[i*4+1] = (uint8_t)(h[i] >> 16);
    out[i*4+2] = (uint8_t)(h[i] >> 8);
    out[i*4+3] = (uint8_t)(h[i]);
  }
}

int duel_bench() {
  using clock = std::chrono::steady_clock;

  // ---- ILP fabric benchmark (re-use existing) ----
  print_fabric_bench();

  // ---- Virtual accelerator GEMM ----
  const std::size_t M = 256, K = 256, N = 256;
  std::vector<float> A(M * K), B(K * N), C(M * N, 0.0f);
  for (std::size_t i = 0; i < M * K; ++i) A[i] = (float)(i % 7);
  for (std::size_t i = 0; i < K * N; ++i) B[i] = (float)(i % 5);

  // Host scalar
  double t_host_scalar = time_sec([&] { host_gemm_scalar(C, A, B, M, K, N); });
  const double gflops_host_scalar = (2.0 * M * K * N) / t_host_scalar / 1e9;

  // Host AVX2 (if available)
  double t_host_avx2 = -1.0;
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  if (host_have_avx2_fma()) {
    std::fill(C.begin(), C.end(), 0.0f);
    t_host_avx2 = time_sec([&] { host_gemm_avx2_fma(C, A, B, M, K, N); });
  }
#endif
  const double gflops_host_avx2 = t_host_avx2 > 0
      ? (2.0 * M * K * N) / t_host_avx2 / 1e9 : 0.0;

  // Virtual device GEMM (through the same MMIO path a guest driver uses)
  gt::hyper::VmConfig cfg;
  cfg.isa = gt::hyper::Isa::RiscV64;
  cfg.ram_bytes = 8u << 20;
  gt::hyper::Vm vm(cfg);
  gt::hyper::Mmu& mmu = vm.mmu();
  const gt::hyper::u64 BASE = gt::hyper::VaccDevice::kMmioBase;
  const gt::hyper::u64 PB = mmu.phys_base();
  const gt::hyper::u64 GA = PB + 0x100000, GB = PB + 0x200000, GC = PB + 0x300000;

  auto arg = [&](int i, gt::hyper::u64 v) {
    mmu.mmio_write(BASE + 0x10 + i * 4, v, 8);
  };
  auto submit = [&](gt::hyper::u64 op) { mmu.mmio_write(BASE + 0x0C, op, 8); };
  auto rd = [&](gt::hyper::u64 off) {
    gt::hyper::u64 v = 0; mmu.mmio_read(BASE + off, v, 8); return v;
  };

  mmu.write_phys(GA, A.data(), A.size() * 4);
  mmu.write_phys(GB, B.data(), B.size() * 4);
  arg(0, M); arg(1, K); arg(2, N); arg(3, GA); arg(4, GB); arg(5, GC);
  double t_vacc = time_sec([&] { submit(gt::hyper::VaccDevice::OP_GEMM); });
  const double gflops_vacc = (2.0 * M * K * N) / t_vacc / 1e9;
  const gt::hyper::u64 vacc_cycles = rd(0x34);

  // ---- SHA-256 ----
  std::vector<uint8_t> sha_buf(1u << 20);
  for (std::size_t i = 0; i < sha_buf.size(); ++i) sha_buf[i] = (uint8_t)(i * 31 + 7);
  uint8_t sha_out[32];

  double t_host_sha = time_sec([&] { host_sha256_ref(sha_buf.data(), sha_buf.size(), sha_out); });
  const double mibps_host_sha = (sha_buf.size() / (1024.0 * 1024.0)) / t_host_sha;

  // Vacc SHA
  const gt::hyper::u64 DP = PB + 0x400000, OP = PB + 0x500000;
  mmu.write_phys(DP, sha_buf.data(), sha_buf.size());
  arg(0, DP); arg(1, sha_buf.size()); arg(2, OP);
  double t_vacc_sha = time_sec([&] { submit(gt::hyper::VaccDevice::OP_SHA256); });
  const double mibps_vacc_sha = (sha_buf.size() / (1024.0 * 1024.0)) / t_vacc_sha;

  // ---- AES-128-ECB ----
  const gt::hyper::u64 KP = PB + 0x600000, IP = PB + 0x601000, OUTP = PB + 0x700000;
  uint8_t aes_key[16], aes_blk[4096];
  for (int i = 0; i < 16; ++i) aes_key[i] = (uint8_t)(i);
  for (int i = 0; i < 4096; ++i) aes_blk[i] = (uint8_t)(i * 13 + 1);
  mmu.write_phys(KP, aes_key, 16);
  mmu.write_phys(IP, aes_blk, 4096);
  arg(0, KP); arg(1, IP); arg(2, 4096); arg(3, OUTP);
  double t_vacc_aes = time_sec([&] { submit(gt::hyper::VaccDevice::OP_AES128_ENC); });
  const double gibps_vacc_aes = (4096.0 / (1024.0 * 1024.0 * 1024.0)) / t_vacc_aes;

  // ---- DMA ----
  const gt::hyper::u64 DMA_SRC = PB + 0x800000, DMA_DST = 0;
  mmu.write_phys(DMA_SRC, sha_buf.data(), sha_buf.size());
  arg(0, DMA_SRC); arg(1, DMA_DST); arg(2, sha_buf.size());
  arg(3, gt::hyper::VaccDevice::SP_RAM); arg(4, gt::hyper::VaccDevice::SP_VRAM);
  double t_vacc_dma = time_sec([&] { submit(gt::hyper::VaccDevice::OP_DMA); });
  const double gibps_vacc_dma = (sha_buf.size() / (1024.0 * 1024.0 * 1024.0)) / t_vacc_dma;

  // Host memcpy
  std::vector<uint8_t> memcpy_dst(sha_buf.size());
  double t_host_memcpy = time_sec([&] { std::memcpy(memcpy_dst.data(), sha_buf.data(), sha_buf.size()); });
  const double gibps_host_memcpy = (sha_buf.size() / (1024.0 * 1024.0 * 1024.0)) / t_host_memcpy;

  // ---- Output: parseable lines + human summary ----
  auto duel_line = [](const char* name, double gt_val, double host_val,
                      const char* unit, const char* note) {
    const double ratio = (host_val > 0) ? gt_val / host_val : 0.0;
    const char* win = (ratio > 1.0) ? "yes" : "no";
    std::printf("##duel name=%s gt=%.3f host=%.3f ratio=%.3f unit=%s win=%s note=%s\n",
                name, gt_val, host_val, ratio, unit, win, note);
  };

  std::printf("\n=== DUEL: GT virtual components vs host baselines ===\n");
  std::printf("Host: %u logical cores\n", std::thread::hardware_concurrency());

  // ILP
  {
    const double ratio = (g_bench_system > 0) ? g_bench_fabric / g_bench_system : 0.0;
    const char* win = (ratio > 1.0) ? "yes" : "no";
    std::printf("##duel name=ilp_fabric gt=%.1f host=%.1f ratio=%.3f unit=MOPS win=%s note=%s\n",
                g_bench_fabric, g_bench_system, ratio, win,
                "same-host dependent chain vs four independent chains per thread");
  }

  // GEMM
  duel_line("gemm_vacc", gflops_vacc, gflops_host_scalar, "GFLOPS",
            "vacc device (AVX2+FMA on x86) vs host naive scalar ikj");
  if (gflops_host_avx2 > 0) {
    duel_line("gemm_host_avx2", gflops_host_avx2, gflops_host_scalar, "GFLOPS",
              "host AVX2+FMA same kernel vs host naive scalar (upper bound)");
    duel_line("gemm_vacc_vs_host_avx2", gflops_vacc, gflops_host_avx2, "GFLOPS",
              "vacc vs host AVX2+FMA (includes VM overhead)");
  }

  // SHA-256
  duel_line("sha256_vacc", mibps_vacc_sha, mibps_host_sha, "MiB/s",
            "vacc device vs host scalar SHA-256 (same algorithm)");

  // AES
  duel_line("aes128_vacc", gibps_vacc_aes, 0.0, "GiB/s",
            "vacc device AES-128-ECB (no host scalar baseline measured)");

  // DMA
  duel_line("dma_vacc", gibps_vacc_dma, gibps_host_memcpy, "GiB/s",
            "vacc DMA (RAM->VRAM via bounce buffer) vs host memcpy");

  // Vacc cycles accounting
  std::printf("##duel name=vacc_gemm_cycles gt=%llu unit=CYCLES note=%s\n",
              (unsigned long long)vacc_cycles,
              "GEMM last_cycles_ reports m*k*n MACs");

  std::printf("\n=== END DUEL ===\n");
  return 0;
}

}  // namespace

namespace {
bool read_bytes(const std::string& path, std::vector<gt::hyper::u8>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return !out.empty();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 1;
  }
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--help") == 0) {
      usage();
      return 0;
    }
  }
  // The native GUI runs this against the same host while the real Pop!_OS
  // guest is running.  No guest image is loaded: this is a wall-clock
  // measurement of the two execution paths, not a fabric projection.
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) {
      print_fabric_bench();
      return 0;
    }
    if (std::strcmp(argv[i], "--gpu-demo") == 0) {
      const char* ppm = "gpu_demo.ppm";
      if (i + 1 < argc && argv[i + 1][0] != '-') ppm = argv[i + 1];
      return gpu_demo(ppm);
    }
    if (std::strcmp(argv[i], "--vacc-demo") == 0) {
      return vacc_demo();
    }
    if (std::strcmp(argv[i], "--duel") == 0) {
      return duel_bench();
    }
  }

  gt::hyper::VmConfig cfg;
  gt::hyper::u64 steps = 1000000;
  bool dump = false;
  bool efi = false;
  bool trace = false;
  bool itrace = false;
  bool live = false;
  bool ram_stats = false;
  std::string live_console;
  std::string live_status;
  std::string live_framebuffer;
  gt::hyper::u64 peek = 0;
  bool peek_set = false;
  bool break_set = false;
  std::vector<gt::hyper::u64> break_rips;
  std::vector<gt::hyper::u64> break_rips_skip;
  std::vector<gt::hyper::u64> break_log_rips;
  struct DumpRange {
    gt::hyper::u64 addr = 0;
    gt::hyper::u64 len = 0;
    std::string file;
  };
  std::vector<DumpRange> dump_ranges;
  bool watch_set = false;
  gt::hyper::u64 watch_va = 0;
  gt::hyper::u64 vm_skip = 0;
  std::string disk_path;
  std::string image_path;
  std::string efi_options;
  gt::hyper::u64 disk_off = 0, disk_size = 0;
  bool disk_set = false;
  const std::string image = argv[1];

  for (int i = 2; i < argc; ++i) {
    const char* arg = argv[i];
    if (std::strcmp(arg, "--dump") == 0) {
      dump = true;
      continue;
    }
    if (std::strcmp(arg, "--efi") == 0) {
      efi = true;
      continue;
    }
    if (std::strcmp(arg, "--trace") == 0) {
      trace = true;
      continue;
    }
    if (std::strcmp(arg, "--live") == 0) {
      live = true;
      continue;
    }
    if (std::strcmp(arg, "--live-console") == 0 ||
        std::strcmp(arg, "--live-status") == 0 ||
        std::strcmp(arg, "--live-framebuffer") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", arg);
        return 1;
      }
      if (arg[7] == 'c') live_console = argv[++i];
      else if (arg[7] == 's') live_status = argv[++i];
      else live_framebuffer = argv[++i];
      continue;
    }
    if (std::strcmp(arg, "--watch") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for --watch\n");
        return 1;
      }
      const char* spec = argv[++i];
      const char* colon = std::strchr(spec, ':');
      std::string addr_s = spec;
      gt::hyper::u64 skip = 0;
      if (colon) {
        addr_s = std::string(spec, colon - spec);
        if (!parse_u64(colon + 1, skip)) {
          std::fprintf(stderr, "bad --watch skip count: %s\n", spec);
          return 1;
        }
      }
      if (!parse_u64(addr_s.c_str(), watch_va)) {
        std::fprintf(stderr, "bad --watch address: %s\n", spec);
        return 1;
      }
      vm_skip = skip;
      watch_set = true;
      continue;
    }
    if (std::strcmp(arg, "--dump-range") == 0) {
      if (i + 2 >= argc) {
        std::fprintf(stderr, "missing value for --dump-range\n");
        return 1;
      }
      DumpRange dr;
      if (!parse_u64(argv[++i], dr.addr) || !parse_u64(argv[++i], dr.len)) {
        std::fprintf(stderr, "bad --dump-range value: %s %s\n", argv[i - 1], argv[i]);
        return 1;
      }
      if (i + 1 < argc && argv[i + 1][0] != '-') dr.file = argv[++i];
      else dr.file = "guest_dump.bin";
      dump_ranges.push_back(std::move(dr));
      continue;
    }
    if (std::strcmp(arg, "--itrace") == 0) {
      itrace = true;
      continue;
    }
    if (std::strcmp(arg, "--ram-stats") == 0) {
      ram_stats = true;
      continue;
    }
    if (std::strcmp(arg, "--ram-compress") == 0) {
      cfg.ram_compression = true;
      continue;
    }
    if (std::strcmp(arg, "--ram-dedup") == 0) {
      cfg.ram_dedup = true;
      continue;
    }
    if (std::strcmp(arg, "--timing-model") == 0) {
      cfg.timing_model = true;
      continue;
    }
    if (std::strcmp(arg, "--break") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for --break\n");
        return 1;
      }
      // Syntax: --break ADDR[:SKIP] — stop before executing ADDR, after
      // SKIP warm-up hits of that same address have been seen (default 0).
      const char* spec = argv[++i];
      const char* colon = std::strchr(spec, ':');
      std::string addr_s = spec;
      gt::hyper::u64 skip = 0;
      if (colon) {
        addr_s = std::string(spec, colon - spec);
        if (!parse_u64(colon + 1, skip)) {
          std::fprintf(stderr, "bad --break skip count: %s\n", spec);
          return 1;
        }
      }
      gt::hyper::u64 addr = 0;
      if (!parse_u64(addr_s.c_str(), addr)) {
        std::fprintf(stderr, "bad --break address: %s\n", spec);
        return 1;
      }
      break_rips.push_back(addr);
      break_rips_skip.push_back(skip);
      break_set = true;
      continue;
    }
    if (std::strcmp(arg, "--break-log") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for --break-log\n");
        return 1;
      }
      gt::hyper::u64 addr = 0;
      if (!parse_u64(argv[++i], addr)) {
        std::fprintf(stderr, "bad --break-log address: %s\n", argv[i]);
        return 1;
      }
      break_log_rips.push_back(addr);
      continue;
    }
    if (std::strcmp(arg, "--disk") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for --disk\n");
        return 1;
      }
      if (!parse_disk_spec(argv[++i], disk_path, disk_off, disk_size)) {
        std::fprintf(stderr, "bad --disk spec: %s (want <path>[@<off>][:<size>])\n",
                     argv[i]);
        return 1;
      }
      disk_set = true;
      continue;
    }
    if (std::strcmp(arg, "--image-path") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for --image-path\n");
        return 1;
      }
      image_path = argv[++i];
      continue;
    }
    if (std::strcmp(arg, "--efi-options") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for --efi-options\n");
        return 1;
      }
      efi_options = argv[++i];
      continue;
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "missing value for %s\n", arg);
      return 1;
    }
    const char* value = argv[++i];
    if (std::strcmp(arg, "--isa") == 0) {
      if (!parse_isa(value, cfg.isa)) {
        std::fprintf(stderr, "unknown ISA: %s\n", value);
        return 1;
      }
    } else if (std::strcmp(arg, "--abi") == 0) {
      if (!parse_abi(value, cfg.abi)) {
        std::fprintf(stderr, "unknown ABI: %s\n", value);
        return 1;
      }
    } else if (std::strcmp(arg, "--entry") == 0) {
      if (!parse_u64(value, cfg.entry)) {
        std::fprintf(stderr, "bad entry address: %s\n", value);
        return 1;
      }
    } else if (std::strcmp(arg, "--ram") == 0) {
      if (!parse_u64(value, cfg.ram_bytes) || cfg.ram_bytes < 4096) {
        std::fprintf(stderr, "bad RAM size: %s\n", value);
        return 1;
      }
    } else if (std::strcmp(arg, "--steps") == 0) {
      if (!parse_u64(value, steps)) {
        std::fprintf(stderr, "bad step budget: %s\n", value);
        return 1;
      }
    } else if (std::strcmp(arg, "--peek") == 0) {
      if (!parse_u64(value, peek)) {
        std::fprintf(stderr, "bad peek address: %s\n", value);
        return 1;
      }
      peek_set = true;
    } else {
      std::fprintf(stderr, "unknown option: %s\n", arg);
      return 1;
    }
  }

  if (efi) {
    cfg.isa = gt::hyper::Isa::X86_64;  // EFI apps are x86-64 on this media
    if (cfg.ram_bytes < (64ull << 20)) cfg.ram_bytes = 64ull << 20;  // headroom
  }
  gt::hyper::Vm vm(cfg);
  vm.set_instruction_trace(itrace);
  for (std::size_t i = 0; i < break_rips.size(); ++i) vm.add_break_rip(break_rips[i], break_rips_skip[i]);
  for (std::size_t i = 0; i < break_log_rips.size(); ++i) vm.add_break_log(break_log_rips[i]);
  if (watch_set) {
    vm.mmu().set_watch_write(watch_va);
    if (vm_skip) vm.mmu().set_watch_skip(vm_skip);
  }
  gt::hyper::VmRunResult r;
  if (efi) {
    // Load and execute a real PE/COFF EFI application through the firmware:
    // relocate it into RAM, install the spec-correct BootServices/RuntimeServices
    // dispatch tables, enter IA32e, then run.  This exercises genuine x86-64
    // machine code from the Pop!_OS stick, not a canned banner.
    std::vector<gt::hyper::u8> file;
    if (!read_bytes(image, file)) {
      std::fprintf(stderr, "cannot read EFI image at %s\n", image.c_str());
      return 1;
    }
    // Attach the host-file disk window before the load so the firmware
    // publishes BlockIo / LoadedImage / DevicePath handles at entry.
    if (disk_set) {
      if (!vm.firmware().attach_disk(disk_path, disk_off, disk_size)) {
        std::fprintf(stderr, "cannot attach disk window %s@%llu:%llu\n",
                    disk_path.c_str(), (unsigned long long)disk_off,
                    (unsigned long long)disk_size);
        return 1;
      }
      std::printf("disk: %s @%s +%s = %llu sectors (BlockIo-backed)\n",
                  disk_path.c_str(), gt::hyper::hex64(disk_off).c_str(),
                  gt::hyper::hex64(vm.firmware().disk_size_bytes()).c_str(),
                  (unsigned long long)vm.firmware().disk_sectors());
    }
    if (!image_path.empty()) vm.firmware().set_image_name(image_path);
    if (!efi_options.empty()) vm.firmware().set_load_options(efi_options);
    if (!vm.load_real_efi_app(file)) {
      std::fprintf(stderr, "EFI loader rejected %s (not a PE32+/AMD64 image?)\n",
                   image.c_str());
      return 1;
    }
    std::printf("efi: load_base=%s entry=%s handle=%s system_table=%s bs=%s\n",
                gt::hyper::hex64(vm.firmware().load_base()).c_str(),
                gt::hyper::hex64(vm.entry()).c_str(),
                gt::hyper::hex64(vm.firmware().image_handle()).c_str(),
                gt::hyper::hex64(vm.firmware().system_table()).c_str(),
                gt::hyper::hex64(vm.firmware().boot_services()).c_str());
    vm.boot();
    r = run_guest(vm, steps, live, live_console, live_status, live_framebuffer);
  } else {
    if (!vm.load_file(image)) {
      std::fprintf(stderr, "cannot load image at %s: %s\n",
                   gt::hyper::hex64(vm.entry()).c_str(), image.c_str());
      return 1;
    }
    vm.boot();
    r = run_guest(vm, steps, live, live_console, live_status, live_framebuffer);
  }

  if (!r.console.empty()) {
    std::fwrite(r.console.data(), 1, r.console.size(), stdout);
    std::fflush(stdout);
  }

  // Any text the EFI image wrote through ConOut->OutputString.
  const std::string& efi_console = vm.firmware().efi_console();
  if (!efi_console.empty()) {
    std::printf("\n--- EFI ConOut output (%zu chars) ---\n%s\n",
                efi_console.size(), efi_console.c_str());
  }

  if (ram_stats) {
    const auto& mm = vm.mmu();
    std::printf("ram-stats: guest=%.1f MiB host_committed=%.1f MiB "
                "resident_pages=%llu compressed_pages=%llu shared_pages=%llu "
                "store_unique=%llu (overcommit x%.1f)\n",
                (double)mm.ram_size() / (1024.0 * 1024.0),
                (double)mm.committed_bytes() / (1024.0 * 1024.0),
                (unsigned long long)mm.resident_pages(),
                (unsigned long long)mm.compressed_pages(),
                (unsigned long long)mm.shared_pages(),
                (unsigned long long)gt::hyper::Mmu::page_store().unique_pages(),
                mm.ram_size() ? (double)mm.ram_size() /
                                    (double)(mm.committed_bytes() ? mm.committed_bytes() : 1)
                              : 0.0);
  }

  if (cfg.timing_model) {
    const auto t = vm.timing_stats();
    std::printf("timing-model: sim_cycles=%llu l1_hits=%llu l1_misses=%llu "
                "instructions=%llu ipc=%.3f\n",
                (unsigned long long)t.sim_cycles,
                (unsigned long long)t.l1_hits,
                (unsigned long long)t.l1_misses,
                (unsigned long long)t.instructions,
                t.ipc);
  }

  if (trace && vm.firmware().real_mode()) {
    const auto& calls = vm.firmware().efi_trace();
    std::printf("\n--- EFI boot-service trace (%zu calls) ---\n", calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
      const auto& c = calls[i];
      std::printf("  #%3zu %-32s sel=%s -> %s (rcx=%s rdx=%s r8=%s r9=%s status=%s",
                  i + 1,
                  gt::hyper::EfiFirmware::efi_service_name(c.selector),
                  gt::hyper::hex64(c.selector).c_str(),
                  c.status == 0 ? "EFI_SUCCESS" : "EFI_ERROR",
                  gt::hyper::hex64(c.a0).c_str(), gt::hyper::hex64(c.a1).c_str(),
                  gt::hyper::hex64(c.a2).c_str(), gt::hyper::hex64(c.a3).c_str(),
                  gt::hyper::hex64(c.status).c_str());
      if (c.glo || c.ghi)
        std::printf(" guid=%016llx%016llx", (unsigned long long)c.ghi,
                    (unsigned long long)c.glo);
      std::printf(")\n");
    }
  }

  // On a halt in EFI mode, show the faulting instruction bytes so the gap in
  // the decoder is concrete and diagnosable rather than an opaque trap code.
  if (efi && !r.exited) {
    const gt::hyper::u64 pc = vm.cpu_state().pc;
    gt::hyper::u8 bytes[16] = {};
    vm.mmu().read(pc, bytes, sizeof bytes);
    std::printf("halt at pc=%s bytes:", gt::hyper::hex64(pc).c_str());
    for (int i = 0; i < 16; ++i) std::printf(" %02x", bytes[i]);
    std::printf("\n");
  }

  // Last executed instructions (real control flow), most recent last.
  if (itrace) {
    const auto tr = vm.itrace();
    std::printf("\n--- instruction trace (last %zu) ---\n", tr.size());
    for (std::size_t i = 0; i < tr.size(); ++i) {
      std::printf("  pc=%s rax=%s rbx=%s rdx=%s rsp=%s  bytes:",
                  gt::hyper::hex64(tr[i].pc).c_str(),
                  gt::hyper::hex64(tr[i].rax).c_str(),
                  gt::hyper::hex64(tr[i].rbx).c_str(),
                  gt::hyper::hex64(tr[i].rdx).c_str(),
                  gt::hyper::hex64(tr[i].rsp).c_str());
      for (int k = 0; k < 10; ++k) std::printf(" %02x", tr[i].bytes[k]);
      std::printf("\n");
    }
  }

  if (peek_set) {
    gt::hyper::u8 buf[128] = {};
    const bool ok = vm.mmu().read(peek & ~0xFull, buf,
                                  sizeof buf);  // paging: whole 128B run
    std::printf("\n--- guest memory @%s ---\n", gt::hyper::hex64(peek).c_str());
    for (int i = 0; i < 128; i += 8)
      std::printf("  %s: %02x %02x %02x %02x %02x %02x %02x %02x\n",
                  ok ? gt::hyper::hex64((peek & ~0xFull) + i).c_str() : "??",
                  buf[i], buf[i + 1], buf[i + 2], buf[i + 3],
                  buf[i + 4], buf[i + 5], buf[i + 6], buf[i + 7]);
  }

  std::printf(
      "isa=%s abi=%s entry=%s steps=%llu exited=%d halted=%d exit_code=%lld "
      "last_trap=%s\n",
      gt::hyper::isa_name(cfg.isa), gt::hyper::abi_name(cfg.abi),
      gt::hyper::hex64(vm.entry()).c_str(), (unsigned long long)r.steps,
      r.exited ? 1 : 0, r.halted ? 1 : 0, (long long)r.exit_code,
      gt::hyper::trap_name(r.last_trap));

  if (dump) {
    const gt::hyper::CpuState& st = vm.cpu_state();
    for (int i = 0; i < 32; ++i) {
      std::printf("x%02d=%s%s", i, gt::hyper::hex64(st.regs[i]).c_str(),
                  (i % 4 == 3) ? "\n" : " ");
    }
    std::printf("pc=%s flags=%s\n", gt::hyper::hex64(st.pc).c_str(),
                gt::hyper::hex64(st.csr[0]).c_str());
  }

  for (const auto& dr : dump_ranges) {
    std::ofstream out(dr.file, std::ios::binary | std::ios::trunc);
    if (!out) {
      std::fprintf(stderr, "cannot open dump file %s\n", dr.file.c_str());
      return 1;
    }
    constexpr gt::hyper::u64 kChunk = 1ull << 20;
    gt::hyper::u64 remaining = dr.len;
    gt::hyper::u64 addr = dr.addr;
    std::vector<gt::hyper::u8> chunk((std::size_t)std::min<gt::hyper::u64>(kChunk, remaining));
    while (remaining > 0) {
      const std::size_t take = (std::size_t)std::min<gt::hyper::u64>(remaining, kChunk);
      if (!vm.mmu().read(addr, chunk.data(), take)) {
        std::fprintf(stderr, "guest memory read failed at %s (+%llu bytes into dump)\n",
                     gt::hyper::hex64(addr).c_str(),
                     (unsigned long long)(dr.len - remaining));
        break;
      }
      out.write((const char*)chunk.data(), (std::streamsize)take);
      addr += take;
      remaining -= take;
    }
    std::printf("dumped %llu of %llu guest bytes from %s to %s\n",
                (unsigned long long)(dr.len - remaining),
                (unsigned long long)dr.len, gt::hyper::hex64(dr.addr).c_str(),
                dr.file.c_str());
  }

  if (watch_set) {
    std::printf("watch %s: %s\n", gt::hyper::hex64(watch_va).c_str(),
                vm.mmu().watch_write_hit() ? "guest wrote the byte" : "no guest write to the byte");
  }
  if (!break_log_rips.empty()) {
    const auto& log = vm.break_log();
    std::printf("\n--- break-log (%zu hits) ---\n", log.size());
    for (std::size_t i = 0; i < log.size(); ++i) {
      const auto& e = log[i];
      std::printf("#%04zu rip=%s rax=%s rcx=%s rdx=%s rbx=%s rsp=%s rbp=%s "
                  "rsi=%s rdi=%s r8=%s r9=%s r10=%s r11=%s r12=%s r13=%s "
                  "r14=%s r15=%s flags=%s\n",
                  i, gt::hyper::hex64(e.rip).c_str(),
                  gt::hyper::hex64(e.regs[0]).c_str(), gt::hyper::hex64(e.regs[1]).c_str(),
                  gt::hyper::hex64(e.regs[2]).c_str(), gt::hyper::hex64(e.regs[3]).c_str(),
                  gt::hyper::hex64(e.regs[4]).c_str(), gt::hyper::hex64(e.regs[5]).c_str(),
                  gt::hyper::hex64(e.regs[6]).c_str(), gt::hyper::hex64(e.regs[7]).c_str(),
                  gt::hyper::hex64(e.regs[8]).c_str(), gt::hyper::hex64(e.regs[9]).c_str(),
                  gt::hyper::hex64(e.regs[10]).c_str(), gt::hyper::hex64(e.regs[11]).c_str(),
                  gt::hyper::hex64(e.regs[12]).c_str(), gt::hyper::hex64(e.regs[13]).c_str(),
                  gt::hyper::hex64(e.regs[14]).c_str(), gt::hyper::hex64(e.regs[15]).c_str(),
                  gt::hyper::hex64(e.rflags).c_str());
    }
  }
  if (break_set) {
    const auto& hits = vm.break_hits();
    for (std::size_t i = 0; i < hits.size(); ++i)
      std::printf("breakpoint %s hits=%llu%s\n",
                  gt::hyper::hex64(break_rips[i]).c_str(),
                  (unsigned long long)hits[i],
                  (hits[i] && !vm.break_hit()) ? "" : " (stopped)");
  }
  const bool stopped = (break_set && vm.break_hit()) || (watch_set && vm.break_hit());
  if (stopped) {
    const gt::hyper::CpuState& st = vm.cpu_state();
    std::printf("\n--- %s at RIP=%s (guest stopped before executing it) ---\n",
                watch_set ? "watch-write" : "breakpoint",
                gt::hyper::hex64(vm.break_hit_rip()).c_str());
    static const char* names[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp",
                                    "rsi", "rdi", "r8",  "r9",  "r10", "r11",
                                    "r12", "r13", "r14", "r15"};
    const int xorder[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    for (int i = 0; i < 16; ++i)
      std::printf("%s=%s%s", names[xorder[i]],
                  gt::hyper::hex64(st.regs[xorder[i]]).c_str(),
                  (i % 4 == 3) ? "\n" : " ");
    std::printf("\nrflags=%s\n", gt::hyper::hex64(st.csr[0]).c_str());
  }

  if (r.exited) return (int)(r.exit_code & 0xFF);
  return r.halted ? 0 : 2;
}
