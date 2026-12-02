#include "gt/system.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#include <windows.h>
#else
#include <sys/types.h>
#include <sys/utsname.h>
#include <unistd.h>
#if defined(__linux__)
#include <fstream>
#endif
#endif

namespace gt {
namespace {

constexpr u64 kMiB = 1024ull * 1024ull;

int clamp_int(long long v, int lo, int hi) {
  return (int)std::max<long long>(lo, std::min<long long>(hi, v));
}

u64 clamp_u64(u64 v, u64 lo, u64 hi) { return std::max(lo, std::min(hi, v)); }

double clamp_double(double v, double lo, double hi) {
  return std::max(lo, std::min(hi, v));
}

std::string json_escape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (char c : in) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if ((unsigned char)c >= 32 && (unsigned char)c < 127)
          out += c;
        else
          out += '?';
        break;
    }
  }
  return out;
}

#if defined(_WIN32)
std::string windows_cpu_name() {
  HKEY key = nullptr;
  char buf[256] = {};
  DWORD len = (DWORD)sizeof(buf);
  DWORD type = 0;
  if (RegOpenKeyExA(HKEY_LOCAL_MACHINE,
                    "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", 0,
                    KEY_READ, &key) == ERROR_SUCCESS) {
    if (RegQueryValueExA(key, "ProcessorNameString", nullptr, &type,
                         reinterpret_cast<LPBYTE>(buf), &len) == ERROR_SUCCESS &&
        type == REG_SZ) {
      buf[sizeof(buf) - 1] = '\0';
    }
    RegCloseKey(key);
  }
  std::string name(buf);
  while (!name.empty() && (name.back() == ' ' || name.back() == '\0'))
    name.pop_back();
  return name.empty() ? "unknown x86 cpu" : name;
}

std::string windows_arch(WORD arch) {
  switch (arch) {
    case PROCESSOR_ARCHITECTURE_AMD64: return "x86_64";
#ifdef PROCESSOR_ARCHITECTURE_ARM64
    case PROCESSOR_ARCHITECTURE_ARM64: return "aarch64";
#endif
    case PROCESSOR_ARCHITECTURE_INTEL: return "x86";
    case PROCESSOR_ARCHITECTURE_ARM: return "arm";
    default: return "unknown";
  }
}
#endif

}  // namespace

// ---------------------------------------------------------------------------
SystemSpecs probe_system() {
  SystemSpecs s;
#if defined(_WIN32)
  SYSTEM_INFO si;
  std::memset(&si, 0, sizeof(si));
  GetNativeSystemInfo(&si);
  s.logical_cores = (int)std::max<DWORD>(1, si.dwNumberOfProcessors);
  s.page_size = (u64)std::max<DWORD>(1, si.dwPageSize);
  s.arch = windows_arch(si.wProcessorArchitecture);
  s.cpu_name = windows_cpu_name();
  s.os = "windows";

  MEMORYSTATUSEX ms;
  std::memset(&ms, 0, sizeof(ms));
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    s.total_ram_bytes = (u64)ms.ullTotalPhys;
    s.available_ram_bytes = (u64)ms.ullAvailPhys;
  }

  // Walk the logical-processor topology once: count physical cores and keep
  // the largest cache reported at each level.
  DWORD bytes = 0;
  GetLogicalProcessorInformation(nullptr, &bytes);
  if (bytes > 0) {
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(
        bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION) + 1);
    if (GetLogicalProcessorInformation(info.data(), &bytes)) {
      const DWORD count = bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
      int cores = 0;
      for (DWORD i = 0; i < count; ++i) {
        const SYSTEM_LOGICAL_PROCESSOR_INFORMATION& e = info[i];
        if (e.Relationship == RelationProcessorCore) {
          ++cores;
        } else if (e.Relationship == RelationCache) {
          const u64 size = (u64)e.Cache.Size;
          switch (e.Cache.Level) {
            case 1: s.l1_cache_bytes = std::max(s.l1_cache_bytes, size); break;
            case 2: s.l2_cache_bytes = std::max(s.l2_cache_bytes, size); break;
            case 3: s.l3_cache_bytes = std::max(s.l3_cache_bytes, size); break;
            default: break;
          }
        }
      }
      s.physical_cores = cores > 0 ? cores : std::max(1, s.logical_cores / 2);
    }
  }
  if (s.physical_cores < 1)
    s.physical_cores = std::max(1, s.logical_cores / 2);
#else
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  s.logical_cores = n > 0 ? (int)n : 1;
  long page = sysconf(_SC_PAGESIZE);
  s.page_size = page > 0 ? (u64)page : 4096;
  long phys = sysconf(_SC_PHYS_PAGES);
  if (phys > 0) s.total_ram_bytes = (u64)phys * s.page_size;
  long avail = sysconf(_SC_AVPHYS_PAGES);
  if (avail > 0) s.available_ram_bytes = (u64)avail * s.page_size;
  s.physical_cores = std::max(1, s.logical_cores / 2);
  s.os = "unix";

  struct utsname un;
  if (uname(&un) == 0) {
    s.os = std::string(un.sysname) + " " + un.release;
    s.arch = un.machine;
  }

#if defined(_SC_LEVEL1_DCACHE_SIZE)
  long l1 = sysconf(_SC_LEVEL1_DCACHE_SIZE);
  if (l1 > 0) s.l1_cache_bytes = (u64)l1;
#endif
#if defined(_SC_LEVEL2_CACHE_SIZE)
  long l2 = sysconf(_SC_LEVEL2_CACHE_SIZE);
  if (l2 > 0) s.l2_cache_bytes = (u64)l2;
#endif
#if defined(_SC_LEVEL3_CACHE_SIZE)
  long l3 = sysconf(_SC_LEVEL3_CACHE_SIZE);
  if (l3 > 0) s.l3_cache_bytes = (u64)l3;
#endif

#if defined(__linux__)
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  int cores_seen = 0;
  while (std::getline(cpuinfo, line)) {
    if (s.cpu_name == "unknown" &&
        line.compare(0, 10, "model name") == 0) {
      const std::size_t colon = line.find(':');
      if (colon != std::string::npos) {
        std::string name = line.substr(colon + 1);
        while (!name.empty() && name.front() == ' ') name.erase(name.begin());
        if (!name.empty()) s.cpu_name = name;
      }
    }
    if (line.compare(0, 9, "cpu cores") == 0) {
      const std::size_t colon = line.find(':');
      if (colon != std::string::npos) {
        const int c = std::atoi(line.c_str() + colon + 1);
        if (c > cores_seen) cores_seen = c;
      }
    }
  }
  if (cores_seen > 0) s.physical_cores = cores_seen;
#endif
#endif

  s.logical_cores = std::max(1, s.logical_cores);
  s.physical_cores = std::max(1, std::min(s.physical_cores, s.logical_cores));
  if (s.available_ram_bytes == 0) s.available_ram_bytes = s.total_ram_bytes;
  if (s.available_ram_bytes > s.total_ram_bytes)
    s.available_ram_bytes = s.total_ram_bytes;
  return s;
}

// ---------------------------------------------------------------------------
AutoSpecs auto_specs(const SystemSpecs& s, AutoMode mode) {
  AutoSpecs a;
  a.mode = mode;

  const int logical = std::max(1, s.logical_cores);
  const int physical = std::max(1, std::min(s.physical_cores, logical));

  u64 base_cap = 400000;
  u64 ram_cap = 256ull << 20;
  switch (mode) {
    case AutoMode::Safe:
      a.cores = clamp_int((long long)physical * 16, 64, 4096);
      a.exact_tiles = 64;
      a.pattern_size = 64;
      ram_cap = 64ull << 20;
      a.vm_ipc = 1.0;
      base_cap = 150000;
      break;
    case AutoMode::Max:
      a.cores = clamp_int((long long)physical * 256, 1024, 65536);
      a.exact_tiles = clamp_int((long long)physical * 128, 128, 1024);
      a.pattern_size = 128;
      ram_cap = 512ull << 20;
      a.vm_ipc = 4.0;
      base_cap = 1200000;
      break;
    case AutoMode::Auto:
    default:
      a.cores = clamp_int((long long)physical * 64, 256, 16384);
      a.exact_tiles = clamp_int((long long)physical * 64, 64, 512);
      a.pattern_size = 64;
      ram_cap = 256ull << 20;
      a.vm_ipc = 2.0;
      base_cap = 400000;
      break;
  }

  // Never commit more than half of the currently free RAM to the guest, and
  // never less than the smallest useful image.
  const u64 avail = s.available_ram_bytes ? s.available_ram_bytes
                                          : s.total_ram_bytes;
  u64 ram = ram_cap;
  if (avail > 0) ram = std::min(ram, std::max(32ull << 20, avail / 2));
  a.vm_ram_bytes = clamp_u64(ram, 16ull << 20, 512ull << 20);

  // More logical cores mean the host can feed a larger guest instruction
  // budget; keep the growth bounded so a 128-thread box is not asked to run
  // millions of interpreted instructions per frame.
  const double scale = clamp_double((double)logical / 4.0, 0.5, 4.0);
  const double cap = (double)base_cap * scale;
  a.vm_max_inst = (u64)clamp_double(cap, (double)base_cap * 0.5,
                                    (double)base_cap * 4.0);

  return a;
}

AutoSpecs auto_specs(AutoMode mode) { return auto_specs(probe_system(), mode); }

const char* auto_mode_name(AutoMode mode) {
  switch (mode) {
    case AutoMode::Safe: return "safe";
    case AutoMode::Max: return "max";
    case AutoMode::Auto:
    default: return "auto";
  }
}

// ---------------------------------------------------------------------------
std::string system_json(const SystemSpecs& s) {
  std::ostringstream out;
  out << "{\"cpu\":\"" << json_escape(s.cpu_name) << "\","
      << "\"os\":\"" << json_escape(s.os) << "\","
      << "\"arch\":\"" << json_escape(s.arch) << "\","
      << "\"logical_cores\":" << s.logical_cores << ","
      << "\"physical_cores\":" << s.physical_cores << ","
      << "\"total_ram_bytes\":" << s.total_ram_bytes << ","
      << "\"available_ram_bytes\":" << s.available_ram_bytes << ","
      << "\"page_size\":" << s.page_size << ","
      << "\"l1_cache_bytes\":" << s.l1_cache_bytes << ","
      << "\"l2_cache_bytes\":" << s.l2_cache_bytes << ","
      << "\"l3_cache_bytes\":" << s.l3_cache_bytes << "}";
  return out.str();
}

std::string auto_specs_json(const AutoSpecs& a) {
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "{\"mode\":\"%s\",\"cores\":%d,\"exact_tiles\":%d,"
                "\"pattern_size\":%d,\"vm_ram_bytes\":%llu,"
                "\"vm_ipc\":%.6g,\"vm_max_inst\":%llu}",
                auto_mode_name(a.mode), a.cores, a.exact_tiles, a.pattern_size,
                (unsigned long long)a.vm_ram_bytes, a.vm_ipc,
                (unsigned long long)a.vm_max_inst);
  return buf;
}

}  // namespace gt
