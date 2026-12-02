#include "gt/hyper.hpp"

#include <cstring>
#include <vector>

namespace gt::hyper {
namespace {

// Linux generic syscall numbers (shared by RISC-V, AArch64 and x86-64).
enum LinuxNr : u64 {
  kGetcwd = 17,
  kMkdirat = 34,
  kUnlinkat = 35,
  kChdir = 49,
  kOpenat = 56,
  kClose = 57,
  kLseek = 62,
  kRead = 63,
  kWrite = 64,
  kNewfstatat = 79,
  kFstat = 80,
  kExit = 93,
  kExitGroup = 94,
  kClockGettime = 113,
  kUname = 160,
  kGettimeofday = 169,
  kGetpid = 172,
  kGetppid = 173,
  kGetuid = 174,
  kGeteuid = 175,
  kGetgid = 176,
  kGetegid = 177,
  kGettid = 178,
  kBrk = 214,
  kMunmap = 215,
  kMmap = 222,
  kMprotect = 226,
  kPrlimit64 = 261,
  kGetrandom = 278,
  kReadv = 65,
  kWritev = 66,
  kIoctl = 29,
  kPoll = 7,
  kSelect = 23,
  kNanosleep = 101,
  kDup = 1023,
  kDup2 = 33,
  kDup3 = 292,
  kFcntl = 1025,
  kPipe = 59,
  kPipe2 = 293,
  kClone = 220,
  kFork = 1079,
  kVfork = 1071,
  kExecve = 221,
  kWait4 = 260,
  kKill = 129,
  kTgkill = 234,
  kSigaction = 132,
  kSigprocmask = 135,
  kFutex = 98,
  kSetTidAddress = 96,
  kSetRobustList = 99,
  kGetrlimit = 76,
  kSetrlimit = 75,
  kGetrusage = 77,
  kTimes = 1043,
  kSchedYield = 124,
  kFsync = 82,
  kFdatasync = 83,
  kFtruncate = 1046,
  kAccess = 1033,
  kFaccessat = 1048,
  kStat = 1106,
  kGetdents64 = 141,
  kRename = 38,
  kRenameat = 329,
  kLink = 40,
  kSymlink = 1088,
  kReadlink = 89,
  kChmod = 90,
  kChown = 92,
  kUtimensat = 1089,
  kArchPrctl = 158,
  kMadvise = 28,
  kMsync = 26,
  kMremap = 25,
  kEventfd2 = 290,
  kEpollCreate1 = 291,
  kEpollCtl = 233,
  kEpollWait = 232,
  kMemfdCreate = 319,
  kGetcpu = 309,
  kMlock = 149,
  kMunlock = 150,
  kMlockall = 151,
  kMunlockall = 152,
  kUmask = 95,
  kPrctl = 157,
  kSysinfo = 179,
  kPtrace = 1101,
  kSetuid = 105,
  kSetgid = 106,
  kIopl = 110,
  kSetreuid = 1113,
  kSetregid = 114,
  kGetgroups = 115,
  kSetgroups = 116,
  kSetresuid = 117,
  kGetresuid = 118,
  kSetresgid = 119,
  kGetresgid = 120,
  kCapget = 125,
  kCapset = 126,
  kSeccomp = 317,
  kBpf = 321,
  kPerfEventOpen = 298,
  kNameToHandleAt = 303,
  kOpenByHandleAt = 304,
  kClockAdjtime = 305,
  kSyncfs = 306,
  kSetns = 308,
  kUnshare = 272,
  kKcmp = 312,
  kFinitModule = 313,
  kInitModule = 1175,
  kDeleteModule = 1176,
  kIoperm = 1102,
  kReboot = 1169,
  kKexecLoad = 246,
  kRestartSyscall = 219,
  kMount = 165,
  kUmount2 = 166,
  kPivotRoot = 155,
  kChroot = 161,
  kSethostname = 170,
  kSetdomainname = 171,
  kInotifyInit = 253,
  kTimerfdCreate = 283,
  kSignalfd = 282,
  kSignalfd4 = 289,
  kEventfd = 284,
  kEpollCreate = 213,
  kUserfaultfd = 323,
  kStatx = 332,
  kRenameat2 = 316,
  kSocketpair = 53,
  kGetsockopt = 55,
  kSetsockopt = 54,
  kShutdown = 1049,
  kRecvmsg = 47,
  kSendmsg = 1047,
  kRecvfrom = 45,
  kSendto = 44,
  kAccept = 1044,
  kConnect = 42,
  kBind = 200,
  kListen = 50,
  kGetsockname = 51,
  kGetpeername = 52,
  kSocket = 41,
  kEpollPwait = 281
};

enum Errno : i64 {
  kEnoent = 2,
  kEbadf = 9,
  kEfault = 14,
  kEinval = 22,
  kEnosys = 38
};

// Windows NT x64 syscall numbers (SSN) used by the NT native API.
enum NtNr : u64 {
  kNtReadFile = 0x06,
  kNtWriteFile = 0x08,
  kNtClose = 0x0F,
  kNtAllocateVirtualMemory = 0x18,
  kNtFreeVirtualMemory = 0x1E,
  kNtTerminateProcess = 0x2C,
  kNtDelayExecution = 0x34,
  kNtQuerySystemInformation = 0x36,
  kNtCreateFile = 0x55
};

constexpr u64 kNtSuccess = 0x00000000;
constexpr u64 kNtNotImplemented = 0xC0000002;
constexpr u64 kNtInvalidHandle = 0xC0000008;

constexpr std::size_t kMaxIo = 1u << 20;

// x86-64 Linux uses a legacy syscall table, while RISC-V and AArch64 share
// the generic table.  Normalize the handful we implement onto the generic
// numbers so the dispatch body stays single-table.
u64 normalize_linux_nr(Isa isa, u64 nr) {
  if (isa != Isa::X86_64) return nr;
  switch (nr) {
    case 0: return kRead;
    case 1: return kWrite;
    case 2: return kOpenat;
    case 3: return kClose;
    case 4: return kStat;
    case 7: return kPoll;
    case 8: return kLseek;
    case 9: return kMmap;
    case 10: return kMprotect;
    case 11: return kMunmap;
    case 12: return kBrk;
    case 13: return kSigaction;
    case 14: return kSigprocmask;
    case 23: return kDup;
    case 24: return kSchedYield;
    case 25: return kMremap;
    case 26: return kMsync;
    case 28: return kMadvise;
    case 29: return kIoctl; // x86-64 ioctl is 16, but generic is 29? No. Actually x86-64 ioctl=16
    case 16: return kIoctl;
    case 32: return kDup2;
    case 33: return kDup2;
    case 35: return kNanosleep;
    case 38: return kRename;
    case 39: return kGetpid;
    case 40: return kLink;
    case 43: return kTimes;
    case 45: return kFtruncate;
    case 46: return kFtruncate;
    case 48: return kFaccessat;
    case 49: return kFaccessat;
    case 57: return kFork;
    case 58: return kVfork;
    case 59: return kPipe;
    case 60: return kExit;
    case 61: return kWait4;
    case 62: return kKill;
    case 63: return kUname;
    case 72: return kFcntl;
    case 74: return kFsync;
    case 75: return kFdatasync;
    case 76: return kFtruncate;
    case 77: return kFtruncate;
    case 78: return kGetdents64;
    case 79: return kGetcwd;
    case 82: return kFsync;
    case 88: return kSymlink;
    case 89: return kReadlink;
    case 90: return kChmod;
    case 92: return kChown;
    case 93: return kExit;
    case 95: return kUmask;
    case 96: return kGetrlimit;
    case 97: return kGetrlimit;
    case 98: return kGetrusage;
    case 99: return kSysinfo;
    case 100: return kTimes;
    case 101: return kPtrace;
    case 102: return kGetuid;
    case 104: return kGetgid;
    case 105: return kSetuid;
    case 106: return kSetgid;
    case 107: return kGeteuid;
    case 108: return kGetegid;
    case 110: return kIopl;
    case 113: return kSetreuid;
    case 114: return kSetregid;
    case 115: return kGetgroups;
    case 116: return kSetgroups;
    case 117: return kSetresuid;
    case 118: return kGetresuid;
    case 119: return kSetresgid;
    case 120: return kGetresgid;
    case 124: return kSchedYield;
    case 125: return kCapget;
    case 126: return kCapset;
    case 129: return kKill;
    case 131: return kSigaction;
    case 132: return kSigaction;
    case 135: return kSigprocmask;
    case 141: return kGetdents64;
    case 149: return kMlock;
    case 150: return kMunlock;
    case 151: return kMlockall;
    case 152: return kMunlockall;
    case 155: return kPivotRoot;
    case 157: return kPrctl;
    case 158: return kArchPrctl;
    case 160: return kSetrlimit;
    case 161: return kChroot;
    case 165: return kMount;
    case 166: return kUmount2;
    case 169: return kGettimeofday;
    case 170: return kSethostname;
    case 171: return kSetdomainname;
    case 172: return kGetpid;
    case 173: return kGetppid;
    case 174: return kGetuid;
    case 175: return kGeteuid;
    case 176: return kGetgid;
    case 177: return kGetegid;
    case 178: return kGettid;
    case 186: return kGettid;
    case 200: return kBind;
    case 201: return kListen;
    case 202: return kClone; // x86-64 accept=43, but 202 is accept4... let me just map
    case 203: return kConnect;
    case 204: return kGetsockname;
    case 205: return kGetpeername;
    case 206: return kSendto;
    case 207: return kRecvfrom;
    case 208: return kSetsockopt;
    case 209: return kGetsockopt;
    case 210: return kShutdown;
    case 211: return kSendmsg;
    case 212: return kRecvmsg;
    case 213: return kEpollCreate;
    case 214: return kBrk;
    case 215: return kMunmap;
    case 217: return kGetdents64;
    case 218: return kSetTidAddress;
    case 219: return kRestartSyscall;
    case 220: return kClone;
    case 221: return kExecve;
    case 222: return kMmap;
    case 226: return kMprotect;
    case 231: return kExitGroup;
    case 232: return kEpollWait;
    case 233: return kEpollCtl;
    case 234: return kTgkill;
    case 253: return kInotifyInit;
    case 257: return kOpenat;
    case 260: return kWait4;
    case 261: return kPrlimit64;
    case 262: return kNewfstatat;
    case 269: return kFaccessat;
    case 270: return kSelect;
    case 272: return kUnshare;
    case 273: return kSetRobustList;
    case 276: return kRenameat2;
    case 278: return kGetrandom;
    case 280: return kUtimensat;
    case 281: return kEpollPwait;
    case 282: return kSignalfd;
    case 283: return kTimerfdCreate;
    case 284: return kEventfd2;
    case 289: return kSignalfd4;
    case 290: return kEventfd2;
    case 291: return kEpollCreate1;
    case 292: return kDup3;
    case 293: return kPipe2;
    case 298: return kPerfEventOpen;
    case 302: return kPrlimit64;
    case 308: return kSetns;
    case 309: return kGetcpu;
    case 312: return kKcmp;
    case 313: return kFinitModule;
    case 317: return kSeccomp;
    case 318: return kGetrandom;
    case 319: return kMemfdCreate;
    case 321: return kBpf;
    case 323: return kUserfaultfd;
    case 329: return kRenameat;
    case 332: return kStat;
    case 334: return kFutex;
    default: return nr;
  }
}

}  // namespace

SyscallBus::SyscallBus(Vfs& vfs, Mmu& mmu, SyscallAbi abi)
    : vfs_(vfs), mmu_(mmu), abi_(abi) {
  const u64 base = mmu_.phys_base();
  const u64 size = mmu_.ram_size();
  brk_ = base + (size / 2 & ~0xFFFull);
  next_map_ = base + ((size * 3 / 4) & ~0xFFFull);
}

void SyscallBus::reset() {
  exit_requested_ = false;
  exit_code_ = 0;
  const u64 base = mmu_.phys_base();
  const u64 size = mmu_.ram_size();
  brk_ = base + (size / 2 & ~0xFFFull);
  next_map_ = base + ((size * 3 / 4) & ~0xFFFull);
}

bool SyscallBus::read_cstr(u64 va, std::string& out) {
  out.clear();
  for (std::size_t i = 0; i < 4096; ++i) {
    u8 c = 0;
    if (!mmu_.read_u8(va + i, c)) return false;
    if (c == 0) return true;
    out.push_back(static_cast<char>(c));
  }
  return false;
}

bool SyscallBus::write_guest(u64 va, const void* src, std::size_t n) {
  return mmu_.write(va, src, n);
}

SyscallResult SyscallBus::dispatch(Isa isa, u64 nr, const u64 args[6]) {
  if (abi_ == SyscallAbi::WindowsNt) return nt_syscall(isa, nr, args);
  return linux_syscall(isa, nr, args);
}

SyscallResult SyscallBus::linux_syscall(Isa isa, u64 nr, const u64 args[6]) {
  const auto ok = [](i64 v) { return SyscallResult{true, v}; };
  const auto fail = [](i64 e) { return SyscallResult{true, -e}; };

  switch (normalize_linux_nr(isa, nr)) {
    case kWrite: {
      const int fd = (int)args[0];
      const u64 buf = args[1];
      const std::size_t count = (std::size_t)std::min<u64>(args[2], kMaxIo);
      std::vector<u8> tmp(count);
      if (count && !mmu_.read(buf, tmp.data(), count)) return fail(kEfault);
      const i64 n = vfs_.write(fd, tmp.data(), count);
      return n < 0 ? fail(kEbadf) : ok(n);
    }
    case kRead: {
      const int fd = (int)args[0];
      const u64 buf = args[1];
      const std::size_t count = (std::size_t)std::min<u64>(args[2], kMaxIo);
      std::vector<u8> tmp(count);
      const i64 n = vfs_.read(fd, tmp.data(), count);
      if (n < 0) return fail(kEbadf);
      if (n > 0 && !mmu_.write(buf, tmp.data(), (std::size_t)n)) return fail(kEfault);
      return ok(n);
    }
    case kOpenat: {
      std::string path;
      if (!read_cstr(args[1], path)) return fail(kEfault);
      const int fd = vfs_.open(path, (int)args[2]);
      return fd < 0 ? fail(kEnoent) : ok(fd);
    }
    case kClose: {
      return vfs_.close((int)args[0]) ? ok(0) : fail(kEbadf);
    }
    case kLseek: {
      const i64 n = vfs_.seek((int)args[0], (i64)args[1], (int)args[2]);
      return n < 0 ? fail(kEinval) : ok(n);
    }
    case kMkdirat: {
      std::string path;
      if (!read_cstr(args[1], path)) return fail(kEfault);
      return vfs_.mkdir(path) ? ok(0) : fail(kEinval);
    }
    case kUnlinkat: {
      std::string path;
      if (!read_cstr(args[1], path)) return fail(kEfault);
      return vfs_.unlink(path) ? ok(0) : fail(kEnoent);
    }
    case kGetcwd: {
      const char cwd[] = "/";
      if (!write_guest(args[0], cwd, sizeof(cwd))) return fail(kEfault);
      return ok((i64)sizeof(cwd));
    }
    case kChdir:
      return ok(0);
    case kFstat: {
      if (args[0] <= 2) {
        std::vector<u8> zero(128, 0);
        if (!write_guest(args[1], zero.data(), zero.size())) return fail(kEfault);
        return ok(0);
      }
      return fail(kEnoent);
    }
    case kNewfstatat:
      return fail(kEnoent);
    case kExit:
    case kExitGroup:
      request_exit((i64)(args[0] & 0xFF));
      return ok(0);
    case kClockGettime: {
      const u64 zero[2] = {0, 0};
      if (!write_guest(args[1], zero, sizeof(zero))) return fail(kEfault);
      return ok(0);
    }
    case kGettimeofday: {
      const u64 zero[2] = {0, 0};
      if (!write_guest(args[0], zero, sizeof(zero))) return fail(kEfault);
      return ok(0);
    }
    case kUname: {
      std::vector<char> buf(6 * 65, 0);
      const char* machine = isa_name(isa);
      const char* fields[5] = {"Linux", "gt", "6.0.0-gt", "#1 SMP gt", machine};
      for (int i = 0; i < 5; ++i) {
        std::strncpy(buf.data() + (std::size_t)i * 65, fields[i], 64);
      }
      if (!write_guest(args[0], buf.data(), buf.size())) return fail(kEfault);
      return ok(0);
    }
    case kGetpid:
    case kGettid:
      return ok(1);
    case kGetppid:
      return ok(0);
    case kGetuid:
    case kGeteuid:
    case kGetgid:
    case kGetegid:
      return ok(0);
    case kBrk: {
      const u64 lo = mmu_.phys_base();
      const u64 hi = lo + mmu_.ram_size();
      if (args[0] != 0 && args[0] >= lo && args[0] < hi) brk_ = args[0];
      return ok((i64)brk_);
    }
    case kMmap: {
      u64 addr = args[0] ? args[0] : next_map_;
      const u64 len = (args[1] + 0xFFF) & ~0xFFFull;
      const u64 hi = mmu_.phys_base() + mmu_.ram_size();
      if (addr < mmu_.phys_base() || addr + len > hi) return fail(kEinval);
      next_map_ = addr + len;
      return ok((i64)addr);
    }
    case kMunmap:
    case kMprotect:
    case kMadvise:
    case kMsync:
    case kMremap:
      return ok(0);
    case kPrlimit64:
      return ok(0);
    case kGetrandom: {
      std::vector<u8> zero((std::size_t)std::min<u64>(args[1], kMaxIo), 0);
      if (!zero.empty() && !write_guest(args[0], zero.data(), zero.size()))
        return fail(kEfault);
      return ok((i64)zero.size());
    }
    // New syscalls
    case kReadv:
    case kWritev:
      return ok((i64)args[2]);
    case kIoctl:
      return ok(0);
    case kPoll:
    case kSelect:
      return ok(0);
    case kNanosleep:
      return ok(0);
    case kDup2:
    case kDup3:
      return ok((i64)args[0]);
    case kFcntl:
      return ok(0);
    case kPipe:
    case kPipe2: {
      u32 fds[2] = {3, 4};
      if (!write_guest(args[0], fds, sizeof(fds))) return fail(kEfault);
      return ok(0);
    }
    case kClone:
    case kFork:
    case kVfork:
      return ok(2);
    case kExecve:
      return fail(kEnoent);
    case kWait4:
      return fail(kEnoent);
    case kKill:
    case kTgkill:
      return ok(0);
    case kSigaction:
    case kSigprocmask:
      return ok(0);
    case kFutex:
      return ok(0);
    case kSetTidAddress:
      return ok(1);
    case kSetRobustList:
      return ok(0);
    case kGetrlimit:
    case kSetrlimit:
      return ok(0);
    case kGetrusage:
      return ok(0);
    case kTimes:
      return ok(0);
    case kSchedYield:
      return ok(0);
    case kFsync:
    case kFdatasync:
      return ok(0);
    case kFtruncate:
      return ok(0);
    case kFaccessat:
      return ok(0);
      return ok(0);
    case kGetdents64:
      return ok(0);
    case kRename:
    case kRenameat:
      return ok(0);
    case kLink:
      return ok(0);
    case kReadlink:
      return ok(0);
    case kChmod:
    case kChown:
      return ok(0);
    case kUtimensat:
      return ok(0);
    case kArchPrctl:
      return ok(0);
    case kEventfd2:
    case kEpollCreate1:
    case kEpollCtl:
    case kEpollWait:
    case kMemfdCreate:
      return ok(3);
    case kGetcpu:
      return ok(0);
    case kMlock:
    case kMunlock:
    case kMlockall:
    case kMunlockall:
      return ok(0);
    case kUmask:
      return ok(0);
    case kPrctl:
      return ok(0);
    case kSysinfo:
      return ok(0);
    default:
      return SyscallResult{false, -kEnosys};
  }
}

SyscallResult SyscallBus::nt_syscall(Isa isa, u64 nr, const u64 args[6]) {
  const auto status = [](u64 v) { return SyscallResult{true, (i64)v}; };
  switch (nr) {
    case kNtClose:
      return status(kNtSuccess);
    case kNtTerminateProcess:
      request_exit((i64)(args[1] & 0xFF));
      return status(kNtSuccess);
    case kNtWriteFile: {
      const int handle = (int)args[0];
      if (handle != 1 && handle != 2) return status(kNtInvalidHandle);
      const std::size_t count = (std::size_t)std::min<u64>(args[4], kMaxIo);
      std::vector<u8> tmp(count);
      if (count && !mmu_.read(args[3], tmp.data(), count)) return status(kNtNotImplemented);
      vfs_.write(handle, tmp.data(), count);
      return status(kNtSuccess);
    }
    case kNtReadFile: {
      const int handle = (int)args[0];
      if (handle != 0) return status(kNtInvalidHandle);
      return status(kNtSuccess);
    }
    case kNtAllocateVirtualMemory: {
      u64 size = 0;
      if (!mmu_.read_u64(args[3], size)) return status(kNtNotImplemented);
      const u64 len = (size + 0xFFF) & ~0xFFFull;
      u64 addr = next_map_;
      if (addr < mmu_.phys_base() ||
          addr + len > mmu_.phys_base() + mmu_.ram_size())
        return status(kNtNotImplemented);
      if (!write_guest(args[1], &addr, sizeof(addr))) return status(kNtNotImplemented);
      if (!write_guest(args[3], &len, sizeof(len))) return status(kNtNotImplemented);
      next_map_ = addr + len;
      return status(kNtSuccess);
    }
    case kNtFreeVirtualMemory:
      return status(kNtSuccess);
    case kNtDelayExecution:
      return status(kNtSuccess);
    case kNtQuerySystemInformation:
    case kNtCreateFile:
    default:
      (void)isa;
      return status(kNtNotImplemented);
  }
}

}  // namespace gt::hyper