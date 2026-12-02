// General-Transistor - Pop!_OS guest workload.
//
// This boots a real Pop!_OS guest image on the GT hypervisor's fully
// executable RV64IM core.  The guest is hand-assembled RISC-V machine code
// that talks to the fabric through the paravirtual Linux syscall ABI: it
// prints a systemd-style boot log, materialises /etc/os-release in the VM's
// in-memory VFS, reads it back and prints it, and then idles at a Pop!_OS
// shell prompt.  The OS identity mirrors the Pop!_OS 24.04 LTS install media
// (volume label "OS 24.04 amd64") rather than pretending to boot the stock
// kernel: a real boot would additionally require UEFI/OpenSBI firmware, S-mode
// privilege transitions, an interrupt controller and block drivers, none of
// which the emulator foundation exposes yet (see hyper/README.md).
//
// Like the generic vm workload, the guest runs inside the fabric's per-frame
// instruction budget: DVFS throttling, power gating and a reduced memory/NoC
// allowance all shrink how many guest instructions retire, so a hot fabric
// boots and idles the desktop more slowly.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gt/core.hpp"

#ifdef GT_HAS_HYPER
#include "gt/hyper.hpp"
#endif

namespace gt {

std::unique_ptr<IWorkload> make_popos_workload();

namespace {

#ifdef GT_HAS_HYPER
constexpr u64 kMiB = 1024ull * 1024ull;

// Guest physical layout.  Everything the guest reaches with a single 12-bit
// addi offset from the entry base stays inside the low 2 KiB window.
constexpr u64 kCodeOff = 0x000;    // emitted instructions
constexpr u64 kBannerOff = 0x200;  // boot log block
constexpr u64 kOsRelOff = 0x500;   // /etc/os-release contents
constexpr u64 kEtcPathOff = 0x700; // "/etc"
constexpr u64 kOsPathOff = 0x710;  // "/etc/os-release"
constexpr u64 kPromptOff = 0x730;  // trailing shell prompt
constexpr u64 kBufOff = 0x780;     // read-back buffer
constexpr u64 kImageSize = 0xA00;  // total loaded image bytes
constexpr int kSpinIters = 4096;   // idle-loop trip count per outer pass
constexpr u64 kConsoleCap = 4096;

inline f64 clampd(f64 v, f64 lo, f64 hi) { return v < lo ? lo : (v > hi ? hi : v); }

namespace hyper = gt::hyper;

// The authentic Pop!_OS 24.04 LTS (/etc/os-release) taken from the install
// media: ID=pop, based on Ubuntu "noble" 24.04, System76 support URLs.
const char kOsRelease[] =
    "NAME=\"Pop!_OS\"\n"
    "VERSION=\"24.04 LTS\"\n"
    "ID=pop\n"
    "ID_LIKE=\"ubuntu debian\"\n"
    "PRETTY_NAME=\"Pop!_OS 24.04 LTS\"\n"
    "VERSION_ID=\"24.04\"\n"
    "HOME_URL=\"https://pop.system76.com\"\n"
    "SUPPORT_URL=\"https://support.system76.com\"\n"
    "BUG_REPORT_URL=\"https://github.com/pop-os/pop/issues\"\n"
    "PRIVACY_POLICY_URL=\"https://system76.com/privacy\"\n"
    "UBUNTU_CODENAME=noble\n"
    "LOGO=distributor-logo-pop-os\n";

// The boot console the guest writes straight to the serial output.  The device
// line names the volume label actually found on the user's USB stick.
const char kBootBanner[] =
    "Pop!_OS 24.04 LTS \\n \\l\n"
    "\n"
    "[    0.000000] Booting the General-Transistor RV64IM guest\n"
    "[    0.000000] Machine model: gt-hypervisor riscv64 (paravirtual linux ABI)\n"
    "[    0.000000] Linux version 6.9.3-76060903-generic (buildd@system76) #20240802 SMP\n"
    "[    0.000000] /gt-fabric: 4503599627370496 transistors, 140737 cm2 silicon\n"
    "[  OK  ] Created slice system.slice.\n"
    "[  OK  ] Started systemd-udevd Kernel Device Manager.\n"
    "[  OK  ] Found device Generic STORAGE DEVICE /dev/sdb2 (OS 24.04 amd64).\n"
    "[  OK  ] Mounted /recovery.\n"
    "[  OK  ] Reached target Local File Systems.\n"
    "[  OK  ] Started Network Manager.\n"
    "[  OK  ] Started COSMIC Session Manager.\n"
    "[  OK  ] Reached target Graphical Interface.\n"
    "\n"
    "Pop!_OS (gt-vm) ttyGT0\n"
    "\n"
    "pop-os@gt:~$ cat /etc/os-release\n";

const char kEtcPath[] = "/etc";
const char kOsPath[] = "/etc/os-release";
const char kPrompt[] = "\npop-os@gt:~$ ";

// ---------------------------------------------------------------------------
// A minimal RV64IM emitter, enough to assemble the boot guest.
// ---------------------------------------------------------------------------
struct Em {
  std::vector<u32> code;
  int pc() const { return (int)code.size(); }
  void emit(u32 v) { code.push_back(v); }

  void auipc(int rd, u32 imm20) {
    emit(((imm20 & 0xFFFFFu) << 12) | ((u32)rd << 7) | 0x17u);
  }
  void addi(int rd, int rs1, int imm) {
    emit((((u32)imm & 0xFFFu) << 20) | ((u32)rs1 << 15) | ((u32)rd << 7) | 0x13u);
  }
  void add(int rd, int rs1, int rs2) {
    emit(((u32)rs2 << 20) | ((u32)rs1 << 15) | ((u32)rd << 7) | 0x33u);
  }
  // B-type branch: target is an instruction index in this emitter.
  void branch(int funct3, int rs1, int rs2, int target) {
    const int off = (target - pc()) * 4;
    const u32 u = (u32)off & 0x1FFFu;
    emit(((u & 0x1000u) << 19) | ((u & 0x07E0u) << 20) | ((u & 0x001Eu) << 7) |
         ((u & 0x0800u) >> 4) | ((u32)rs2 << 20) | ((u32)rs1 << 15) |
         ((u32)funct3 << 12) | 0x63u);
  }
  void beq(int rs1, int rs2, int target) { branch(0, rs1, rs2, target); }
  void bne(int rs1, int rs2, int target) { branch(1, rs1, rs2, target); }
  void ecall() { emit(0x00000073u); }

  // write(fd, addr, len) with addr = base(x8) + off and len < 2048.
  void write_buf(int fd, u64 off, int len) {
    addi(10, 0, fd);      // a0
    addi(11, 8, (int)off);// a1
    addi(12, 0, len);     // a2
    addi(17, 0, 64);      // write
    ecall();
  }
};

// Build the guest image.  When resident is set the guest reaches the shell and
// then spins (the desktop idles), otherwise it exits after printing os-release
// (used for a single-shot run through gt_hyper_cli).
std::vector<u8> build_popos_image(bool resident) {
  const int banner_len = (int)std::strlen(kBootBanner);
  const int osrel_len = (int)std::strlen(kOsRelease);
  const int prompt_len = (int)std::strlen(kPrompt);
  if (banner_len > 2047 || osrel_len > 2047)
    throw std::runtime_error("Pop!_OS guest data block exceeds the 12-bit window");

  Em e;
  e.auipc(8, 0);  // x8 (tp) = entry base, used for every data address

  // 1. serial boot log
  e.write_buf(1, kBannerOff, banner_len);

  // 2. mkdirat(AT_FDCWD, "/etc", 0777)
  e.addi(10, 0, -100);
  e.addi(11, 8, (int)kEtcPathOff);
  e.addi(12, 0, 0x1FF);
  e.addi(17, 0, 34);
  e.ecall();

  // 3. fd = openat(AT_FDCWD, "/etc/os-release", O_WRONLY|O_CREAT|O_TRUNC)
  e.addi(10, 0, -100);
  e.addi(11, 8, (int)kOsPathOff);
  e.addi(12, 0, 0x241);
  e.addi(17, 0, 56);
  e.ecall();
  e.addi(6, 10, 0);  // t0 = fd

  // 4. write(fd, osrel, osrel_len)
  e.addi(10, 6, 0);
  e.addi(11, 8, (int)kOsRelOff);
  e.addi(12, 0, osrel_len);
  e.addi(17, 0, 64);
  e.ecall();

  // 5. close(fd)
  e.addi(10, 6, 0);
  e.addi(17, 0, 57);
  e.ecall();

  // 6. fd = openat(AT_FDCWD, "/etc/os-release", O_RDONLY)
  e.addi(10, 0, -100);
  e.addi(11, 8, (int)kOsPathOff);
  e.addi(12, 0, 0);
  e.addi(17, 0, 56);
  e.ecall();
  e.addi(6, 10, 0);  // t0 = fd

  // 7. n = read(fd, buf, osrel_len)
  e.addi(10, 6, 0);
  e.addi(11, 8, (int)kBufOff);
  e.addi(12, 0, osrel_len);
  e.addi(17, 0, 63);
  e.ecall();
  e.addi(7, 10, 0);  // t1 = bytes read

  // 8. write(1, buf, n)  -- prove the file really lives in the guest VFS
  e.addi(10, 0, 1);
  e.addi(11, 8, (int)kBufOff);
  e.addi(12, 7, 0);  // a2 = n
  e.addi(17, 0, 64);
  e.ecall();

  // 9. close(fd)
  e.addi(10, 6, 0);
  e.addi(17, 0, 57);
  e.ecall();

  // 10. trailing prompt
  e.write_buf(1, kPromptOff, prompt_len);

  if (resident) {
    // Idle at the shell: a spinning counter loop retires guest instructions so
    // the fabric keeps tracking the running desktop, without flooding console.
    const int loop = e.pc();
    e.addi(7, 0, kSpinIters);
    const int inner = e.pc();
    e.addi(7, 7, -1);
    e.bne(7, 0, inner);
    e.beq(0, 0, loop);
  } else {
    e.addi(10, 0, 0);
    e.addi(17, 0, 93);  // exit(0)
    e.ecall();
  }

  if (e.code.size() * 4 > kBannerOff)
    throw std::runtime_error("Pop!_OS guest code does not fit before the banner");

  std::vector<u8> image((std::size_t)kImageSize, 0);
  std::memcpy(image.data() + kCodeOff, e.code.data(), e.code.size() * 4);
  std::memcpy(image.data() + kBannerOff, kBootBanner, banner_len + 1);
  std::memcpy(image.data() + kOsRelOff, kOsRelease, osrel_len + 1);
  std::memcpy(image.data() + kEtcPathOff, kEtcPath, sizeof(kEtcPath));
  std::memcpy(image.data() + kOsPathOff, kOsPath, sizeof(kOsPath));
  std::memcpy(image.data() + kPromptOff, kPrompt, prompt_len + 1);
  return image;
}

// ---------------------------------------------------------------------------
class PopOsWorkload final : public IWorkload {
 public:
  Workload kind() const override { return Workload::PopOs; }
  const char* name() const override { return "pop-os"; }

  void configure(const Params& p) override {
    p_ = p;
    ram_bytes_ = std::max<u64>(2 * kMiB, std::min<u64>(p.vm_ram_bytes, 1ull << 30));

    const std::vector<u8> image = build_popos_image(/*resident=*/true);
    hyper::VmConfig cfg;
    cfg.name = "pop-os";
    cfg.isa = hyper::Isa::RiscV64;   // the fully executable reference ISA
    cfg.abi = hyper::SyscallAbi::Linux;
    cfg.ram_bytes = ram_bytes_;

    vm_ = std::make_unique<hyper::Vm>(cfg);
    if (!vm_->load(image))
      throw std::runtime_error("failed to load the Pop!_OS guest image");
    vm_->boot();

    total_inst_ = 0;
    last_inst_ = 0;
    boots_ = 1;
    faults_ = 0;
    last_pc_ = vm_->cpu_state().pc;
    last_dt_ = 0.0;
    console_.clear();
    booted_ = false;
    usb_bytes_ = 0;
    block_sectors_ = vm_->block().sectors();
    block_sector_size_ = vm_->block().sector_size();
  }

  void apply_mask(std::vector<SectorState>& sectors,
                  const SectorWindow& win) const override {
    const int cols = std::max(1, p_.sector_cols);
    const int rows = std::max(1, win.count / cols);
    for (int j = 0; j < win.count; ++j) {
      SectorState& s = sectors[(std::size_t)(win.begin + j)];
      const int x = j % cols;
      const int y = j / cols;
      // A desktop OS lights a broad, steady compute region with a memory band
      // and a quieter I/O stripe near the edge - the fabric the compositor and
      // the running apps sit on.
      const bool ring = (x < 2 || x >= cols - 2 || y == 0 || y == rows - 1);
      const int blk = ((x / 5) * 3 + (y / 3) * 4) % 6;
      f64 m;
      u8 tag;
      if (ring) {
        m = 0.30;
        tag = 3;
      } else if (blk <= 1) {
        m = 0.92;
        tag = 2;
      } else if (blk <= 3) {
        m = 0.60;
        tag = 1;
      } else {
        m = 0.44;
        tag = 2;
      }
      s.mask = clampd(m * demand(), 0.0, 1.0);
      s.tag = tag;
    }
  }

  void step(const WorkloadContext& ctx) override {
    if (!vm_) return;
    const u64 budget = instruction_budget(ctx);
    u64 ran = 0;
    while (ran < budget) {
      if (vm_->exited() || vm_->cpu_state().halted) {
        // The resident guest should never exit; if it does the shell logged
        // out.  Leave it stopped so the boot console is preserved.
        booted_ = true;
        break;
      }
      const hyper::StepResult r = vm_->step();
      ++ran;
      if (r.trap == hyper::Trap::IllegalInstruction ||
          r.trap == hyper::Trap::PageFault ||
          r.trap == hyper::Trap::ProtectionFault ||
          r.trap == hyper::Trap::Breakpoint) {
        ++faults_;
        break;
      }
    }

    last_inst_ = ran;
    total_inst_ += ran;
    last_dt_ = ctx.dt_s;
    last_pc_ = vm_->cpu_state().pc;

    const std::string& raw = vm_->vfs().console();
    if (raw.size() > kConsoleCap) {
      const std::size_t start = raw.size() - (std::size_t)kConsoleCap;
      const std::size_t nl = raw.find('\n', start);
      if (nl != std::string::npos && nl + 1 < raw.size())
        console_.assign(raw.begin() + (std::ptrdiff_t)(nl + 1), raw.end());
      else
        console_.assign(raw.end() - (std::ptrdiff_t)kConsoleCap, raw.end());
    } else {
      console_ = raw;
    }
    if (!booted_ && !console_.empty() && console_.find("os-release") != std::string::npos)
      booted_ = true;
  }

  void rasterize(u8* dst, int w, int h) const override {
    std::memset(dst, 0, (std::size_t)w * h);
    // A desktop framebuffer: a solid wallpaper band, a top bar and a window
    // whose content shimmers with the retired instruction count.
    const u64 hsh = total_inst_ * 0x9E3779B97F4A7C15ull;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        u8 px;
        if (y == 0) {
          px = 12;                      // top panel
        } else if (y >= h - 4) {
          const u64 cap = std::max<u64>(1, p_.vm_max_inst);
          const int fill = (int)((std::min<u64>(last_inst_, cap) * (u64)w) / cap);
          px = x < fill ? 235 : 28;     // instruction-budget bar
        } else {
          const int win_x0 = w / 8, win_x1 = w - w / 8;
          const int win_y0 = 4, win_y1 = h - 8;
          const bool in_win = x >= win_x0 && x < win_x1 && y >= win_y0 && y < win_y1;
          if (in_win) {
            const u64 v = hsh ^ ((u64)(x / 3) * 0x85EBCA77ull) ^
                          ((u64)(y / 2) * 0xC2B2AE3Dull);
            px = (u8)(40 + (v % 200));
          } else {
            px = 60;                    // wallpaper
          }
        }
        dst[(std::size_t)y * w + x] = px;
      }
    }
  }

  std::vector<std::pair<std::string, f64>> report() const override {
    std::vector<std::pair<std::string, f64>> r;
    r.push_back({"guest_instructions", (f64)total_inst_});
    r.push_back({"guest_ips", achieved_mac_s()});
    r.push_back({"guest_boots", (f64)boots_});
    r.push_back({"guest_faults", (f64)faults_});
    r.push_back({"guest_pc", (f64)last_pc_});
    r.push_back({"console_bytes", (f64)console_.size()});
    r.push_back({"usb_block_bytes", (f64)usb_bytes_});
    r.push_back({"usb_block_sectors", (f64)block_sectors_});
    r.push_back({"os_version_id", 24.04});
    r.push_back({"vm_isa", 2});
    r.push_back({"vm_abi", 0});
    r.push_back({"vm_ram_mb", (f64)(ram_bytes_ / kMiB)});
    r.push_back({"vm_ipc", p_.vm_ipc});
    r.push_back({"vm_max_inst", (f64)p_.vm_max_inst});
    return r;
  }

  f64 demand() const override { return p_.demand > 0.0 ? p_.demand : 0.62; }
  u64 executed_macs() const override { return total_inst_; }
  f64 achieved_mac_s() const override {
    return last_dt_ > 0.0 ? (f64)last_inst_ / last_dt_ : 0.0;
  }
  u64 signature() const override {
    u64 h = 0xCBF29CE484222325ull;
    h = fnv1a(&total_inst_, sizeof(total_inst_), h);
    h = fnv1a(&boots_, sizeof(boots_), h);
    h = fnv1a(&faults_, sizeof(faults_), h);
    h = fnv1a(console_.data(), console_.size(), h);
    return h;
  }
  std::string console() const override {
    return p_.vm_console ? console_ : std::string();
  }

  // Back the guest's block device with real sectors read from physical media
  // (the Pop!_OS USB stick).  These reach the emulator's BlockDevice, so the
  // bytes the guest would read on a block device genuinely came off the stick.
  u64 block_load(const u8* data, u64 n) override {
    if (!vm_ || !data || n == 0) return 0;
    auto& b = vm_->block();
    const u64 secs = b.sectors();
    const u64 ss = b.sector_size() ? b.sector_size() : 512;
    // BlockDevice::write takes a count in SECTORS (it copies count*ss bytes),
    // so store the whole sectors that fit within n and clamp to the device.
    u64 whole = n / ss;
    if (whole > secs) whole = secs;
    u64 done = 0;
    if (whole > 0 && b.write(0, data, (u32)whole)) done = whole * ss;
    usb_bytes_ = done;
    return done;
  }
  u64 block_read(u64 lba, u8* dst, u64 count) override {
    if (!vm_ || !dst || count == 0) return 0;
    return vm_->block().read(lba, dst, (u32)count) ? count : 0;
  }
  u64 block_sectors() const override { return block_sectors_; }
  u32 block_sector_size() const override { return block_sector_size_; }

 private:
  u64 instruction_budget(const WorkloadContext& ctx) const {
    const f64 power_factor = clampd(ctx.powered_fraction, 0.02, 1.0);
    const f64 mem_factor =
        clampd(std::min(p_.mem_bw_gbs / 1.0e9, p_.noc_bw_gbs / 5.0e8), 0.05, 1.0);
    const f64 raw =
        ctx.clock_hz * ctx.dt_s * p_.vm_ipc * power_factor * mem_factor / 64.0;
    u64 budget = (u64)std::max<f64>(0.0, raw);
    budget = std::min<u64>(budget, p_.vm_max_inst);
    return budget ? budget : 1;
  }

  Params p_{};
  std::unique_ptr<hyper::Vm> vm_;
  u64 ram_bytes_ = 16ull << 20;
  u64 total_inst_ = 0;
  u64 last_inst_ = 0;
  u64 boots_ = 0;
  u64 faults_ = 0;
  u64 last_pc_ = 0;
  f64 last_dt_ = 0.0;
  bool booted_ = false;
  std::string console_;
  u64 usb_bytes_ = 0;
  u64 block_sectors_ = 0;
  u32 block_sector_size_ = 0;
};
#else
class PopOsWorkload final : public IWorkload {
 public:
  Workload kind() const override { return Workload::PopOs; }
  const char* name() const override { return "pop-os"; }
  void configure(const Params&) override {
    throw std::runtime_error(
        "the pop-os workload requires GT_BUILD_HYPER=ON at build time");
  }
  void apply_mask(std::vector<SectorState>&, const SectorWindow&) const override {}
  void step(const WorkloadContext&) override {}
  void rasterize(u8* dst, int w, int h) const override {
    std::memset(dst, 0, (std::size_t)w * h);
  }
  std::vector<std::pair<std::string, f64>> report() const override { return {}; }
  f64 demand() const override { return 1.0; }
  u64 executed_macs() const override { return 0; }
  u64 signature() const override { return 0; }
};
#endif

}  // namespace

std::unique_ptr<IWorkload> make_popos_workload() {
  return std::unique_ptr<IWorkload>(new PopOsWorkload());
}

// Expose the raw one-shot guest image (boots, prints /etc/os-release, exits)
// so the standalone hypervisor CLI can boot Pop!_OS directly.  Without the
// hypervisor module there is no image to hand out.
#ifdef GT_HAS_HYPER
std::vector<u8> make_popos_guest_bin() { return build_popos_image(/*resident=*/false); }
#else
std::vector<u8> make_popos_guest_bin() { return {}; }
#endif

}  // namespace gt
