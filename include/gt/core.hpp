// General-Transistor (GT) - hierarchical transistor fabric simulator
// ESS KS Life Tech - core engine definitions
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace gt {

// ---------------------------------------------------------------------------
// scalar aliases
// ---------------------------------------------------------------------------
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;

constexpr int kMajor = 1;
constexpr int kMinor = 0;
constexpr int kPatch = 0;

// ---------------------------------------------------------------------------
// virtual display geometry (the fabric's display controller framebuffer)
// ---------------------------------------------------------------------------
constexpr int kFrameW = 320;
constexpr int kFrameH = 180;

constexpr int kSectorCols = 32;
constexpr int kSectorRows = 16;
constexpr int kSectorPx = 7;  // 32 * 7 = 224 px wide, 16 * 7 = 112 px tall

// bottom band: workload viewport | live meters (52 px tall, y = 112..164)
constexpr int kViewX = 0, kViewY = 112, kViewW = 180, kViewH = 52;
constexpr int kStatusX = 180, kStatusY = 112, kStatusW = 140, kStatusH = 52;

// right band: power / temperature / clock / utilisation traces
constexpr int kWaveX = 224, kWaveY = 0, kWaveW = 96, kWaveH = 112;
constexpr int kWaveBand = 28;  // vertical pitch of one trace
constexpr int kWavePlotH = 24;

// bottom strip: thermal colour ramp used by the die map
constexpr int kRampX = 4, kRampY = 167, kRampW = kFrameW - 8, kRampH = 9;

// transistor-equivalents required per MAC lane (multiplier + adder tree +
// pipeline registers + local routing) in a 2 nm standard-cell library
constexpr f64 kTransistorsPerMac = 1200.0;

enum class Workload : int {
  Ai = 0,
  Robot = 1,
  Super = 2,
  Multi = 3,
  Pattern = 4,
  Vm = 5,
  // A real Pop!_OS guest image booted on the GT RISC-V hypervisor.  The
  // media identity is taken from the Pop!_OS 24.04 LTS install stick; the
  // guest runs on the fully-executable RV64IM core through the paravirtual
  // Linux syscall ABI and reports a serial boot console.
  PopOs = 6,
};
const char* workload_name(Workload w);

// full-system pattern kernels.  These are the simulator's own mathematical
// workloads: each one owns a real field, a real update rule and a real
// compute/memory/NoC traffic profile.
enum class PatternKind : int {
  Wave = 0,
  Diffusion = 1,
  Graph = 2,
  Tensor = 3,
  Cellular = 4,
  Fft = 5,
};

// ---------------------------------------------------------------------------
// configuration
// ---------------------------------------------------------------------------
struct Params {
  u64 total_transistors = 1ull << 52;  // 2^52 = 4.5036e15 (quadrillions)
  i32 sector_cols = kSectorCols;
  i32 sector_rows = kSectorRows;
  i32 exact_tiles = 64;     // device-physics tiles solved exactly per frame
  i32 tile_log2 = 10;       // devices per exact tile (1024)

  f64 node_nm = 2.0;
  f64 vdd = 0.70;
  f64 clock_ghz = 5.0;
  f64 temp_ambient_c = 20.0;
  f64 t_junction_max_c = 95.0;
  f64 t_throttle_c = 78.0;

  // process / device
  f64 density_mtr_mm2 = 320.0;  // transistors per mm^2 at this node
  f64 c_eff_ff = 0.50;          // switched capacitance per transistor (fF)
  f64 i_off_na = 0.18;          // subthreshold current per device @ nominal (nA)
  f64 vth0_mv = 220.0;
  f64 alpha = 1.30;             // velocity saturation exponent
  f64 ss_mv_dec = 72.0;         // subthreshold swing
  f64 tc_vt_mv_k = -0.90;       // dVth/dT

  // power / cooling
  f64 power_budget_w = 24.0e6;
  f64 cooling_w_cm2 = 160.0;
  f64 cool_delta_k = 45.0;      // delta T at rated cooling capacity
  f64 gated_leak_ratio = 0.02;  // residual leakage of a power-gated sector
  f64 utilization = 0.85;       // sustained MAC throughput per lane
  f64 demand = 0.0;             // workload demand override (0 = workload default)

  // multi-tenant scheduling: three workloads sharing one fabric
  bool multi_tenant = false;
  f64 share[3] = {0.50, 0.25, 0.25};   // requested sector share, ai/robot/super
  f64 slo[3] = {0.90, 0.90, 0.85};     // required fraction of the demanded rate

  // interconnect, lumped into the switched capacitance and critical path
  f64 wire_energy_frac = 0.35;  // wire share of the energy per switch
  f64 wire_delay_frac = 0.30;   // wire share of the gate critical path

  // power delivery network
  f64 pdn_droop_frac = 0.0003;  // Vdd droop per W/cm2 (0.06 % per W/cm2)
  f64 turbo_frac = 0.25;        // transient budget headroom (0 = no turbo)

  // soft errors and yield
  f64 qcrit_fc = 0.30;           // critical charge for an upset (fC)
  f64 neutron_flux_cm2_h = 13.0; // sea-level neutron flux per cm2 per hour
  f64 ser_sensitive_frac = 0.010; // fraction of the area that collects charge
  f64 defect_d0_cm2 = 0.25;      // Poisson defect density per cm2
  f64 chiplet_area_cm2 = 8.0;

  // chiplet topology (multi-tenant interference only)
  i32 chiplet_cols = 4;
  i32 chiplet_rows = 2;
  f64 remote_link_penalty = 0.02;  // per extra chiplet a tenant spans

  // workload
  Workload workload = Workload::Ai;
  u64 seed = 0x6C1F7EEu;
  f64 dt_sim_s = 2.5e-4;  // simulated seconds advanced per frame

  // full-system pattern simulation: the machine is a tiled compute fabric with
  // an aggregate memory system and a mesh NoC.  The pattern supplies the
  // arithmetic intensity; the system model supplies the roofline.
  i32 pattern = 0;             // PatternKind
  i32 pattern_size = 64;       // pattern domain edge (power of two for FFT)
  i32 cores = 1024;             // scheduling / latency parallelism
  f64 mem_bw_gbs = 4.0e9;       // aggregate memory bandwidth (GB/s)
  f64 noc_bw_gbs = 2.0e9;       // aggregate network bandwidth (GB/s)
  f64 mem_latency_ns = 40.0;    // memory latency
  f64 ipc = 8.0;                // MACs retired per core-cycle

  // guest VM workload: a real hypervisor guest running on the simulated
  // fabric.  The fabric's clock, power headroom and interconnect budget set
  // how many guest instructions retire per frame.
  i32 vm_isa = 2;              // 0 x86-64, 1 aarch64, 2 riscv64
  i32 vm_abi = 0;              // 0 Linux, 1 Windows NT
  u64 vm_ram_bytes = 16ull << 20;
  f64 vm_ipc = 1.0;            // guest instructions per fabric cycle (scaled)
  u64 vm_max_inst = 250000;    // hard safety cap per frame
  bool vm_console = true;      // expose the guest's serial output
};

// ---------------------------------------------------------------------------
// fabric
// ---------------------------------------------------------------------------
struct SectorState {
  u64 transistors = 0;
  f64 mask = 0.0;         // spatial workload demand 0..1
  f64 duty = 0.0;         // fraction of cycles actually clocked
  f64 temp_c = 32.0;
  f64 dyn_w = 0.0;
  f64 leak_w = 0.0;
  f64 power_w = 0.0;
  f64 area_cm2 = 0.0;
  f64 density_w_cm2 = 0.0;
  f64 vth_drift_mv = 0.0;
  f64 soft_errors = 0.0;
  f64 vdd_droop_v = 0.0;
  bool powered = false;
  bool dead = false;  // injected hard fault
  u8 tag = 0;         // 0 = gated, 1 = memory, 2 = compute, 3 = interconnect
  u8 owner = 0;       // tenant index, 255 = spare capacity
};

struct FabricState {
  std::vector<SectorState> sectors;
  u64 total = 0;
  u64 stride = 0;  // transistors per sector (power-of-two aligned)
  u64 active = 0;
  f64 switches = 0.0;
  f64 clock_hz = 0.0;
  f64 vdd_v = 0.0;
  f64 power_w = 0.0;
  f64 dyn_w = 0.0;
  f64 leak_w = 0.0;
  f64 power_cap_w = 0.0;  // cap enforced during this frame's power solve
  bool retention = false;  // leakage alone exceeded the cap: fabric is gated
  f64 area_cm2 = 0.0;
  f64 temp_min = 0.0;
  f64 temp_max = 0.0;
  f64 temp_avg = 0.0;
  f64 density_w_cm2 = 0.0;
  f64 throttle = 1.0;
  f64 aging_mv = 0.0;
  f64 yield_pct = 100.0;
  f64 wire_w = 0.0;
  f64 ir_drop_v = 0.0;
  f64 soft_errors = 0.0;
  i32 powered_sectors = 0;
  i32 spare_sectors = 0;
  i32 dead_sectors = 0;
  bool lattice_aligned = false;
  u64 lattice_remainder = 0;
};

// one evaluated tile of the exact device slice
struct SliceSample {
  i32 sector = 0;
  f64 ion_a = 0.0;
  f64 ioff_a = 0.0;
  f64 delay_s = 0.0;
  f64 vdd_v = 0.0;
  f64 drift_mv = 0.0;
};

// exact device slice (the part solved with device physics every frame)
struct DeviceSlice {
  u64 devices = 0;
  u64 evaluations = 0;
  f64 mean_ion_a = 0.0;
  f64 mean_ioff_a = 0.0;
  f64 mean_delay_s = 0.0;
  f64 worst_delay_s = 0.0;
  f64 mean_esw_j = 0.0;
  f64 mean_wire_delay_s = 0.0;
  i32 timing_failures = 0;
  i32 samples = 0;
  std::vector<SliceSample> tiles;
};

// ---------------------------------------------------------------------------
// device model
// ---------------------------------------------------------------------------
class DeviceModel {
 public:
  void configure(const Params& p);
  f64 vth(f64 drift_mv, f64 temp_c) const;
  f64 i_off(f64 drift_mv, f64 temp_c) const;
  f64 i_on(f64 drift_mv, f64 temp_c) const;
  f64 i_on(f64 drift_mv, f64 temp_c, f64 vdd) const;  // at a local rail
  f64 delay(f64 drift_mv, f64 temp_c) const;
  f64 delay(f64 drift_mv, f64 temp_c, f64 vdd) const;  // at a local rail
  f64 e_switch(f64 vdd) const;
  f64 e_switch_total(f64 vdd) const;  // gate + interconnect
  f64 wire_delay_frac() const { return wire_delay_frac_; }
  f64 wire_frac() const { return wire_frac_; }

  // reliability and manufacturability
  f64 ser_per_s(f64 area_cm2, f64 vdd) const;
  f64 yield_pct(f64 chiplet_area_cm2) const;
  f64 droop_v(f64 density_w_cm2, f64 vdd) const;

  f64 e_switch() const { return e_switch(vdd_); }
  f64 ss_decade(f64 temp_c) const;
  f64 nominal_vdd() const { return vdd_; }
  f64 c_eff() const { return c_eff_; }

 private:
  f64 vdd_ = 0.70;
  f64 c_eff_ = 0.5e-15;
  f64 i_off_ = 0.5e-9;
  f64 vth0_ = 0.220;
  f64 alpha_ = 1.30;
  f64 ss_ = 0.072;
  f64 tc_vt_ = -0.0009;
  f64 i_on_ref_ = 2.0e-5;
  f64 wire_frac_ = 0.35;
  f64 wire_delay_frac_ = 0.30;
  f64 qcrit_ = 0.30e-15;
  f64 flux_h_ = 13.0;
  f64 ser_frac_ = 0.010;
  f64 d0_ = 0.25;
  f64 droop_frac_ = 0.0006;
};

// ---------------------------------------------------------------------------
// workload interface
// ---------------------------------------------------------------------------
struct WorkloadContext {
  f64 dt_s = 0.0;
  f64 clock_hz = 0.0;
  f64 ops_capacity = 0.0;      // MACs the powered fabric could retire this frame
  f64 powered_fraction = 1.0;  // fraction of the tenant's sectors that are on
  u64 frame = 0;
};

// the contiguous slice of the die a tenant owns; a workload paints its own
// spatial profile inside this window, never outside it
struct SectorWindow {
  int begin = 0;
  int count = 0;
};

class IWorkload {
 public:
  virtual ~IWorkload() = default;
  virtual Workload kind() const = 0;
  virtual const char* name() const = 0;
  virtual void configure(const Params& p) = 0;
  virtual void apply_mask(std::vector<SectorState>& sectors,
                          const SectorWindow& win) const = 0;
  virtual void step(const WorkloadContext& ctx) = 0;
  virtual void rasterize(u8* dst, int w, int h) const = 0;
  virtual std::vector<std::pair<std::string, f64>> report() const = 0;
  virtual f64 demand() const = 0;
  virtual u64 executed_macs() const = 0;
  virtual u64 signature() const = 0;
  // full-system workloads report the rate the machine can actually sustain.
  // The default keeps the legacy fabric-capacity accounting for the existing
  // AI / robotics / HPC workloads.
  virtual f64 achieved_mac_s() const { return 0.0; }
  // serial/console output for workloads that run a real guest
  virtual std::string console() const { return std::string(); }
  // Media backing for the guest's block device (pop-os / vm).  The default is
  // a no-op so workloads without storage are unaffected.  block_load copies
  // real sectors (512-byte, little endian) into the guest block device and
  // returns the number of bytes stored; block_read reads a sector back, which
  // is how the emulator proves the bytes it holds came from physical media.
  virtual u64 block_load(const u8* data, u64 n) { (void)data; (void)n; return 0; }
  virtual u64 block_read(u64 lba, u8* dst, u64 count) {
    (void)lba; (void)dst; (void)count; return 0;
  }
  virtual u64 block_sectors() const { return 0; }
  virtual u32 block_sector_size() const { return 0; }
};

std::unique_ptr<IWorkload> make_workload(Workload kind);
std::unique_ptr<IWorkload> make_vm_workload();
std::unique_ptr<IWorkload> make_popos_workload();

// A one-shot Pop!_OS guest image (RV64IM): boots, writes and reads back
// /etc/os-release through the paravirtual Linux ABI, prints the boot console
// and exits.  Empty when the hypervisor module is not compiled in.  This is
// the raw bytes gt_hyper_cli needs to boot Pop!_OS on its own.
std::vector<u8> make_popos_guest_bin();

// one tenant of a shared fabric: a workload, the sectors it owns and the
// service level it expects
struct TenantSlot {
  std::unique_ptr<IWorkload> wl;
  int begin = 0;  // first sector index owned
  int count = 0;  // sectors owned
  f64 plan = 0.0; // requested share of the fabric
  f64 mac_s = 0.0;
  f64 demand_mac_s = 0.0;
  f64 satisfaction = 1.0;
  f64 power_w = 0.0;
  f64 utilization = 0.0;
  f64 slice_frac = 1.0;  // capacity left after cross-chiplet contention
  u64 executed = 0;
  u64 slo_misses = 0;
  int chiplets = 1;
};

// result of one physical invariant check
struct CheckResult {
  std::string name;
  bool pass = true;
  f64 value = 0.0;
  std::string detail;
};

// ---------------------------------------------------------------------------
// display
// ---------------------------------------------------------------------------
struct Frame {
  std::vector<u8> rgba;
  int w = kFrameW;
  int h = kFrameH;
};

struct WorkloadView {
  std::vector<u8> raster;  // kViewW * kViewH, luminance
  int palette = 0;         // 0 heat, 1 ice, 2 gray
};

void rasterize_workload(const IWorkload& wl, WorkloadView& out);

// ---------------------------------------------------------------------------
// engine
// ---------------------------------------------------------------------------
class Engine {
 public:
  explicit Engine(const Params& p);
  ~Engine();

  void step();
  u32 step_frame();
  const Frame& render();
  const FabricState& fabric() const { return fabric_; }
  const DeviceSlice& slice() const { return slice_; }
  const Params& params() const { return p_; }
  const IWorkload& workload() const { return *tenants_.front().wl; }
  IWorkload& workload_mut() { return *tenants_.front().wl; }
  const std::vector<TenantSlot>& tenants() const { return tenants_; }
  bool multi_tenant() const { return p_.multi_tenant; }
  u64 frame_index() const { return frame_; }

  f64 sim_time_s() const { return frame_ * p_.dt_sim_s; }
  f64 throughput_mac_s() const { return throughput_; }
  f64 executed_macs() const { return executed_; }
  f64 capacity_mac_s() const;  // what the whole fabric delivers right now
  f64 efficiency_mac_j() const;
  f64 turbo_credit_j() const { return turbo_credit_j_; }

  // live controls shared by the CLI and the browser dashboard
  bool set_control(const std::string& key, f64 value);
  void kill_sector(int idx, bool dead);

  std::string metrics_json() const;
  std::string state_json() const;
  std::string control_json() const;
  std::string sector_json(int idx) const;
  std::string validate_json() const;
  std::vector<CheckResult> validate() const;
  u64 state_hash() const;

 private:
  void apply_workload_masks();
  void solve_power();
  void update_thermal();
  void update_dvfs();
  void update_slice();
  void run_tenants();
  void schedule(bool force);
  f64 tenant_lanes(const TenantSlot& t) const;
  void compose();
  void push_history();

  Params p_;
  FabricState fabric_;
  DeviceModel dev_;
  DeviceSlice slice_;
  std::vector<TenantSlot> tenants_;
  std::vector<SectorState> scratch_;  // one workload's unowned mask proposal
  std::vector<f64> prev_temp_;
  std::vector<WorkloadView> views_;
  Frame fb_;
  WorkloadView view_;
  u64 frame_ = 0;
  f64 clock_scale_ = 1.0;
  f64 power_scale_ = 1.0;
  f64 throughput_ = 0.0;
  f64 executed_ = 0.0;
  f64 turbo_credit_j_ = 0.0;
  f64 turbo_limit_j_ = 1.0;
  u64 switches_ = 0;

  static constexpr int kHist = 64;
  f64 hist_power_[kHist] = {};
  f64 hist_temp_[kHist] = {};
  f64 hist_clock_[kHist] = {};
  f64 hist_util_[kHist] = {};
  int hist_pos_ = 0;
};

// ---------------------------------------------------------------------------
// util
// ---------------------------------------------------------------------------
std::string format_eng(f64 v, int digits = 3);
u64 fnv1a(const void* data, std::size_t n, u64 seed = 1469598103934665603ull);

}  // namespace gt
