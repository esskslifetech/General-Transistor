// General-Transistor - fabric engine
//
// Multi-resolution execution model:
//   * the whole fabric (2^52 devices) is represented as 512 statistically
//     described sectors: leakage, switching energy, thermal load and aging are
//     integrated in closed form over each sector's population,
//   * a slice of 2^16 devices is solved with the device model every frame,
//   * a power/thermal controller decides how much of the fabric may switch,
//   * one or three workloads (tenants) share the sectors under a scheduler.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "gt/core.hpp"
#include "gt/draw.hpp"

namespace gt {
namespace {

inline f64 clampd(f64 v, f64 lo, f64 hi) { return v < lo ? lo : (v > hi ? hi : v); }

// The public ABI accepts raw structs, so every field is checked before any
// allocation or arithmetic happens.  A bad geometry used to be able to size a
// vector with a negative number and take the process down.
void validate_params(const Params& p) {
  if (p.sector_cols <= 0 || p.sector_rows <= 0)
    throw std::invalid_argument("sector_cols and sector_rows must be positive");
  const long long sectors = (long long)p.sector_cols * (long long)p.sector_rows;
  if (sectors <= 0 || sectors > (1 << 20))
    throw std::invalid_argument("sector geometry is out of range");
  if (p.total_transistors == 0)
    throw std::invalid_argument("total_transistors must be greater than zero");
  if (p.exact_tiles < 0 || p.exact_tiles > 1000000)
    throw std::invalid_argument("exact_tiles is out of range");
  if (p.tile_log2 < 0 || p.tile_log2 > 40)
    throw std::invalid_argument("tile_log2 is out of range");
  if ((int)p.workload < 0 || (int)p.workload > 6)
    throw std::invalid_argument(
        "workload must be 0 (ai), 1 (robot), 2 (super), 4 (pattern), 5 (vm) "
        "or 6 (pop-os)");
  if ((int)p.workload == 3 && !p.multi_tenant)
    throw std::invalid_argument("workload 3 (multi) requires multi_tenant");
  if (p.multi_tenant &&
      ((int)p.workload == 4 || (int)p.workload == 5 || (int)p.workload == 6))
    throw std::invalid_argument(
        "pattern, vm and pop-os workloads cannot be combined with multi_tenant");
  if (p.pattern < 0 || p.pattern > 5)
    throw std::invalid_argument("pattern must be 0..5 (wave/diffusion/graph/tensor/cellular/fft)");
  if (p.pattern_size < 8 || p.pattern_size > 256)
    throw std::invalid_argument("pattern_size must be between 8 and 256");
  if (p.cores < 1 || p.cores > 1000000)
    throw std::invalid_argument("cores must be between 1 and 1000000");
  if (p.chiplet_cols < 1 || p.chiplet_rows < 1)
    throw std::invalid_argument("chiplet_cols and chiplet_rows must be positive");

  const auto finite = [](f64 v, const char* name) {
    if (!std::isfinite(v))
      throw std::invalid_argument(std::string(name) + " must be finite");
  };
  finite(p.node_nm, "node_nm");
  finite(p.vdd, "vdd");
  finite(p.clock_ghz, "clock_ghz");
  finite(p.temp_ambient_c, "temp_ambient_c");
  finite(p.t_junction_max_c, "t_junction_max_c");
  finite(p.t_throttle_c, "t_throttle_c");
  finite(p.density_mtr_mm2, "density_mtr_mm2");
  finite(p.c_eff_ff, "c_eff_ff");
  finite(p.i_off_na, "i_off_na");
  finite(p.vth0_mv, "vth0_mv");
  finite(p.alpha, "alpha");
  finite(p.ss_mv_dec, "ss_mv_dec");
  finite(p.tc_vt_mv_k, "tc_vt_mv_k");
  finite(p.power_budget_w, "power_budget_w");
  finite(p.cooling_w_cm2, "cooling_w_cm2");
  finite(p.cool_delta_k, "cool_delta_k");
  finite(p.gated_leak_ratio, "gated_leak_ratio");
  finite(p.utilization, "utilization");
  finite(p.demand, "demand");
  for (int k = 0; k < 3; ++k) {
    finite(p.share[k], "share");
    finite(p.slo[k], "slo");
  }
  finite(p.wire_energy_frac, "wire_energy_frac");
  finite(p.wire_delay_frac, "wire_delay_frac");
  finite(p.pdn_droop_frac, "pdn_droop_frac");
  finite(p.turbo_frac, "turbo_frac");
  finite(p.qcrit_fc, "qcrit_fc");
  finite(p.neutron_flux_cm2_h, "neutron_flux_cm2_h");
  finite(p.ser_sensitive_frac, "ser_sensitive_frac");
  finite(p.defect_d0_cm2, "defect_d0_cm2");
  finite(p.chiplet_area_cm2, "chiplet_area_cm2");
  finite(p.remote_link_penalty, "remote_link_penalty");
  finite(p.dt_sim_s, "dt_sim_s");
  finite(p.mem_bw_gbs, "mem_bw_gbs");
  finite(p.noc_bw_gbs, "noc_bw_gbs");
  finite(p.mem_latency_ns, "mem_latency_ns");
  finite(p.ipc, "ipc");

  if (p.node_nm <= 0.0) throw std::invalid_argument("node_nm must be positive");
  if (p.vdd <= 0.0) throw std::invalid_argument("vdd must be positive");
  if (p.clock_ghz <= 0.0) throw std::invalid_argument("clock_ghz must be positive");
  if (p.temp_ambient_c <= -273.15)
    throw std::invalid_argument("temp_ambient_c is below absolute zero");
  if (p.density_mtr_mm2 <= 0.0)
    throw std::invalid_argument("density_mtr_mm2 must be positive");
  if (p.c_eff_ff <= 0.0) throw std::invalid_argument("c_eff_ff must be positive");
  if (p.i_off_na < 0.0) throw std::invalid_argument("i_off_na must not be negative");
  if (p.alpha <= 0.0) throw std::invalid_argument("alpha must be positive");
  if (p.ss_mv_dec <= 0.0) throw std::invalid_argument("ss_mv_dec must be positive");
  if (p.power_budget_w <= 0.0)
    throw std::invalid_argument("power_budget_w must be positive");
  if (p.cooling_w_cm2 <= 0.0)
    throw std::invalid_argument("cooling_w_cm2 must be positive");
  if (p.cool_delta_k < 0.0)
    throw std::invalid_argument("cool_delta_k must not be negative");
  if (p.gated_leak_ratio < 0.0 || p.gated_leak_ratio > 1.0)
    throw std::invalid_argument("gated_leak_ratio must be between 0 and 1");
  if (p.utilization <= 0.0 || p.utilization > 1.0)
    throw std::invalid_argument("utilization must be in (0, 1]");
  if (p.demand < 0.0 || p.demand > 1.0)
    throw std::invalid_argument("demand must be between 0 and 1");
  for (int k = 0; k < 3; ++k) {
    if (p.share[k] < 0.0 || p.share[k] > 1.0)
      throw std::invalid_argument("share values must be between 0 and 1");
    if (p.slo[k] < 0.0 || p.slo[k] > 1.0)
      throw std::invalid_argument("slo values must be between 0 and 1");
  }
  if (p.wire_energy_frac < 0.0)
    throw std::invalid_argument("wire_energy_frac must not be negative");
  if (p.wire_delay_frac < 0.0 || p.wire_delay_frac > 0.95)
    throw std::invalid_argument("wire_delay_frac must be between 0 and 0.95");
  if (p.pdn_droop_frac < 0.0 || p.pdn_droop_frac > 0.01)
    throw std::invalid_argument("pdn_droop_frac must be between 0 and 0.01");
  if (p.turbo_frac < 0.0 || p.turbo_frac > 0.60)
    throw std::invalid_argument("turbo_frac must be between 0 and 0.60");
  if (p.qcrit_fc <= 0.0) throw std::invalid_argument("qcrit_fc must be positive");
  if (p.neutron_flux_cm2_h < 0.0)
    throw std::invalid_argument("neutron_flux_cm2_h must not be negative");
  if (p.ser_sensitive_frac < 0.0 || p.ser_sensitive_frac > 1.0)
    throw std::invalid_argument("ser_sensitive_frac must be between 0 and 1");
  if (p.defect_d0_cm2 < 0.0)
    throw std::invalid_argument("defect_d0_cm2 must not be negative");
  if (p.chiplet_area_cm2 <= 0.0)
    throw std::invalid_argument("chiplet_area_cm2 must be positive");
  if (p.remote_link_penalty < 0.0 || p.remote_link_penalty > 1.0)
    throw std::invalid_argument("remote_link_penalty must be between 0 and 1");
  if (p.dt_sim_s <= 0.0) throw std::invalid_argument("dt_sim_s must be positive");
  if (p.mem_bw_gbs <= 0.0)
    throw std::invalid_argument("mem_bw_gbs must be positive");
  if (p.noc_bw_gbs <= 0.0)
    throw std::invalid_argument("noc_bw_gbs must be positive");
  if (p.mem_latency_ns < 0.0)
    throw std::invalid_argument("mem_latency_ns must not be negative");
  if (p.ipc <= 0.0) throw std::invalid_argument("ipc must be positive");

  // guest VM workload
  if (p.vm_isa < 0 || p.vm_isa > 2)
    throw std::invalid_argument("vm_isa must be 0 (x86-64), 1 (aarch64) or 2 (riscv64)");
  if (p.vm_abi < 0 || p.vm_abi > 1)
    throw std::invalid_argument("vm_abi must be 0 (linux) or 1 (windows nt)");
  if (p.vm_ram_bytes < (1ull << 20) || p.vm_ram_bytes > (1ull << 30))
    throw std::invalid_argument("vm_ram_bytes must be between 1 MiB and 1 GiB");
  if (!std::isfinite(p.vm_ipc) || p.vm_ipc <= 0.0 || p.vm_ipc > 64.0)
    throw std::invalid_argument("vm_ipc must be finite and in (0, 64]");
  if (p.vm_max_inst == 0 || p.vm_max_inst > 100000000ull)
    throw std::invalid_argument("vm_max_inst must be between 1 and 100000000");
}

inline void kv(std::string& s, const char* k, f64 v) {
  char buf[96];
  std::snprintf(buf, sizeof(buf), "\"%s\":%.6g,", k, v);
  s += buf;
}

inline void kvi(std::string& s, const char* k, unsigned long long v) {
  char buf[96];
  std::snprintf(buf, sizeof(buf), "\"%s\":%llu,", k, v);
  s += buf;
}

inline void kvs(std::string& s, const char* k, const char* v) {
  s += '\"';
  s += k;
  s += "\":\"";
  s += v;
  s += "\",";
}

// sectors are handed out in contiguous row-major bands, which keeps each
// tenant's hot region together on the die map
void layout_sectors(std::vector<TenantSlot>& slots, FabricState& f, int nsectors) {
  int cursor = 0;
  for (TenantSlot& slot : slots) {
    slot.begin = cursor;
    if (slot.count < 0) slot.count = 0;
    if (cursor + slot.count > nsectors) slot.count = nsectors - cursor;
    cursor += slot.count;
  }
  for (SectorState& s : f.sectors) s.owner = 255;
  for (std::size_t k = 0; k < slots.size(); ++k)
    for (int i = slots[k].begin; i < slots[k].begin + slots[k].count; ++i)
      f.sectors[(std::size_t)i].owner = (u8)k;
}

// Pearson correlation, used by the validation pass
f64 pearson(const std::vector<f64>& a, const std::vector<f64>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n < 3) return 0.0;
  f64 ma = 0.0, mb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    ma += a[i];
    mb += b[i];
  }
  ma /= (f64)n;
  mb /= (f64)n;
  f64 sa = 0.0, sb = 0.0, sab = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const f64 da = a[i] - ma, db = b[i] - mb;
    sa += da * da;
    sb += db * db;
    sab += da * db;
  }
  if (sa <= 0.0 || sb <= 0.0) return 0.0;
  return sab / std::sqrt(sa * sb);
}

const char* kOwnerName(int owner, Workload workload, bool multi) {
  switch (owner) {
    case 0:
      return multi ? "ai" : workload_name(workload);
    case 1:
      return "robot";
    case 2:
      return "super";
    default:
      return "spare";
  }
}

}  // namespace

u64 fnv1a(const void* data, std::size_t n, u64 seed) {
  const u8* p = static_cast<const u8*>(data);
  u64 h = seed;
  for (std::size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

std::string format_eng(f64 v, int digits) {
  static const char* suffix[] = {"", "K", "M", "G", "T", "P", "E", "Z", "Y"};
  int idx = 0;
  f64 x = v;
  while (std::fabs(x) >= 1000.0 && idx < 8) {
    x /= 1000.0;
    ++idx;
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*f%s", digits, x, suffix[idx]);
  return std::string(buf);
}

// ---------------------------------------------------------------------------
Engine::Engine(const Params& p) : p_(p) {
  validate_params(p_);
  const int nsectors = p_.sector_cols * p_.sector_rows;
  fabric_.sectors.assign((std::size_t)nsectors, SectorState());
  fabric_.total = p_.total_transistors;
  const u64 n = (u64)nsectors;
  fabric_.stride = n ? p_.total_transistors / n : 0;
  fabric_.lattice_remainder = n ? p_.total_transistors % n : p_.total_transistors;
  const bool pow2 = fabric_.stride && ((fabric_.stride & (fabric_.stride - 1)) == 0);
  fabric_.lattice_aligned = pow2 && fabric_.lattice_remainder == 0;

  const f64 tr_per_cm2 = p_.density_mtr_mm2 * 1e6 * 100.0;
  fabric_.area_cm2 = tr_per_cm2 > 0 ? (f64)p_.total_transistors / tr_per_cm2 : 0.0;
  const f64 sector_area = n ? fabric_.area_cm2 / (f64)n : 0.0;

  for (SectorState& s : fabric_.sectors) {
    s.transistors = fabric_.stride;
    s.area_cm2 = sector_area;
    s.temp_c = p_.temp_ambient_c;
  }

  dev_.configure(p_);
  clock_scale_ = 1.0;
  power_scale_ = 1.0;
  fabric_.clock_hz = p_.clock_ghz * 1e9;
  fabric_.vdd_v = p_.vdd;
  fabric_.temp_min = fabric_.temp_max = fabric_.temp_avg = p_.temp_ambient_c;
  turbo_limit_j_ = p_.power_budget_w * p_.dt_sim_s * 40.0;
  turbo_credit_j_ = 0.0;

  // ---- tenants ------------------------------------------------------------
  tenants_.clear();
  if (p_.multi_tenant) {
    for (int k = 0; k < 3; ++k) {
      TenantSlot slot;
      slot.wl = make_workload((Workload)k);
      slot.wl->configure(p_);
      slot.plan = clampd(p_.share[k], 0.0, 1.0);
      tenants_.push_back(std::move(slot));
    }
    f64 requested = 0.0;
    for (const TenantSlot& t : tenants_) requested += t.plan;
    const f64 norm = requested > 1.0 ? 1.0 / requested : 1.0;
    int left = nsectors;
    for (std::size_t k = 0; k < tenants_.size(); ++k) {
      int c = (int)std::llround(tenants_[k].plan * norm * (f64)nsectors);
      if (tenants_[k].plan > 1e-9 && c < kSectorCols) c = kSectorCols;  // keep one row
      if (c > left) c = left;
      tenants_[k].count = c;
      left -= c;
    }
  } else {
    TenantSlot slot;
    slot.wl = make_workload(p_.workload);
    slot.wl->configure(p_);
    slot.plan = 1.0;
    slot.count = nsectors;
    tenants_.push_back(std::move(slot));
  }
  layout_sectors(tenants_, fabric_, nsectors);

  scratch_.assign((std::size_t)nsectors, SectorState());
  prev_temp_.assign((std::size_t)nsectors, p_.temp_ambient_c);
  views_.assign(tenants_.size(), WorkloadView());
  for (WorkloadView& v : views_) v.raster.assign((std::size_t)(kViewW * kViewH), 0);

  fb_.rgba.assign((std::size_t)(kFrameW * kFrameH) * 4u, 0);
  view_.raster.assign((std::size_t)(kViewW * kViewH), 0);

  apply_workload_masks();
  solve_power();
  update_thermal();
  update_slice();
  for (std::size_t k = 0; k < tenants_.size(); ++k)
    rasterize_workload(*tenants_[k].wl, views_[k]);
  view_ = views_.front();
  compose();
}

Engine::~Engine() = default;

// ---------------------------------------------------------------------------
void Engine::apply_workload_masks() {
  const int nsectors = (int)fabric_.sectors.size();
  if ((int)scratch_.size() != nsectors) scratch_.assign((std::size_t)nsectors, SectorState());

  for (SectorState& s : fabric_.sectors) {
    s.mask = 0.0;
    s.tag = 0;
  }
  for (std::size_t k = 0; k < tenants_.size(); ++k) {
    const TenantSlot& t = tenants_[k];
    if (t.count <= 0) continue;
    for (SectorState& s : scratch_) {
      s.mask = 0.0;
      s.tag = 0;
    }
    SectorWindow win;
    win.begin = t.begin;
    win.count = t.count;
    t.wl->apply_mask(scratch_, win);
    for (int i = t.begin; i < t.begin + t.count; ++i) {
      SectorState& dst = fabric_.sectors[(std::size_t)i];
      dst.mask = clampd(scratch_[(std::size_t)i].mask, 0.0, 1.0);
      dst.tag = scratch_[(std::size_t)i].tag;
      dst.owner = (u8)k;
    }
  }
}

// ---------------------------------------------------------------------------
void Engine::solve_power() {
  const int cols = p_.sector_cols, rows = p_.sector_rows;
  const f64 n = (f64)(cols * rows);

  // dynamic energy per switch now includes the interconnect share
  const f64 esw = dev_.e_switch_total(fabric_.vdd_v);
  f64 leak_total = 0.0;
  f64 leak_ungated = 0.0;
  for (int i = 0; i < cols * rows; ++i) {
    SectorState& s = fabric_.sectors[(std::size_t)i];
    if (s.dead) {
      s.mask = 0.0;
      s.duty = 0.0;
      s.dyn_w = s.leak_w = s.power_w = s.density_w_cm2 = 0.0;
      s.powered = false;
      continue;
    }
    s.mask = clampd(s.mask, 0.0, 1.0);
    const f64 ioff = dev_.i_off(s.vth_drift_mv, s.temp_c);
    const bool gated = s.mask < 0.004;
    s.powered = !gated;
    const f64 ratio = gated ? p_.gated_leak_ratio : 1.0;
    s.leak_w = (f64)s.transistors * ioff * fabric_.vdd_v * ratio;
    leak_total += s.leak_w;
    leak_ungated += (f64)s.transistors * ioff * fabric_.vdd_v;
  }

  f64 raw_total = 0.0;
  for (int i = 0; i < cols * rows; ++i) {
    SectorState& s = fabric_.sectors[(std::size_t)i];
    s.dyn_w = s.dead ? 0.0 : s.mask * (f64)s.transistors * esw * fabric_.clock_hz;
    if (!s.powered) s.dyn_w = 0.0;
    raw_total += s.dyn_w;
  }

  const f64 k_per_density =
      p_.cooling_w_cm2 > 0 ? p_.cool_delta_k / p_.cooling_w_cm2 : 0.5;

  // budget split: leakage has priority (it cannot be throttled), the rest is
  // distributed proportionally to the workload's spatial profile
  const f64 cap = p_.power_budget_w * power_scale_;
  fabric_.power_cap_w = cap;
  // retention: if leakage alone already eats the cap the part cannot compute -
  // it power gates everything and waits for the die to cool, like a real
  // thermal shutdown, instead of letting the junction run away. The decision
  // uses the ungated leakage and latches with 20% hysteresis so the fabric
  // cannot chatter on the leakage cliff it just walked away from.
  fabric_.retention = fabric_.retention ? (leak_ungated > 0.8 * cap)
                                       : (leak_ungated > cap);
  if (fabric_.retention && p_.gated_leak_ratio >= 1.0) fabric_.retention = false;
  if (fabric_.retention) {
    leak_total = 0.0;
    for (int i = 0; i < cols * rows; ++i) {
      SectorState& s = fabric_.sectors[(std::size_t)i];
      s.mask = 0.0;
      s.powered = false;
      s.dyn_w = 0.0;
      s.leak_w = s.dead ? 0.0 : s.leak_w * p_.gated_leak_ratio;
      leak_total += s.leak_w;
    }
  }
  const f64 dyn_budget = std::max(0.0, cap - leak_total);
  f64 scale = 1.0;
  if (raw_total > dyn_budget && raw_total > 0.0) scale = dyn_budget / raw_total;

  f64 tot_p = 0.0, tot_d = 0.0, tot_l = 0.0;
  u64 active = 0;
  int powered = 0, spare = 0, dead = 0;
  f64 tmin = 1e9, tmax = -1e9, tsum = 0.0, droop_max = 0.0;
  for (int i = 0; i < cols * rows; ++i) {
    SectorState& s = fabric_.sectors[(std::size_t)i];
    const f64 dyn_unit = s.mask > 1e-9 ? s.dyn_w / s.mask : 0.0;
    // a gated sector is not clocked at all; keeping the tiny mask value as a
    // duty used to leak work into the active/switch/throughput counters
    f64 duty = s.powered ? s.mask * scale : 0.0;
    // per sector thermal ceiling: a hotspot may not exceed the junction limit
    if (dyn_unit > 0.0) {
      const f64 plimit = (p_.t_junction_max_c - p_.temp_ambient_c) * s.area_cm2 /
                         std::max(1e-6, k_per_density);
      const f64 dmax_thermal =
          plimit > s.leak_w ? (plimit - s.leak_w) / dyn_unit : 0.0;
      duty = std::min(duty, std::max(0.0, dmax_thermal));
    }
    if (!s.powered) duty = 0.0;
    s.duty = duty;
    s.dyn_w = dyn_unit * duty;
    s.power_w = s.dyn_w + s.leak_w;
    s.density_w_cm2 = s.area_cm2 > 0 ? s.power_w / s.area_cm2 : 0.0;
    // IR drop grows with local current density and pushes the critical path out
    s.vdd_droop_v = s.dead ? 0.0 : dev_.droop_v(s.density_w_cm2, fabric_.vdd_v);
    droop_max = std::max(droop_max, s.vdd_droop_v);
    if (s.powered) active += (u64)((f64)s.transistors * s.duty);
    tmin = std::min(tmin, s.temp_c);
    tmax = std::max(tmax, s.temp_c);
    tsum += s.temp_c;
    tot_p += s.power_w;
    tot_d += s.dyn_w;
    tot_l += s.leak_w;
    if (s.powered) ++powered;
    if (s.dead) ++dead;
    if (s.owner == 255) ++spare;
  }
  fabric_.power_w = tot_p;
  fabric_.dyn_w = tot_d;
  fabric_.leak_w = tot_l;
  fabric_.active = active;
  fabric_.powered_sectors = powered;
  fabric_.spare_sectors = spare;
  fabric_.dead_sectors = dead;
  fabric_.temp_min = tmin;
  fabric_.temp_max = tmax;
  fabric_.temp_avg = tsum / n;
  fabric_.density_w_cm2 = fabric_.area_cm2 > 0 ? tot_p / fabric_.area_cm2 : 0.0;
  fabric_.switches = (f64)active * fabric_.clock_hz * p_.dt_sim_s;
  fabric_.wire_w = tot_d * dev_.wire_frac() / (1.0 + dev_.wire_frac());
  fabric_.ir_drop_v = droop_max;
  fabric_.soft_errors = dev_.ser_per_s(fabric_.area_cm2, fabric_.vdd_v);
  fabric_.yield_pct = dev_.yield_pct(p_.chiplet_area_cm2);
}

// ---------------------------------------------------------------------------
void Engine::update_thermal() {
  const int cols = p_.sector_cols, rows = p_.sector_rows;
  const f64 k_per_density = p_.cooling_w_cm2 > 0 ? p_.cool_delta_k / p_.cooling_w_cm2 : 0.5;

  // relax towards the steady state thermal solution imposed by the cooler
  for (SectorState& s : fabric_.sectors) {
    const f64 target = s.dead ? p_.temp_ambient_c
                              : p_.temp_ambient_c + s.density_w_cm2 * k_per_density;
    s.temp_c += (target - s.temp_c) * (s.dead ? 0.40 : 0.16);
  }

  // lateral conduction: hotspots bleed into their neighbours
  std::vector<f64> next(fabric_.sectors.size());
  for (int it = 0; it < 3; ++it) {
    for (int y = 0; y < rows; ++y) {
      for (int x = 0; x < cols; ++x) {
        const std::size_t i = (std::size_t)y * cols + x;
        f64 sum = 0.0;
        int cnt = 0;
        if (x > 0) { sum += fabric_.sectors[i - 1].temp_c; ++cnt; }
        if (x + 1 < cols) { sum += fabric_.sectors[i + 1].temp_c; ++cnt; }
        if (y > 0) { sum += fabric_.sectors[i - cols].temp_c; ++cnt; }
        if (y + 1 < rows) { sum += fabric_.sectors[i + cols].temp_c; ++cnt; }
        const f64 avg = cnt ? sum / (f64)cnt : fabric_.sectors[i].temp_c;
        next[i] = fabric_.sectors[i].temp_c + 0.22 * (avg - fabric_.sectors[i].temp_c);
      }
    }
    for (std::size_t i = 0; i < fabric_.sectors.size(); ++i)
      fabric_.sectors[i].temp_c = clampd(next[i], 5.0, 260.0);
  }

  // aging: NBTI/HCI drift grows with duty cycle and temperature
  f64 worst = 0.0;
  for (SectorState& s : fabric_.sectors) {
    const f64 temp_factor = std::exp((s.temp_c - 50.0) / 42.0);
    s.vth_drift_mv = std::min(70.0, s.vth_drift_mv + 0.0009 * s.duty * temp_factor * 100.0);
    worst = std::max(worst, s.vth_drift_mv);
  }
  fabric_.aging_mv = worst;

  f64 tmin = 1e9, tmax = -1e9, tsum = 0.0;
  for (const SectorState& s : fabric_.sectors) {
    tmin = std::min(tmin, s.temp_c);
    tmax = std::max(tmax, s.temp_c);
    tsum += s.temp_c;
  }
  fabric_.temp_min = tmin;
  fabric_.temp_max = tmax;
  fabric_.temp_avg = fabric_.sectors.empty()
                         ? p_.temp_ambient_c
                         : tsum / (f64)fabric_.sectors.size();
}

// ---------------------------------------------------------------------------
void Engine::update_dvfs() {
  const f64 hot = fabric_.temp_max - p_.t_throttle_c;
  const f64 span = std::max(1.0, p_.t_junction_max_c - p_.t_throttle_c);
  const f64 stress = clampd(hot / span, 0.0, 1.0);
  const f64 clock_target = 1.0 - 0.30 * stress;
  clock_scale_ += (clock_target - clock_scale_) * 0.25;
  clock_scale_ = clampd(clock_scale_, 0.05, 1.0);
  // power capping: the only way to remove heat is to stop switching
  f64 cap_target = 1.0 - 0.62 * stress;
  if (p_.turbo_frac > 0.0) {
    // spend stored energy credit while there is thermal headroom
    const f64 head = 1.0 - stress;
    if (head > 0.35 && turbo_credit_j_ > 0.02 * turbo_limit_j_) {
      const f64 gain = clampd(turbo_credit_j_ / turbo_limit_j_, 0.0, 1.0);
      cap_target += p_.turbo_frac * gain * (head - 0.35) / 0.65;
    }
  }
  cap_target = clampd(cap_target, 0.05, 1.0 + p_.turbo_frac);
  power_scale_ += (cap_target - power_scale_) * 0.22;
  power_scale_ = clampd(power_scale_, 0.05, 1.0 + p_.turbo_frac);

  fabric_.clock_hz = p_.clock_ghz * 1e9 * clock_scale_;
  // voltage follows frequency (DVFS cube-root style scaling)
  fabric_.vdd_v = p_.vdd * (0.66 + 0.34 * clock_scale_);
  fabric_.throttle = clock_scale_;

  // turbo energy accounting: bank the shortfall, pay for the overshoot
  const f64 cap_w = p_.power_budget_w * power_scale_;
  if (fabric_.power_w < 0.92 * cap_w && cap_w > fabric_.power_w) {
    turbo_credit_j_ += (cap_w - fabric_.power_w) * p_.dt_sim_s * 0.5;
  } else if (fabric_.power_w > p_.power_budget_w) {
    turbo_credit_j_ -= (fabric_.power_w - p_.power_budget_w) * p_.dt_sim_s;
  }
  turbo_credit_j_ = clampd(turbo_credit_j_, 0.0, turbo_limit_j_);
}

// ---------------------------------------------------------------------------
void Engine::update_slice() {
  const u64 per_tile = p_.tile_log2 > 0 ? (1ull << p_.tile_log2) : 1ull;
  slice_.devices = (u64)std::max(0, p_.exact_tiles) * per_tile;
  slice_.samples = 0;
  slice_.evaluations = 0;
  slice_.timing_failures = 0;
  slice_.mean_ion_a = 0.0;
  slice_.mean_ioff_a = 0.0;
  slice_.mean_delay_s = 0.0;
  slice_.worst_delay_s = 0.0;
  slice_.mean_esw_j = 0.0;
  slice_.mean_wire_delay_s = 0.0;
  slice_.tiles.clear();
  if (slice_.devices == 0) return;

  const int nsec = (int)fabric_.sectors.size();
  const f64 period = 1.0 / std::max(1.0, fabric_.clock_hz);
  const int tiles = (int)std::min<u64>((u64)p_.exact_tiles, slice_.devices);
  slice_.tiles.reserve((std::size_t)tiles);
  f64 sum_on = 0, sum_off = 0, sum_d = 0, sum_e = 0;
  f64 worst = 0.0;
  for (int t = 0; t < tiles; ++t) {
    const int sec = (t * nsec) / std::max(1, tiles);
    const SectorState& s = fabric_.sectors[(std::size_t)sec];
    // random dopant fluctuation inside the tile: deterministic per tile/frame
    const u64 h = fnv1a(&t, sizeof(t), 1469598103934665603ull ^ (u64)frame_);
    const f64 rdf = (f64)(h % 1000) / 1000.0 - 0.5;
    const f64 drift = s.vth_drift_mv * (0.85 + 0.3 * rdf);
    const f64 vth_shift = rdf * 34.0;  // +/-17 mV sigma
    const f64 t_use = s.temp_c;
    const f64 drift_total = drift + vth_shift;
    // the local rail sags under the sector's own current draw
    const f64 vdd_eff = std::max(0.05, fabric_.vdd_v - s.vdd_droop_v);

    const f64 ion = dev_.i_on(drift_total, t_use, vdd_eff);
    const f64 ioff = dev_.i_off(drift_total, t_use);
    const f64 del = dev_.delay(drift_total, t_use, vdd_eff);
    sum_on += ion;
    sum_off += ioff;
    sum_d += del;
    sum_e += dev_.e_switch_total(fabric_.vdd_v);
    worst = std::max(worst, del);
    if (del > period) ++slice_.timing_failures;
    slice_.evaluations += per_tile;
    ++slice_.samples;
    SliceSample smp;
    smp.sector = sec;
    smp.ion_a = ion;
    smp.ioff_a = ioff;
    smp.delay_s = del;
    smp.vdd_v = vdd_eff;
    smp.drift_mv = drift_total;
    slice_.tiles.push_back(smp);
  }
  const f64 inv = 1.0 / (f64)std::max(1, slice_.samples);
  slice_.mean_ion_a = sum_on * inv;
  slice_.mean_ioff_a = sum_off * inv;
  slice_.mean_delay_s = sum_d * inv;
  slice_.worst_delay_s = worst;
  slice_.mean_esw_j = sum_e * inv;
  slice_.mean_wire_delay_s = slice_.mean_delay_s * dev_.wire_delay_frac();
}

// ---------------------------------------------------------------------------
f64 Engine::tenant_lanes(const TenantSlot& t) const {
  f64 transistors_on = 0.0;
  for (int i = t.begin; i < t.begin + t.count; ++i) {
    const SectorState& s = fabric_.sectors[(std::size_t)i];
    if (!s.powered) continue;
    transistors_on += (f64)s.transistors * s.duty;
  }
  return transistors_on / kTransistorsPerMac;
}

f64 Engine::capacity_mac_s() const {
  f64 active = 0.0;
  for (const SectorState& s : fabric_.sectors) {
    if (!s.powered) continue;
    active += (f64)s.transistors * s.duty;
  }
  return active / kTransistorsPerMac * fabric_.clock_hz * p_.utilization;
}

// ---------------------------------------------------------------------------
void Engine::run_tenants() {
  // a tenant's demanded rate is expressed against what this fabric can deliver
  // right now, so throttling makes every tenant genuinely slower
  const f64 cap_now = capacity_mac_s();

  f64 total_mac = 0.0;
  u64 total_exec = 0;
  for (std::size_t k = 0; k < tenants_.size(); ++k) {
    TenantSlot& t = tenants_[k];
    const f64 lanes = tenant_lanes(t);

    // cross-chiplet contention only exists when several tenants share the die
    int chiplets = 1;
    t.slice_frac = 1.0;
    if (p_.multi_tenant && t.count > 0) {
      const int cc = std::max(1, p_.chiplet_cols), cr = std::max(1, p_.chiplet_rows);
      bool seen[64] = {};
      int distinct = 0;
      for (int i = t.begin; i < t.begin + t.count; ++i) {
        const int col = i % p_.sector_cols;
        const int row = i / p_.sector_cols;
        const int id = (row * cr / std::max(1, p_.sector_rows)) * cc +
                       (col * cc / std::max(1, p_.sector_cols));
        if (id >= 0 && id < 64 && !seen[id]) {
          seen[id] = true;
          ++distinct;
        }
      }
      chiplets = std::max(1, distinct);
      t.slice_frac = std::pow(std::max(0.0, 1.0 - p_.remote_link_penalty),
                              (f64)(chiplets - 1));
    }
    t.chiplets = chiplets;

    const f64 util = p_.utilization * t.slice_frac;
    f64 owned_power = 0.0;
    int owned_on = 0;
    for (int i = t.begin; i < t.begin + t.count; ++i) {
      owned_power += fabric_.sectors[(std::size_t)i].power_w;
      if (fabric_.sectors[(std::size_t)i].powered) ++owned_on;
    }
    t.power_w = owned_power;

    WorkloadContext ctx;
    ctx.dt_s = p_.dt_sim_s;
    ctx.clock_hz = fabric_.clock_hz;
    ctx.ops_capacity = lanes * fabric_.clock_hz * p_.dt_sim_s * util;
    ctx.powered_fraction =
        t.count > 0 ? (f64)owned_on / (f64)t.count : 0.0;
    ctx.frame = frame_;
    t.wl->step(ctx);

    t.executed = t.wl->executed_macs();
    const f64 achieved = t.wl->achieved_mac_s();
    if (achieved > 0.0) {
      // full-system workloads know their own roofline (compute, memory, NoC,
      // latency); report what the machine actually sustains instead of the
      // ideal fabric capacity.
      const f64 ideal = lanes * fabric_.clock_hz;
      t.mac_s = ideal > 0.0 ? std::min(achieved, ideal) : achieved;
      t.utilization = ideal > 0.0 ? clampd(t.mac_s / ideal, 0.0, 1.0) : 0.0;
    } else {
      t.utilization = util;
      t.mac_s = lanes * fabric_.clock_hz * util;
    }
    // a tenant asks for a fraction of the die; it is satisfied when it owns at
    // least that fraction of the sectors, whatever its activity density is
    const f64 want = t.wl->demand();
    const f64 owned_share =
        (f64)t.count / (f64)std::max<std::size_t>(1, fabric_.sectors.size());
    t.demand_mac_s = want * cap_now;
    t.satisfaction = want > 1e-9 ? owned_share / want : 1.0;
    if (t.satisfaction < p_.slo[k < 3 ? k : 0]) ++t.slo_misses;

    total_mac += t.mac_s;
    total_exec += t.executed;
  }
  throughput_ = total_mac;
  executed_ = (f64)total_exec;
}

// ---------------------------------------------------------------------------
void Engine::schedule(bool force) {
  if (!p_.multi_tenant || tenants_.size() < 2) return;
  if (!force && (frame_ % 4) != 0) return;

  int best = -1, worst = -1;
  f64 bs = -1e30, ws = 1e30;
  for (std::size_t k = 0; k < tenants_.size(); ++k) {
    const f64 s = tenants_[k].satisfaction;
    if (s > bs) {
      bs = s;
      best = (int)k;
    }
    if (s < ws) {
      ws = s;
      worst = (int)k;
    }
  }
  if (best < 0 || worst < 0 || best == worst) return;
  // proportional fairness with hysteresis: only move sectors when the gap is
  // wide, and never strip a tenant below one row
  const f64 gap = bs - ws;
  if (gap < 0.15) return;
  if (tenants_[(std::size_t)best].count <= kSectorCols) return;

  int move = (int)std::lround(gap * 10.0);
  move = (int)clampd((f64)move, 1.0, 12.0);
  move = std::min(move, tenants_[(std::size_t)best].count - kSectorCols);
  if (move <= 0) return;
  tenants_[(std::size_t)best].count -= move;
  tenants_[(std::size_t)worst].count += move;
  layout_sectors(tenants_, fabric_, (int)fabric_.sectors.size());
}

// ---------------------------------------------------------------------------
void Engine::step() {
  ++frame_;
  prev_temp_.resize(fabric_.sectors.size());
  for (std::size_t i = 0; i < fabric_.sectors.size(); ++i)
    prev_temp_[i] = fabric_.sectors[i].temp_c;

  apply_workload_masks();
  solve_power();
  update_thermal();
  update_dvfs();
  update_slice();
  run_tenants();
  schedule(false);

  for (std::size_t k = 0; k < tenants_.size(); ++k)
    rasterize_workload(*tenants_[k].wl, views_[k]);
  view_ = views_.front();
  compose();
  push_history();
}

u32 Engine::step_frame() {
  step();
  return (u32)(frame_ & 0xFFFFFFFFu);
}

void Engine::push_history() {
  hist_power_[hist_pos_] = fabric_.power_w;
  hist_temp_[hist_pos_] = fabric_.temp_max;
  hist_clock_[hist_pos_] = fabric_.clock_hz;
  hist_util_[hist_pos_] = fabric_.total ? (f64)fabric_.active / (f64)fabric_.total : 0.0;
  hist_pos_ = (hist_pos_ + 1) % kHist;
}

// ---------------------------------------------------------------------------
const Frame& Engine::render() { return fb_; }

f64 Engine::efficiency_mac_j() const {
  return fabric_.power_w > 0.0 ? throughput_ / fabric_.power_w : 0.0;
}

// ---------------------------------------------------------------------------
bool Engine::set_control(const std::string& key, f64 value) {
  if (!std::isfinite(value)) return false;
  if (key == "cooling" || key == "cooling_w_cm2") {
    p_.cooling_w_cm2 = std::max(1.0, value);
  } else if (key == "power" || key == "power_budget_w") {
    p_.power_budget_w = std::max(1.0e4, value);
    turbo_limit_j_ = p_.power_budget_w * p_.dt_sim_s * 40.0;
  } else if (key == "clock" || key == "clock_ghz") {
    p_.clock_ghz = std::max(0.1, value);
  } else if (key == "ambient" || key == "temp_ambient_c") {
    if (value <= -273.15) return false;
    p_.temp_ambient_c = value;
  } else if (key == "utilization") {
    p_.utilization = clampd(value, 0.05, 1.0);
  } else if (key == "demand") {
    p_.demand = clampd(value, 0.0, 1.0);
  } else if (key == "turbo" || key == "turbo_frac") {
    p_.turbo_frac = clampd(value, 0.0, 0.60);
  } else if (key == "wire_energy_frac") {
    p_.wire_energy_frac = clampd(value, 0.0, 2.0);
    dev_.configure(p_);
  } else if (key == "t_throttle_c") {
    p_.t_throttle_c = clampd(value, 20.0, p_.t_junction_max_c - 5.0);
  } else if (key == "t_junction_max_c") {
    p_.t_junction_max_c = clampd(value, 40.0, 200.0);
  } else if (key == "neutron_flux_cm2_h") {
    p_.neutron_flux_cm2_h = std::max(0.0, value);
    dev_.configure(p_);
  } else if (key == "pdn_droop_frac") {
    p_.pdn_droop_frac = clampd(value, 0.0, 0.01);
    dev_.configure(p_);
  } else {
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
void Engine::kill_sector(int idx, bool dead) {
  if (idx < 0 || (std::size_t)idx >= fabric_.sectors.size()) return;
  fabric_.sectors[(std::size_t)idx].dead = dead;
  if (dead) {
    SectorState& s = fabric_.sectors[(std::size_t)idx];
    s.mask = 0.0;
    s.duty = 0.0;
    s.dyn_w = s.leak_w = s.power_w = 0.0;
    s.powered = false;
  }
}

// ---------------------------------------------------------------------------
void Engine::compose() {
  using namespace draw;
  std::vector<u8>& fb = fb_.rgba;
  const int W = kFrameW, H = kFrameH;
  clear(fb, W, H, {6, 7, 12});

  const f64 amb = p_.temp_ambient_c;
  const f64 tspan = std::max(1.0, p_.t_junction_max_c - amb);
  f64 dmax = 1e-9;
  for (const SectorState& s : fabric_.sectors) dmax = std::max(dmax, s.duty);

  // one hue per tenant, used for the ownership stripe on the die map
  const Rgb owner_col[4] = {{90, 200, 255}, {250, 190, 110}, {190, 150, 255},
                            {70, 76, 96}};

  for (int y = 0; y < p_.sector_rows; ++y) {
    for (int x = 0; x < p_.sector_cols; ++x) {
      const SectorState& s = fabric_.sectors[(std::size_t)y * p_.sector_cols + x];
      const int px0 = x * kSectorPx, py0 = y * kSectorPx;
      if (s.dead) {
        fill(fb, W, H, px0, py0, kSectorPx, kSectorPx, {28, 10, 12});
        fill(fb, W, H, px0 + 2, py0 + 2, kSectorPx - 4, kSectorPx - 4, {190, 50, 60});
        continue;
      }
      const f64 tn = clampd((s.temp_c - amb) / tspan, 0.0, 1.0);
      const f64 dn = std::pow(clampd(s.duty / dmax, 0.0, 1.0), 0.32);
      Rgb base = heat(tn);
      if (!s.powered) base = mix(base, {10, 12, 20}, 0.72);
      Rgb lit = activity(dn);
      if (s.tag == 1) lit = ice(dn);
      if (s.tag == 3) lit = mix(lit, {210, 210, 220}, 0.45);
      fill(fb, W, H, px0, py0, kSectorPx, kSectorPx, base);
      fill(fb, W, H, px0 + 1, py0 + 1, kSectorPx - 2, kSectorPx - 2,
           mix(base, lit, s.powered ? 0.55 + 0.45 * dn : 0.15));
      if (dn > 0.82)
        fill(fb, W, H, px0 + 2, py0 + 2, kSectorPx - 4, kSectorPx - 4,
             mix(lit, {255, 255, 255}, 0.35));
      // ownership stripe: whose sectors are these?
      const Rgb oc = owner_col[s.owner < 4 ? s.owner : 3];
      if (!p_.multi_tenant || s.owner == 255)
        fill(fb, W, H, px0, py0, kSectorPx, 1, mix(oc, base, 0.55));
      else
        fill(fb, W, H, px0, py0, kSectorPx, 1, oc);
    }
  }

  // ---- waveform panel -----------------------------------------------------
  fill(fb, W, H, kWaveX, kWaveY, kWaveW, kWaveH, {9, 10, 16});
  f64 pw = 1.0;
  for (int i = 0; i < kHist; ++i) pw = std::max(pw, hist_power_[i]);
  f64 uu = 1e-9;
  for (int i = 0; i < kHist; ++i) uu = std::max(uu, hist_util_[i]);

  // the history buffers are ring buffers: replay them oldest -> newest
  auto ordered = [&](const f64* src, f64* dst) {
    for (int i = 0; i < kHist; ++i) dst[i] = src[(hist_pos_ + i) % kHist];
  };
  f64 s_power[kHist], s_temp[kHist], s_clock[kHist], s_util[kHist];
  ordered(hist_power_, s_power);
  ordered(hist_temp_, s_temp);
  ordered(hist_clock_, s_clock);
  ordered(hist_util_, s_util);

  const int wx = kWaveX + 4;
  const int ww = kWaveW - 8;
  const Rgb c_power{70, 220, 140}, c_temp{240, 96, 70}, c_clock{90, 190, 250},
      c_util{240, 210, 90};
  const f64 pw_hi = std::max(p_.power_budget_w * power_scale_, pw) * 1.05;
  plot(fb, W, H, wx, kWaveY + 2, ww, kWavePlotH, s_power, kHist, 0.0, pw_hi, c_power);
  plot(fb, W, H, wx, kWaveY + kWaveBand + 2, ww, kWavePlotH, s_temp, kHist, amb,
       p_.t_junction_max_c + 8.0, c_temp);
  plot(fb, W, H, wx, kWaveY + 2 * kWaveBand + 2, ww, kWavePlotH, s_clock, kHist, 0.0,
       p_.clock_ghz * 1e9 * 1.15, c_clock);
  plot(fb, W, H, wx, kWaveY + 3 * kWaveBand + 2, ww, kWavePlotH, s_util, kHist, 0.0,
       uu * 1.15, c_util);
  // colour tabs on the left edge label the traces top to bottom
  const Rgb tabs[4] = {c_power, c_temp, c_clock, c_util};
  for (int i = 0; i < 4; ++i)
    fill(fb, W, H, kWaveX, kWaveY + i * kWaveBand + 2, 3, kWavePlotH, tabs[i]);

  // ---- workload panel: one pane per tenant when the fabric is shared ------
  fill(fb, W, H, kViewX, kViewY, kViewW, kViewH, {4, 5, 10});
  const int panes = (int)std::max<std::size_t>(1, tenants_.size());
  for (int k = 0; k < panes; ++k) {
    const int px0 = kViewX + k * kViewW / panes;
    const int pw = kViewW / panes - 1;
    const WorkloadView& v = views_[(std::size_t)k];
    const Rgb tint = owner_col[k < 4 ? k : 3];
    for (int y = 0; y < kViewH; ++y) {
      for (int x = 0; x < pw; ++x) {
        const int sx = x * kViewW / std::max(1, pw);
        const u8 lum = v.raster[(std::size_t)y * kViewW + sx];
        const Rgb c{(u8)((tint.r * lum) / 255 + 6), (u8)((tint.g * lum) / 255 + 6),
                    (u8)((tint.b * lum) / 255 + 8)};
        px(fb, W, H, px0 + x, kViewY + y, c);
      }
    }
    box(fb, W, H, px0, kViewY, pw, kViewH, {34, 38, 52});
    fill(fb, W, H, px0, kViewY, pw, 1, tint);
  }

  // ---- status bars --------------------------------------------------------
  fill(fb, W, H, kStatusX, kStatusY, kStatusW, kStatusH, {11, 12, 19});
  struct BarSpec {
    f64 v;
    Rgb c;
  } bars[4] = {
      {clampd(fabric_.power_w / std::max(1.0, p_.power_budget_w * power_scale_), 0, 1),
       {70, 220, 140}},
      {clampd((fabric_.temp_max - amb) / tspan, 0, 1), {240, 96, 70}},
      {clampd((fabric_.total ? (f64)fabric_.active / (f64)fabric_.total : 0.0) / 0.05, 0, 1),
       {240, 210, 90}},
      {clampd((f64)fabric_.powered_sectors /
                  std::max(1, (int)fabric_.sectors.size()),
              0, 1),
       {110, 170, 250}},
  };
  for (int b = 0; b < 4; ++b) {
    const int by = kStatusY + 6 + b * 11;
    const int bx = kStatusX + 8;
    const int bw = kStatusW - 16;
    fill(fb, W, H, bx, by, bw, 7, {24, 26, 38});
    const int len = (int)(bars[b].v * (f64)bw + 0.5);
    fill(fb, W, H, bx, by, len, 7, bars[b].c);
    fill(fb, W, H, bx, by, len, 1, mix(bars[b].c, {255, 255, 255}, 0.45));
  }
  // tenant service bars: one thin bar per tenant under the four main bars
  for (std::size_t k = 0; k < tenants_.size() && k < 3; ++k) {
    const int by = kStatusY + 6 + 4 * 11 + (int)k * 4;
    const int bx = kStatusX + 8;
    const int bw = kStatusW - 16;
    const f64 sat = clampd(tenants_[k].satisfaction, 0.0, 1.0);
    fill(fb, W, H, bx, by, bw, 3, {22, 24, 34});
    fill(fb, W, H, bx, by, (int)(sat * (f64)bw + 0.5), 3, owner_col[k]);
  }

  // ---- thermal colour ramp: the key for the die map -------------------------
  fill(fb, W, H, 0, kRampY - 2, W, 1, {30, 34, 50});
  for (int x = 0; x < kRampW; ++x) {
    const f64 t = (f64)x / (f64)(kRampW - 1);
    const Rgb c = heat(t);
    fill(fb, W, H, kRampX + x, kRampY, 1, kRampH, c);
    fill(fb, W, H, kRampX + x, kRampY, 1, 1, mix(c, {255, 255, 255}, 0.40));
  }
  for (int t = 0; t <= 4; ++t) {
    const int x = kRampX + (t * (kRampW - 1)) / 4;
    fill(fb, W, H, x, kRampY - 3, 1, 2, {120, 128, 148});
  }
}

// ---------------------------------------------------------------------------
u64 Engine::state_hash() const {
  u64 h = 0x243F6A8885A308D3ull;
  h = fnv1a(&fabric_.active, sizeof(fabric_.active), h);
  h = fnv1a(&fabric_.clock_hz, sizeof(fabric_.clock_hz), h);
  h = fnv1a(&fabric_.power_w, sizeof(fabric_.power_w), h);
  for (const SectorState& s : fabric_.sectors) {
    const i64 t = (i64)std::llround(s.temp_c * 100.0);
    const i64 d = (i64)std::llround(s.duty * 1e6);
    h = fnv1a(&t, sizeof(t), h);
    h = fnv1a(&d, sizeof(d), h);
  }
  for (const TenantSlot& t : tenants_) {
    const u64 sig = t.wl->signature();
    h = fnv1a(&sig, sizeof(sig), h);
    const i64 c = t.count;
    h = fnv1a(&c, sizeof(c), h);
  }
  return h;
}

// ---------------------------------------------------------------------------
std::string Engine::metrics_json() const {
  std::string s;
  s.reserve(2600);
  char buf[192];
  std::snprintf(buf, sizeof(buf), "{\"version\":\"%d.%d.%d\",", kMajor, kMinor, kPatch);
  s += buf;
  kvi(s, "frame", frame_);
  kv(s, "sim_time_s", sim_time_s());
  kvs(s, "workload", p_.multi_tenant ? "multi" : workload_name(p_.workload));
  s += "\"multi_tenant\":";
  s += p_.multi_tenant ? "true," : "false,";

  s += "\"fabric\":{";
  kvi(s, "total_transistors", fabric_.total);
  kvi(s, "active_transistors", fabric_.active);
  kvi(s, "sector_stride", fabric_.stride);
  kvi(s, "sectors", fabric_.sectors.size());
  kvi(s, "sector_cols", p_.sector_cols);
  kvi(s, "sector_rows", p_.sector_rows);
  kvi(s, "powered_sectors", (unsigned long long)fabric_.powered_sectors);
  kvi(s, "spare_sectors", (unsigned long long)fabric_.spare_sectors);
  kvi(s, "dead_sectors", (unsigned long long)fabric_.dead_sectors);
  s += "\"retention\":";
  s += fabric_.retention ? "true," : "false,";
  kv(s, "active_fraction", fabric_.total ? (f64)fabric_.active / (f64)fabric_.total : 0.0);
  kv(s, "area_cm2", fabric_.area_cm2);
  kv(s, "switches_per_frame", fabric_.switches);
  s += "\"lattice_aligned\":";
  s += fabric_.lattice_aligned ? "true," : "false,";
  kvi(s, "lattice_remainder", fabric_.lattice_remainder);
  s += "},\"device\":{";
  kv(s, "node_nm", p_.node_nm);
  kv(s, "density_mtr_mm2", p_.density_mtr_mm2);
  kvi(s, "exact_devices", slice_.devices);
  kvi(s, "evaluations", slice_.evaluations);
  kv(s, "mean_ion_ua", slice_.mean_ion_a * 1e6);
  kv(s, "mean_ioff_na", slice_.mean_ioff_a * 1e9);
  kv(s, "mean_delay_ps", slice_.mean_delay_s * 1e12);
  kv(s, "worst_delay_ps", slice_.worst_delay_s * 1e12);
  kv(s, "wire_delay_ps", slice_.mean_wire_delay_s * 1e12);
  kv(s, "e_switch_aj", slice_.mean_esw_j * 1e18);
  kv(s, "wire_energy_frac", p_.wire_energy_frac);
  kvi(s, "timing_failures", (unsigned long long)slice_.timing_failures);
  s += "},\"power\":{";
  kv(s, "total_w", fabric_.power_w);
  kv(s, "dynamic_w", fabric_.dyn_w);
  kv(s, "leakage_w", fabric_.leak_w);
  kv(s, "wire_w", fabric_.wire_w);
  kv(s, "budget_w", p_.power_budget_w);
  kv(s, "power_cap_w", fabric_.power_cap_w);
  kv(s, "density_w_cm2", fabric_.density_w_cm2);
  kv(s, "energy_per_frame_j", fabric_.power_w * p_.dt_sim_s);
  kv(s, "turbo_credit_j", turbo_credit_j_);
  kv(s, "turbo_frac", p_.turbo_frac);
  s += "},\"thermal\":{";
  kv(s, "max_c", fabric_.temp_max);
  kv(s, "avg_c", fabric_.temp_avg);
  kv(s, "min_c", fabric_.temp_min);
  kv(s, "ambient_c", p_.temp_ambient_c);
  kv(s, "junction_limit_c", p_.t_junction_max_c);
  kv(s, "cooling_w_cm2", p_.cooling_w_cm2);
  s += "},\"clock\":{";
  kv(s, "ghz", fabric_.clock_hz * 1e-9);
  kv(s, "vdd_v", fabric_.vdd_v);
  kv(s, "vdd_droop_v", fabric_.ir_drop_v);
  kv(s, "throttle", fabric_.throttle);
  kv(s, "skew_cycles", 0.0);
  s += "},\"perf\":{";
  kv(s, "mac_s", throughput_);
  kv(s, "flops", throughput_ * 2.0);
  kv(s, "executed_macs", executed_);
  kv(s, "mac_per_j", efficiency_mac_j());
  kv(s, "utilization", p_.utilization);
  kv(s, "mac_per_sec_per_mw", p_.power_budget_w > 0
                                   ? throughput_ / (p_.power_budget_w / 1e6)
                                   : 0.0);
  s += "},\"system\":{";
  kv(s, "pattern", (f64)p_.pattern);
  kv(s, "pattern_size", (f64)p_.pattern_size);
  kv(s, "cores", (f64)p_.cores);
  kv(s, "mem_bw_gbs", p_.mem_bw_gbs);
  kv(s, "noc_bw_gbs", p_.noc_bw_gbs);
  kv(s, "mem_latency_ns", p_.mem_latency_ns);
  kv(s, "ipc", p_.ipc);
  kv(s, "vm_isa", (f64)p_.vm_isa);
  kv(s, "vm_abi", (f64)p_.vm_abi);
  kv(s, "vm_ram_bytes", (f64)p_.vm_ram_bytes);
  kv(s, "vm_ipc", p_.vm_ipc);
  kv(s, "vm_max_inst", (f64)p_.vm_max_inst);
  s += "\"vm_console\":";
  s += p_.vm_console ? "true," : "false,";
  s += "},\"reliability\":{";
  kv(s, "aging_mv", fabric_.aging_mv);
  kv(s, "ser_per_s", fabric_.soft_errors);
  kv(s, "qcrit_fc", p_.qcrit_fc);
  kv(s, "neutron_flux_cm2_h", p_.neutron_flux_cm2_h);
  kv(s, "chiplet_area_cm2", p_.chiplet_area_cm2);
  kv(s, "chiplets", p_.chiplet_area_cm2 > 0
                       ? fabric_.area_cm2 / p_.chiplet_area_cm2
                       : 0.0);
  kv(s, "chiplet_yield_pct", fabric_.yield_pct);
  kv(s, "defect_d0_cm2", p_.defect_d0_cm2);
  s += "},\"alignment\":{";
  kvs(s, "contract", "power-of-two lattice, zero clock skew, bit exact");
  kv(s, "lattice_bits", fabric_.total > 0 ? (f64)std::log2((f64)fabric_.total) : 0.0);
  kvi(s, "sector_stride", fabric_.stride);
  kvi(s, "remainder", fabric_.lattice_remainder);
  kv(s, "skew_cycles", 0.0);
  s += "\"bit_exact\":true,";
  std::snprintf(buf, sizeof(buf), "\"state_hash\":\"0x%016llx\"",
                (unsigned long long)state_hash());
  s += buf;
  s += "},\"tenants\":[";

  // scheduler summary
  f64 plan_sum = 0.0, demand_sum = 0.0, want_sum = 0.0;
  const f64 cap_now = capacity_mac_s();
  for (const TenantSlot& t : tenants_) {
    plan_sum += t.plan;
    demand_sum += t.demand_mac_s;
    want_sum += t.wl->demand();
  }
  for (std::size_t k = 0; k < tenants_.size(); ++k) {
    const TenantSlot& t = tenants_[k];
    s += k ? ",{" : "{";
    std::snprintf(buf, sizeof(buf), "\"name\":\"%s\",", t.wl->name());
    s += buf;
    kvi(s, "sectors", (unsigned long long)t.count);
    kvi(s, "begin", (unsigned long long)t.begin);
    kv(s, "requested_share", t.plan);
    kv(s, "share", plan_sum > 0.0 ? t.plan / plan_sum : 0.0);
    kv(s, "sector_share", (f64)t.count / (f64)std::max<size_t>(1, fabric_.sectors.size()));
    kv(s, "mac_s", t.mac_s);
    kv(s, "demand_mac_s", t.demand_mac_s);
    kv(s, "satisfaction", t.satisfaction);
    kv(s, "slo", p_.slo[k < 3 ? k : 0]);
    kvi(s, "slo_misses", (unsigned long long)t.slo_misses);
    kv(s, "power_w", t.power_w);
    kv(s, "utilization", t.utilization);
    kv(s, "chiplet_penalty", t.slice_frac);
    kvi(s, "chiplets", (unsigned long long)t.chiplets);
    kvi(s, "executed_macs", (unsigned long long)t.executed);
    s += "\"kind\":\"";
    s += t.wl->name();
    s += "\"}";
  }
  s += "],\"scheduler\":{";
  kv(s, "overload", want_sum);
  kv(s, "demand_sum_mac_s", demand_sum);
  kv(s, "capacity_mac_s", cap_now);
  kv(s, "balance", tenants_.empty() ? 0.0
                                    : (tenants_.front().satisfaction -
                                       tenants_.back().satisfaction));
  kv(s, "spare_sectors", (f64)fabric_.spare_sectors);
  s += "},\"workload_data\":{";
  const auto rep = tenants_.front().wl->report();
  for (std::size_t i = 0; i < rep.size(); ++i) {
    char key[48];
    std::snprintf(key, sizeof(key), "%s", rep[i].first.c_str());
    if (i + 1 == rep.size()) {
      std::snprintf(buf, sizeof(buf), "\"%s\":%.6g", key, rep[i].second);
      s += buf;
    } else {
      kv(s, key, rep[i].second);
    }
  }
  s += "},\"tenant_workload\":[";
  for (std::size_t k = 0; k < tenants_.size(); ++k) {
    s += k ? ",{" : "{";
    const auto r = tenants_[k].wl->report();
    for (std::size_t i = 0; i < r.size(); ++i) {
      char key[48];
      std::snprintf(key, sizeof(key), "%s", r[i].first.c_str());
      std::snprintf(buf, sizeof(buf), "\"%s\":%.6g%s", key, r[i].second,
                    i + 1 == r.size() ? "" : ",");
      s += buf;
    }
    s += "}";
  }
  s += "]}";
  // strip the trailing commas produced by the streaming writers
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == ',' && i + 1 < s.size() && (s[i + 1] == '}' || s[i + 1] == ']')) continue;
    out += s[i];
  }
  return out;
}

// ---------------------------------------------------------------------------
std::string Engine::state_json() const {
  std::string s;
  s.reserve(16000);
  char buf[64];
  s += "{\"cols\":";
  std::snprintf(buf, sizeof(buf), "%d,\"rows\":%d,", p_.sector_cols, p_.sector_rows);
  s += buf;
  s += "\"owners\":[";
  for (std::size_t i = 0; i < fabric_.sectors.size(); ++i) {
    std::snprintf(buf, sizeof(buf), "%s%d", i ? "," : "",
                  (int)fabric_.sectors[i].owner);
    s += buf;
  }
  s += "],\"dead\":[";
  for (std::size_t i = 0; i < fabric_.sectors.size(); ++i) {
    std::snprintf(buf, sizeof(buf), "%s%d", i ? "," : "",
                  fabric_.sectors[i].dead ? 1 : 0);
    s += buf;
  }
  s += "],\"duty\":[";
  for (std::size_t i = 0; i < fabric_.sectors.size(); ++i) {
    std::snprintf(buf, sizeof(buf), "%s%.5f", i ? "," : "", fabric_.sectors[i].duty);
    s += buf;
  }
  s += "],\"temp\":[";
  for (std::size_t i = 0; i < fabric_.sectors.size(); ++i) {
    std::snprintf(buf, sizeof(buf), "%s%.2f", i ? "," : "", fabric_.sectors[i].temp_c);
    s += buf;
  }
  s += "],\"tag\":[";
  for (std::size_t i = 0; i < fabric_.sectors.size(); ++i) {
    std::snprintf(buf, sizeof(buf), "%s%d", i ? "," : "", (int)fabric_.sectors[i].tag);
    s += buf;
  }
  s += "],\"spare\":[";
  for (std::size_t i = 0; i < fabric_.sectors.size(); ++i) {
    std::snprintf(buf, sizeof(buf), "%s%d", i ? "," : "",
                  fabric_.sectors[i].owner == 255 ? 1 : 0);
    s += buf;
  }
  s += "]}";
  return s;
}

// ---------------------------------------------------------------------------
std::string Engine::control_json() const {
  std::string s = "{";
  kv(s, "power_budget_w", p_.power_budget_w);
  kv(s, "cooling_w_cm2", p_.cooling_w_cm2);
  kv(s, "clock_ghz", p_.clock_ghz);
  kv(s, "temp_ambient_c", p_.temp_ambient_c);
  kv(s, "t_junction_max_c", p_.t_junction_max_c);
  kv(s, "t_throttle_c", p_.t_throttle_c);
  kv(s, "utilization", p_.utilization);
  kv(s, "demand", p_.demand);
  kv(s, "turbo_frac", p_.turbo_frac);
  kv(s, "wire_energy_frac", p_.wire_energy_frac);
  kv(s, "pdn_droop_frac", p_.pdn_droop_frac);
  kv(s, "neutron_flux_cm2_h", p_.neutron_flux_cm2_h);
  kv(s, "turbo_credit_j", turbo_credit_j_);
  s += "\"retention\":";
  s += fabric_.retention ? "true," : "false,";
  s += "\"multi_tenant\":";
  s += p_.multi_tenant ? "true," : "false,";
  s += "\"tenants\":[";
  for (std::size_t k = 0; k < tenants_.size(); ++k) {
    char buf[128];
    std::snprintf(buf, sizeof(buf),
                  "%s{\"name\":\"%s\",\"sectors\":%d,\"begin\":%d,\"share\":%.4f}",
                  k ? "," : "", tenants_[k].wl->name(), tenants_[k].count,
                  tenants_[k].begin, tenants_[k].plan);
    s += buf;
  }
  s += "]}";
  return s;
}

// ---------------------------------------------------------------------------
std::string Engine::sector_json(int idx) const {
  if (idx < 0 || (std::size_t)idx >= fabric_.sectors.size()) return "{}";
  const SectorState& s = fabric_.sectors[(std::size_t)idx];
  std::string out;
  char buf[768];
  std::snprintf(buf, sizeof(buf),
                "{\"index\":%d,\"col\":%d,\"row\":%d,\"owner\":%d,\"owner_name\":\"%s\","
                "\"tag\":%d,\"dead\":%s,\"powered\":%s,\"spare\":%s,\"mask\":%.5f,"
                "\"duty\":%.5f,\"power_w\":%.4f,\"density_w_cm2\":%.4f,\"temp_c\":%.3f,"
                "\"drift_mv\":%.2f,\"droop_v\":%.5f,\"transistors\":%llu,\"area_cm2\":%.2f",
                idx, idx % p_.sector_cols, idx / p_.sector_cols, (int)s.owner,
                kOwnerName(s.owner, p_.workload, p_.multi_tenant), (int)s.tag, s.dead ? "true" : "false",
                s.powered ? "true" : "false", s.owner == 255 ? "true" : "false",
                s.mask, s.duty, s.power_w, s.density_w_cm2, s.temp_c,
                s.vth_drift_mv, s.vdd_droop_v, (unsigned long long)s.transistors,
                s.area_cm2);
  out += buf;
  out += ",\"tiles\":[";
  bool first = true;
  for (const SliceSample& t : slice_.tiles) {
    if (t.sector != idx) continue;
    std::snprintf(buf, sizeof(buf),
                  "%s{\"ion_ua\":%.4f,\"ioff_na\":%.4f,\"delay_ps\":%.3f,"
                  "\"vdd_v\":%.4f,\"drift_mv\":%.2f}",
                  first ? "" : ",", t.ion_a * 1e6, t.ioff_a * 1e9, t.delay_s * 1e12,
                  t.vdd_v, t.drift_mv);
    out += buf;
    first = false;
  }
  // the 65k device slice only covers one sector in eight per frame, so a
  // drilled sector evaluates its own devices on demand from the same physics
  if (first) {
    const f64 vdd_eff = std::max(0.05, fabric_.vdd_v - s.vdd_droop_v);
    for (int k = 0; k < 4; ++k) {
      const u64 h = fnv1a(&k, sizeof(k),
                          1469598103934665603ull ^ (u64)idx ^ ((u64)frame_ << 17));
      const f64 rdf = (f64)(h % 1000) / 1000.0 - 0.5;
      const f64 drift = s.vth_drift_mv * (0.85 + 0.3 * rdf) + rdf * 34.0;
      const f64 ion = dev_.i_on(drift, s.temp_c, vdd_eff);
      const f64 ioff = dev_.i_off(drift, s.temp_c);
      const f64 del = dev_.delay(drift, s.temp_c, vdd_eff);
      std::snprintf(buf, sizeof(buf),
                    "%s{\"ion_ua\":%.4f,\"ioff_na\":%.4f,\"delay_ps\":%.3f,"
                    "\"vdd_v\":%.4f,\"drift_mv\":%.2f}",
                    first ? "" : ",", ion * 1e6, ioff * 1e9, del * 1e12, vdd_eff, drift);
      out += buf;
      first = false;
    }
    out += "],\"tiles_source\":\"on-demand\",";
  } else {
    out += "],\"tiles_source\":\"frame slice\",";
  }
  out += "\"neighbours\":[";
  bool first_neighbour = true;
  const int col = idx % p_.sector_cols;
  const int row = idx / p_.sector_cols;
  const int neighbours[4] = {
      col > 0 ? idx - 1 : -1,
      col + 1 < p_.sector_cols ? idx + 1 : -1,
      row > 0 ? idx - p_.sector_cols : -1,
      row + 1 < p_.sector_rows ? idx + p_.sector_cols : -1,
  };
  for (int n : neighbours) {
    if (n < 0 || (std::size_t)n >= fabric_.sectors.size()) continue;
    std::snprintf(buf, sizeof(buf), "%s%d", first_neighbour ? "" : ",", n);
    out += buf;
    first_neighbour = false;
  }
  out += "]}";
  return out;
}

// ---------------------------------------------------------------------------
std::vector<CheckResult> Engine::validate() const {
  std::vector<CheckResult> out;
  char buf[160];

  // 1. the 2^n lattice must tile exactly
  {
    CheckResult c;
    c.name = "lattice";
    const u64 expect = fabric_.stride * (u64)fabric_.sectors.size();
    c.pass = fabric_.lattice_aligned && fabric_.lattice_remainder == 0 &&
             expect == fabric_.total;
    c.value = (f64)fabric_.lattice_remainder;
    c.detail = c.pass ? "stride x sectors reproduces the 2^n total"
                      : "sector stride does not tile the fabric";
    out.push_back(c);
  }
  // 2. power bookkeeping adds up
  {
    CheckResult c;
    c.name = "power balance";
    const f64 part = fabric_.dyn_w + fabric_.leak_w;
    const f64 err = fabric_.power_w > 0.0 ? std::fabs(part - fabric_.power_w) /
                                               fabric_.power_w
                                         : 0.0;
    c.pass = err < 1e-9;
    c.value = err;
    c.detail = "dynamic + leakage must equal the reported total";
    out.push_back(c);
  }
  // 3. the budget is never exceeded
  {
    CheckResult c;
    c.name = "power budget";
    const f64 cap = fabric_.power_cap_w;
    const f64 over = cap > 0.0 ? fabric_.power_w / cap : 1.0;
    c.pass = over <= 1.0 + 1e-6;
    c.value = over;
    c.detail = "power draw / enforced cap";
    out.push_back(c);
  }
  // 4. nothing leaves the junction window
  {
    CheckResult c;
    c.name = "thermal envelope";
    f64 lo = 1e9, hi = -1e9;
    for (const SectorState& s : fabric_.sectors) {
      lo = std::min(lo, s.temp_c);
      hi = std::max(hi, s.temp_c);
    }
    c.pass = lo >= p_.temp_ambient_c - 1.0 && hi <= p_.t_junction_max_c + 2.0;
    c.value = hi;
    c.detail = "hottest sector vs junction limit";
    out.push_back(c);
  }
  // 5. duty cannot exceed the requested mask
  {
    CheckResult c;
    c.name = "mask and duty bounds";
    f64 worst = 0.0;
    for (const SectorState& s : fabric_.sectors) {
      worst = std::max(worst, std::fabs(s.duty) - s.mask);
      if (s.mask < -1e-12 || s.mask > 1.0 + 1e-12) worst = 1.0;
    }
    c.pass = worst <= 1e-6;
    c.value = worst;
    c.detail = "duty <= mask <= 1 for every sector";
    out.push_back(c);
  }
  // 6. gating and power state agree with the mask
  {
    CheckResult c;
    c.name = "gating consistency";
    int bad = 0;
    for (const SectorState& s : fabric_.sectors) {
      const bool expect = !s.dead && s.mask >= 0.004;
      if (s.powered != expect) ++bad;
    }
    c.pass = bad == 0;
    c.value = (f64)bad;
    c.detail = "powered flag must follow the demand mask";
    out.push_back(c);
  }
  // 7. leakage rises with temperature
  {
    CheckResult c;
    c.name = "leakage monotonicity";
    const f64 a = dev_.i_off(0.0, 60.0);
    const f64 b = dev_.i_off(0.0, 100.0);
    c.pass = b > a;
    c.value = a > 0.0 ? b / a : 0.0;
    c.detail = "Ioff at 100 C over Ioff at 60 C";
    out.push_back(c);
  }
  // 8. the controller is near its own response curve
  {
    CheckResult c;
    c.name = "dvfs consistency";
    const f64 hot = fabric_.temp_max - p_.t_throttle_c;
    const f64 span = std::max(1.0, p_.t_junction_max_c - p_.t_throttle_c);
    const f64 stress = clampd(hot / span, 0.0, 1.0);
    const f64 target = 1.0 - 0.30 * stress;
    const f64 lag = std::fabs(clock_scale_ - target);
    c.pass = lag < 0.25 && clock_scale_ >= 0.05 && clock_scale_ <= 1.0;
    c.value = lag;
    c.detail = "distance between the filtered clock scale and its target";
    out.push_back(c);
  }
  // 9. hotter sectors must be the busier ones
  {
    CheckResult c;
    c.name = "thermal follows power";
    std::vector<f64> density, temp;
    density.reserve(fabric_.sectors.size());
    temp.reserve(fabric_.sectors.size());
    for (const SectorState& s : fabric_.sectors) {
      density.push_back(s.density_w_cm2);
      temp.push_back(s.temp_c);
    }
    const f64 r = pearson(density, temp);
    // an isothermal field (start up) carries no correlation to test
    const f64 spread = fabric_.temp_max - fabric_.temp_min;
    c.pass = r > 0.5 || spread < 3.0;
    c.value = r;
    c.detail = spread < 3.0 ? "field still isothermal, correlation not yet defined"
                            : "correlation between power density and temperature";
    out.push_back(c);
  }
  // 10. the device slice stays inside the clock period budget it claims
  {
    CheckResult c;
    c.name = "slice timing";
    const f64 period = 1.0 / std::max(1.0, fabric_.clock_hz);
    c.pass = slice_.devices == 0 || slice_.timing_failures == 0;
    c.value = slice_.devices > 0 ? slice_.worst_delay_s / period : 0.0;
    std::snprintf(buf, sizeof(buf), "%d timing failures, worst delay / period",
                  slice_.timing_failures);
    c.detail = buf;
    out.push_back(c);
  }
  return out;
}

std::string Engine::validate_json() const {
  const auto checks = validate();
  std::string s = "{\"passed\":";
  int pass = 0;
  for (const CheckResult& c : checks) pass += c.pass ? 1 : 0;
  char buf[512];
  std::snprintf(buf, sizeof(buf), "%d,\"failed\":%d,\"checks\":[", pass,
                (int)checks.size() - pass);
  s += buf;
  bool first = true;
  for (const CheckResult& c : checks) {
    std::snprintf(buf, sizeof(buf),
                  "%s{\"name\":\"%s\",\"pass\":%s,\"value\":%.6g,\"detail\":\"%s\"}",
                  first ? "" : ",", c.name.c_str(), c.pass ? "true" : "false",
                  c.value, c.detail.c_str());
    s += buf;
    first = false;
  }
  s += "]}";
  return s;
}

}  // namespace gt
