// General-Transistor - C ABI implementation
#include "gt/capi.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "gt/core.hpp"
#include "gt/system.hpp"

using gt::Engine;
using gt::Params;

namespace {

Params to_params(const gt_params* p) {
  Params q;
  if (!p) return q;
  q.total_transistors = p->total_transistors;
  q.sector_cols = (gt::i32)p->sector_cols;
  q.sector_rows = (gt::i32)p->sector_rows;
  q.exact_tiles = (gt::i32)p->exact_tiles;
  q.tile_log2 = (gt::i32)p->tile_log2;
  q.workload = (gt::Workload)(int)p->workload;
  q.seed = p->seed;
  q.node_nm = p->node_nm;
  q.vdd = p->vdd;
  q.clock_ghz = p->clock_ghz;
  q.temp_ambient_c = p->temp_ambient_c;
  q.t_junction_max_c = p->t_junction_max_c;
  q.t_throttle_c = p->t_throttle_c;
  q.density_mtr_mm2 = p->density_mtr_mm2;
  q.c_eff_ff = p->c_eff_ff;
  q.i_off_na = p->i_off_na;
  q.vth0_mv = p->vth0_mv;
  q.alpha = p->alpha;
  q.ss_mv_dec = p->ss_mv_dec;
  q.tc_vt_mv_k = p->tc_vt_mv_k;
  q.power_budget_w = p->power_budget_w;
  q.cooling_w_cm2 = p->cooling_w_cm2;
  q.cool_delta_k = p->cool_delta_k;
  q.gated_leak_ratio = p->gated_leak_ratio;
  q.utilization = p->utilization;
  q.demand = p->demand;
  q.dt_sim_s = p->dt_sim_s;
  q.multi_tenant = p->multi_tenant != 0;
  q.share[0] = p->share_ai;
  q.share[1] = p->share_robot;
  q.share[2] = p->share_super;
  q.slo[0] = p->slo_ai;
  q.slo[1] = p->slo_robot;
  q.slo[2] = p->slo_super;
  q.wire_energy_frac = p->wire_energy_frac;
  q.wire_delay_frac = p->wire_delay_frac;
  q.pdn_droop_frac = p->pdn_droop_frac;
  q.turbo_frac = p->turbo_frac;
  q.qcrit_fc = p->qcrit_fc;
  q.neutron_flux_cm2_h = p->neutron_flux_cm2_h;
  q.ser_sensitive_frac = p->ser_sensitive_frac;
  q.defect_d0_cm2 = p->defect_d0_cm2;
  q.chiplet_area_cm2 = p->chiplet_area_cm2;
  q.chiplet_cols = (gt::i32)p->chiplet_cols;
  q.chiplet_rows = (gt::i32)p->chiplet_rows;
  q.remote_link_penalty = p->remote_link_penalty;
  q.pattern = (gt::i32)p->pattern;
  q.pattern_size = (gt::i32)p->pattern_size;
  q.cores = (gt::i32)p->cores;
  q.mem_bw_gbs = p->mem_bw_gbs;
  q.noc_bw_gbs = p->noc_bw_gbs;
  q.mem_latency_ns = p->mem_latency_ns;
  q.ipc = p->ipc;
  q.vm_isa = (gt::i32)p->vm_isa;
  q.vm_abi = (gt::i32)p->vm_abi;
  q.vm_ram_bytes = p->vm_ram_bytes;
  q.vm_ipc = p->vm_ipc;
  q.vm_max_inst = p->vm_max_inst;
  q.vm_console = p->vm_console != 0;
  return q;
}

bool valid_auto_mode(int32_t mode) { return mode >= 0 && mode <= 2; }

// snprintf-style contract: always return the full payload length so a caller
// can size its buffer and retry.  The buffer receives at most cap-1 bytes plus
// the NUL terminator.
int copy_out(const std::string& s, char* buf, int32_t cap) {
  if (buf && cap > 0) {
    const std::size_t n = std::min<std::size_t>(s.size(), (std::size_t)cap - 1);
    std::memcpy(buf, s.data(), n);
    buf[n] = '\0';
  }
  const std::size_t limit =
      (std::size_t)std::numeric_limits<int32_t>::max();
  return (int32_t)std::min(s.size(), limit);
}

}  // namespace

struct gt_engine {
  Engine* impl = nullptr;
  std::vector<gt::u8> frame;
};

extern "C" {

GT_API void gt_params_default(gt_params* p) {
  if (!p) return;
  std::memset(p, 0, sizeof(*p));
  Params q;
  p->total_transistors = q.total_transistors;
  p->sector_cols = q.sector_cols;
  p->sector_rows = q.sector_rows;
  p->exact_tiles = q.exact_tiles;
  p->tile_log2 = q.tile_log2;
  p->workload = (int64_t)q.workload;
  p->seed = q.seed;
  p->node_nm = q.node_nm;
  p->vdd = q.vdd;
  p->clock_ghz = q.clock_ghz;
  p->temp_ambient_c = q.temp_ambient_c;
  p->t_junction_max_c = q.t_junction_max_c;
  p->t_throttle_c = q.t_throttle_c;
  p->density_mtr_mm2 = q.density_mtr_mm2;
  p->c_eff_ff = q.c_eff_ff;
  p->i_off_na = q.i_off_na;
  p->vth0_mv = q.vth0_mv;
  p->alpha = q.alpha;
  p->ss_mv_dec = q.ss_mv_dec;
  p->tc_vt_mv_k = q.tc_vt_mv_k;
  p->power_budget_w = q.power_budget_w;
  p->cooling_w_cm2 = q.cooling_w_cm2;
  p->cool_delta_k = q.cool_delta_k;
  p->gated_leak_ratio = q.gated_leak_ratio;
  p->utilization = q.utilization;
  p->demand = q.demand;
  p->dt_sim_s = q.dt_sim_s;
  p->multi_tenant = q.multi_tenant ? 1 : 0;
  p->share_ai = q.share[0];
  p->share_robot = q.share[1];
  p->share_super = q.share[2];
  p->slo_ai = q.slo[0];
  p->slo_robot = q.slo[1];
  p->slo_super = q.slo[2];
  p->wire_energy_frac = q.wire_energy_frac;
  p->wire_delay_frac = q.wire_delay_frac;
  p->pdn_droop_frac = q.pdn_droop_frac;
  p->turbo_frac = q.turbo_frac;
  p->qcrit_fc = q.qcrit_fc;
  p->neutron_flux_cm2_h = q.neutron_flux_cm2_h;
  p->ser_sensitive_frac = q.ser_sensitive_frac;
  p->defect_d0_cm2 = q.defect_d0_cm2;
  p->chiplet_area_cm2 = q.chiplet_area_cm2;
  p->chiplet_cols = q.chiplet_cols;
  p->chiplet_rows = q.chiplet_rows;
  p->remote_link_penalty = q.remote_link_penalty;
  p->pattern = q.pattern;
  p->pattern_size = q.pattern_size;
  p->cores = q.cores;
  p->mem_bw_gbs = q.mem_bw_gbs;
  p->noc_bw_gbs = q.noc_bw_gbs;
  p->mem_latency_ns = q.mem_latency_ns;
  p->ipc = q.ipc;
  p->vm_isa = q.vm_isa;
  p->vm_abi = q.vm_abi;
  p->vm_ram_bytes = q.vm_ram_bytes;
  p->vm_ipc = q.vm_ipc;
  p->vm_max_inst = q.vm_max_inst;
  p->vm_console = q.vm_console ? 1 : 0;
}

GT_API gt_engine* gt_create(const gt_params* p) {
  gt_engine* e = new (std::nothrow) gt_engine();
  if (!e) return nullptr;
  try {
    e->impl = new (std::nothrow) Engine(to_params(p));
  } catch (...) {
    // invalid geometry / non-finite parameters are rejected, never a crash
    delete e;
    return nullptr;
  }
  if (!e->impl) {
    delete e;
    return nullptr;
  }
  e->frame.assign((std::size_t)(gt::kFrameW * gt::kFrameH) * 4u, 0);
  return e;
}

GT_API void gt_destroy(gt_engine* e) {
  if (!e) return;
  delete e->impl;
  delete e;
}

GT_API int32_t gt_step(gt_engine* e) {
  if (!e || !e->impl) return -1;
  e->impl->step();
  return (int32_t)(e->impl->frame_index() & 0xFFFFFFFFull);
}

GT_API int32_t gt_display_size(int32_t* w, int32_t* h) {
  if (w) *w = gt::kFrameW;
  if (h) *h = gt::kFrameH;
  return 0;
}

GT_API int32_t gt_render(gt_engine* e, uint8_t* rgba) {
  if (!e || !e->impl || !rgba) return -1;
  const gt::Frame& f = e->impl->render();
  if (f.rgba.size() != e->frame.size()) return -2;
  std::memcpy(rgba, f.rgba.data(), e->frame.size());
  return 0;
}

GT_API int32_t gt_metrics(gt_engine* e, gt_metrics_t* out) {
  if (!e || !e->impl || !out) return -1;
  std::memset(out, 0, sizeof(*out));
  const gt::Engine& eng = *e->impl;
  const gt::FabricState& fb = eng.fabric();
  const gt::DeviceSlice& sl = eng.slice();
  out->frame = (int64_t)eng.frame_index();
  out->sim_time_s = eng.sim_time_s();
  out->total_transistors = fb.total;
  out->active_transistors = fb.active;
  out->sector_stride = fb.stride;
  out->exact_devices = sl.devices;
  out->evaluations = sl.evaluations;
  out->switches_per_frame = fb.switches;
  out->state_hash = eng.state_hash();
  out->lattice_aligned = fb.lattice_aligned ? 1 : 0;
  out->lattice_remainder = (int64_t)fb.lattice_remainder;
  out->sectors_total = (int64_t)fb.sectors.size();
  out->sectors_powered = fb.powered_sectors;
  out->timing_failures = sl.timing_failures;
  out->workload = eng.multi_tenant() ? (int64_t)gt::Workload::Multi
                                    : (int64_t)eng.params().workload;
  out->active_fraction = fb.total ? (double)fb.active / (double)fb.total : 0.0;
  out->area_cm2 = fb.area_cm2;
  out->power_w = fb.power_w;
  out->dynamic_w = fb.dyn_w;
  out->leakage_w = fb.leak_w;
  out->budget_w = eng.params().power_budget_w;
  out->temp_max_c = fb.temp_max;
  out->temp_avg_c = fb.temp_avg;
  out->temp_min_c = fb.temp_min;
  out->clock_ghz = fb.clock_hz * 1e-9;
  out->vdd_v = fb.vdd_v;
  out->throttle = fb.throttle;
  out->mac_s = eng.throughput_mac_s();
  out->executed_macs = eng.executed_macs();
  out->mac_per_j = eng.efficiency_mac_j();
  out->mean_ion_ua = sl.mean_ion_a * 1e6;
  out->mean_ioff_na = sl.mean_ioff_a * 1e9;
  out->mean_delay_ps = sl.mean_delay_s * 1e12;
  out->aging_mv = fb.aging_mv;
  out->chiplet_yield_pct = fb.yield_pct;
  out->wl_count = 0;
  for (const auto& kv : eng.workload().report()) {
    if (out->wl_count >= 16) break;
    out->wl_values[out->wl_count++] = kv.second;
  }

  out->spare_sectors = fb.spare_sectors;
  out->dead_sectors = fb.dead_sectors;
  out->wire_w = fb.wire_w;
  out->ir_drop_v = fb.ir_drop_v;
  out->ser_per_s = fb.soft_errors;
  out->turbo_credit_j = eng.turbo_credit_j();
  const std::vector<gt::TenantSlot>& tn = eng.tenants();
  out->tenant_count = (int64_t)std::min<std::size_t>(tn.size(), 3);
  double demand_sum = 0.0, want_sum = 0.0;
  for (const gt::TenantSlot& t : tn) {
    demand_sum += t.demand_mac_s;
    want_sum += t.wl->demand();
  }
  out->overload = want_sum;
  for (int i = 0; i < out->tenant_count; ++i) {
    const gt::TenantSlot& t = tn[(std::size_t)i];
    out->tenant_share[i] = t.plan;
    out->tenant_satisfaction[i] = t.satisfaction;
    out->tenant_mac_s[i] = t.mac_s;
    out->tenant_power_w[i] = t.power_w;
    out->tenant_sectors[i] = t.count;
    out->tenant_slo_misses[i] = (int64_t)t.slo_misses;
    out->tenant_wl_count[i] = 0;
    for (const auto& kv : t.wl->report()) {
      if (out->tenant_wl_count[i] >= 8) break;
      out->tenant_wl_values[i * 8 + out->tenant_wl_count[i]++] = kv.second;
    }
  }
  return 0;
}

GT_API int32_t gt_metrics_json(gt_engine* e, char* buf, int32_t cap) {
  if (!e || !e->impl) return -1;
  return copy_out(e->impl->metrics_json(), buf, cap);
}

GT_API int32_t gt_state_json(gt_engine* e, char* buf, int32_t cap) {
  if (!e || !e->impl) return -1;
  return copy_out(e->impl->state_json(), buf, cap);
}

GT_API uint64_t gt_state_hash(gt_engine* e) {
  if (!e || !e->impl) return 0;
  return e->impl->state_hash();
}

GT_API int32_t gt_version(char* buf, int32_t cap) {
  char tmp[64];
  std::snprintf(tmp, sizeof(tmp), "%d.%d.%d", gt::kMajor, gt::kMinor, gt::kPatch);
  return copy_out(tmp, buf, cap);
}

GT_API int32_t gt_set_control(gt_engine* e, const char* key, double value) {
  if (!e || !e->impl || !key) return -1;
  return e->impl->set_control(std::string(key), value) ? 0 : -2;
}

GT_API int32_t gt_control_json(gt_engine* e, char* buf, int32_t cap) {
  if (!e || !e->impl) return -1;
  return copy_out(e->impl->control_json(), buf, cap);
}

GT_API int32_t gt_kill_sector(gt_engine* e, int32_t idx, int32_t dead) {
  if (!e || !e->impl) return -1;
  e->impl->kill_sector((int)idx, dead != 0);
  return 0;
}

GT_API int32_t gt_sector_json(gt_engine* e, int32_t idx, char* buf, int32_t cap) {
  if (!e || !e->impl) return -1;
  return copy_out(e->impl->sector_json((int)idx), buf, cap);
}

GT_API int32_t gt_validate_json(gt_engine* e, char* buf, int32_t cap) {
  if (!e || !e->impl) return -1;
  return copy_out(e->impl->validate_json(), buf, cap);
}

GT_API int32_t gt_probe_system(gt_system_specs_t* out) {
  if (!out) return -1;
  const gt::SystemSpecs s = gt::probe_system();
  std::memset(out, 0, sizeof(*out));
  out->logical_cores = s.logical_cores;
  out->physical_cores = s.physical_cores;
  out->total_ram_bytes = s.total_ram_bytes;
  out->available_ram_bytes = s.available_ram_bytes;
  out->page_size = s.page_size;
  out->l1_cache_bytes = s.l1_cache_bytes;
  out->l2_cache_bytes = s.l2_cache_bytes;
  out->l3_cache_bytes = s.l3_cache_bytes;
  return 0;
}

GT_API int32_t gt_system_json(char* buf, int32_t cap) {
  return copy_out(gt::system_json(gt::probe_system()), buf, cap);
}

GT_API int32_t gt_auto_specs(int32_t mode, gt_auto_specs_t* out) {
  if (!out) return -1;
  if (!valid_auto_mode(mode)) return -2;
  const gt::AutoSpecs a =
      gt::auto_specs(static_cast<gt::AutoMode>(mode));
  std::memset(out, 0, sizeof(*out));
  out->mode = mode;
  out->cores = a.cores;
  out->exact_tiles = a.exact_tiles;
  out->pattern_size = a.pattern_size;
  out->vm_ram_bytes = a.vm_ram_bytes;
  out->vm_ipc = a.vm_ipc;
  out->vm_max_inst = a.vm_max_inst;
  return 0;
}

GT_API int32_t gt_auto_specs_json(int32_t mode, char* buf, int32_t cap) {
  if (!valid_auto_mode(mode)) return -1;
  const gt::AutoSpecs a =
      gt::auto_specs(static_cast<gt::AutoMode>(mode));
  return copy_out(gt::auto_specs_json(a), buf, cap);
}

GT_API int32_t gt_params_auto(gt_params* p, int32_t mode) {
  if (!p) return -1;
  if (!valid_auto_mode(mode)) return -2;
  const gt::AutoSpecs a =
      gt::auto_specs(static_cast<gt::AutoMode>(mode));
  // Only the host-bound fields are replaced; the caller's fabric, package and
  // workload settings are left untouched.
  p->cores = a.cores;
  p->exact_tiles = a.exact_tiles;
  p->pattern_size = a.pattern_size;
  p->vm_ram_bytes = a.vm_ram_bytes;
  p->vm_ipc = a.vm_ipc;
  p->vm_max_inst = a.vm_max_inst;
  return 0;
}

GT_API int32_t gt_workload_console(gt_engine* e, char* buf, int32_t cap) {
  if (!e || !e->impl) return -1;
  return copy_out(e->impl->workload().console(), buf, cap);
}

GT_API int64_t gt_block_load(gt_engine* e, const uint8_t* data, int64_t n) {
  if (!e || !e->impl || !data || n <= 0) return -1;
  return (int64_t)e->impl->workload_mut().block_load(
      reinterpret_cast<const gt::u8*>(data), (gt::u64)n);
}

GT_API int64_t gt_block_read(gt_engine* e, int64_t lba, uint8_t* buf,
                             int64_t count) {
  if (!e || !e->impl || !buf || count <= 0) return -1;
  return (int64_t)e->impl->workload_mut().block_read(
      (gt::u64)lba, reinterpret_cast<gt::u8*>(buf), (gt::u64)count);
}

GT_API int64_t gt_block_sectors(gt_engine* e) {
  if (!e || !e->impl) return 0;
  return (int64_t)e->impl->workload().block_sectors();
}

GT_API int32_t gt_block_sector_size(gt_engine* e) {
  if (!e || !e->impl) return 0;
  return (int32_t)e->impl->workload().block_sector_size();
}

}  // extern "C"
