// General-Transistor - stable C ABI (consumed through Python ctypes)
#ifndef GT_CAPI_H
#define GT_CAPI_H

#include <stdint.h>

#ifdef _WIN32
#define GT_API __declspec(dllexport)
#else
#define GT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gt_engine gt_engine;

// every field is 8 bytes wide so the layout is identical in C and ctypes
typedef struct {
  uint64_t total_transistors;
  int64_t sector_cols;
  int64_t sector_rows;
  int64_t exact_tiles;
  int64_t tile_log2;
  int64_t workload;  // 0 = ai, 1 = robot, 2 = super, 3 = multi, 4 = pattern
  uint64_t seed;
  double node_nm;
  double vdd;
  double clock_ghz;
  double temp_ambient_c;
  double t_junction_max_c;
  double t_throttle_c;
  double density_mtr_mm2;
  double c_eff_ff;
  double i_off_na;
  double vth0_mv;
  double alpha;
  double ss_mv_dec;
  double tc_vt_mv_k;
  double power_budget_w;
  double cooling_w_cm2;
  double cool_delta_k;
  double gated_leak_ratio;
  double utilization;
  double demand;
  double dt_sim_s;

  /* multi-tenant scheduling */
  int64_t multi_tenant;
  double share_ai;
  double share_robot;
  double share_super;
  double slo_ai;
  double slo_robot;
  double slo_super;

  /* interconnect, power delivery, reliability */
  double wire_energy_frac;
  double wire_delay_frac;
  double pdn_droop_frac;
  double turbo_frac;
  double qcrit_fc;
  double neutron_flux_cm2_h;
  double ser_sensitive_frac;
  double defect_d0_cm2;
  double chiplet_area_cm2;
  int64_t chiplet_cols;
  int64_t chiplet_rows;
  double remote_link_penalty;

  /* full-system pattern simulation (appended: preserves the original layout) */
  int64_t pattern;          /* 0 wave, 1 diffusion, 2 graph, 3 tensor, 4 cellular, 5 fft */
  int64_t pattern_size;     /* pattern domain edge, 8..256 */
  int64_t cores;            /* latency / scheduling parallelism */
  double mem_bw_gbs;        /* aggregate memory bandwidth, GB/s */
  double noc_bw_gbs;        /* aggregate mesh network bandwidth, GB/s */
  double mem_latency_ns;    /* memory latency, ns */
  double ipc;               /* MACs retired per core-cycle */

  /* guest VM workload (appended: preserves the original layout) */
  int64_t vm_isa;           /* 0 x86-64, 1 aarch64, 2 riscv64 */
  int64_t vm_abi;           /* 0 Linux, 1 Windows NT */
  uint64_t vm_ram_bytes;    /* guest physical RAM */
  double vm_ipc;            /* guest instructions per fabric cycle (scaled) */
  uint64_t vm_max_inst;     /* hard per-frame guest instruction cap */
  int64_t vm_console;       /* 1 = expose the guest console */
} gt_params;

/* host probe results: all scalar fields are 8 bytes wide */
typedef struct {
  int64_t logical_cores;
  int64_t physical_cores;
  uint64_t total_ram_bytes;
  uint64_t available_ram_bytes;
  uint64_t page_size;
  uint64_t l1_cache_bytes;
  uint64_t l2_cache_bytes;
  uint64_t l3_cache_bytes;
} gt_system_specs_t;

/* automatic host-derived settings (mode: 0 safe, 1 auto, 2 max) */
typedef struct {
  int64_t mode;
  int64_t cores;
  int64_t exact_tiles;
  int64_t pattern_size;
  uint64_t vm_ram_bytes;
  double vm_ipc;
  uint64_t vm_max_inst;
} gt_auto_specs_t;

typedef struct {
  int64_t frame;
  double sim_time_s;
  uint64_t total_transistors;
  uint64_t active_transistors;
  uint64_t sector_stride;
  uint64_t exact_devices;
  uint64_t evaluations;
  uint64_t switches_per_frame;
  uint64_t state_hash;
  int64_t lattice_aligned;
  int64_t lattice_remainder;
  int64_t sectors_total;
  int64_t sectors_powered;
  int64_t timing_failures;
  int64_t workload;
  double active_fraction;
  double area_cm2;
  double power_w;
  double dynamic_w;
  double leakage_w;
  double budget_w;
  double temp_max_c;
  double temp_avg_c;
  double temp_min_c;
  double clock_ghz;
  double vdd_v;
  double throttle;
  double mac_s;
  double executed_macs;
  double mac_per_j;
  double mean_ion_ua;
  double mean_ioff_na;
  double mean_delay_ps;
  double aging_mv;
  double chiplet_yield_pct;
  double wl_values[16];
  int64_t wl_count;

  /* scheduler and physics additions */
  int64_t spare_sectors;
  int64_t dead_sectors;
  int64_t tenant_count;
  double wire_w;
  double ir_drop_v;
  double ser_per_s;
  double turbo_credit_j;
  double overload;
  double tenant_share[3];
  double tenant_satisfaction[3];
  double tenant_mac_s[3];
  double tenant_power_w[3];
  int64_t tenant_sectors[3];
  int64_t tenant_slo_misses[3];

  /* per-tenant workload reports: 8 values per tenant, in ai/robot/super order.
     wl_values above remains the primary tenant's report for compatibility. */
  double tenant_wl_values[24];
  int64_t tenant_wl_count[3];
} gt_metrics_t;

GT_API void gt_params_default(gt_params* p);
GT_API gt_engine* gt_create(const gt_params* p);
GT_API void gt_destroy(gt_engine* e);
GT_API int32_t gt_step(gt_engine* e);
GT_API int32_t gt_display_size(int32_t* w, int32_t* h);
GT_API int32_t gt_render(gt_engine* e, uint8_t* rgba);
GT_API int32_t gt_metrics(gt_engine* e, gt_metrics_t* out);
GT_API int32_t gt_metrics_json(gt_engine* e, char* buf, int32_t cap);
GT_API int32_t gt_state_json(gt_engine* e, char* buf, int32_t cap);
GT_API uint64_t gt_state_hash(gt_engine* e);
GT_API int32_t gt_version(char* buf, int32_t cap);

/* live controls, fault injection, physics validation */
GT_API int32_t gt_set_control(gt_engine* e, const char* key, double value);
GT_API int32_t gt_control_json(gt_engine* e, char* buf, int32_t cap);
GT_API int32_t gt_kill_sector(gt_engine* e, int32_t idx, int32_t dead);
GT_API int32_t gt_sector_json(gt_engine* e, int32_t idx, char* buf, int32_t cap);
GT_API int32_t gt_validate_json(gt_engine* e, char* buf, int32_t cap);

/* host probe and automatic spec selection */
GT_API int32_t gt_probe_system(gt_system_specs_t* out);
GT_API int32_t gt_system_json(char* buf, int32_t cap);
GT_API int32_t gt_auto_specs(int32_t mode, gt_auto_specs_t* out);
GT_API int32_t gt_auto_specs_json(int32_t mode, char* buf, int32_t cap);
GT_API int32_t gt_params_auto(gt_params* p, int32_t mode);

/* serial console of the active guest workload (empty for other workloads) */
GT_API int32_t gt_workload_console(gt_engine* e, char* buf, int32_t cap);

/* back the guest block device with real media sectors (pop-os / vm).
   gt_block_load copies n bytes of 512-byte sectors into the device and returns
   the number stored; gt_block_read reads one sector back through the emulator;
   gt_block_sectors / gt_block_sector_size report the device geometry.  All are
   no-ops (0) for workloads without a block device. */
GT_API int64_t gt_block_load(gt_engine* e, const uint8_t* data, int64_t n);
GT_API int64_t gt_block_read(gt_engine* e, int64_t lba, uint8_t* buf, int64_t count);
GT_API int64_t gt_block_sectors(gt_engine* e);
GT_API int32_t gt_block_sector_size(gt_engine* e);

#ifdef __cplusplus
}
#endif

#endif  // GT_CAPI_H
