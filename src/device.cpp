// General-Transistor - device physics
//
// A compact, deterministic "BSIM-lite" model. Not a replacement for a full
// compact model, but it reproduces the four effects that dominate a
// wafer-scale fabric: threshold roll-off with temperature, subthreshold
// leakage growth, velocity-saturated drive current and dynamic energy.
#include <cmath>
#include <cstdio>

#include "gt/core.hpp"

namespace gt {

void DeviceModel::configure(const Params& p) {
  vdd_ = p.vdd;
  c_eff_ = p.c_eff_ff * 1e-15;
  i_off_ = p.i_off_na * 1e-9;
  vth0_ = p.vth0_mv * 1e-3;
  alpha_ = p.alpha;
  ss_ = p.ss_mv_dec * 1e-3;
  tc_vt_ = p.tc_vt_mv_k * 1e-3;
  // reference drive current at nominal overdrive (Vdd - Vth0 ~ 0.48 V)
  f64 vov_ref = p.vdd - p.vth0_mv * 1e-3;
  if (vov_ref < 0.05) vov_ref = 0.05;
  (void)vov_ref;
  i_on_ref_ = 2.0e-5;

  wire_frac_ = p.wire_energy_frac < 0.0 ? 0.0 : p.wire_energy_frac;
  wire_delay_frac_ = p.wire_delay_frac < 0.0 ? 0.0 : p.wire_delay_frac;
  if (wire_delay_frac_ > 0.95) wire_delay_frac_ = 0.95;
  qcrit_ = p.qcrit_fc > 0.0 ? p.qcrit_fc * 1e-15 : 1e-22;
  flux_h_ = p.neutron_flux_cm2_h < 0.0 ? 0.0 : p.neutron_flux_cm2_h;
  ser_frac_ = p.ser_sensitive_frac < 0.0 ? 0.0 : p.ser_sensitive_frac;
  d0_ = p.defect_d0_cm2 < 0.0 ? 0.0 : p.defect_d0_cm2;
  droop_frac_ = p.pdn_droop_frac < 0.0 ? 0.0 : p.pdn_droop_frac;
}

f64 DeviceModel::vth(f64 drift_mv, f64 temp_c) const {
  // NBTI/HCI drift raises Vth, temperature lowers it
  return vth0_ + drift_mv * 1e-3 + tc_vt_ * (temp_c - 25.0);
}

f64 DeviceModel::ss_decade(f64 temp_c) const {
  // subthreshold swing degrades roughly linearly with temperature (kT/q)
  return ss_ * (1.0 + (temp_c - 25.0) / 300.0);
}

f64 DeviceModel::i_off(f64 drift_mv, f64 temp_c) const {
  const f64 dv = vth0_ - vth(drift_mv, temp_c);  // positive when Vth is lower
  const f64 decades = dv / ss_decade(temp_c);
  const f64 tscale = std::pow((temp_c + 273.15) / 298.15, 2.0);
  return i_off_ * std::pow(10.0, decades) * tscale;
}

f64 DeviceModel::i_on(f64 drift_mv, f64 temp_c) const {
  return i_on(drift_mv, temp_c, vdd_);
}

f64 DeviceModel::i_on(f64 drift_mv, f64 temp_c, f64 vdd) const {
  f64 vov = vdd - vth(drift_mv, temp_c);
  if (vov < 1e-3) vov = 1e-3;
  const f64 vov_ref = 0.48;
  const f64 tscale = 1.0 - 0.0018 * (temp_c - 25.0);  // mobility degradation
  return i_on_ref_ * std::pow(vov / vov_ref, alpha_) * (tscale > 0.4 ? tscale : 0.4);
}

f64 DeviceModel::delay(f64 drift_mv, f64 temp_c) const {
  return delay(drift_mv, temp_c, vdd_);
}

f64 DeviceModel::delay(f64 drift_mv, f64 temp_c, f64 vdd) const {
  // critical path = gate (C*Vdd/Ion, fan-out 1.6) + interconnect share, so the
  // gate term is normalised by the fraction of the path that stays inside it
  const f64 rail = vdd < 0.05 ? 0.05 : vdd;
  f64 vov = rail - vth(drift_mv, temp_c);
  if (vov < 1e-3) vov = 1e-3;
  const f64 vov_ref = 0.48;
  const f64 tscale = 1.0 - 0.0018 * (temp_c - 25.0);
  const f64 ion = i_on_ref_ * std::pow(vov / vov_ref, alpha_) *
                  (tscale > 0.4 ? tscale : 0.4);
  const f64 gate = 1.6 * c_eff_ * rail / ion;
  return gate / (1.0 - wire_delay_frac_);
}

f64 DeviceModel::e_switch(f64 vdd) const {
  return 0.5 * c_eff_ * vdd * vdd;
}

f64 DeviceModel::e_switch_total(f64 vdd) const {
  // dynamic energy is spent charging the gate plus the wires that drive it
  return 0.5 * c_eff_ * vdd * vdd * (1.0 + wire_frac_);
}

f64 DeviceModel::ser_per_s(f64 area_cm2, f64 vdd) const {
  // a neutron hit upsets a node when the collected charge exceeds Qcrit; the
  // collected charge scales with the node capacitance and the local rail, so
  // lowering Vdd raises the soft error rate
  const f64 qcol = 0.5 * c_eff_ * (vdd > 0.02 ? vdd : 0.02);
  const f64 qc = qcrit_ > 1e-30 ? qcrit_ : 1e-30;
  const f64 prob = std::exp(-qc / (qcol > 1e-30 ? qcol : 1e-30));
  return (flux_h_ / 3600.0) * area_cm2 * ser_frac_ * prob;
}

f64 DeviceModel::yield_pct(f64 chiplet_area_cm2) const {
  // Poisson yield: a chiplet is good when it collects no fatal defect
  const f64 a = chiplet_area_cm2 > 0.0 ? chiplet_area_cm2 : 0.0;
  return 100.0 * std::exp(-d0_ * a);
}

f64 DeviceModel::droop_v(f64 density_w_cm2, f64 vdd) const {
  f64 frac = droop_frac_ * (density_w_cm2 > 0.0 ? density_w_cm2 : 0.0);
  if (frac > 0.35) frac = 0.35;
  return frac * vdd;
}

}  // namespace gt
