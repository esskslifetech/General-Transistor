"""General-Transistor test suite.

Run with ``pytest tests`` or plainly ``python tests/test_core.py``.
The tests exercise the native core through the same ctypes ABI the
CLI uses, so a green run means the shipped binary really works.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from generaltransistor import (  # noqa: E402
    AUTO_MODES,
    DEFAULT_PARAMS,
    VM_ABIS,
    VM_ISAS,
    WORKLOADS,
    apply_auto_specs,
    auto_specs,
    create_engine,
    decode_trace,
    encode_trace,
    plot_png,
    probe_system,
    render_ansi,
    snapshot_png,
)
from generaltransistor.display import FONT, fit_text, text_width  # noqa: E402

FRAME_W, FRAME_H = 320, 180


def test_native_library_is_present() -> None:
    engine = create_engine()
    assert engine.metrics()["workload"] in WORKLOADS
    engine.close()


def test_fabric_lattice_is_exact() -> None:
    total = DEFAULT_PARAMS["total_transistors"]
    assert total == 2 ** 52 == 4_503_599_627_370_496
    assert total & (total - 1) == 0, "fabric must be a power of two"

    engine = create_engine()
    engine.step()
    fab = engine.metrics()["fabric"]
    assert fab["total_transistors"] == total
    assert fab["sector_stride"] * fab["sectors"] == total
    assert fab["lattice_remainder"] == 0
    assert fab["sector_stride"] % 1024 == 0, "sector stride must divide into tiles"
    engine.close()


def test_determinism_state_hash() -> None:
    hashes = []
    for _ in range(3):
        engine = create_engine()
        for _ in range(30):
            engine.step()
        hashes.append(engine.state_hash())
        engine.close()
    assert len(set(hashes)) == 1, f"non deterministic runs: {hashes}"


def test_metrics_payload_and_abi_struct() -> None:
    engine = create_engine()
    for _ in range(5):
        engine.step()
    data = engine.metrics()
    json.dumps(data)  # must be serialisable for the web display
    for section in ("fabric", "device", "power", "thermal", "clock", "perf",
                    "workload_data", "alignment", "reliability"):
        assert section in data, f"missing section {section}"
    assert data["device"]["exact_devices"] == 64 * 1024

    # the raw C struct must agree with the JSON view
    raw = engine.struct_metrics()
    assert raw["frame"] == data["frame"]
    assert raw["total_transistors"] == data["fabric"]["total_transistors"]
    pw = data["power"]["total_w"]
    assert abs(raw["power_w"] - pw) / pw < 1e-5, "ABI struct and JSON disagree"

    state = engine.state()
    assert len(state["duty"]) == data["fabric"]["sectors"]
    assert len(state["temp"]) == data["fabric"]["sectors"]
    engine.close()


def test_power_and_thermal_stay_in_envelope() -> None:
    """The closed-loop controller must never blow the junction budget."""
    for workload in WORKLOADS:
        engine = create_engine(workload=workload)
        for _ in range(60):
            engine.step()
        m = engine.metrics()
        assert m["power"]["total_w"] <= m["power"]["budget_w"] * 1.01
        assert m["thermal"]["max_c"] <= m["thermal"]["junction_limit_c"] + 0.5
        assert m["clock"]["ghz"] > 0.5, "clock collapsed"
        engine.close()


def test_workloads_produce_meaningful_output() -> None:
    ai = create_engine(workload="ai")
    for _ in range(40):
        ai.step()
    ai_data = ai.metrics()["workload_data"]
    assert ai_data["accuracy_pct"] > 85.0, "digit classifier should be accurate"
    assert 0 <= ai_data["prediction"] <= 9
    assert ai_data["prediction"] == ai_data["ground_truth"] or ai_data["accuracy_pct"] > 90
    ai.close()

    robot = create_engine(workload="robot")
    for _ in range(40):
        robot.step()
    robot_data = robot.metrics()["workload_data"]
    assert 0.0 <= robot_data["rms_error_deg"] < 45.0
    assert robot_data["peak_torque_nm"] > 0.0
    robot.close()

    sup = create_engine(workload="super")
    for _ in range(40):
        sup.step()
    sup_data = sup.metrics()["workload_data"]
    assert sup_data["iterations_total"] > 0
    assert sup_data["field_max"] > sup_data["field_mean"] > 0.0
    sup.close()


def test_framebuffer_and_display_output() -> None:
    engine = create_engine()
    for _ in range(10):
        engine.step()
    frame = engine.frame()
    assert len(frame) == FRAME_W * FRAME_H * 4
    assert engine.width == FRAME_W and engine.height == FRAME_H
    # the compositor must paint something other than the background
    assert len(set(frame[i:i + 3] for i in range(0, len(frame), 4))) > 16

    ansi = render_ansi(frame, FRAME_W, FRAME_H, 80, 24)
    assert ansi.count("\n") == 23
    assert "\x1b[38;2;" in ansi

    png = snapshot_png(frame, FRAME_W, FRAME_H, engine.metrics(), scale=2)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 5000
    engine.close()


def test_caption_never_overflows() -> None:
    limit = 320 - 8
    for text in ("X" * 200, "LATTICE 2^52 EXACT  STRIDE 8.796T  SKEW 0  SER 1.3/S"):
        assert text_width(fit_text(text, limit)) <= limit
    assert "^" in FONT and "@" in FONT


def test_alignment_hash_repeatable_across_engines() -> None:
    a = create_engine(seed=7)
    b = create_engine(seed=7)
    for _ in range(25):
        a.step()
        b.step()
    assert a.state_hash() == b.state_hash()
    assert a.metrics()["perf"]["mac_s"] == b.metrics()["perf"]["mac_s"]
    a.close()
    b.close()


def test_physics_depth_is_derived() -> None:
    """Interconnect, droop, SER and yield must follow their formulas."""
    base = create_engine()
    for _ in range(6):
        base.step()
    bm = base.metrics()
    assert bm["power"]["wire_w"] > 0.0, "interconnect must cost real power"
    assert bm["clock"]["vdd_droop_v"] > 0.0, "PDN droop must polarise the rail"
    assert bm["device"]["wire_delay_ps"] > 0.0

    # chiplet yield is Poisson, not a hardcoded number
    expect = 100.0 * math.exp(-DEFAULT_PARAMS["defect_d0_cm2"] *
                              DEFAULT_PARAMS["chiplet_area_cm2"])
    assert abs(bm["reliability"]["chiplet_yield_pct"] - expect) < 0.05, \
        (bm["reliability"]["chiplet_yield_pct"], expect)

    # SER is linear in the neutron flux
    hot = create_engine(neutron_flux_cm2_h=1300.0)
    hot.step()
    ratio = hot.metrics()["reliability"]["ser_per_s"] / max(1e-12, bm["reliability"]["ser_per_s"])
    assert 40.0 < ratio < 250.0, f"flux scaling broken: {ratio}"
    hot.close()

    # more wire energy means less throughput at the same power ceiling
    cheap = create_engine(wire_energy_frac=0.0)
    rich = create_engine(wire_energy_frac=0.60)
    for _ in range(25):
        cheap.step()
        rich.step()
    assert rich.metrics()["perf"]["mac_s"] < cheap.metrics()["perf"]["mac_s"]
    assert rich.metrics()["power"]["wire_w"] > cheap.metrics()["power"]["wire_w"]
    cheap.close()
    rich.close()
    base.close()


def test_multi_tenant_scheduler_converges() -> None:
    engine = create_engine(multi_tenant=1)
    for _ in range(200):
        engine.step()
    m = engine.metrics()
    tenants = m["tenants"]
    assert m["multi_tenant"] is True
    assert len(tenants) == 3
    assert sum(t["sectors"] for t in tenants) <= m["fabric"]["sectors"]
    for t in tenants:
        assert t["sectors"] >= DEFAULT_PARAMS["sector_cols"], "tenant starved"
        assert 0.05 < t["satisfaction"] <= 1.5
    sat = [t["satisfaction"] for t in tenants]
    assert max(sat) - min(sat) < 0.45, f"scheduler did not balance: {sat}"
    assert m["scheduler"]["overload"] > 0.99  # three tenants ask for more than one die
    assert m["perf"]["mac_s"] > 0.0
    engine.close()


def test_live_controls_and_fault_injection() -> None:
    cool = create_engine()
    warm = create_engine()
    assert cool.set_control("cooling", 240.0) is True
    assert abs(cool.controls()["cooling_w_cm2"] - 240.0) < 1e-9
    assert cool.set_control("not_a_control", 1.0) is False
    for _ in range(60):
        cool.step()
        warm.step()
    assert cool.metrics()["thermal"]["max_c"] < warm.metrics()["thermal"]["max_c"] - 5.0
    assert cool.metrics()["perf"]["mac_s"] > warm.metrics()["perf"]["mac_s"]
    cool.close()
    warm.close()

    engine = create_engine()
    for _ in range(5):
        engine.step()
    engine.kill_sector(64, True)
    engine.step()
    m = engine.metrics()
    assert m["fabric"]["dead_sectors"] == 1
    assert engine.state()["dead"][64] == 1
    assert engine.state()["duty"][64] == 0.0
    assert engine.sector(64)["dead"] is True

    engine.kill_sector(64, False)
    engine.step()
    assert engine.metrics()["fabric"]["dead_sectors"] == 0
    engine.close()


def test_sector_drilldown_payload() -> None:
    engine = create_engine()
    for _ in range(4):
        engine.step()
    s = engine.sector(100)
    assert s["index"] == 100
    assert s["col"] == 100 % DEFAULT_PARAMS["sector_cols"]
    assert s["row"] == 100 // DEFAULT_PARAMS["sector_cols"]
    assert s["transistors"] == engine.metrics()["fabric"]["sector_stride"]
    assert 0.0 <= s["mask"] <= 1.0 and 0.0 <= s["duty"] <= 1.0
    assert s["area_cm2"] > 0.0
    assert isinstance(s["tiles"], list) and len(s["tiles"]) <= 64
    for t in s["tiles"]:
        assert t["delay_ps"] > 0.0 and t["ion_ua"] > 0.0
    assert engine.sector(10 ** 9) == {}
    engine.close()


def test_physical_invariants_hold() -> None:
    for kwargs in ({}, {"multi_tenant": 1}):
        engine = create_engine(**kwargs)
        for _ in range(90):
            engine.step()
        rep = engine.validate()
        failed = [c["name"] for c in rep["checks"] if not c["pass"]]
        assert rep["failed"] == 0, f"invariants failed: {failed}"
        assert rep["passed"] >= 8
        engine.close()


def test_trace_roundtrip_and_plot() -> None:
    cols, rows = 4, 2
    frames = [
        ([i / 8.0 for i in range(cols * rows)], [40.0 + i for i in range(cols * rows)]),
        ([1.0] * (cols * rows), [90.0] * (cols * rows)),
    ]
    blob = encode_trace(cols, rows, frames)
    assert blob[:4] == b"GTT1"
    back = decode_trace(blob)
    assert back["cols"] == cols and back["rows"] == rows
    assert len(back["frames"]) == 2
    assert abs(back["frames"][1]["temp"][0] - 90.0) < 0.11
    assert back["frames"][1]["duty"][0] > 0.99

    png = plot_png("cooling sweep", "cooling", [40, 90, 140, 190],
                   [("MAC/s (E)", [7.3, 21.2, 29.7, 35.2], (90, 210, 250)),
                    ("max temp (C)", [94.5, 85.8, 77.4, 71.3], (240, 110, 80))])
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 2000


def test_scenario_presets_are_physical() -> None:
    space = create_engine(temp_ambient_c=-20.0, cooling_w_cm2=25.0,
                          neutron_flux_cm2_h=1500.0)
    edge = create_engine(temp_ambient_c=60.0, cooling_w_cm2=45.0)
    for _ in range(60):
        space.step()
        edge.step()
    sm, em = space.metrics(), edge.metrics()
    assert em["thermal"]["max_c"] > sm["thermal"]["max_c"]
    assert sm["reliability"]["ser_per_s"] > 20.0 * em["reliability"]["ser_per_s"]
    assert space.set_control("turbo", 0.4) is True
    assert abs(space.controls()["turbo_frac"] - 0.4) < 1e-9
    space.close()
    edge.close()


def test_retention_protects_a_starved_fabric() -> None:
    """A budget below the leakage floor gates the die instead of melting it."""
    engine = create_engine(temp_ambient_c=120.0, cooling_w_cm2=10.0,
                           power_budget_w=1.0e5)
    for _ in range(60):
        engine.step()
    m = engine.metrics()
    assert m["fabric"]["retention"] is True
    assert m["power"]["dynamic_w"] < 1.0e3, "a gated fabric must not be switching"
    assert m["thermal"]["max_c"] <= 260.0, "retention must stop the thermal runaway"
    engine.close()


def test_every_scenario_preset_is_viable() -> None:
    """Each packaged part must compute instead of sitting in retention."""
    from generaltransistor.cli import SCENARIOS

    for name, preset in SCENARIOS.items():
        engine = create_engine(**preset)
        for _ in range(200):
            engine.step()
        m = engine.metrics()
        assert m["fabric"]["retention"] is False, f"{name} runs in retention"
        assert m["perf"]["mac_s"] > 1e6, f"{name} produces no work"
        assert m["thermal"]["max_c"] <= m["thermal"]["junction_limit_c"] + 10.0, name
        engine.close()


def _expect_value_error(fn) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_invalid_parameters_are_rejected() -> None:
    """Bad geometry, workloads and non-finite values must fail fast."""
    cases = (
        {"sector_cols": 0},
        {"sector_rows": -1},
        {"total_transistors": 0},
        {"workload": 99},
        {"vdd": float("nan")},
        {"temp_ambient_c": -300.0},
        {"demand": 1.5},
        {"utilization": 0.0},
    )
    for kwargs in cases:
        _expect_value_error(lambda kw=kwargs: create_engine(**kw))


def test_non_finite_controls_are_rejected_without_hanging() -> None:
    import time

    engine = create_engine()
    try:
        assert engine.set_control("ambient", float("nan")) is False
        assert engine.set_control("ambient", float("inf")) is False
        assert engine.set_control("ambient", -273.15) is False
        start = time.time()
        engine.step()
        assert time.time() - start < 5.0, "a rejected control must not hang the step"
        assert math.isfinite(engine.metrics()["thermal"]["max_c"])
    finally:
        engine.close()


def test_demand_override_is_applied_once_and_gating_is_consistent() -> None:
    """Demand scales the mask once; gated sectors must not report work."""
    engine = create_engine(workload="robot", demand=0.01)
    try:
        engine.step()
        m = engine.metrics()
        state = engine.state()
        assert max(state["duty"]) <= 0.01 + 1e-9
        assert m["fabric"]["powered_sectors"] > 0, "a tiny demand must still compute"
        assert m["fabric"]["active_transistors"] > 0
        assert m["power"]["dynamic_w"] > 0.0

        active = 0
        for i, duty in enumerate(state["duty"]):
            report = engine.sector(i)
            assert 0.0 <= duty <= 1.0
            if report["mask"] < 0.004:
                assert report["powered"] is False
                assert duty == 0.0
                assert report["duty"] == 0.0
            else:
                assert report["powered"] is True
                active += int(report["transistors"] * duty)
        # state() serialises duty with five decimals, so allow that rounding
        tolerance = m["fabric"]["total_transistors"] * 1e-5 + m["fabric"]["sectors"]
        assert abs(active - m["fabric"]["active_transistors"]) <= tolerance
        assert m["fabric"]["switches_per_frame"] <= (
            m["fabric"]["active_transistors"] * m["clock"]["ghz"] * 1e9 *
            DEFAULT_PARAMS["dt_sim_s"] * 1.0001)
    finally:
        engine.close()


def test_seed_uses_the_full_64_bit_range() -> None:
    hashes = []
    for seed in (7, 7 + 2 ** 32):
        engine = create_engine(seed=seed)
        for _ in range(5):
            engine.step()
        hashes.append(engine.state_hash())
        engine.close()
    assert hashes[0] != hashes[1], "the upper seed bits were truncated"


def test_multi_tenant_abi_and_reports() -> None:
    engine = create_engine(multi_tenant=1)
    try:
        engine.step()
        m = engine.metrics()
        raw = engine.struct_metrics()
        assert m["workload"] == "multi"
        assert m["multi_tenant"] is True
        assert len(m["tenants"]) == 3
        assert len(m["tenant_workload"]) == 3
        assert sum(t["sectors"] for t in m["tenants"]) <= m["fabric"]["sectors"]
        assert raw["workload"] == 3, "the C ABI must identify the multi workload"
        assert raw["tenant_count"] == 3
        assert sum(raw["tenant_wl_count"]) > 0
        assert any(abs(v) > 0.0 for v in raw["tenant_wl_values"])
        assert raw["tenant_sectors"][0] > 0
    finally:
        engine.close()


def test_copy_out_reports_the_full_payload_size() -> None:
    import ctypes

    engine = create_engine()
    try:
        engine.step()
        small = ctypes.create_string_buffer(10)
        required = int(engine._lib.gt_metrics_json(engine._handle, small, 10))
        assert required > 10, "copy_out must return the full payload length"
        assert len(small.value) < 10

        buf = ctypes.create_string_buffer(required + 1)
        again = int(engine._lib.gt_metrics_json(engine._handle, buf, required + 1))
        assert again == required
        parsed = json.loads(buf.value.decode())
        assert parsed["fabric"]["total_transistors"] == DEFAULT_PARAMS["total_transistors"]
    finally:
        engine.close()


def test_super_reports_engine_time_not_domain_time() -> None:
    engine = create_engine(workload="super")
    try:
        for _ in range(120):
            engine.step()
        m = engine.metrics()
        assert abs(m["workload_data"]["sim_time_s"] - m["sim_time_s"]) < 1e-9
        assert m["workload_data"]["domain_time_s"] >= 0.0
        assert m["workload_data"]["iterations_total"] > 0
    finally:
        engine.close()


def test_sector_neighbours_spare_flag_and_multi_spares() -> None:
    engine = create_engine()
    try:
        engine.step()
        assert engine.sector(0)["neighbours"] == [1, 32]
        assert engine.sector(31)["neighbours"] == [30, 63]
        assert engine.sector(511)["neighbours"] == [510, 479]
        assert engine.sector(0)["spare"] is False
        for idx in (0, 31, 511):
            for n in engine.sector(idx)["neighbours"]:
                assert 0 <= n < engine.metrics()["fabric"]["sectors"]
    finally:
        engine.close()

    engine = create_engine(multi_tenant=1, share_ai=0.2, share_robot=0.2,
                           share_super=0.2)
    try:
        engine.step()
        state = engine.state()
        spare = [i for i, flag in enumerate(state["spare"]) if flag]
        assert spare, "unallocated sectors must be marked spare"
        assert engine.sector(spare[0])["spare"] is True
        assert engine.metrics()["fabric"]["spare_sectors"] == len(spare)
    finally:
        engine.close()


def test_reference_engine_has_native_control_and_multi_parity() -> None:
    from generaltransistor.reference import ReferenceEngine

    engine = ReferenceEngine(multi_tenant=1, share_ai=0.5, share_robot=0.25,
                             share_super=0.25)
    try:
        engine.step()
        m = engine.metrics()
        assert m["multi_tenant"] is True and m["workload"] == "multi"
        assert len(m["tenants"]) == 3 and len(m["tenant_workload"]) == 3
        assert m["scheduler"]["overload"] > 0.99
        for key, value in (("wire_energy_frac", 0.5),
                           ("pdn_droop_frac", 0.001),
                           ("neutron_flux_cm2_h", 100.0),
                           ("t_junction_max_c", 90.0)):
            assert engine.set_control(key, value) is True
            assert abs(engine.controls()[key] - value) < 1e-12
        assert engine.set_control("ambient", float("nan")) is False
        assert engine.set_control("ambient", -273.15) is False
        assert engine.sector(0)["neighbours"] == [1, 32]
        assert engine.sector(511)["neighbours"] == [510, 479]
        assert "spare" in engine.sector(0)
        assert engine.validate()["failed"] == 0
    finally:
        engine.close()

    robot = ReferenceEngine(workload="robot", demand=0.01)
    try:
        robot.step()
        assert max(robot.mask) <= 0.01 + 1e-9
        assert any(robot.powered), "tiny demand must still switch something"
        assert robot.metrics()["fabric"]["active_transistors"] > 0
    finally:
        robot.close()

    for kwargs in ({"sector_cols": 0}, {"total_transistors": 0},
                   {"workload": 99}):
        _expect_value_error(lambda kw=kwargs: ReferenceEngine(**kw))


def test_number_parser_accepts_display_units() -> None:
    from generaltransistor.cli import _num_clock, num

    assert num("12MW") == 12e6
    assert num("120W/cm2") == 120.0
    assert num("120w/cm²") == 120.0
    assert num("4.2GHz") == 4.2e9
    assert num("2^52") == 2 ** 52
    assert num("4.5e15") == 4.5e15
    assert _num_clock("4.2GHz") == 4.2
    assert _num_clock("4.2") == 4.2
    _expect_value_error(lambda: num("12 parsecs"))


def test_macos_library_candidate_is_discovered() -> None:
    from generaltransistor.capi import _candidates

    names = {path.name for path in _candidates()}
    assert "gt_core.dylib" in names


def test_pattern_kernels_are_live_and_reported() -> None:
    """Every full-system kernel must run real math and expose its own report."""
    expected = {
        0: ("amplitude", "energy", "residual", "cfl"),
        1: ("field_max", "field_mean", "residual", "reaction_rate"),
        2: ("graph_nodes", "graph_edges", "visited", "diameter"),
        3: ("tiles_total", "tile_macs", "gflops"),
        4: ("live_cells", "entropy", "generation", "rule"),
        5: ("spectral_energy", "butterflies", "stages_total"),
    }
    for kind, keys in expected.items():
        engine = create_engine(workload="pattern", pattern=kind,
                               pattern_size=32, exact_tiles=8)
        try:
            for _ in range(12):
                engine.step()
            m = engine.metrics()
            wd = m["workload_data"]
            assert m["workload"] == "pattern"
            assert wd["pattern"] == kind
            assert wd["pattern_size"] == 32
            assert wd["system_mac_s"] > 0.0
            assert wd["executed_macs"] > 0.0
            assert 0.0 <= wd["compute_util"] <= 1.0
            assert 0.0 <= wd["memory_util"] <= 1.0
            assert 0.0 <= wd["noc_util"] <= 1.0
            for key in keys:
                assert key in wd, f"pattern {kind} is missing {key}"
                assert math.isfinite(wd[key])
            assert engine.struct_metrics()["workload"] == 4
            assert engine.sector(0)["owner_name"] == "pattern"
        finally:
            engine.close()


def test_pattern_roofline_responds_to_system_limits() -> None:
    """Memory, NoC, latency and core count must move the achieved rate."""
    base = dict(workload="pattern", pattern=3, pattern_size=32,
                exact_tiles=8)

    fast = create_engine(**base, cores=256, mem_bw_gbs=1.0e9)
    slow = create_engine(**base, cores=256, mem_bw_gbs=1.0e-3)
    try:
        for _ in range(8):
            fast.step()
            slow.step()
        assert (slow.metrics()["workload_data"]["system_mac_s"] <
                fast.metrics()["workload_data"]["system_mac_s"] * 0.5)
    finally:
        fast.close()
        slow.close()

    low_lat = create_engine(**base, cores=256, mem_latency_ns=0.0)
    high_lat = create_engine(**base, cores=256, mem_latency_ns=10000.0)
    try:
        for _ in range(8):
            low_lat.step()
            high_lat.step()
        assert (high_lat.metrics()["workload_data"]["system_mac_s"] <
                low_lat.metrics()["workload_data"]["system_mac_s"])
    finally:
        low_lat.close()
        high_lat.close()

    few = create_engine(**base, cores=4)
    many = create_engine(**base, cores=1024)
    try:
        for _ in range(8):
            few.step()
            many.step()
        assert (many.metrics()["workload_data"]["system_mac_s"] >
                few.metrics()["workload_data"]["system_mac_s"])
    finally:
        few.close()
        many.close()


def test_pattern_is_deterministic() -> None:
    params = dict(workload="pattern", pattern=1, pattern_size=32,
                  exact_tiles=8, seed=0x5EED1234)
    a = create_engine(**params)
    b = create_engine(**params)
    try:
        for _ in range(15):
            a.step()
            b.step()
        assert a.state_hash() == b.state_hash()
        assert (a.metrics()["workload_data"]["executed_macs"] ==
                b.metrics()["workload_data"]["executed_macs"])
    finally:
        a.close()
        b.close()


def test_pattern_invalid_parameters_are_rejected() -> None:
    cases = (
        {"pattern": 6},
        {"pattern": -1},
        {"pattern_size": 4},
        {"pattern_size": 512},
        {"cores": 0},
        {"mem_bw_gbs": 0.0},
        {"noc_bw_gbs": -1.0},
        {"mem_latency_ns": -1.0},
        {"ipc": 0.0},
    )
    for kwargs in cases:
        _expect_value_error(
            lambda kw=kwargs: create_engine(workload="pattern", **kw))
    _expect_value_error(lambda: create_engine(workload=3))
    _expect_value_error(
        lambda: create_engine(workload="pattern", multi_tenant=1))


def test_pattern_long_runs_stay_finite() -> None:
    """Repeated FFT / tensor passes must not overflow into NaN or gate the die."""
    for kind in (3, 5):
        engine = create_engine(workload="pattern", pattern=kind,
                               pattern_size=32, exact_tiles=0)
        try:
            for _ in range(240):
                engine.step()
            m = engine.metrics()
            assert m["fabric"]["active_transistors"] > 0
            assert math.isfinite(m["power"]["total_w"])
            assert math.isfinite(m["thermal"]["max_c"])
            assert math.isfinite(m["perf"]["mac_s"])
            wd = m["workload_data"]
            for value in wd.values():
                assert math.isfinite(value), f"pattern {kind} produced {value}"
        finally:
            engine.close()


def test_pattern_abi_defaults_match_ctypes_layout() -> None:
    """The appended pattern fields must land where ctypes expects them."""
    import ctypes

    from generaltransistor.capi import GtParams, _Lib

    p = GtParams()
    _Lib.load().gt_params_default(ctypes.byref(p))
    assert p.workload == 0
    assert p.pattern == 0
    assert p.pattern_size == 64
    assert p.cores == 1024
    assert p.mem_bw_gbs == 4.0e9
    assert p.noc_bw_gbs == 2.0e9
    assert p.mem_latency_ns == 40.0
    assert p.ipc == 8.0


def test_reference_engine_supports_pattern_mode() -> None:
    from generaltransistor.reference import ReferenceEngine

    engine = ReferenceEngine(workload="pattern", pattern=0, pattern_size=32)
    try:
        for _ in range(4):
            engine.step()
        m = engine.metrics()
        assert m["workload"] == "pattern"
        assert m["workload_data"]["pattern"] == 0
        assert m["workload_data"]["system_mac_s"] > 0.0
    finally:
        engine.close()


def test_vm_guest_runs_on_every_isa_and_abi() -> None:
    """A real guest must boot, print, compute and exit on all six targets."""
    seen = set()
    for isa_name, isa in VM_ISAS.items():
        for abi_name, abi in VM_ABIS.items():
            engine = create_engine(workload="vm", vm_isa=isa, vm_abi=abi,
                                   vm_ram_bytes=8 << 20, vm_ipc=2.0,
                                   vm_max_inst=40000, exact_tiles=8)
            try:
                for _ in range(4):
                    engine.step()
                m = engine.metrics()
                wd = m["workload_data"]
                assert m["workload"] == "vm"
                assert wd["vm_isa"] == isa and wd["vm_abi"] == abi
                assert wd["vm_ram_mb"] == 8
                assert wd["guest_instructions"] > 0
                assert wd["guest_boots"] >= 1
                assert wd["guest_faults"] == 0, f"{isa_name}/{abi_name} faulted"
                assert wd["guest_result"] > 0
                assert wd["guest_pc"] > 0
                assert engine.struct_metrics()["workload"] == 5
                console = engine.console()
                assert isa_name.replace("-", "_") in console
                assert abi_name in console
                seen.add((isa, abi))
            finally:
                engine.close()
    assert len(seen) == len(VM_ISAS) * len(VM_ABIS) == 6


def test_popos_guest_boots_on_the_riscv_hypervisor() -> None:
    """A real Pop!_OS guest must boot on the RV64IM core and read back
    /etc/os-release through the paravirtual Linux syscall ABI."""
    from generaltransistor.reference import ReferenceEngine

    engine = create_engine(workload="pop-os", vm_ram_bytes=8 << 20,
                           vm_ipc=2.0, vm_max_inst=60000, exact_tiles=8)
    try:
        for _ in range(6):
            engine.step()
        m = engine.metrics()
        wd = m["workload_data"]
        assert m["workload"] == "pop-os"
        assert engine.struct_metrics()["workload"] == 6
        assert wd["vm_isa"] == 2 and wd["vm_abi"] == 0, "riscv64/linux guest"
        assert wd["guest_instructions"] > 0
        assert wd["guest_boots"] >= 1
        assert wd["guest_faults"] == 0, "the Pop!_OS guest faulted"
        console = engine.console()
        assert "Pop!_OS 24.04" in console
        assert "cat /etc/os-release" in console
        # the file must really live in the guest VFS and be read back
        assert "ID=pop" in console
        assert "PRETTY_NAME=\"Pop!_OS 24.04 LTS\"" in console
    finally:
        engine.close()

    ref = ReferenceEngine(workload="pop-os", vm_max_inst=60000, exact_tiles=8)
    try:
        for _ in range(4):
            ref.step()
        assert ref.metrics()["workload"] == "pop-os"
        assert "Pop!_OS" in ref.console()
    finally:
        ref.close()


def test_vm_budget_follows_memory_and_power_gating() -> None:
    def run(**overrides: Any) -> dict[str, Any]:
        base = dict(workload="vm", vm_max_inst=40000, exact_tiles=8)
        base.update(overrides)
        engine = create_engine(**base)
        try:
            for _ in range(5):
                engine.step()
            return engine.metrics()
        finally:
            engine.close()

    fast = run(mem_bw_gbs=1.0e9)
    slow = run(mem_bw_gbs=1.0e6)
    fast_inst = fast["workload_data"]["guest_instructions"]
    slow_inst = slow["workload_data"]["guest_instructions"]
    assert fast_inst > 0 and slow_inst > 0
    assert slow_inst < fast_inst * 0.5, (slow_inst, fast_inst)

    starved = run(power_budget_w=2.0e5)
    assert starved["fabric"]["retention"] is True
    assert starved["workload_data"]["guest_instructions"] < fast_inst * 0.2

    ipc1 = run(vm_ipc=1.0)["workload_data"]["guest_instructions"]
    ipc4 = run(vm_ipc=4.0)["workload_data"]["guest_instructions"]
    assert ipc4 > ipc1 * 2.0, (ipc1, ipc4)

    capped = run(vm_max_inst=5000)["workload_data"]["guest_instructions"]
    assert capped <= 5000 * 5


def test_host_probe_and_auto_specs_are_bounded() -> None:
    specs = probe_system()
    for key in ("cpu", "os", "arch", "logical_cores", "physical_cores",
                "total_ram_bytes", "available_ram_bytes", "page_size",
                "l1_cache_bytes", "l2_cache_bytes", "l3_cache_bytes"):
        assert key in specs, f"host probe is missing {key}"
    assert specs["logical_cores"] >= 1
    assert 1 <= specs["physical_cores"] <= specs["logical_cores"]
    assert specs["page_size"] >= 512
    if specs["total_ram_bytes"]:
        assert 0 < specs["available_ram_bytes"] <= specs["total_ram_bytes"]
    assert set(AUTO_MODES) == {"safe", "auto", "max"}

    policies: dict[str, dict[str, Any]] = {}
    for mode in AUTO_MODES:
        a = auto_specs(mode)
        policies[mode] = a
        assert a["mode"] == mode
        assert a["cores"] >= 1
        assert 64 <= a["exact_tiles"] <= 1024
        assert 8 <= a["pattern_size"] <= 256
        assert (16 << 20) <= a["vm_ram_bytes"] <= (512 << 20)
        assert 0.0 < a["vm_ipc"] <= 64.0
        assert 0 < a["vm_max_inst"] <= 100_000_000

    assert policies["safe"]["cores"] <= policies["auto"]["cores"]
    assert policies["auto"]["cores"] <= policies["max"]["cores"]
    assert policies["safe"]["exact_tiles"] <= policies["auto"]["exact_tiles"]
    assert policies["auto"]["exact_tiles"] <= policies["max"]["exact_tiles"]
    assert policies["safe"]["vm_ipc"] < policies["auto"]["vm_ipc"]
    assert policies["auto"]["vm_ipc"] < policies["max"]["vm_ipc"]
    assert policies["safe"]["vm_max_inst"] <= policies["auto"]["vm_max_inst"]
    assert policies["auto"]["vm_max_inst"] <= policies["max"]["vm_max_inst"]

    avail = specs["available_ram_bytes"] or specs["total_ram_bytes"]
    if avail > (32 << 20):
        # auto_specs probes again, so free RAM may move slightly between calls
        for a in policies.values():
            assert a["vm_ram_bytes"] <= max(32 << 20, avail // 2) + (16 << 20)

    params: dict[str, Any] = {"workload": "vm", "power_budget_w": 7.5e6,
                              "cores": 1}
    apply_auto_specs(params, "safe")
    assert params["workload"] == "vm"
    assert params["power_budget_w"] == 7.5e6
    assert params["cores"] == policies["safe"]["cores"]
    # apply_auto_specs probes again, so free RAM may move slightly between calls
    assert (16 << 20) <= params["vm_ram_bytes"] <= (512 << 20)
    assert params["vm_max_inst"] == policies["safe"]["vm_max_inst"]

    _expect_value_error(lambda: auto_specs("turbo"))
    _expect_value_error(lambda: auto_specs(9))


def test_vm_abi_defaults_and_params_auto_layout() -> None:
    import ctypes

    from generaltransistor.capi import GtAutoSpecs, GtParams, GtSystemSpecs, _Lib

    lib = _Lib.load()
    # every public structure field is 8 bytes wide
    assert ctypes.sizeof(GtParams) == 59 * 8
    assert ctypes.sizeof(GtSystemSpecs) == 8 * 8
    assert ctypes.sizeof(GtAutoSpecs) == 7 * 8

    p = GtParams()
    lib.gt_params_default(ctypes.byref(p))
    assert (p.vm_isa, p.vm_abi) == (2, 0)
    assert p.vm_ram_bytes == 16 << 20
    assert p.vm_ipc == 1.0
    assert p.vm_max_inst == 250_000
    assert p.vm_console == 1

    probes = GtSystemSpecs()
    assert lib.gt_probe_system(ctypes.byref(probes)) == 0
    assert probes.logical_cores >= 1
    assert 1 <= probes.physical_cores <= probes.logical_cores
    assert probes.page_size >= 512

    p.workload = 5
    p.vm_isa = 1
    p.vm_abi = 1
    p.vm_console = 0
    p.seed = 0x5EED1234
    p.power_budget_w = 5.5e6
    p.total_transistors = 1 << 40
    p.vm_ipc = 3.5
    assert lib.gt_params_auto(ctypes.byref(p), AUTO_MODES["max"]) == 0
    selected = auto_specs("max")
    for key in ("cores", "exact_tiles", "pattern_size", "vm_ipc",
                "vm_max_inst"):
        assert getattr(p, key) == selected[key]
    # the guest RAM cap follows currently-free host RAM, which can move
    # between the native and Python probes
    assert (16 << 20) <= p.vm_ram_bytes <= (512 << 20)
    # caller-owned scenario and guest settings survive the auto pass
    assert p.workload == 5
    assert (p.vm_isa, p.vm_abi, p.vm_console) == (1, 1, 0)
    assert p.seed == 0x5EED1234
    assert p.power_budget_w == 5.5e6
    assert p.total_transistors == 1 << 40
    assert lib.gt_params_auto(ctypes.byref(p), 7) == -2

    auto_struct = GtAutoSpecs()
    assert lib.gt_auto_specs(AUTO_MODES["safe"], ctypes.byref(auto_struct)) == 0
    assert auto_struct.mode == 0 and auto_struct.cores >= 1
    assert lib.gt_auto_specs(9, ctypes.byref(auto_struct)) == -2


def test_vm_invalid_parameters_are_rejected() -> None:
    cases = (
        {"vm_isa": 3},
        {"vm_isa": -1},
        {"vm_abi": 2},
        {"vm_ram_bytes": 1 << 19},
        {"vm_ram_bytes": 2 << 30},
        {"vm_ipc": 0.0},
        {"vm_ipc": 65.0},
        {"vm_max_inst": 0},
        {"vm_max_inst": 200_000_000},
    )
    for kwargs in cases:
        _expect_value_error(
            lambda kw=kwargs: create_engine(workload="vm", **kw))
    _expect_value_error(lambda: create_engine(workload="vm", multi_tenant=1))


def test_vm_console_can_be_disabled() -> None:
    muted = create_engine(workload="vm", vm_console=0, vm_ipc=2.0,
                          vm_max_inst=40000)
    try:
        for _ in range(4):
            muted.step()
        assert muted.console() == ""
    finally:
        muted.close()

    loud = create_engine(workload="vm", vm_console=1, vm_ipc=2.0,
                         vm_max_inst=40000)
    try:
        for _ in range(4):
            loud.step()
        text = loud.console()
        assert "gt-vm" in text and text.endswith("\n")
        assert loud.metrics()["workload_data"]["console_bytes"] == len(text)
    finally:
        loud.close()


def test_reference_engine_supports_vm_mode() -> None:
    from generaltransistor.reference import ReferenceEngine

    engine = ReferenceEngine(workload="vm", vm_isa=0, vm_abi=1,
                             vm_max_inst=200000, vm_ipc=2.0)
    try:
        for _ in range(4):
            engine.step()
        m = engine.metrics()
        assert m["workload"] == "vm"
        wd = m["workload_data"]
        assert wd["isa"] == 0.0 and wd["abi"] == 1.0
        assert wd["instructions"] > 0
        assert wd["passes"] > 0
        assert "gt-vm x86-64/windows-nt" in engine.console()
        assert m["tenant_workload"][0]["guest_result"] == wd["guest_result"]
    finally:
        engine.close()

    muted = ReferenceEngine(workload="vm", vm_console=0, vm_max_inst=200000)
    try:
        for _ in range(2):
            muted.step()
        assert muted.console() == ""
    finally:
        muted.close()


def test_python_probe_fallback_when_native_core_is_absent() -> None:
    from generaltransistor import capi

    old_find = capi.find_library
    old_instance = capi._Lib._instance
    capi.find_library = lambda: None
    capi._Lib._instance = None
    try:
        specs = capi.probe_system()
        policy = capi.auto_specs("auto")
    finally:
        capi.find_library = old_find
        capi._Lib._instance = old_instance

    assert specs["logical_cores"] >= 1
    assert 1 <= specs["physical_cores"] <= specs["logical_cores"]
    assert specs["page_size"] >= 512
    assert policy["mode"] == "auto"
    assert (16 << 20) <= policy["vm_ram_bytes"] <= (512 << 20)
    assert 0.0 < policy["vm_ipc"] <= 64.0
    assert policy["vm_max_inst"] > 0


def test_cli_specs_and_vm_flag_wiring() -> None:
    import subprocess

    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, str(root / "gt.py"), "specs",
                           "--json"], cwd=root, capture_output=True,
                          text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert set(data["policies"]) == {"safe", "auto", "max"}
    for policy in data["policies"].values():
        assert policy["vm_ram_bytes"] >= 1 << 20
        assert policy["vm_max_inst"] > 0

    from generaltransistor.cli import _engine_params, build_parser

    args = build_parser().parse_args(
        ["run", "--workload", "vm", "--vm-isa", "aarch64",
         "--vm-abi", "nt", "--vm-ram", "32", "--vm-ipc", "3",
         "--vm-max-inst", "12345", "--no-vm-console", "--auto-spec", "off"])
    params = _engine_params(args)
    assert params["workload"] == "vm"
    assert params["vm_isa"] == VM_ISAS["aarch64"]
    assert params["vm_abi"] == VM_ABIS["nt"]
    assert params["vm_ram_bytes"] == 32 << 20
    assert params["vm_ipc"] == 3.0
    assert params["vm_max_inst"] == 12345
    assert params["vm_console"] == 0


def test_rfb_keysym_mapping() -> None:
    from generaltransistor.rfb import keysym_for

    assert keysym_for("Return") == 0xFF0D
    assert keysym_for("Escape") == 0xFF1B
    assert keysym_for("F11") == 0xFFC8
    assert keysym_for("Shift_L") == 0xFFE1
    assert keysym_for("a", "a") == ord("a")
    assert keysym_for("space", " ") == 0x20
    assert keysym_for("comma", ",") == ord(",")
    assert keysym_for("UnknownKey", "") is None


def test_popos_media_probe_reads_a_real_iso_descriptor() -> None:
    import tempfile
    from generaltransistor.poposvm import PopOsError, _media_info, find_media

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "pop-os-test.iso"
        pvd = bytearray(2048)
        pvd[0] = 1
        pvd[1:6] = b"CD001"
        pvd[40:72] = b"Pop_OS 24.04 amd64".ljust(32)
        with path.open("wb") as fh:
            fh.seek(16 * 2048)
            fh.write(pvd)
            fh.seek((1 << 20) - 1)
            fh.write(b"\x00")
        media = _media_info(path, "iso")
        assert media.kind == "iso"
        assert "Pop_OS 24.04" in media.label
        assert media.size == 1 << 20
        assert find_media(iso=path).path == path.resolve()

        junk = Path(td) / "not-an-iso.iso"
        junk.write_bytes(b"this is not ISO 9660")
        try:
            _media_info(junk, "iso")
        except PopOsError:
            pass
        else:
            raise AssertionError("a non-ISO file must be rejected")


def test_gui_popos_flags_are_wired() -> None:
    from generaltransistor.cli import build_parser

    args = build_parser().parse_args(
        ["gui", "--popos", "--popos-iso", "x.iso", "--popos-ram", "1536",
         "--popos-cpus", "3", "--popos-accel", "tcg"])
    assert args.popos is True
    assert args.popos_iso == "x.iso"
    assert args.popos_ram == 1536
    assert args.popos_cpus == 3
    assert args.popos_accel == "tcg"
    assert callable(args.func)


def test_gui_popos_default_ram_fits_the_live_initrd() -> None:
    from generaltransistor.cli import build_parser
    from generaltransistor.poposvm import PopMedia, PopOsVM

    args = build_parser().parse_args(["gui", "--popos"])
    assert args.popos_ram == 4608
    media = PopMedia(Path("pop-os.iso"), "iso", "Pop_OS", 1)
    assert PopOsVM(media, qemu=Path("qemu.exe")).ram_mb == 4608
    # The 213 MiB live initrd cannot unpack in 1 GiB; never allow that.
    assert PopOsVM(media, qemu=Path("qemu.exe"), ram_mb=1024).ram_mb == 2048


def test_measured_fabric_bench_beats_dependent_scalar_path() -> None:
    from generaltransistor.poposvm import run_fabric_bench

    result = run_fabric_bench()
    if result is None:
        return  # native hypervisor CLI is not built in this checkout
    assert result["cores"] >= 1
    assert result["system_mops"] > 0
    assert result["fabric_mops"] > 0
    assert result["fabric_mops"] > result["system_mops"], (
        "the four-chain fabric path must retire more real operations than the "
        "single dependent chain on the same cores")


def test_autoboot_classifier_separates_verified_visual_and_hard_failure() -> None:
    from generaltransistor.autoboot import classify_boot

    bad = classify_boot(
        "EFI stub: ERROR: Failed to decompress kernel\n"
        "ZSTD-compressed data is corrupt", 25.0)
    assert bad["hard_failure"] is True
    assert bad["failure"] == "kernel-decompress"
    assert bad["grade"] <= 0.10
    assert bad["verified"] is False

    good = classify_boot(
        "systemd[1]: Reached target Graphical Interface.", 190.0)
    assert good["verified"] is True
    assert good["grade"] == 1.0

    visual = classify_boot("", 120.0, visual=True, timed_out=True)
    assert visual["verified"] is False
    assert visual["visual"] is True
    assert 0.5 <= visual["grade"] < 1.0

    stalled = classify_boot("Linux version 6.9.3\nsystemd[1]: Started Load Kernel Modules",
                            300.0, timed_out=True)
    assert stalled["verified"] is False
    assert 0.0 < stalled["grade"] < 0.85


def test_autoboot_policy_rewards_progress_and_masks_impossible_accel() -> None:
    from generaltransistor.autoboot import (AdaptiveBootSearch, BootConfig,
                                             BootOutcome)

    whpx = BootConfig("whpx", 4, 4608)
    tcg = BootConfig("tcg", 2, 4096)
    search = AdaptiveBootSearch([whpx, tcg], seed=7, host_mb=8192)
    before = search.stats[whpx.key].mean_success
    search.observe(BootOutcome(
        config=whpx, started_at="now", elapsed_s=180.0, qemu_accel="whpx",
        verified=True, grade=1.0))
    assert search.stats[whpx.key].mean_success > before
    assert search.stats[whpx.key].successes == 1

    # A hard failure is worth much more than one ordinary miss: after two,
    # the sampler must never choose that configuration again.
    for _ in range(2):
        search.observe(BootOutcome(
            config=tcg, started_at="now", elapsed_s=2.0, qemu_accel="tcg",
            failure="whpx-failed", hard_failure=True, grade=0.0))
    assert search.stats[tcg.key].hard_failures == 2
    assert all(search.choose().key == whpx.key for _ in range(8))

    # A visual-only success is fractional, not a fabricated full success.
    search.observe(BootOutcome(
        config=whpx, started_at="now", elapsed_s=140.0, qemu_accel="whpx",
        visual=True, grade=0.85))
    assert search.stats[whpx.key].successes == 2
    assert search.summary()["successes"] >= 2


class _SolidImage:
    """Minimal PIL-compatible image for exercising frame_stats without Pillow."""

    def __init__(self, width: int, height: int, color: tuple[int, int, int]) -> None:
        self.size = (width, height)
        self._color = color

    def convert(self, mode: str) -> "_SolidImage":
        assert mode == "RGB"
        return self

    def tobytes(self) -> bytes:
        return bytes(self._color) * (self.size[0] * self.size[1])


def test_autoboot_state_roundtrip_and_framebuffer_metrics() -> None:
    import tempfile

    from generaltransistor.autoboot import (AdaptiveBootSearch, BootConfig,
                                             BootOutcome, desktop_like,
                                             frame_stats)

    with tempfile.TemporaryDirectory() as scratch:
        return _autoboot_state_roundtrip_and_framebuffer_metrics(
            Path(scratch))


def _autoboot_state_roundtrip_and_framebuffer_metrics(tmp_path: Path) -> None:
    from generaltransistor.autoboot import (AdaptiveBootSearch, BootConfig,
                                             BootOutcome, desktop_like,
                                             frame_stats)

    cfg = [BootConfig("tcg", 2, 4096), BootConfig("whpx", 4, 4608)]
    search = AdaptiveBootSearch(cfg, seed=11, host_mb=8192)
    search.observe(BootOutcome(
        config=cfg[1], started_at="now", elapsed_s=123.0, qemu_accel="whpx",
        visual=True, grade=0.85))
    path = tmp_path / "state.json"
    search.save(path)
    loaded = AdaptiveBootSearch(cfg, state=json.loads(path.read_text()))
    assert loaded.stats[cfg[1].key].trials == 1
    assert loaded.stats[cfg[1].key].best_grade == 0.85

    dark = frame_stats(_SolidImage(16, 16, (0, 0, 0)), sample=1)
    assert dark["nonblack"] == 0.0
    assert not desktop_like(dark)
    bright = frame_stats(_SolidImage(1280, 800, (200, 120, 40)), sample=8)
    assert bright["width"] == 1280 and bright["nonblack"] > 0.9
    assert desktop_like(bright) is False  # one flat colour is not a desktop
    assert bright["colors"] <= 2


def test_boot_cli_defaults_are_headless_and_bounded() -> None:
    from generaltransistor.cli import build_parser

    args = build_parser().parse_args(["boot"])
    assert args.trials == 1
    assert args.timeout == 420.0
    assert args.accel == "auto"
    assert args.no_screenshot is False
    assert callable(args.func)


if __name__ == "__main__":
    failures = 0
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001 - simple runner
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    raise SystemExit(1 if failures else 0)
