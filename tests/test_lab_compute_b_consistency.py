"""A1b -- consistency of the compute layer across neighbouring scopes (the SAME arrays reach every plot that shows them) and of the isolated mode (a block studied on the canonical upstream
equals the integrated chain run on that canonical upstream). Oracles: the arrays of other blocks, direct antenna_pattern calls, lab_core.canonical_state. SYNTHETIC."""
import math

import numpy as np
import pytest

import test_lab_compute_b_common as K
from fmcwsim import antenna_pattern as ap
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_compute_b as B

T = K.T
N1 = "t1 (oscillating target)"


def test_the_receiver_output_of_scope_5_is_the_rf_input_of_scope_6():
    st = K.cw()
    res = K.run6(st)
    b5 = B.plot_data("s5.before_after", st, res)
    rl = B.plot_data("s6.rf_lo", st, res)
    assert np.array_equal(res["B5"].array("output_voltage_phasor_v"), res["B6"].array("coherent_rf_phasor_v"))                      # one Stage 4 evaluation feeds both blocks
    assert np.array_equal(b5.trace("receiver output phase").y, rl.trace("RF coherent sum").y)                                       # the same complex phasor in both scopes
    echo = B.plot_data("s5.echoes_sum", st, res).trace("echo " + N1)
    rf_t = res["B6"].array("target_rf_phasor_v")[0]
    assert np.max(np.abs(np.abs(rf_t) - echo.y)) < 1e-12 * float(np.max(echo.y))                                                    # |per-target RF phasor| = the per-target output voltage of scope 5
    mo = B.plot_data("s6.mixer_out", st, res)
    g = mo.value("voltage_conversion_g")
    assert np.max(np.abs(res["B6"].array("magnitude_v") - g * np.abs(res["B5"].array("output_voltage_phasor_v")))) < 1e-12 * float(np.max(res["B6"].array("magnitude_v")))     # |z| = g |v_out|: scope 6 follows scope 5


def test_the_echo_of_scope_4_feeds_scope_5_through_the_antenna_and_the_chain():
    st = K.cw(*K.static(1.5, 0.7, 0.9))
    res = K.run6(st)
    s4 = B.plot_data("s4.signals", st, res, {"signal_view": "phasor_record"}).trace("echo " + N1)
    assert np.array_equal(np.abs(s4.y), res["B4"].array("echo_amplitudes")[0])                                                      # scope 4 plots the B4 amplitudes (E3b Stage 3)
    assert np.array_equal(res["B3"].array("amplitudes"), res["B4"].array("echo_amplitudes"))                                       # with no receive factor B4 IS the B3 result (same arrays)
    g = B.plot_data("s4.geometry", st, None)
    assert g.value("t1.delay_t0_s") == res["B3"].array("delays_s")[0, 0]                                                            # scope 3's delay at the first instant = the geometry readout (exact retarded-time delay)
    # a receive pattern scales the echo of scope 4 AND the output of scope 5 by the same sqrt(f_r PLF) (E2: B4 reads rx.pattern / rx.pol_factor, B3 does not)
    pat = K.cw(*K.static(1.5, 0.7, 0.9), ("targets[t1].azimuth_deg", 15.0), ("rx.pattern", "circular_aperture"), ("rx.pattern_diameter_m", 0.3), ("rx.pol_factor", 0.8))
    rp = K.run6(pat)
    f_r = float(ap.CircularAperturePattern(0.3, K.C0 / 2.4e9).power_pattern(ap.direction_from_angles(math.radians(15.0), 0.0)))            # the receive power factor f_r(u), a direct antenna_pattern call
    assert 0.0 < f_r < 1.0
    factor = math.sqrt(f_r * 0.8)
    s4p = B.plot_data("s4.signals", pat, rp, {"signal_view": "phasor_record"}).trace("echo " + N1)
    assert np.max(np.abs(np.abs(s4p.y) / np.abs(s4.y) - factor)) < 1e-12                                                          # scope 4 echo ratio = sqrt(f_r PLF)
    s5a = B.plot_data("s5.echoes_sum", st, res).trace("echo " + N1).y
    s5b = B.plot_data("s5.echoes_sum", pat, rp).trace("echo " + N1).y
    assert np.max(np.abs(s5b / s5a - factor)) < 1e-12                                                                                # the same factor reaches the receiver output
    assert not np.array_equal(res["B3"].array("amplitudes"), rp["B4"].array("echo_amplitudes"))
    assert np.array_equal(rp["B3"].array("amplitudes"), res["B3"].array("amplitudes"))                                              # B3 does not read the receive pattern


def test_an_isolated_block_equals_the_integrated_chain_on_the_canonical_upstream():
    st = K.cw().with_mode("isolated")
    res = K.run6(st)
    canon = L.canonical_state(st, "B5").with_mode("integrated")
    assert canon.generator.kind == "sawtooth" and st.generator.kind == "cw"                                                         # the canonical upstream of the scale is the default sawtooth
    rc = C.ChainRunner().run(canon, "B5", explicit=True)
    iso = B.plot_data("s5.echoes_sum", st, res, {"mode": "coherent"}).trace("coherent sum")
    ref = B.plot_data("s5.echoes_sum", canon, rc, {"mode": "coherent"}).trace("coherent sum")
    assert np.array_equal(iso.y, ref.y, equal_nan=True) and np.array_equal(iso.x, ref.x)                                                            # bit for bit
    cw_int = K.cw()
    ci = B.plot_data("s5.echoes_sum", cw_int, K.run6(cw_int), {"mode": "coherent"}).trace("coherent sum")
    assert not np.array_equal(iso.y, ci.y, equal_nan=True)                                                                                           # the integrated CW chain differs: the generator is the user's
    pd = B.plot_data("s5.echoes_sum", st, res)
    assert pd.mode == "isolated" and "CANONICAL" in pd.standard_upstream and pd.state_hash == L.block_hash(st, "B5")
    r4 = B.plot_data("s4.velocity_doppler", st, res)                                                                                 # the scene (targets, record) is the user's even in isolation
    assert np.array_equal(r4.trace("v " + N1).y, B.plot_data("s4.velocity_doppler", cw_int, K.run6(cw_int)).trace("v " + N1).y)


def test_the_estimator_rule_no_scope_4_to_6_object_reaches_an_estimator_and_the_truth_stays_apart():
    st = K.cw()
    res = K.run6(st)
    for pid in B.PLOT_IDS["B4"]:
        pd = B.plot_data(pid, st, res)
        for t in pd.traces():
            if pid in ("s4.position", "s4.velocity_doppler") or t.name.startswith("f_D") or "(disabled)" in t.name:
                assert t.kind in ("ground_truth", "model_prediction", "parameter"), (pid, t.name)                                    # the simulated truth is labelled as such
    for pid in B.PLOT_IDS["B5"] + B.PLOT_IDS["B6"]:
        for t in B.plot_data(pid, st, res).traces():
            assert t.kind != "estimate", (pid, t.name)                                                                              # no estimator output is drawn in scopes 5 and 6
    sp = B.plot_data("s6.spectra", st, res, {"inputs": False})
    assert all(sp.trace(n).kind == "ground_truth" for n in sp.trace_names() if n.startswith("expected line")) or not any(n.startswith("expected line") for n in sp.trace_names())
    for d in sp.derived.values():
        if d.name.endswith("beat_frequency_expected_hz") or d.name.endswith("beat_lines_hz"):
            assert d.kind == "ground_truth"                                                                                          # a truth annotation, never a measurement
    assert not hasattr(B, "estimate_displacement") and not any("estimator" in n.lower() and callable(getattr(B, n)) for n in dir(B) if not n.startswith("_"))


def test_the_lab_class_default_sawtooth_after_the_run_button():
    """ONE lab-class case (50 000 samples, 2 kHz, the 2.1475 GHz-class sawtooth, a 0.2 Hz oscillation): the heaviest chain of the laboratory, evaluated once."""
    import time
    st = L.default_state()
    res = C.ChainRunner().run(st, "B6", explicit=True)
    assert [res[b].status for b in ("B3", "B4", "B5", "B6")] == ["EVALUATED"] * 4
    worst = 0.0
    for blk in ("B4", "B5", "B6"):
        for pid in B.PLOT_IDS[blk]:
            t0 = time.perf_counter()
            pd = B.plot_data(pid, st, res)
            worst = max(worst, time.perf_counter() - t0)
            assert pd.status == "EVALUATED" and pd.formulation.startswith("LAB-CLASS"), (pid, pd.reasons)
            assert pd.cost_class == ("auto" if pid == "s4.geometry" else "run")
    assert worst < 5.0                                                                          # EMPIRICAL: 0.18 s measured for the slowest plot (a spectrum of 50 000 samples), this machine
    g = st.generator
    S, tau = g.bandwidth_hz / g.chirp_s, 2.0 * 1.5 / K.C0
    sp = B.plot_data("s6.spectra", st, res, {"inputs": False})
    assert sp.value("t1.beat_frequency_expected_hz") == pytest.approx(-S * tau, abs=1.0)        # -S tau = -252.7 Hz; the 3 mm oscillation moves tau by 20 ps: +-0.5 Hz
    assert abs(sp.value("peak_line_hz") - (-S * tau)) < 0.5 / g.t_rep_s + sp.value("resolution_hz")
    mo = B.plot_data("s6.mixer_out", st, res)
    assert mo.derived["total_output_evaluated"].status == "NOT_EVALUATED"                       # the 2.1 GHz-class carrier is never sampled
    assert B.plot_data("s4.signals", st, res, {"signal_view": "rf_waveform"}).status == "NOT_EVALUATED"
    sig = B.plot_data("s4.signals", st, res)
    assert sig.view == "envelope_window" and sig.value("window_fs_hz") == pytest.approx(4.0 * 252.5e6, rel=1e-12)
    pos = B.plot_data("s4.position", st, res)
    assert pos.value("t1.displacement_pp_m") == pytest.approx(6.0e-3, rel=2e-4)
    dp = B.decimate_plot(B.plot_data("s6.iq_overlay", st, res), 2000)
    assert all(t.x.size <= 2000 for t in dp.traces()) and B.cursor_readout(dp, 10.0)
