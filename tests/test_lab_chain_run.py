"""A0c -- ChainRunner: the staged pipeline against ext_chain.run (bitwise), the consistency of the quantities passed from block k to block k + 1 (same array, bit for bit), every
number against a direct call of the underlying fmcwsim function under an INDEPENDENT configuration, the cache / stale logic, the cost gating (NEEDS_RUN), the refusals (named
parameter, no silent fallback), the isolated mode and the estimator rule. SYNTHETIC."""
import dataclasses
import math
import time

import numpy as np
import pytest

import test_lab_chain_common as T
from fmcwsim import adc_nonideal as an
from fmcwsim import ext_chain as ec
from fmcwsim import ext_if as ei
from fmcwsim import ext_mixer as em
from fmcwsim import ext_reference as er
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import motion_scene as ms

BLK = L.BLOCKS
PARITY = ["ref_sawtooth_iq_single_scaled_noif", "ref_sawtooth_iq_single_scaled_if", "ref_sawtooth_real_multi_scaled_if", "ref_triangle_iq_single_scaled_if",
          "ref_triangle_real_single_scaled_noif", "ref_sfcw_iq_single_scaled_if", "ref_sfcw_real_single_scaled_noif", "ref_cw_iq_single_lab_if", "ref_cw_real_multi_lab_noif",
          "ref_cw_iq_multi_lab_noif", "ref_sfcw_iq_single_lab_noif"]


def _fast(name="ref_sawtooth_iq_single_scaled_noif", n_rep=40, **kw):
    st = T.short(T.preset(name), n_rep)
    st = T.setp(st, [("dsp.route", "range_time")]) if st.generator.kind in ("sawtooth", "triangle") else st
    return T.setp(st, list(kw.items()))


# ============================================================================== (1) the staged pipeline IS ext_chain.run, bit for bit
@pytest.mark.parametrize("name", PARITY)
def test_staged_pipeline_equals_ext_chain_run_bitwise(name):
    st = T.preset(name)
    ref = ec.run(C.build_scenario(st, "B9"))
    run = T.run_state(st)
    assert all(run[b].status in ("EVALUATED", "NOT_REQUESTED") for b in BLK), [(b, run[b].status, run[b].reasons) for b in BLK]
    b8, b9 = run["B8"], run["B9"]
    assert T.same(b8.objects["record"].samples, ref.record.samples) and T.same(b8.objects["record"].t_s, ref.record.t_s)
    for bk, y in ref.analog.items():
        assert T.same(b8.objects["branches"][bk], y), bk                       # the analog arrays that go to the ADC (placeholder 0 V included) are the engine's
    ra = ref.adc
    if ref.scenario.architecture == "real":
        assert T.same(b8.arrays["codes"], ra.codes) and T.same(b8.arrays["level_v"], ra.level_v)
    else:
        assert T.same(b8.arrays["i_codes"], ra.i.codes) and T.same(b8.arrays["q_level_v"], ra.q.level_v)
    assert set(ref.dsp) == set(b9.objects["dsp"])
    for k, dout in ref.dsp.items():
        assert T.walk(dout.results, b9.objects["dsp"][k].results) == [], k


def test_jitter_and_aperture_on_a_guard_extended_dense_grid_equal_ext_chain_run_bitwise():
    st = T.setp(T.short(T.preset(T.SCALED_SAW), 30), [("dsp.route", "none"), ("adc.jitter_sigma_s", 2.0e-5), ("adc.aperture_t_a_s", 1.0e-5), ("record.oversample", 4), ("record.t0_s", 0.05)])
    ref = ec.run(C.build_scenario(st, "B9"))
    run = T.run_state(st)
    assert all(run.status(b) in ("EVALUATED", "NOT_REQUESTED") for b in BLK), [(b, run.status(b), run[b].reasons[:1]) for b in BLK]
    tb = run["B3"].objects["tb"]
    assert tb.guard == ref.guard > 0 and tb.oversample == ref.oversample == 4
    assert T.same(run["B3"].arrays["t_dense_s"], ref.t_dense_s) and T.same(run["B8"].arrays["t_nominal_s"], ref.t_s)
    assert T.same(run["B8"].objects["record"].samples, ref.record.samples) and T.same(run["B8"].arrays["i_t_actual_s"], ref.adc.i.t_actual_s)
    assert T.same(run["B8"].arrays["i_jitter_s"], ref.adc.i.delta_s)
    assert run["B8"].derived["interp_error_estimate_v"].status == "MODEL" and run["B8"].derived["interp_error_estimate_v"].value == ref.interp_error_estimate_v
    assert any("NOT a bound" in w or "ESTIMATE" in w for w in run["B8"].warnings)


def test_the_warnings_of_ext_chain_run_are_reported_by_the_blocks():
    st = T.preset("ref_sawtooth_iq_single_scaled_if")
    ref = ec.run(C.build_scenario(st, "B9"))
    mine = {w for b in T.run_state(st).blocks.values() for w in b.warnings}
    for w in ref.warnings:
        assert w in mine, w[:120]


def test_analog_arrays_handed_to_the_adc_are_the_engine_arrays():
    st = T.preset("ref_sawtooth_real_single_scaled_if")
    ref = ec.run(C.build_scenario(st, "B9"))
    run = T.run_state(st)
    a = run["B7"].arrays["analog_v"]                                    # B7: the chain output with its NaN masks; B8 / the engine: the explicit placeholder 0 V
    assert np.isnan(a).any() and T.same(np.where(np.isfinite(a), a, 0.0), ref.analog["real"])
    assert T.same(run["B8"].objects["branches"]["real"], ref.analog["real"]) and T.same(run["B8"].arrays["analog_v"], ref.analog["real"])
    b7 = run["B7"]
    assert T.same(b7.arrays["output_v"], ref.if_.channels().output_v) and T.same(b7.arrays["input_v"], ref.if_.channels().input_v)


# ============================================================================== (2) block k -> block k + 1: the SAME array
@pytest.fixture(scope="module")
def run_if():
    return T.run_preset(T.SCALED_SAW_IF)


@pytest.fixture(scope="module")
def run_noif():
    return T.run_preset(T.SCALED_SAW)


def test_b3_echoes_are_the_b5_and_b6_stage3_bitwise(run_if):
    s3 = run_if["B3"].objects["echoes"].stage3
    s3_b5 = run_if["B5"].objects["stage4"].stage3
    s3_b6 = run_if["B6"].objects["r5"].stage4.stage3
    for f in ("tx_frequency_hz", "delays_s", "reflection_ranges_m", "frequency_offsets_hz", "amplitudes", "power_densities", "phase_lags_rad", "phasor", "error_bound"):
        assert T.same(getattr(s3, f), getattr(s3_b5, f)), f
        assert T.same(getattr(s3, f), getattr(s3_b6, f)), f
    assert T.same(run_if["B3"].arrays["t_dense_s"], run_if["B5"].arrays["t_dense_s"]) and run_if["B3"].arrays["t_dense_s"] is run_if["B6"].arrays["t_dense_s"]


def test_b5_output_phasor_is_the_b6_rf_phasor_bitwise(run_if):
    assert T.same(run_if["B5"].arrays["output_voltage_phasor_v"], run_if["B6"].arrays["coherent_rf_phasor_v"])
    st4, r5 = run_if["B5"].objects["stage4"], run_if["B6"].objects["r5"]
    assert T.same(st4.port_voltage_phasor_v, r5.stage4.port_voltage_phasor_v) and T.same(st4.echo_frequency_hz, r5.echo_frequency_hz)
    assert T.same(run_if["B5"].arrays["echo_frequency_hz"], run_if["B6"].arrays["echo_frequency_hz"])


def test_b6_channels_are_the_b7_input_bitwise(run_if):
    b6, b7 = run_if["B6"], run_if["B7"]
    ok = np.isfinite(b6.arrays["i_v"])                                    # E5 gives Q = 0 (the imaginary part of NaN + 0j) at a masked instant; E6 marks both channels NaN there
    assert T.same(b6.arrays["i_v"], b7.arrays["input_i_v"]) and T.same(b6.arrays["q_v"][ok], b7.arrays["input_q_v"][ok])
    assert ok.sum() < ok.size and not np.isfinite(b7.arrays["input_q_v"][~ok]).any() and b7.arrays["masked"][~ok].all()
    z, ok = b7.arrays["output_z_v"], np.isfinite(b7.arrays["output_z_v"])
    assert ok.any() and T.same(z[ok], (b7.arrays["output_i_v"] + 1j * b7.arrays["output_q_v"])[ok])
    assert T.same(b7.arrays["analog_i_v"], b7.objects["branches"]["I"])


def test_without_an_if_chain_the_adc_input_is_the_mixer_channel_itself(run_noif):
    b6, b7 = run_noif["B6"], run_noif["B7"]
    assert b7.status == "NOT_REQUESTED"
    assert b7.arrays["analog_i_v"] is b6.arrays["i_v"] and b7.arrays["analog_q_v"] is b6.arrays["q_v"]
    assert b7.arrays["t_dense_s"] is b6.arrays["t_dense_s"]


def test_adc_samples_the_analog_arrays_at_the_nominal_instants(run_if):
    b7, b8 = run_if["B7"], run_if["B8"]
    rec = run_if.state.record
    idx = np.arange(rec.n_samples) * rec.oversample
    mask = np.zeros(b7.arrays["analog_i_v"].shape, bool)
    mask[b8.arrays["masked_indices"]] = True
    for ch, key in (("i", "analog_i_v"), ("q", "analog_q_v")):
        a = np.where(mask, 0.0, b7.arrays[key])[idx]                 # the explicit placeholder 0 V of the chirp waveform
        assert T.same(a, b8.arrays[f"{ch}_x_v"])
    z = b8.arrays["i_level_v"] + 1j * b8.arrays["q_level_v"]
    assert T.same(z, b8.arrays["record_samples"]) and b8.arrays["record_samples"] is run_if["B9"].arrays["record_samples"]
    assert b8.arrays["record_t_s"] is run_if["B9"].arrays["record_t_s"]


def test_the_truth_of_b4_is_the_truth_attached_to_b9_and_the_run(run_if):
    b4, b9 = run_if["B4"], run_if["B9"]
    for k in b4.truth:
        assert b9.truth[k] is b4.truth[k]
    assert run_if.truth.displacement_m is not None and T.same(run_if.truth.displacement_m, b4.truth["displacement_m"]) and T.same(run_if.truth.t_s, b4.arrays["t_nominal_s"])
    assert not set(b9.arrays) & set(b4.truth)                                   # no truth array among the estimator-side arrays


def test_every_array_is_read_only_and_has_a_unit_and_a_kind(run_if):
    for b in run_if.blocks.values():
        assert set(b.units) == set(b.arrays) == set(b.kinds)
        for k, a in b.arrays.items():
            assert isinstance(a, np.ndarray) and not a.flags.writeable, (b.block, k)
            assert b.kinds[k] in C.KINDS, (b.block, k, b.kinds[k])
        for k, a in b.truth.items():
            assert not a.flags.writeable and k in b.truth_units
        for d in b.derived.values():
            assert d.status in C.DERIVED_STATUSES and d.kind in C.KINDS


# ============================================================================== (3) every number = a direct call of the fmcwsim function, INDEPENDENT configuration
def test_numbers_equal_direct_fmcwsim_calls(run_if):
    st = run_if.state
    t_dense, t_nom = T.d_grid(st)
    d_scene = T.d_scene(st)
    # B3: E3b echoes
    s3 = ms.simulate(d_scene, t_dense).stage3
    for f, name in (("delays_s", "delays_s"), ("amplitudes", "amplitudes"), ("phase_lags_rad", "phase_lags_rad"), ("frequency_offsets_hz", "frequency_offsets_hz"),
                    ("power_densities", "power_densities"), ("tx_frequency_hz", "tx_frequency_hz")):
        assert T.same(run_if["B3"].arrays[name], getattr(s3, f)), f
    assert run_if["B3"].derived["eirp_w"].value == s3.eirp_w
    # B4: ground truth on the nominal grid
    gt = ms.ground_truth(d_scene, t_nom)
    assert T.same(run_if["B4"].truth["position_m"], gt.position_m) and T.same(run_if["B4"].truth["doppler_hz"], gt.doppler_hz)
    # B6: the extended mixer
    cfg = T.d_mixer_config(st)
    r5 = em.simulate(cfg, t_dense)
    assert T.same(run_if["B6"].arrays["i_v"], r5.i_v) and T.same(run_if["B6"].arrays["q_v"], r5.q_v) and T.same(run_if["B6"].arrays["z_v"], r5.z_v)
    assert T.same(run_if["B6"].truth["beat_frequency_hz"], r5.beat_frequency_hz)
    # B5: Stage 4
    r4 = em.build_stage4(d_scene, t_dense, cfg.antenna, cfg.chain, None)
    assert T.same(run_if["B5"].arrays["target_port_voltage_peak_v"], r4.chain_result.target_port_voltage_peak_v)
    assert T.same(run_if["B5"].arrays["output_voltage_phasor_v"], r4.output_voltage_phasor_v)
    # B7: the E6 chain (OscSweptIFSpec of the swept waveform)
    sc = T.d_scenario(st)
    s = sc.if_spec
    p = ei.propagate(r5, s.chain, chain_q=s.chain_q, output_tolerance_v=s.output_tolerance_v, initial_state=s.initial_state, period_s=s.period_s,
                     transition_policy=s.transition_policy, input_error_bound_v=s.input_error_bound_v, noise=s.noise, warm_up_epsilon_v=s.warm_up_epsilon_v,
                     settling_ratio=s.settling_ratio, settling_policy=s.settling_policy, oscillating_swept="derived")
    assert T.same(run_if["B7"].arrays["output_i_v"], p.channels().output_i_v) and T.same(run_if["B7"].arrays["output_error_bound_i_v"], p.outputs["I"].output_error_bound_v)
    # B8: the E7 converter on the nominal samples of the analog arrays (placeholder 0 V where masked, as the chirp policy)
    br = ec._analog_branches(r5, p)
    masked = ~np.isfinite(br["I"]) | ~np.isfinite(br["Q"])
    xi, xq = (np.where(masked, 0.0, br[k]) for k in ("I", "Q"))
    out = an.convert_iq(xi[:: st.record.oversample], xq[:: st.record.oversample], t_nom, sc.adc.config, None, None, None, clock=st.adc.clock)
    assert T.same(run_if["B8"].arrays["i_codes"], out.i.codes) and T.same(run_if["B8"].arrays["q_level_v"], out.q.level_v)
    # B9: the estimators of the reference scenario's own step applied to the same digitalized record
    ref_step = er.by_name(T.SCALED_SAW_IF).scenario.dsp[0]
    d = ec.apply_dsp(run_if["B8"].objects["record"], ref_step)
    assert T.walk(d.results, run_if["B9"].objects["dsp"]["disp"].results) == []


# ============================================================================== (4) cache / stale logic: ONLY the stale blocks are recomputed
@pytest.fixture(scope="module")
def fast_runner():
    r = C.ChainRunner(L.ResultCache(max_per_block=32))        # the default keeps the last 4 configurations of a block; the test walks 10 edits and returns to the start
    st = _fast()
    run = r.run(st, "B9")                                   # the scaled 40-repetition record is cost class 'auto' throughout
    return r, st, run


def test_the_fast_scene_is_cost_class_auto_and_runs_without_the_run_button(fast_runner):
    r, st, run = fast_runner
    assert all(L.cost_class(b, st) == "auto" for b in BLK)
    assert run.computed == BLK and run.needs_run == () and run.ok


def test_a_second_run_reuses_every_block(fast_runner):
    r, st, run = fast_runner
    again = r.run(st, "B9")
    assert again.computed == () and again.reused == BLK
    assert all(again[b] is run[b] for b in BLK)


EDITS = [("dsp.window", "hamming"), ("adc.n_bits", 10), ("generator.f0_hz", 1100.0), ("generator.spectrum_n_samples", 2048), ("targets[t1].range_m", 1.1), ("tx.gain_db", 12.0),
         ("rx.lna_gain_db", 18.0), ("mixer.lo_phase_rad", 0.5), ("record.n_samples", 98 * 30), ("propagation.c_mps", 990.0)]


@pytest.mark.parametrize("path,value", EDITS)
def test_only_the_stale_blocks_are_recomputed(fast_runner, path, value):
    r, st, _ = fast_runner
    new = L.set_field(st, path, value)
    changed = L.changed_blocks(st, new)
    assert len(changed) >= 1
    assert set(r.cache.stale_blocks(new)) == set(changed)                            # the stale indicator is exactly the set of changed hashes
    run = r.run(new, "B9")
    assert set(run.computed) == set(changed), (path, run.computed, changed)
    assert set(run.reused) == set(BLK) - set(changed)
    assert all(run[b].state_hash == L.block_hash(new, b) for b in BLK)             # nothing obsolete is shown as current
    assert r.cache.stale_blocks(new) == ()
    r.run(st, "B9")                                                                  # returning to the former configuration is a cache hit
    assert r.last_computed == ()


def test_the_generator_view_window_feeds_b1_and_the_tx_window_of_b2_only(fast_runner):
    r, st, run0 = fast_runner
    new = L.set_field(st, "generator.spectrum_window", "blackman")
    assert L.changed_blocks(st, new) == ("B1", "B2")                                   # lab_core: the view window is also the window of the Stage 2 TX view
    run = r.run(new, "B9")
    assert run.computed == ("B1", "B2") and run["B1"].value("spectrum_window") == "blackman"
    assert run["B2"].objects["generator_stage"].spectrum.window_name == "blackman" and run0["B2"].objects["generator_stage"].spectrum.window_name == "hann"
    assert not T.same(run["B2"].arrays["tx_spectrum_amplitude_v"], run0["B2"].arrays["tx_spectrum_amplitude_v"])
    assert all(run[b] is run0[b] for b in BLK[2:])
    r.run(st, "B9")


def test_the_chain_follows_a_store_and_its_stale_indicator():
    store = L.LabStore(_fast())
    r = C.ChainRunner(store.cache)
    r.run(store.state, "B9")
    assert store.cache.stale_blocks(store.state) == () and all(store.status(b) == "current" for b in BLK)
    ch = store.set("dsp.window", "hamming")
    assert ch.changed == ("B9",) and store.status("B9") == "stale" and store.status("B8") == "current"
    assert store.cache.latest("B9").result.state_hash != L.block_hash(store.state, "B9")        # the stored result is the OBSOLETE one: flagged, never current
    r.run(store.state, "B9")
    assert store.status("B9") == "current"
    ch = store.set("generator.f0_hz", 1200.0)
    assert ch.changed == BLK and store.cache.stale_blocks(store.state) == BLK


def test_returned_arrays_of_a_stale_block_are_not_the_new_ones(fast_runner):
    r, st, run0 = fast_runner
    new = L.set_field(st, "targets[t1].range_m", 1.3)
    run1 = r.run(new, "B9")
    assert not T.same(run0["B3"].arrays["delays_s"], run1["B3"].arrays["delays_s"])
    assert run0["B1"] is run1["B1"] and run0["B2"] is run1["B2"]
    r.run(st, "B9")


# ============================================================================== (5) cost gating: 'run' blocks need the Run button
def test_blocks_of_class_run_are_not_computed_without_the_run_button():
    st = L.default_state("lab_class_example")
    classes = {b: L.cost_class(b, st) for b in BLK}
    assert classes["B1"] == classes["B2"] == "auto" and all(classes[b] == "run" for b in BLK[2:])
    r = C.ChainRunner()
    run = r.run(st, "B9")
    assert [run.status(b) for b in BLK] == ["EVALUATED", "EVALUATED"] + ["NEEDS_RUN"] * 7
    assert run.needs_run == BLK[2:] and run.computed == ("B1", "B2")
    for b in BLK[2:]:
        assert not run[b].arrays and run[b].cost_class == "run" and run[b].reasons[0].text
        assert r.cache.status(b, st) == "missing"                                  # a NEEDS_RUN placeholder is never cached as a result
    assert not run.ok


def test_after_the_run_button_the_lab_class_chain_is_cached_and_a_stale_run_block_waits_for_the_button():
    st = L.default_state("lab_class_example")
    r = C.ChainRunner()
    run = r.run(st, "B9", explicit=True)
    assert run.computed == BLK and all(run.status(b) in ("EVALUATED", "NOT_REQUESTED") for b in BLK), [(b, run.status(b)) for b in BLK]
    assert r.run(st, "B9").computed == ()
    new = L.set_field(st, "mixer.lo_phase_rad", 0.5)                               # B6 ... B9 stale; B6 re-evaluates the E3b echoes (0.8 s measured): class 'run', it waits
    assert r.cache.status("B6", new) == "stale"
    assert r.gate(new, "B6")[0] == "run" and r.gate(new, "B6")[1] > L.AUTO_BUDGET_S
    run2 = r.run(new, "B9")                                                        # the cached upstream (B1 ... B5) is reused, the rest waits for the button
    assert run2.status("B6") == "NEEDS_RUN" and run2.reused == BLK[:5] and run2.needs_run == BLK[5:] and not run2["B6"].arrays
    assert r.cache.status("B6", new) == "stale"
    run3 = r.run(new, "B9", explicit=True)
    assert run3.computed == BLK[5:] and run3.status("B9") == "EVALUATED"
    for b in BLK:                                                                  # the declared (from-scratch) class of every block is the one lab_core states
        assert run3[b].cost_class == L.cost_class(b, new)


def test_a_trivial_edit_of_the_last_blocks_of_a_cached_lab_class_chain_does_not_need_the_run_button():
    """sci-A0c-R2-02: the gate charges what is STALE, not the from-scratch cost of the block (the cumulative lab_core class of B9 is 'run'; the DSP step alone takes about 0.3 s)."""
    st = L.default_state("lab_class_example")
    r = C.ChainRunner()
    run = r.run(st, "B9", explicit=True)
    assert all(run[b].cost_class == "run" for b in BLK[2:])                        # from scratch: the whole chain from B3 needs the button
    est_dsp = L.dsp_cost_estimate_s(st)
    for field, value, first in (("dsp.window", "hamming", "B9"), ("adc.n_bits", 8, "B8")):
        new = L.set_field(st, field, value)
        stale = r.stale(new)
        assert stale[0] == first and stale[-1] == "B9"
        cls, est = r.gate(new, "B9")
        assert cls == "auto" and est <= L.AUTO_BUDGET_S                              # model: the estimate is the cumulative one of B9 minus the cached B7 (ADC 0.03 s + DSP)
        base = BLK[BLK.index(first) - 1]                                             # the last cached block
        assert est == pytest.approx(L.cost_estimate_s("B9", new) - L.cost_estimate_s(base, new), rel=1e-12, abs=1e-12) and est <= 0.03 + est_dsp + 1e-9
        run2 = r.run(new, "B9")                                                    # NO explicit run
        assert run2.needs_run == () and run2.computed == BLK[BLK.index(first):] and run2.reused == BLK[:BLK.index(first)]
        assert all(run2.status(b) == "EVALUATED" for b in BLK[BLK.index(first):])
        t0 = time.perf_counter()
        r.run(L.set_field(new, "dsp.window", "blackman"), "B9")
        assert time.perf_counter() - t0 <= 3.0 * L.AUTO_BUDGET_S + 1.0              # EMPIRICAL: the promised interactive update (measured 0.3 s)
        st = new


def test_the_gate_estimate_follows_the_stale_span_and_the_rf_noise_rule():
    st = L.default_state("lab_class_example")
    assert C.gate_cost("B1", st) == ("auto", L.cost_estimate_s("B1", st)) and C.gate_cost("B6", st, "B2")[0] == "run"
    assert C.gate_cost("B9", st, "B9") == ("auto", 0.0)                             # a cached block has nothing to recompute
    full = C.gate_cost("B9", st)[1]
    assert C.gate_cost("B9", st, "B8")[1] == pytest.approx(full - L.cost_estimate_s("B8", st), rel=1e-12)
    assert C.gate_cost("B9", st, "B5")[1] == full                                   # base before B6: B3 ... B6 re-evaluate the echoes, no discount
    rf = L.set_fields(st, [("mixer.noise_mode", "rf")])
    assert C.gate_cost("B8", rf, "B2")[0] == "run" and C.gate_cost("B8", rf, "B5")[0] == "run"          # RF-rate realization: always 'run' while B6 is stale
    assert C.gate_cost("B8", rf, "B6")[0] == "auto"                                 # B6 (with its realization) cached: the ADC is cheap
    cw = L.set_field(L.preset_state("ref_cw_iq_multi_lab_if"), "mixer.noise_mode", "rf")           # a cheap chain (< 0.75 s from scratch): only the RF rule can make it 'run'
    assert L.cost_estimate_s("B8", cw) < L.AUTO_BUDGET_S and L.cost_class("B8", cw) == "run"
    assert C.gate_cost("B8", cw, None)[0] == "run" and C.gate_cost("B8", cw, "B5")[0] == "run" and C.gate_cost("B8", cw, "B6")[0] == "auto"
    assert C.gate_cost("B8", L.set_field(cw, "mixer.noise_mode", "off"), "B5")[0] == "auto"
    with pytest.raises(L.LabRefusal) as ei:
        C.gate_cost("B0", st)
    assert ei.value.parameter == "block"
    with pytest.raises(L.LabRefusal) as ei:
        C.gate_cost("B9", st, "B0")
    assert ei.value.parameter == "base"


def test_a_downstream_block_of_an_unrun_block_is_not_evaluated_from_a_stale_result():
    st = L.default_state("lab_class_example")
    r = C.ChainRunner()
    r.run(st, "B9", explicit=True)
    new = L.set_field(st, "targets[t1].range_m", 1.6)
    run = r.run(new, "B9")
    assert [run.status(b) for b in BLK[:2]] == ["EVALUATED", "EVALUATED"] and all(run.status(b) == "NEEDS_RUN" for b in BLK[2:])
    assert all(not run[b].arrays for b in BLK[2:])


# ============================================================================== (6) refusals: named parameter, no silent fallback
def test_an_engine_refusal_is_a_refused_block_with_the_engine_parameter():
    st = _fast("ref_sawtooth_iq_multi_lab_if", n_rep=10)
    assert L.validate(st).status_of("B7") == "NOT_EVALUATED"                         # constructible: expected_run says the run decides
    run = C.ChainRunner().run(st, "B9", explicit=True)
    assert [run.status(b) for b in BLK] == ["EVALUATED"] * 6 + ["REFUSED", "NOT_EVALUATED", "NOT_EVALUATED"]
    rs = [r for r in run["B7"].reasons if r.status == "REFUSED"]
    assert rs and rs[0].parameter == "if_spec.output_tolerance_v" and rs[0].source.startswith("engine")
    assert "upstream block B7" in run["B8"].reasons[0].text and not run["B8"].arrays
    assert not run.ok
    with pytest.raises(L.LabRefusal) as ei:
        C.ChainRunner().run(st, "B9", explicit=True, raise_on_refusal=True)
    assert getattr(ei.value, "parameter", None) == "if_spec.output_tolerance_v"


def test_a_refusal_found_by_validate_never_reaches_the_engine(monkeypatch):
    st = T.setm(_fast(), propagation__clutter="requested")
    calls = []
    orig = ms.simulate
    monkeypatch.setattr(ms, "simulate", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    run = C.ChainRunner().run(st, "B9", explicit=True)
    assert calls == []
    assert run.status("B3") == "REFUSED" and run["B3"].reasons[0].parameter == "clutter" and "R-CLUTTER" in run["B3"].reasons[0].text
    assert [run.status(b) for b in BLK] == ["EVALUATED", "EVALUATED", "REFUSED"] + ["NOT_EVALUATED"] * 6
    assert run["B1"].evaluated and run["B2"].evaluated


def test_refused_results_are_cached_deterministically(monkeypatch):
    st = T.setm(_fast(), propagation__clutter="requested")
    r = C.ChainRunner()
    r.run(st, "B9", explicit=True)
    again = r.run(st, "B9", explicit=True)
    assert again.computed == () and again.reused == BLK


def test_no_adc_with_a_route_is_refused_by_name():
    st = T.setm(_fast(), adc__enabled=False)
    run = C.ChainRunner().run(st, "B9", explicit=True)
    assert run.status("B8") == "NOT_REQUESTED" and run.status("B9") == "REFUSED" and run["B9"].reasons[0].parameter == "adc"


def test_masked_instants_of_a_stepped_scene_are_refused_not_interpolated():
    st = T.short(T.preset("ref_sfcw_iq_single_scaled_noif"), 10)
    st = T.setp(st, [("record.t0_s", 0.0), ("dsp.route", "none")])                      # the first instant sits ON a dwell boundary
    run = C.ChainRunner().run(st, "B9", explicit=True)
    rs = [r for b in run.blocks.values() for r in b.reasons if r.status == "REFUSED"]
    assert rs and rs[0].parameter == "masked_policy" and run.status("B8") == "REFUSED" and run.status("B9") == "NOT_EVALUATED"


def test_ac_coupled_displacement_with_no_dc_is_refused_by_name():
    st = T.setp(T.preset("ref_cw_iq_single_lab_if"), [("if_chain.hpf_enabled", True)])
    run = C.ChainRunner().run(st, "B9", explicit=True)
    assert run.status("B9") == "REFUSED" and run["B9"].reasons[0].parameter == "dc" and run["B9"].reasons[0].text.count("R-AC-DISPLACEMENT")


def test_a_companion_step_that_the_estimator_refuses_leaves_the_record_and_names_the_parameter():
    st = T.setp(T.preset("ref_cw_iq_single_lab_noif"), [("dsp.f_bracket_lo_hz", 9.0), ("dsp.f_bracket_hi_hz", 9.5)])        # order 1 of the sideband comb reaches the Nyquist frequency
    b9 = T.run_state(st)["B9"]
    side = [r for r in b9.reasons if r.status == "REFUSED"]
    assert len(side) == 1 and side[0].parameter == "max_order" and "step 'side'" in side[0].text and side[0].source.startswith("engine")
    assert "record_samples" in b9.arrays and "disp.displacement_m" in b9.arrays and set(b9.objects["dsp"]) == {"disp"}       # the primary displacement step still ran
    assert b9.status == "EVALUATED"


def test_a_primary_step_that_the_estimator_refuses_makes_b9_refused_but_keeps_the_record():
    st = T.setp(T.preset("ref_cw_iq_single_lab_noif"), [("dsp.f_bracket_lo_hz", 0.01), ("dsp.f_bracket_hi_hz", 0.02)])
    b9 = T.run_state(st)["B9"]
    assert b9.status == "REFUSED" and b9.reasons[0].parameter == "observation_time" and "record_samples" in b9.arrays and "record_spectrum_amplitude_v" in b9.arrays
    assert not [k for k in b9.arrays if k.startswith("disp.")]


# ============================================================================== (7) isolated mode
def _iso_state():
    st = _fast()
    st = T.setp(st, [("tx.gain_db", 9.0), ("rx.lna_gain_db", 17.0), ("mixer.lo_phase_rad", 0.2)])
    return st.with_mode("isolated")


def test_an_isolated_block_equals_the_integrated_run_on_the_canonical_upstream():
    iso = _iso_state()
    r = C.ChainRunner()
    run = r.run(iso, "B9", explicit=True)
    for b in BLK:
        cs = L.canonical_state(iso, b).with_mode("integrated")
        ref = C.ChainRunner().run(cs, b, explicit=True, blocks=(b,))[b]
        out = run[b]
        assert out.mode == "isolated" and out.state_hash == L.block_hash(iso, b) and out.standard_upstream and "CANONICAL" in out.standard_upstream
        assert out.status == ref.status and set(out.arrays) == set(ref.arrays)
        for k in out.arrays:
            assert T.same(out.arrays[k], ref.arrays[k]), (b, k)


def test_a_change_of_another_block_does_not_move_an_isolated_block():
    iso = _iso_state()
    r = C.ChainRunner()
    run = r.run(iso, "B9", explicit=True)
    new = L.set_field(iso, "tx.gain_db", 4.0)
    assert L.changed_blocks(iso, new) == ("B2",)
    run2 = r.run(new, "B9", explicit=True)
    assert set(run2.computed) == {"B2"} and run2.reused == tuple(b for b in BLK if b != "B2")
    for b in BLK:
        if b != "B2":
            assert run2[b] is run[b]
    # the SAME edit in the integrated chain moves everything from B2 on
    integ = _iso_state().with_mode("integrated")
    ri = C.ChainRunner()
    a = ri.run(integ, "B9", explicit=True)
    b = ri.run(L.set_field(integ, "tx.gain_db", 4.0), "B9", explicit=True)
    assert b.computed == BLK[1:] and not T.same(a["B5"].arrays["port_voltage_phasor_v"], b["B5"].arrays["port_voltage_phasor_v"])


def test_the_isolated_block_uses_the_canonical_upstream_not_the_users():
    iso = _iso_state()
    run = C.ChainRunner().run(iso, "B5", explicit=True)
    integ = C.ChainRunner().run(iso.with_mode("integrated"), "B5", explicit=True)
    assert not T.same(run["B5"].arrays["port_voltage_phasor_v"], integ["B5"].arrays["port_voltage_phasor_v"])      # the user's TX gain (9 dB) reaches only the integrated B5
    # the LNA gain is B5's own parameter: it reaches both
    d = np.abs(run["B5"].arrays["output_voltage_phasor_v"]) / np.abs(run["B5"].arrays["port_voltage_phasor_v"])
    st = iso
    r_m = st.rx.matching_r_out_ohm or st.rx.reference_impedance_ohm                      # |v_out| / |v_port| = sqrt(G_total R_out / R_ref): the closed form of the ideal matched cascade (Stage 4.2)
    g_tot = math.sqrt(10.0 ** ((st.rx.lna_gain_db - st.rx.cable_loss_db) / 10.0) * r_m / st.rx.reference_impedance_ohm)
    assert np.nanmax(np.abs(d - g_tot)) < 1e-12 * g_tot                                  # DERIVED: a product of 4 stage factors and one division: a few ulp


def test_isolated_mode_has_the_standard_upstream_documented():
    d = C.standard_upstream_description(_iso_state())
    assert set(d) >= set(BLK) | {"time base"} and "sawtooth" in d["B1"] and "iq" in d["B6"]
    assert C.ChainRunner().run(_fast(), "B2")["B2"].standard_upstream is None


def test_isolated_needs_run_is_reported_per_block():
    iso = L.default_state("lab_class_example").with_mode("isolated")
    run = C.ChainRunner().run(iso, "B9", blocks=("B2", "B6"))
    assert run.status("B2") == "EVALUATED" and run.status("B6") == "NEEDS_RUN" and run.needs_run == ("B6",)


# ============================================================================== (8) the estimator rule
def test_the_estimators_receive_the_record_only_and_the_truth_is_never_read():
    st = _fast()
    r = C.ChainRunner()
    r.run(st, "B8")
    new = L.set_field(st, "dsp.window", "hamming")
    calls = []
    orig = ms.ground_truth
    ms.ground_truth = lambda *a, **k: (calls.append(1), orig(*a, **k))[1]
    try:
        run = r.run(new, "B9")
    finally:
        ms.ground_truth = orig
    assert run.computed == ("B9",) and calls == [] and run.status("B9") == "EVALUATED"


def test_the_runtime_guard_refuses_ground_truth_during_an_estimator_call():
    st = _fast()
    with C._no_truth():
        with pytest.raises(ec.ExtChainRefusal) as ei:
            ms.ground_truth(ms.MotionSceneConfig(T.d_waveform(st)), np.array([0.0]))
        assert ei.value.parameter == "source"
    assert ms.ground_truth(ms.MotionSceneConfig(T.d_waveform(st)), np.array([0.0])) is not None                    # restored afterwards, also after an exception
    with pytest.raises(RuntimeError):
        with C._no_truth():
            raise RuntimeError("boom")
    assert ms.ground_truth.__name__ == "ground_truth"


def test_the_estimates_do_not_depend_on_the_truth_object():
    st = _fast()
    r = C.ChainRunner()
    run = r.run(st, "B9")
    up = dict(run.blocks)
    poisoned = dataclasses.replace(up["B4"], truth=type(up["B4"].truth)({k: np.full_like(v, 1.0e6) for k, v in up["B4"].truth.items()}))
    up["B4"] = poisoned
    o = C._compute_b9(st, up=up).freeze("x", "x", 0.0, "auto")
    for k, a in run["B9"].arrays.items():
        assert T.same(a, o.arrays[k]), k
    assert all(float(np.max(v)) == 1.0e6 for v in o.truth.values())                                              # the (poisoned) truth is only attached, after the estimates


def test_a_truth_object_is_refused_as_an_estimator_input():
    run = T.run_preset(T.SCALED_SAW)
    gt = run["B4"].objects["ground_truth"]
    step = C.build_dsp_steps(run.state)[0]
    with pytest.raises(ec.ExtChainRefusal) as ei:
        ec.apply_dsp(gt, step)
    assert ei.value.parameter == "source"
    with pytest.raises(ec.ExtChainRefusal):
        ec.apply_dsp(run["B6"].objects["r5"], step)


def test_the_run_without_truth_gives_the_same_estimates():
    st = _fast()
    a = C.ChainRunner().run(st, "B9", with_truth=True)
    b = C.ChainRunner().run(st, "B9", with_truth=False)
    assert a.truth is not None and b.truth is None
    for k, v in a["B9"].arrays.items():
        assert T.same(v, b["B9"].arrays[k]), k


# ============================================================================== (9) experiments: traces and scalars of a block feed lab_core's snapshot / export
def test_block_traces_and_scalars_feed_snapshot_and_export(tmp_path, run_if):
    b1, b9 = run_if["B1"], run_if["B9"]
    tr = [b1.trace("law_frequency_hz", "law_t_s"), b9.trace("displacement_m", "displacement_t_s", name="B9.disp") if "displacement_m" in b9.arrays else
          b9.trace("disp.displacement_m", "disp.displacement_t_s"), run_if["B4"].trace("displacement_m", "t_nominal_s", truth=True, index=0, name="truth_disp")]
    sc = [s for s in b1.scalars() if s.name.endswith("f_max_hz")]
    exp = L.snapshot("exp", run_if.state, tr + sc)
    files = L.export_experiment(exp, tmp_path, "e", formats=("npz", "json"))
    meta, traces, scalars = L.load_npz(files["npz"])
    assert set(traces) == {t.name for t in tr} and meta["label"] == "SYNTHETIC"
    assert tr[2].y.shape == run_if["B4"].truth["displacement_m"][0].shape
    with pytest.raises(L.LabRefusal):
        b1.array("no_such_array")
    with pytest.raises(L.LabRefusal):
        b1.value("no_such_value")


# ============================================================================== (10) the public surface: inputs, selections, reports
def test_bad_inputs_are_refused_by_name():
    r = C.ChainRunner()
    st = _fast()
    for kw, par in (({"upto": "B10"}, "upto"), ({"blocks": ("B1", "B0")}, "blocks")):
        with pytest.raises(L.LabRefusal) as ei:
            r.run(st, **kw)
        assert ei.value.parameter == par
    with pytest.raises(L.LabRefusal) as ei:
        r.run({"not": "a state"})
    assert ei.value.parameter == "state"
    with pytest.raises(L.LabRefusal):
        C.build_scenario(st, "B0")


def test_a_selection_of_blocks_returns_only_those_but_computes_the_upstream():
    r = C.ChainRunner()
    st = _fast()
    run = r.run(st, "B9", blocks=("B5",))
    assert tuple(run.blocks) == ("B5",) and run.computed == BLK[:5]
    assert r.cache.status("B3", st) == "current" and r.cache.status("B6", st) == "missing"
    assert r.block(st, "B5") is run["B5"] and r.stale(st) == ()
    new = L.set_field(st, "adc.n_bits", 10)
    assert r.stale(new) == ()                                                       # B8 / B9 were never computed: 'missing', not 'stale'
    r.run(st, "B9")
    assert r.stale(new) == ("B8", "B9") and r.stale(st) == ()


def test_the_run_and_the_blocks_describe_themselves():
    run = T.run_preset(T.SCALED_SAW_IF)
    rep = run.report()
    assert all(b in rep for b in BLK) and "computed" in rep
    for b in BLK:
        s = run[b].summary()
        assert run[b].title in s and run[b].status in s and run[b].formulation in s
        assert run[b].label == "SYNTHETIC" and "Nothing is certified" in run[b].validity_note and run[b].engine_calls
    assert "EDUCATIONALLY SCALED" in run["B3"].formulation and "LAB-CLASS" in C.formulation_of(L.default_state("lab_class_example"))
    assert run["B1"].conventions["signs"].startswith("R(t) radar-target range")
    assert C.truth_of(run.state).t_s is not None and T.same(C.truth_of(run.state).displacement_m, run["B4"].truth["displacement_m"])


def test_isolated_run_truth_is_the_truth_of_the_canonical_scene_the_blocks_ran_on():
    """sci-A0c-F2: a CW 2.4 GHz user state studied in ISOLATED mode: the blocks run on the canonical (sawtooth) upstream, so the truth drawn next to their estimates must be that scene's
    (Doppler follows the instantaneous carrier of the canonical generator), not the user's CW scene."""
    st = T.preset("ref_cw_iq_single_lab_noif").with_mode("isolated")
    run = C.ChainRunner().run(st, "B4", explicit=True)
    cs = L.canonical_state(st, "B4")
    assert cs.generator.kind != "cw" and st.generator.kind == "cw"
    t_nom = T.d_grid(cs)[1]                                                                                   # independent grid and scene (hand-built, not lab_chain's builders)
    gt = ms.ground_truth(T.d_scene(cs), t_nom)
    for k, ref in (("doppler_hz", gt.doppler_hz), ("delay_s", gt.delay_s), ("position_m", gt.position_m), ("displacement_m", gt.displacement_m), ("radial_velocity_mps", gt.radial_velocity_mps)):
        assert T.same(getattr(run.truth, k), run["B4"].truth[k]), k                                          # the run truth IS the isolated B4 truth
        assert np.max(np.abs(getattr(run.truth, k) - ref)) <= 1e-12 * max(1.0, float(np.max(np.abs(ref)))), k       # DERIVED: the same float64 closed-form kernel; 1e-12 relative to the peak
    user = C.truth_of(st)                                                                                     # the USER scene (CW): a different Doppler record
    assert np.max(np.abs(user.doppler_hz - run.truth.doppler_hz)) > 1e-3 * np.max(np.abs(run.truth.doppler_hz))
    assert T.same(user.displacement_m, run.truth.displacement_m)                                              # the kinematics depend only on the targets
    integ = C.ChainRunner().run(st.with_mode("integrated"), "B4", explicit=True)
    assert T.same(integ.truth.doppler_hz, user.doppler_hz)                                                    # integrated mode: the user's scene


def test_units_follow_the_fmcwsim_suffix_convention():
    for name, unit in (("range_m", "m"), ("t_s", "s"), ("freq_hz", "Hz"), ("amplitude_v", "V"), ("phase_rad", "rad"), ("speed_mps", "m/s"), ("slope_hz_per_s", "Hz/s"), ("x_v2", "V^2"),
                       ("psd_v2_per_hz", "V^2/Hz"), ("power_w", "W"), ("count", "1")):
        assert C.suffix_unit(name) == unit, name


def test_a_scene_the_engine_refuses_gives_refused_blocks_and_no_truth_without_raising():
    st = T.setp(_fast(), [("targets[t1].motion", "constant_velocity"), ("targets[t1].range_m", 0.3), ("targets[t1].velocity_mps", -1.0)])            # reaches the radar inside the record
    assert any(f.id == "L-RANGE-NEGATIVE" for f in L.validate(st).findings)
    run = C.ChainRunner().run(st, "B9", explicit=True)
    assert run.truth is None
    assert [run.status(b) for b in BLK] == ["EVALUATED", "EVALUATED", "REFUSED"] + ["NOT_EVALUATED"] * 6                 # the E3b scene refuses R(t) < 0 at the first block that evaluates the trajectory
    assert run["B3"].reasons[0].parameter == "t_s" and run["B3"].reasons[0].source.startswith("engine")


EXPECTED_REFUSED = [n for n in er.names() if er.by_name(n).expected_run["status"] == "REFUSED_AT_RUN"]


def test_the_reference_scenarios_that_the_engine_refuses_are_the_four_lab_class_multi_target_chain_cells():
    assert EXPECTED_REFUSED == ["ref_sawtooth_iq_multi_lab_if", "ref_sawtooth_real_multi_lab_if", "ref_triangle_iq_multi_lab_if", "ref_triangle_real_multi_lab_if"]


@pytest.mark.parametrize("name", EXPECTED_REFUSED)
def test_the_run_reproduces_the_expected_refusal_of_the_reference_scenario(name):
    exp = er.by_name(name).expected_run
    st = T.setm(T.short(L.preset_state(name), 10), dsp__route="none")
    f = [x for x in L.validate(st).findings if x.expected_run]
    assert f and f[0].expected_run == exp["parameter"]                                       # lab_core announces it before the run (NOT_EVALUATED, expected_run)
    run = C.ChainRunner().run(st, "B9", explicit=True)
    assert run.status("B7") == "REFUSED" and run["B7"].reasons[0].parameter == exp["parameter"]
    assert [run.status(b) for b in BLK[7:]] == ["NOT_EVALUATED", "NOT_EVALUATED"]
