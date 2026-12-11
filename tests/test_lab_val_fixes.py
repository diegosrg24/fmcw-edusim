"""VAL fix pass: one test (or more) per corrected finding of the validation round (sci-VAL-01 ... 06, ui-VAL-F01 ... F04, ped-VAL-01, -02, -04 ... -07).

Every expected value comes from an INDEPENDENT source: a direct fmcwsim engine call with the same configuration, a closed form (the formulas are written next to the assertion), scipy,
or an exact fraction. Tolerances are DERIVED (the justification is written at the assertion) or labelled EMPIRICAL. SYNTHETIC scenes; records of 3000 to 5000 samples."""
import dataclasses
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import adc as _adc  # noqa: E402
from fmcwsim import adc_noise as _an  # noqa: E402
from fmcwsim import dsp_radar as _dr  # noqa: E402
from fmcwsim import ext_chain as _ec  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_a as CA  # noqa: E402
from fmcwsim import lab_compute_b as KB  # noqa: E402
from fmcwsim import lab_compute_c as K  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_a as TA  # noqa: E402
from fmcwsim import lab_text_b as TB  # noqa: E402
from fmcwsim import lab_text_c as T  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_b as VB  # noqa: E402
from fmcwsim import motion_scene as _ms  # noqa: E402

C0 = 299792458.0
SCALED = L.default_state("scaled_educational")


def run_state(st, upto="B9", cache=None, runner=None):
    return (runner or C.ChainRunner()).run(st, upto=upto, explicit=True, cache=cache or L.ResultCache())


def short(st=SCALED, n=5000, *fields):
    return L.set_fields(st, [("record.n_samples", n)] + list(fields))


# ============================================================================================================ sci-VAL-01
def test_leftover_iq_correction_is_inactive_off_the_range_doppler_route():
    """The field is ACTIVE only on range_doppler (engine ROUTE_PARAMETERS): on every other route a leftover 'requested' neither refuses B9, nor moves a hash, nor changes the status of a
    cold run against a warm one (VAL v09: warm EVALUATED vs cold REFUSED before the fix)."""
    base = short(SCALED, 3000, ("dsp.route", "range_time"))
    left = dataclasses.replace(base, dsp=dataclasses.replace(base.dsp, iq_imbalance_correction="requested"))
    assert L.block_hashes(left) == L.block_hashes(base)                                         # the hash ignores the inactive field
    assert [f for f in L.validate(left).blocks["B9"].findings if f.id == "R-IQ-CORRECTION-RD"] == []
    cache = L.ResultCache()
    runner = C.ChainRunner()
    run_state(base, cache=cache, runner=runner)
    warm = run_state(left, cache=cache, runner=runner).blocks["B9"].status
    cold = run_state(left).blocks["B9"].status
    assert warm == cold == "EVALUATED"
    # on the route that uses it the refusal is still the engine's, named
    rd = L.set_fields(SCALED, [("dsp.route", "range_doppler"), ("dsp.iq_imbalance_correction", "requested")])
    f = next(f for f in L.validate(rd).blocks["B9"].findings if f.id == "R-IQ-CORRECTION-RD")
    assert f.status == "REFUSED" and f.parameter == "iq_imbalance_correction"


# ============================================================================================================ sci-VAL-02
def test_unsupported_delay_model_is_owned_by_the_propagation_block_cold_and_warm():
    """The engine (MotionSceneConfig) refuses delay_model != 'exact'; the message names [B3]. B3 owns that refusal in a cold run and in a warm one; B2 (the transmitter) never reads the delay
    model, so it stays EVALUATED with the same arrays as with the exact model."""
    st = short(SCALED, 3000)
    base_run = run_state(st, "B3")
    bad = L.set_field(st, "propagation.delay_model", "first_order")
    cfg = C.build_scene(st)[0]
    with pytest.raises(ValueError, match="delay_model"):                                         # independent oracle: the engine constructor itself
        dataclasses.replace(cfg, delay_model="first_order")
    cache, runner = L.ResultCache(), C.ChainRunner()
    run_state(st, "B3", cache=cache, runner=runner)
    for run in (run_state(bad, "B3", cache=cache, runner=runner), run_state(bad, "B3")):         # warm, cold
        assert run.blocks["B2"].status == "EVALUATED" and run.blocks["B3"].status == "REFUSED"
        assert run.blocks["B3"].reasons[0].parameter == "delay_model"
        for k, v in base_run.blocks["B2"].arrays.items():
            assert np.array_equal(np.nan_to_num(np.asarray(v)), np.nan_to_num(np.asarray(run.blocks["B2"].arrays[k]))), k


# ============================================================================================================ sci-VAL-03 / ui-VAL-F04
def test_runtime_only_refusals_are_stated_where_the_validation_is_shown():
    assert "only when the block runs" in U.RUNTIME_ONLY_NOTE and "time-base guard" in U.RUNTIME_ONLY_NOTE
    import test_lab_notebook_common as NC
    text = "\n".join(NC.md_sources(NC.cells_placeholder()))
    assert "Pre-run validation and run-time refusals" in text and "`t0_s`" in text and "`fs_hz`" in text and "`dc`" in text


def test_refusal_text_is_readable():
    """numpy reprs become plain numbers, a repeated parameter prefix collapses, LabRefusal never prefixes twice, and the IF-bound refusal reads as a sentence with the engine's numbers."""
    assert L.clean_message("x: np.float64(0.9668552265553912) V", "x") == "x: 0.966855 V"
    assert L.clean_message("p.q: p.q: boom", "p.q") == "p.q: boom"
    assert L.clean_message("a: b", "other") == "a: b"
    assert str(L.LabRefusal("p", "p: already named")) == "p: already named" and str(L.LabRefusal("p", "plain")) == "p: plain"
    assert L.reason_text("p", "p: x") == "p: x" and L.reason_text("p", "x") == "p: x" and L.reason_text(None, "x") == "x"
    st = short(SCALED, 5000, ("if_chain.enabled", True), ("if_chain.output_tolerance_v", 0.5))
    with pytest.raises(ValueError) as ei:                                                       # the engine's own refusal of the same scenario: its numbers are the oracle
        _ec.run(C.build_scenario(st, "B7"))
    raw = str(ei.value)
    bound = float(re.search(r"output_error_bound_v = (?:np\.float64\()?([0-9.eE+-]+)", raw).group(1))
    reasons = run_state(st, "B7").blocks["B7"].reasons
    r = next(r for r in reasons if r.status == "REFUSED")
    assert r.parameter == "if_spec.output_tolerance_v"
    assert "np.float64" not in r.text and "accepted propagator refusal" not in r.text
    assert r.text.count("if_spec.output_tolerance_v:") <= 1
    assert f"{bound:.3g} V" in r.text and "0.5 V" in r.text and "raise the IF output tolerance" in r.text
    assert "if_spec.output_tolerance_v: if_spec" not in str(L.LabRefusal(r.parameter, r.text))


# ============================================================================================================ sci-VAL-04
def _cw_alias_state(v=3.0, fs=40.0):
    cw = L.preset_state("ref_cw_iq_single_lab_noif")
    t = dataclasses.replace(cw.targets.targets[0], motion="constant_velocity", range_m=100.0, velocity_mps=v)
    st = dataclasses.replace(cw, targets=L.TargetsParams(targets=(t,)))
    return L.set_fields(st, [("record.fs_hz", fs), ("generator.f0_hz", 2.4e9)])


def test_cw_doppler_above_half_the_sampling_rate_is_flagged():
    """CW Doppler f_D = -2 v f0 / c (project convention): 48.0332 Hz for v = 3 m/s at 2.4 GHz, above f_s / 2 = 20 Hz, folded to |48.0332 - 40| = 8.0332 Hz."""
    st = _cw_alias_state()
    fd = 2.0 * 3.0 * 2.4e9 / C0
    b8 = run_state(st, "B8").blocks["B8"]
    assert b8.status == "EVALUATED"
    # the engine's Doppler is the EXACT retarded-time one, f_D = 2 v f0 / (c + v) for a receding target (first order 2 v f0 / c, relative difference v / c = 1.0e-8): both are checked
    assert b8.derived["doppler_max_hz"].value == pytest.approx(2.0 * 3.0 * 2.4e9 / (C0 + 3.0), rel=1e-12)
    assert b8.derived["doppler_max_hz"].value == pytest.approx(fd, rel=3.0 * 3.0 / C0)
    msg = [w for w in b8.warnings if "N-ADC-ALIAS" in w]
    assert len(msg) == 1 and f"{fd:.6g}" in msg[0] and f"{abs(fd - 40.0):.6g}" in msg[0]
    assert any(r.parameter == "N-ADC-ALIAS" for r in b8.reasons)
    d = K.derived_quantities("S8", st, run_state(st, "B8"))
    fd_exact = 2.0 * 3.0 * 2.4e9 / (C0 + 3.0)
    assert d["alias_of_doppler_max_hz"].value == pytest.approx(abs(fd_exact - 40.0), rel=1e-9) and d["nyquist_ok"].value is False
    # a slow target (0.1 m/s: 1.6 Hz < 20 Hz) is not flagged; the pure function agrees with the closed form
    slow = run_state(_cw_alias_state(v=0.1), "B8").blocks["B8"]
    assert not any("N-ADC-ALIAS" in w for w in slow.warnings)
    assert C.cw_alias_warning(19.99, 40.0) is None and C.cw_alias_warning(20.01, 40.0) is not None
    assert "ADC grid" not in (C.cw_alias_warning(30.0, 40.0, oversample=4, has_if_chain=True) or "") and "IF chain acts on the dense grid" in C.cw_alias_warning(30.0, 40.0, 4, True)


# ============================================================================================================ sci-VAL-05
def _displacement_state(r_scene, r_decl):
    s = L.preset_state("ref_sawtooth_iq_single_lab_noif")
    t = dataclasses.replace(s.targets.targets[0], range_m=r_scene)
    return L.set_field(dataclasses.replace(s, targets=L.TargetsParams(targets=(t,))), "dsp.declared_range_m", r_decl)


def test_declared_range_is_checked_against_the_strongest_line_of_the_record():
    """The displacement estimators read the bin at the DECLARED range. The range profile of the record shows its distance to the strongest line: a scene at 2.5 m declared at 1.5 m is more
    than one range cell away (warning); declared 2.5 m or a scene at 1.5 m declared 1.5 m is within it (no warning)."""
    out = {}
    for r_scene, r_decl in ((2.5, 1.5), (2.5, 2.5), (1.5, 1.5)):
        st = _displacement_state(r_scene, r_decl)
        pl = K.plot_data("s9_range_profile", st, run_state(st), explicit=True)
        assert pl.status == "EVALUATED"
        out[(r_scene, r_decl)] = pl
    sl = L.preset_state("ref_sawtooth_iq_single_lab_noif").generator.slope_hz_per_s
    bad = out[(2.5, 1.5)]
    cell = bad.derived["range_resolution_m"].value
    # independent cell: c / (2 |S| T_keep) with the kept window of the preset (the lab floors T_keep to whole samples: < 2 % for the 100+ kept samples of this record)
    keep = L.preset_state("ref_sawtooth_iq_single_lab_noif").dsp
    assert cell == pytest.approx(_dr.range_resolution(sl, keep.keep_stop_s - keep.keep_start_s, C0), rel=0.02)
    # the strongest line sits at the true range to within half a cell (a bin is never coarser than the cell here; Doppler shift c f_D / (2 S) is negligible)
    assert abs(bad.derived["strongest_line_range_m"].value - 2.5) < 0.5 * cell
    assert bad.derived["declared_minus_strongest_m"].value == pytest.approx(1.5 - bad.derived["strongest_line_range_m"].value, abs=1e-12)
    assert any("declared range" in w and "update dsp.declared_range_m" in w for w in bad.warnings)
    assert any(v.name.startswith("declared range") for v in bad.vlines)
    for key in ((2.5, 2.5), (1.5, 1.5)):
        assert not any("declared range" in w for w in out[key].warnings)
        assert abs(out[key].derived["declared_minus_strongest_m"].value) < 0.5 * cell
    assert "dsp.declared_range_m" in T.plot_text("s9_range_profile").artifacts and "DECLARED range" in T.plot_text("s9_range_profile").artifacts
    assert "in step with the scene" in L.field_registry()["dsp.declared_range_m"].doc


# ============================================================================================================ sci-VAL-06
def test_scope7_plots_carry_the_first_order_hold_warning():
    """B7 warns that the sampled IF output is the response to the first-order hold of the E5 nodes (gain sinc^2(f_b / f_grid)); the scope-7 plots that compare amplitudes now carry it."""
    st = short(L.preset_state("ref_sawtooth_iq_single_scaled_if"), 5000)
    run = run_state(st, "B7")
    b7 = run.blocks["B7"]
    assert b7.status == "EVALUATED" and any("first-order hold" in w for w in b7.warnings)
    g = st.generator
    slope = g.bandwidth_hz / g.chirp_s
    t = st.targets.targets[0]
    fb = slope * 2.0 * (t.range_m + t.osc_amplitude_m) / st.propagation.c_mps + 2.0 * 2.0 * math.pi * t.osc_frequency_hz * t.osc_amplitude_m * g.f_max_hz / st.propagation.c_mps
    gain = float(np.sinc(fb / st.record.fs_hz) ** 2)
    for pid in ("s7_response", "s7_waveform", "s7_beat"):
        pl = K.plot_data(pid, st, run, explicit=True)
        assert pl.status == "EVALUATED", pid
        w = [w for w in pl.warnings if "first-order hold" in w]
        assert len(w) == 1, pid
        shown = float(re.search(r"sinc\^2\(f_b / f_grid\) = ([0-9.]+)", w[0]).group(1))
        # DERIVED tolerance: d sinc^2 / d f_b = -2 pi^2 f_b / (3 f_grid^2) = 2.0e-4 per Hz here; the nominal beat of the lab and this closed form differ by < 4 Hz (Doppler term) -> < 1e-3
        assert abs(shown - gain) < 1e-3, (pid, shown, gain)
        assert any("sinc^2" in n for n in pl.notes), pid
    for pid in ("s7_response", "s7_waveform"):
        assert "first-order hold" in T.plot_text(pid).artifacts and "sinc^2" in T.plot_text(pid).artifacts, pid


# ============================================================================================================ ui-VAL-F01
@pytest.mark.parametrize("path,block,param", [("targets[t1].reflection_mag", "B4", "reflection_mag"), ("targets[t1].rcs_m2", "B4", "rcs_m2"), ("rx.pol_factor", "B5", "pol_factor")])
def test_zero_echo_is_refused_by_name(path, block, param):
    """An echo amplitude of exactly 0 (the left rail of three sliders) has no sine regime, no range peak and no SNR: REFUSED by name, downstream NOT_EVALUATED, never an ERROR. 0.001 is legal."""
    st = short(SCALED, 3000)
    with pytest.raises(ValueError, match="amplitude_v"):                                         # independent oracle: the ADC model refuses a zero amplitude itself
        _an.sine_sqnr_model(0.0, _adc.ADCConfig(10, 5.0, "unipolar"))
    zero = L.set_field(st, path, 0.0)
    f = [f for f in L.validate(zero).blocks[block].findings if f.status == "REFUSED"]
    assert [x.parameter for x in f] == [param]
    run = run_state(zero)
    assert run.blocks[block].status == "REFUSED" and run.blocks[block].reasons[0].parameter == param
    assert run.blocks["B8"].status == "NOT_EVALUATED" and run.blocks["B9"].status == "NOT_EVALUATED"
    ok = L.set_field(st, path, 0.001)
    assert [x for x in L.validate(ok).blocks[block].findings if x.status == "REFUSED"] == []
    assert run_state(ok, "B8").blocks["B8"].status == "EVALUATED"


def test_scope8_sine_regime_is_not_evaluated_for_zero_amplitude():
    st = L.set_field(L.default_state("scaled_educational"), "adc.enabled", True)
    res = {r.cid: r for r in T.evaluate_conditions("S8", st, {"amplitude_v": 0.0})}
    assert res["S8-C4"].status == "NOT_EVALUATED" and "no echo" in res["S8-C4"].message
    assert {r.cid: r for r in T.evaluate_conditions("S8", st, {"amplitude_v": 0.25})}["S8-C4"].status in ("SATISFIED", "VIOLATED")


def test_a_failing_status_refresh_never_leaves_the_block_running():
    """The old failure: an exception of the status refresh (raised after the block was marked RUNNING) left it RUNNING for good and raised out of the Run button."""
    ctrl = U.LabController(backend="manual")
    ctrl.register_block("B1", lambda state: "result")
    real = ctrl._refresh_block
    calls = {"n": 0}

    def boom(block):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("synthetic refresh failure")
        return real(block)
    ctrl._refresh_block = boom
    ctrl.run("B1")                                                                               # does not raise
    assert "B1" not in ctrl.running
    assert ctrl.block_status("B1") in ("ERROR", "STALE", "NOT_COMPUTED", "CURRENT")
    assert any("synthetic refresh failure" in str(m) for m in (ctrl.errors.get("B1", ""), ctrl.message.value))


# ============================================================================================================ ui-VAL-F02
def test_latency_statements_name_the_whole_chain():
    t = VB.InteractionCost("B4", "auto", 0.3, 1.0, 0.5, 2, 0.3, 2.1, ("B4",)).text()
    assert "whole chain" in t and "4-5 s" in t
    import test_lab_notebook_common as NC
    assert "PER BLOCK" in "\n".join(NC.md_sources(NC.cells_placeholder()))
