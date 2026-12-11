"""A0a -- validate() of fmcwsim/lab_core.py against the LIVE ext_chain.SUPPORT_MATRIX and against the engine itself: every matrix-linked rule is triggered by a lab state AND the
same combination is built in the engine, whose refusal carries the SAME named parameter (the probes of build_lab/A0a/scripts/probe_refusals.py). Also: the reference scenarios
(ext_reference) validate as the reference says, mode semantics (isolated vs integrated), the disabled controls and option_status. SYNTHETIC; scaled scenes for the runs."""
import dataclasses
import warnings

import numpy as np
import pytest

import test_lab_core_common as T
from fmcwsim import adc_nonideal as an
from fmcwsim import ext_chain as ec
from fmcwsim import ext_mixer as em
from fmcwsim import ext_reference as er
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import lab_core as L
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt

LAB = L.default_state("lab_class_example")
SCALED = L.default_state("scaled_educational")


def S(state, **paths):
    for p, v in paths.items():
        state = L.set_field(state, p.replace("__", "."), v)
    return state


def cw_state(**kw):
    s = L.preset_state("ref_cw_iq_single_lab_noif")
    return S(s, **kw)


def finding(state, fid, block=None):
    rep = L.validate(state)
    hits = rep.by_id(fid)
    assert hits, f"{fid} not reported; findings: {[f.id for f in rep.findings]}"
    return hits[0] if block is None else next(h for h in hits if h.block == block)


# ------------------------------------------------------------------------------------------------ the matrix link table
def test_every_matrix_linked_rule_exists_in_the_live_matrix_with_the_expected_kind():
    m = {e.id: e for e in ec.SUPPORT_MATRIX}
    rows = L.refusal_table()
    assert len(rows) >= 25
    for r in rows:
        e = m[r["id"]]
        assert r["matrix_status"] == e.status and r["matrix_parameter"] == e.parameter
        assert e.status == {"R": "REFUSED", "N": "NOT_EVALUATED", "S": "SUPPORTED"}[r["id"][0]], r["id"]


def test_the_default_scenes_have_no_refusal_and_the_report_is_never_certified():
    for s in (LAB, SCALED):
        rep = L.validate(s)
        assert rep.refused() == () and rep.certified is False and rep.label == "SYNTHETIC"
        assert set(b.status for b in rep.blocks.values()) <= set(L.STATUSES)
        assert all(b.runnable for b in rep.blocks.values())
    assert L.validate(LAB).status_of("B4") == "DERIVED_CONDITIONAL" and L.validate(LAB).status_of("B9") == "MODEL"
    assert L.validate(LAB).status_of("B1") == "SUPPORTED"


# ------------------------------------------------------------------------------------------------ rule table: trigger, parameter, absence
LAB_IF = S(LAB, if_chain__enabled=True)
SFCW = L.preset_state("ref_sfcw_iq_single_lab_noif")
CASES = [
    # id, block, status, parameter (engine), triggering state, quieting state
    ("R-CLUTTER", "B3", "REFUSED", "clutter", S(LAB, propagation__clutter="requested"), LAB),
    ("L-DELAY-MODEL", "B3", "REFUSED", "delay_model", S(LAB, propagation__delay_model="first_order"), LAB),
    ("L-RECORD-LENGTH", "B3", "REFUSED", "n_samples", S(LAB, record__n_samples=ec.MAX_DENSE + 1), LAB),
    ("L-RECORD-DENSE", "B3", "REFUSED", "adc.oversample", S(LAB, record__n_samples=1 << 20, record__oversample=4), S(LAB, record__n_samples=1 << 20, record__oversample=1)),
    ("L-NO-TARGET", "B4", "REFUSED", "targets", S(LAB, **{"targets[t1].enabled": False}), LAB),
    ("L-VELOCITY", "B4", "REFUSED", "velocity", S(LAB, propagation__c_mps=1000.0, **{"targets[t1].range_m": 5.0, "targets[t1].osc_frequency_hz": 100.0, "targets[t1].osc_amplitude_m": 3.0}), LAB),
    ("L-RANGE-NEGATIVE", "B4", "REFUSED", "t_s", L.add_target(LAB, L.TargetSpec(id="t2", motion="constant_velocity", range_m=1.0, velocity_mps=-1.0)),
     L.add_target(LAB, L.TargetSpec(id="t2", motion="constant_velocity", range_m=1.0, velocity_mps=0.01))),
    ("R-IF-TOTAL", "B6", "REFUSED", "output", S(LAB_IF, mixer__output="total"), LAB_IF),
    ("R-NOISE-ENV-SWEPT", "B6", "REFUSED", "waveform", S(LAB, mixer__noise_mode="envelope", mixer__noise_additive_band_hz=100.0), S(LAB, mixer__noise_mode="rf", mixer__noise_additive_band_hz=100.0)),
    ("R-NOISE-RF-GHZ", "B6", "REFUSED", "fs_hz", S(LAB, mixer__noise_mode="rf", mixer__noise_stage4_budget=True, rx__noise_enabled=True, mixer__noise_additive_band_hz=100.0),
     S(LAB, mixer__noise_mode="rf", mixer__noise_stage4_budget=True, rx__noise_enabled=True, mixer__noise_additive_band_hz=100.0, record__fs_hz=1.0e10)),
    ("L-NOISE-BAND", "B6", "REFUSED", "additive", S(LAB, mixer__noise_mode="rf"), S(LAB, mixer__noise_mode="rf", mixer__noise_additive_band_hz=100.0)),
    ("L-NOISE-NYQUIST", "B6", "REFUSED", "fs_hz", S(LAB, mixer__noise_mode="rf", mixer__noise_additive_band_hz=1000.0), S(LAB, mixer__noise_mode="rf", mixer__noise_additive_band_hz=999.0)),
    ("L-NOISE-SOURCE", "B6", "REFUSED", "noise", S(LAB, mixer__noise_mode="rf", mixer__noise_additive_density_v2_hz=0.0), S(LAB, mixer__noise_mode="rf", mixer__noise_additive_band_hz=100.0)),
    ("L-NOISE-BUDGET", "B6", "REFUSED", "stage4_noise", S(LAB, mixer__noise_mode="rf", mixer__noise_stage4_budget=True, mixer__noise_additive_band_hz=100.0),
     S(LAB, mixer__noise_mode="rf", mixer__noise_stage4_budget=True, rx__noise_enabled=True, mixer__noise_additive_band_hz=100.0)),
    ("R-OSC-SWEPT-IF", "B7", "REFUSED", "waveform", S(LAB_IF, if_chain__oscillating_swept="refuse"), LAB_IF),
    ("R-OSC-SWEPT-IF-PERIODIC", "B7", "REFUSED", "if_spec.initial_state", S(LAB_IF, if_chain__period_s=5.0, if_chain__initial_state="periodic"), LAB_IF),
    ("R-JITTER-ARRAY", "B8", "REFUSED", "adc.oversample", S(LAB, adc__jitter_sigma_s=1.0e-6), S(LAB, adc__jitter_sigma_s=1.0e-6, record__oversample=4)),
    ("R-DSP-NO-ADC", "B9", "REFUSED", "adc", S(LAB, adc__enabled=False), LAB),
    ("L-ROUTE-WAVEFORM", "B9", "REFUSED", "dsp.route", S(LAB, dsp__route="cw_sidebands"), LAB),
    ("R-REAL-SIGNED", "B9", "REFUSED", "record", cw_state(mixer__architecture="real", dsp__route="cw_displacement"), cw_state(dsp__route="cw_displacement")),
    ("R-SFCW-DISPLACEMENT-REAL", "B9", "REFUSED", "record", S(SFCW, mixer__architecture="real"), SFCW),
    ("R-SFCW-REAL", "B9", "REFUSED", "record", S(SFCW, mixer__architecture="real", dsp__route="sfcw_profile"), S(SFCW, dsp__route="sfcw_profile")),
    ("R-AC-DISPLACEMENT", "B9", "REFUSED", "dc", S(cw_state(dsp__route="cw_displacement"), if_chain__enabled=True, if_chain__hpf_enabled=True, if_chain__lpf_fc_hz=1.0, if_chain__hpf_fc_hz=0.05),
     S(cw_state(dsp__route="cw_displacement"), if_chain__enabled=True, if_chain__lpf_fc_hz=1.0)),
    ("R-IQ-CORRECTION-RD", "B9", "REFUSED", "iq_imbalance_correction", S(LAB, dsp__route="range_doppler", dsp__iq_imbalance_correction="requested"), S(LAB, dsp__route="range_doppler")),
    ("L-BEAT-SIGN-DECLARE", "B9", "REFUSED", "beat_sign", S(LAB, mixer__architecture="real", dsp__beat_sign="none"), S(LAB, mixer__architecture="real", dsp__beat_sign="project_convention")),
    ("L-BEAT-SIGN-WRONG", "B9", "REFUSED", "beat_sign", S(LAB, mixer__architecture="real", dsp__beat_sign="reversed"), S(LAB, mixer__architecture="real", dsp__beat_sign="project_convention")),
]


@pytest.mark.parametrize("fid,block,status,param,trig,quiet", CASES, ids=[c[0] for c in CASES])
def test_refusal_rule_triggers_with_the_named_parameter_and_clears(fid, block, status, param, trig, quiet):
    f = finding(trig, fid, block)
    assert (f.status, f.parameter) == (status, param)
    assert f.controls or fid == "L-NO-TARGET"
    assert f.reason and f.summary
    if fid.startswith("R-"):
        e = next(x for x in ec.SUPPORT_MATRIX if x.id == fid)
        assert f.source == "ext_chain.SUPPORT_MATRIX" and f.reason == e.reason and f.parameter == e.parameter and e.status == "REFUSED"
    rep_q = L.validate(quiet)
    assert not [x for x in rep_q.by_id(fid) if x.status == "REFUSED"], f"{fid} still reported"


def test_not_evaluated_derived_and_model_rules():
    # N-ADC-ALIAS: nominal beat above f_s / 2
    low = S(LAB, record__fs_hz=400.0)
    f = finding(low, "N-ADC-ALIAS")
    assert f.status == "NOT_EVALUATED" and "f_s / 2" in f.summary
    assert "N-ADC-ALIAS" not in L.validate(LAB).ids()
    assert "N-ADC-ALIAS" in L.validate(S(LAB, record__fs_hz=400.0, record__oversample=1)).ids()
    # R-IF-BOUND-TOLERANCE: the derived bound is known only at RUN. On the REFERENCE CELL of its class (every upstream block, the IF chain except the tolerance, the record and the enabled
    # rows equal to the cell the bound was measured on) a tolerance BELOW the measured bound predicts a refusal (expected_run, named parameter); above it nothing is predicted but the
    # finding stays NOT_EVALUATED (a run may still be refused); it is never SUPPORTED. Any edit that moves the bound removes the prediction (sci-A0a-R02b, tests below).
    s = L.preset_state("ref_sawtooth_iq_multi_lab_if")
    for tol in (0.5, 5.0, 1.0e3, 5.0e4):                                  # the old 0.5 V threshold and 'a larger tolerance only reports it' were wrong: refused up to 5.76e4 V
        f = finding(S(s, if_chain__output_tolerance_v=tol), "R-IF-BOUND-TOLERANCE")
        assert f.status == "NOT_EVALUATED" and f.expected_run == "if_spec.output_tolerance_v" and f.parameter is None and not f.informational, tol
        assert "larger tolerance only" not in f.summary and "EXPECTED to be REFUSED" in f.summary and "is the reference cell of its class" in f.summary
    f2 = finding(S(s, if_chain__output_tolerance_v=1.0e6), "R-IF-BOUND-TOLERANCE")
    assert f2.expected_run is None and not f2.informational and f2.status == "NOT_EVALUATED" and "known only at RUN" in f2.summary
    assert L.validate(S(s, if_chain__output_tolerance_v=1.0e6)).status_of("B7") == "NOT_EVALUATED"        # never SUPPORTED while the bound is unknown
    sc = L.preset_state("ref_sawtooth_iq_multi_scaled_if")
    for tol, exp in ((1.0, True), (5.0, True), (6.0, False), (20.0, False)):
        f = finding(S(sc, if_chain__output_tolerance_v=tol), "R-IF-BOUND-TOLERANCE")
        assert f.status == "NOT_EVALUATED" and (f.expected_run is not None) == exp and not f.informational, tol
    # a record off the reference grid rate gets no prediction (the bound scales with the sample spacing), only the NOT_EVALUATED note naming the record
    off = finding(S(sc, if_chain__output_tolerance_v=1.0, record__fs_hz=16000.0), "R-IF-BOUND-TOLERANCE")
    assert off.expected_run is None and not off.informational and "differs from that reference cell in record" in off.summary
    # an oscillating row only: informational unless the reference bound is above the tolerance
    assert finding(LAB_IF, "R-IF-BOUND-TOLERANCE").informational and finding(LAB_IF, "R-IF-BOUND-TOLERANCE").expected_run is None
    assert finding(S(LAB_IF, if_chain__output_tolerance_v=0.1), "R-IF-BOUND-TOLERANCE").expected_run == "if_spec.output_tolerance_v"
    assert finding(S(L.preset_state("ref_sawtooth_iq_single_scaled_if"), if_chain__output_tolerance_v=0.5), "R-IF-BOUND-TOLERANCE").expected_run == "if_spec.output_tolerance_v"
    # a scaled scene whose chain keeps the LABORATORY-CLASS corner (low-pass 800 Hz instead of the reference 3000 Hz) is NOT the reference cell: no prediction, the difference is named
    plain = finding(S(SCALED, if_chain__enabled=True, if_chain__lpf_fc_hz=800.0, if_chain__output_tolerance_v=0.5), "R-IF-BOUND-TOLERANCE")
    assert plain.expected_run is None and "differs from that reference cell in if_chain" in plain.summary
    # VAL fix ped-VAL-01: the scaled default now carries the IF values of the scaled reference (3000 Hz, 5 V) behind its disabled chain, so the chain merely switched on IS the reference
    # cell (the bound of 1.27 V of the reference record is above a 0.5 V tolerance: the refusal is predicted) and runs with the 5 V tolerance of the reference
    assert SCALED.if_chain.lpf_fc_hz == 3000.0 and SCALED.if_chain.output_tolerance_v == 5.0 and not SCALED.if_chain.enabled
    assert finding(S(SCALED, if_chain__enabled=True, if_chain__output_tolerance_v=0.5), "R-IF-BOUND-TOLERANCE").expected_run == "if_spec.output_tolerance_v"
    assert finding(S(SCALED, if_chain__enabled=True), "R-IF-BOUND-TOLERANCE").expected_run is None
    # oscillating swept through the chain with the opt-in: DERIVED_CONDITIONAL; CW: DERIVED_CONDITIONAL; no oscillating target: no such finding
    rep = L.validate(LAB_IF)
    assert rep.status_of("B7") == "DERIVED_CONDITIONAL" and finding(LAB_IF, "S-OSC-SWEPT-IF").parameter is None
    assert L.validate(S(cw_state(), if_chain__enabled=True)).status_of("B7") == "DERIVED_CONDITIONAL"
    stat = S(S(SCALED, if_chain__enabled=True), **{"targets[t1].motion": "static"})
    assert L.validate(stat).status_of("B7") == "NOT_EVALUATED" and L.validate(stat).status_of("B4") == "SUPPORTED"      # static row through a chirp chain: the bound is known only at run
    assert L.validate(S(LAB_IF, **{"targets[t1].motion": "static"})).status_of("B7") == "NOT_EVALUATED"      # lab-class chirp, static row: the bound tolerance
    # SFCW several samples per dwell, no assumed input-sample error
    sf = S(SFCW, if_chain__enabled=True, record__fs_hz=40000.0)
    f = finding(sf, "R-OSC-SFCW-COHERENT-INPUT-ERROR")
    assert f.status == "NOT_EVALUATED" and f.expected_run == "if_spec.input_error_bound_v"
    assert "R-OSC-SFCW-COHERENT-INPUT-ERROR" not in L.validate(S(sf, if_chain__input_error_bound_v=1e-3)).ids()
    assert "R-OSC-SFCW-COHERENT-INPUT-ERROR" not in L.validate(S(SFCW, if_chain__enabled=True)).ids()               # one sample per dwell
    # whole repetitions
    assert finding(S(LAB, record__fs_hz=1999.5), "L-WHOLE-REPETITIONS").status == "NOT_EVALUATED"
    # MODEL: patterns, ADC impairments, estimators
    assert L.validate(S(LAB, tx__pattern="circular_aperture")).status_of("B2") == "MODEL"
    assert L.validate(S(LAB, rx__pattern="rectangular_aperture")).status_of("B5") == "MODEL"
    assert L.validate(S(LAB, adc__gain_error=0.01)).status_of("B8") == "MODEL"
    # noise
    nz = S(LAB, mixer__noise_mode="rf", mixer__noise_additive_band_hz=100.0, record__fs_hz=2000.0)
    assert "N-NOISE-BOUND" in L.validate(nz).ids()
    assert "N-NOISE-EXCLUDED" in L.validate(S(nz, if_chain__enabled=True, if_chain__noise="exclude")).ids()
    # SUPPORTED combinations of the matrix
    assert "S-CW-OSC-IQ-IF-ADC-DSP" in L.validate(cw_state(dsp__route="cw_displacement")).ids()
    assert "S-SFCW-DISPLACEMENT" in L.validate(SFCW).ids()
    assert "S-OSC-SWEPT-NOIF" in L.validate(LAB).ids()


def test_velocity_boundary_is_strict():
    """|v|max < c is strict (E3a: no unique root at |v| = c)."""
    sc = S(SCALED, propagation__c_mps=1000.0)
    at = L.add_target(sc, L.TargetSpec(id="t2", motion="constant_velocity", range_m=0.5, velocity_mps=1000.0))
    below = L.add_target(sc, L.TargetSpec(id="t2", motion="constant_velocity", range_m=0.5, velocity_mps=999.999))
    assert L.validate(at).by_id("L-VELOCITY") and not L.validate(below).by_id("L-VELOCITY")


def test_the_aliasing_indicator_boundary_and_its_use_of_the_engine_helper_and_t0():
    # the aliasing indicator is exactly f_s / 2 (nominal beat 252 Hz of the lab scene at 1.5 m)
    assert "N-ADC-ALIAS" in L.validate(S(LAB, record__fs_hz=400.0)).ids() and "N-ADC-ALIAS" not in L.validate(S(LAB, record__fs_hz=600.0)).ids()
    # R11: t0 and the sign of v enter (the beat at the LAST instant of the record is the largest of a receding target); the oracle is dsp_radar.beat_frequency itself
    from fmcwsim import dsp_radar as dr
    t0, v, r0 = 1000.0, 1.0e-3, 3.0
    s2 = S(LAB, record__t0_s=t0, **{"targets[t1].motion": "constant_velocity", "targets[t1].range_m": r0, "targets[t1].velocity_mps": v})
    g, c = s2.generator, s2.propagation.c_mps

    def fb_end(fs, n=50000):                       # beat at the LAST instant of the record (t0 included); the record length n / f_s depends on f_s
        r_end = r0 + v * (t0 + n / fs)
        return abs(dr.beat_frequency(r_end, 0.0, g.slope_hz_per_s, c / g.f0_hz, c)) + abs(dr.doppler_from_velocity(v, c / g.f0_hz))

    def no_t0(fs, n=50000):                        # the formula without t0
        return g.slope_hz_per_s * 2.0 * (r0 + v * (n / fs)) / c + 2.0 * v * g.f0_hz / c

    fs = 1100.0
    for _ in range(6):                             # fixed point: f_s / 2 just above the t0-aware beat at that f_s
        fs = 2.0 * fb_end(fs) * 1.002
    assert fb_end(fs) > no_t0(fs) * 1.2            # the case discriminates: without t0 the indicator is silent
    assert "N-ADC-ALIAS" not in L.validate(S(s2, record__fs_hz=fs)).ids()
    fs_below = 2.0 * fb_end(fs) * 0.998
    assert no_t0(fs_below) < fs_below / 2.0 < fb_end(fs_below)                                # f_s / 2 above the old (t0-less) estimate, below the true one
    assert "N-ADC-ALIAS" in L.validate(S(s2, record__fs_hz=fs_below)).ids()
    assert abs(L._beat_max_hz(S(s2, record__fs_hz=fs_below)) - fb_end(fs_below)) <= 1e-9 * fb_end(fs_below)       # same helper, same number
    d = L.default_state()
    t = d.targets.targets[0]
    ref = abs(dr.beat_frequency(t.range_m + t.osc_amplitude_m, 0.0, d.generator.slope_hz_per_s, d.propagation.c_mps / d.generator.f0_hz, d.propagation.c_mps)) \
        + abs(dr.doppler_from_velocity(2 * 3.141592653589793 * t.osc_frequency_hz * t.osc_amplitude_m, d.propagation.c_mps / d.generator.f0_hz))
    assert abs(L._beat_max_hz(d) - ref) <= 1e-12 * ref


def test_a_wrong_option_in_one_block_blocks_the_later_blocks_only_in_integrated_mode():
    s = S(LAB, propagation__clutter="requested", dsp__route="cw_sidebands")
    rep = L.validate(s)
    assert rep.status_of("B3") == "REFUSED" and not rep.blocks["B3"].runnable and rep.blocks["B3"].blocked_by is None
    for b in T.BLK[3:]:
        assert rep.blocks[b].blocked_by == "B3" and not rep.blocks[b].runnable and rep.status_of(b) in ("NOT_EVALUATED", "REFUSED")
    assert rep.status_of("B9") == "REFUSED"                                # its own refusal stays visible
    assert rep.status_of("B4") == "NOT_EVALUATED" and any(f.id == "L-UPSTREAM-REFUSED" for f in rep.blocks["B4"].findings)
    iso = L.validate(s.with_mode("isolated"))
    assert iso.status_of("B3") == "REFUSED"
    assert all(iso.blocks[b].blocked_by is None and iso.blocks[b].runnable for b in T.BLK if b not in ("B3", "B9"))
    assert iso.status_of("B4") == "DERIVED_CONDITIONAL"
    assert L.validate(LAB).blocks["B9"].blocked_by is None


def test_isolated_mode_judges_a_block_on_the_canonical_upstream():
    """A CW generator with a CW route is fine integrated; studied ISOLATED the DSP block sees the canonical sawtooth upstream, so the route is refused there."""
    s = cw_state(dsp__route="cw_sidebands")
    assert L.validate(s).refused() == ()
    iso = L.validate(s.with_mode("isolated"))
    assert iso.status_of("B9") == "REFUSED" and iso.by_id("L-ROUTE-WAVEFORM")[0].block == "B9"
    cs = L.canonical_state(s.with_mode("isolated"), "B9")
    assert cs.generator.kind == "sawtooth" and cs.targets == s.targets and cs.record == s.record and cs.dsp == s.dsp
    assert L.canonical_state(s.with_mode("isolated"), "B1").generator.kind == "cw"
    assert L.canonical_state(s, "B9") is s


def test_disabled_controls_and_option_status():
    s = S(LAB, propagation__clutter="requested", if_chain__enabled=True, if_chain__oscillating_swept="refuse")
    dc = L.validate(s).disabled_controls()
    assert "propagation.clutter" in dc and "clutter" in dc["propagation.clutter"] and "if_chain.oscillating_swept" in dc
    assert L.option_status(LAB, "propagation.clutter", "requested")[0] == "REFUSED"
    assert L.option_status(LAB, "propagation.clutter", "none") == ("SUPPORTED", "")
    st, why = L.option_status(LAB, "dsp.route", "cw_sidebands")
    assert st == "REFUSED" and "dsp.route" in why
    st, why = L.option_status(LAB, "adc.n_bits", 99)
    assert st == "REFUSED" and "adc.n_bits" in why
    assert L.option_status(S(LAB, adc__enabled=False), "dsp.route", "range_time")[0] == "REFUSED"
    assert L.option_status(LAB_IF, "if_chain.oscillating_swept", "refuse")[0] == "REFUSED"
    assert L.option_status(LAB_IF, "if_chain.oscillating_swept", "derived")[0] == "DERIVED_CONDITIONAL"
    with pytest.raises(L.LabRefusal):
        L.validate("not a state")


# ------------------------------------------------------------------------------------------------ the engine refuses the same combination with the same parameter
def _engine_param(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception) as e:
            fn()
    return getattr(e.value, "parameter", None), type(e.value).__name__


_SC_IF = er.reference_scenario("sawtooth", scale="scaled", with_if=True).scenario
_SC_NOIF = er.reference_scenario("sawtooth", scale="scaled", with_if=False).scenario
_CW_IF = er.reference_scenario("cw", with_if=True).scenario
_CW_REAL = er.reference_scenario("cw", architecture="real", with_if=False).scenario
_HP = cas.IFChain(lpf=flt.design("butterworth", 2, 1.0), hpf=flt.design("butterworth", 1, 0.05, kind="highpass"))
_STEP_CWD = ec.DSPStep("d", "cw_displacement", dict(wavelength_m=0.125, dc="none", fit_bracket_hz=(0.15, 0.25), t_ref_s=0.0))
_RD_BASE = dict(slope_hz_per_s=4.0e5, wavelength_m=0.25, t_rep_s=12.25e-3, t_keep_start_s=2.5e-3, t_keep_stop_s=10e-3, c_mps=1000.0)


def _run(sc):
    return ec.run(sc, with_truth=False)


def _real_fmcw(**changes):
    rr = er.reference_scenario("sawtooth", architecture="real", scale="scaled").scenario
    p = dict(rr.dsp[0].params)
    for k, v in changes.items():
        if v is None:
            p.pop(k, None)
        else:
            p[k] = v
    return dataclasses.replace(rr, dsp=(ec.DSPStep("d", "fmcw_displacement", p),))


_SFCW_IQ = er.reference_scenario("sfcw", architecture="iq", scale="scaled").scenario
_SFCW_RE = er.reference_scenario("sfcw", architecture="real", scale="scaled").scenario

PROBES = {
    "R-OSC-SWEPT-IF": lambda: _run(dataclasses.replace(_SC_IF, if_spec=ec.IFSpec(_SC_IF.if_spec.chain, output_tolerance_v=5.0, settling_policy="flag"), dsp=())),
    "R-OSC-SWEPT-IF-PERIODIC": lambda: dataclasses.replace(_SC_IF, if_spec=ec.OscSweptIFSpec(_SC_IF.if_spec.chain, output_tolerance_v=5.0, initial_state="periodic", period_s=0.5)),
    "R-AC-DISPLACEMENT": lambda: dataclasses.replace(_CW_IF, if_spec=ec.IFSpec(_HP, output_tolerance_v=1e-3, initial_state="rest"), dsp=(_STEP_CWD,)),
    "R-DSP-NO-ADC": lambda: dataclasses.replace(_CW_IF, adc=None),
    "R-JITTER-ARRAY": lambda: dataclasses.replace(_CW_IF, adc=dataclasses.replace(_CW_IF.adc, impairments_i=an.Impairments(jitter=an.JitterSpec("gaussian", 1e-6, None, 3)))),
    "L-RECORD-LENGTH": lambda: dataclasses.replace(_CW_IF, n_samples=ec.MAX_DENSE + 1),
    "L-RECORD-DENSE": lambda: _run(dataclasses.replace(_CW_IF, n_samples=1 << 20, adc=dataclasses.replace(_CW_IF.adc, oversample=4), dsp=())),
    "R-NOISE-ENV-SWEPT": lambda: _run(dataclasses.replace(_SC_NOIF, mixer=dataclasses.replace(_SC_NOIF.mixer, noise=em.NoiseInsertion("envelope", 1, additive_density_v2_hz=1e-12, additive_band_hz=100.0)), dsp=())),
    "L-NOISE-NYQUIST": lambda: _run(dataclasses.replace(_CW_IF, mixer=dataclasses.replace(_CW_IF.mixer, noise=em.NoiseInsertion("envelope", 1, additive_density_v2_hz=1e-12, additive_band_hz=100.0)), dsp=())),
    "L-NOISE-SOURCE": lambda: em.NoiseInsertion("envelope", 1),
    "L-NOISE-BAND": lambda: em.NoiseInsertion("envelope", 1, additive_density_v2_hz=1e-12),
    "L-DELAY-MODEL": lambda: ms.MotionSceneConfig(_SC_IF.mixer.scene.waveform, delay_model="first_order"),
    "L-VELOCITY": lambda: ms.MotionSceneConfig(_SC_IF.mixer.scene.waveform, targets=(mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(1.0, 2000.0), 1.0),), c=1000.0),
    "L-RANGE-NEGATIVE": lambda: mt.ConstantVelocityTrajectory(1.0, -1.0).validate(299792458.0, t=np.array([0.0, 25.0])),
    "R-REAL-SIGNED": lambda: _run(dataclasses.replace(_CW_REAL, dsp=(_STEP_CWD,))),
    "L-BEAT-SIGN-DECLARE": lambda: _run(_real_fmcw(beat_sign=None)),
    "L-BEAT-SIGN-WRONG": lambda: _run(_real_fmcw(beat_sign=+1)),
    "R-CLUTTER": lambda: _run(dataclasses.replace(_SC_NOIF, dsp=(ec.DSPStep("rd", "range_doppler", dict(_RD_BASE, clutter="mti")),))),
    "R-IQ-CORRECTION-RD": lambda: _run(dataclasses.replace(_SC_NOIF, dsp=(ec.DSPStep("rd", "range_doppler", dict(_RD_BASE, iq_imbalance_correction=True)),))),
    "R-SFCW-DISPLACEMENT-REAL": lambda: _run(dataclasses.replace(_SFCW_RE, dsp=(_SFCW_IQ.dsp[0],))),
    "R-SFCW-REAL": lambda: _run(dataclasses.replace(_SFCW_RE, dsp=(ec.DSPStep("p", "sfcw_profile", dict(plan=_SFCW_IQ.dsp[0].params["plan"])),))),
}


@pytest.mark.parametrize("fid", sorted(PROBES))
def test_the_engine_refuses_the_same_combination_with_the_same_named_parameter(fid):
    """The lab finding's parameter equals the `.parameter` of the refusal the ENGINE raises for the equivalent configuration (the probe builds it directly with fmcwsim)."""
    case = next(c for c in CASES if c[0] == fid)
    lab_param = finding(case[4], fid, case[1]).parameter
    eng_param, _ = _engine_param(PROBES[fid])
    assert lab_param == eng_param, f"{fid}: lab {lab_param!r}, engine {eng_param!r}"


def test_probes_cover_every_engine_refusal_rule_except_the_ones_without_a_cheap_probe():
    ids = {c[0] for c in CASES}
    # R-IF-TOTAL (needs an RF-resolved sum record), R-NOISE-RF-GHZ (needs a Stage 4 budget realization), L-NOISE-BUDGET (a lab rule of the bridge), L-NO-TARGET, L-ROUTE-WAVEFORM
    # (the routes are defined by their parameters): evidence is the matrix entry / the E5-E8 docstrings, listed in the notes
    assert ids - set(PROBES) == {"R-IF-TOTAL", "R-NOISE-RF-GHZ", "L-NOISE-BUDGET", "L-NO-TARGET", "L-ROUTE-WAVEFORM"}
    assert set(PROBES) - ids == set()


def test_the_aliasing_indicator_agrees_with_the_engine_warning():
    """N-ADC-ALIAS is NOT_EVALUATED in both: the lab flags the combination, run() warns (it never refuses)."""
    for fs, n, alias in ((1000.0, 2000, True), (8000.0, 2000, False)):
        s = S(SCALED, record__fs_hz=fs, record__n_samples=n, dsp__route="none")
        assert ("N-ADC-ALIAS" in L.validate(s).ids()) == alias
        sc = dataclasses.replace(_SC_NOIF, fs_hz=fs, n_samples=n, dsp=())
        run = ec.run(sc, with_truth=False)
        assert any("N-ADC-ALIAS" in w for w in run.warnings) == alias


# ------------------------------------------------------------------------------------------------ the reference scenarios
@pytest.mark.parametrize("name", er.names())
def test_reference_scenarios_validate_as_the_reference_states(name):
    r = er.by_name(name)
    rep = L.validate(L.preset_state(name))
    assert rep.refused() == (), [(f.id, f.parameter) for f in rep.refused()]
    expected_refusal = r.expected_run["status"] == "REFUSED_AT_RUN"
    exp = [f for f in rep.findings if f.expected_run is not None]
    assert bool(exp) == expected_refusal
    if expected_refusal:
        assert exp[0].expected_run == r.expected_run["parameter"] and exp[0].id == "R-IF-BOUND-TOLERANCE"
    # every SUPPORTED entry the reference lists for its combination is reported by the lab as well
    for e in r.support:
        if e["status"] == "SUPPORTED":
            assert e["id"] in rep.ids(), (name, e["id"])
    assert not any(f.id == "N-ADC-ALIAS" for f in rep.findings), name                 # the reference satisfies its own beat_over_nyquist check
    beat = [c for c in r.checks if c.name == "beat_over_nyquist"]
    assert all(c.status != "VIOLATED" for c in beat)


def test_edusim_presets_validate_without_refusal():
    for n in L.edusim_preset_names():
        rep = L.validate(L.preset_state(n))
        assert rep.refused() == (), (n, [(f.id, f.parameter) for f in rep.refused()])





