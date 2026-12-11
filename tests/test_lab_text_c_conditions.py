"""A1c_text - the validity predicates and the evaluated equation quantities of scopes 7-9 (fmcwsim/lab_text_c.py). Every predicate is exercised on both sides of its limit; the numbers it reports
are compared with closed forms written here (independent of the module); every preset of the laboratory evaluates without an exception."""
import math

import numpy as np
import pytest

from fmcwsim import dsp_motion as DM
from fmcwsim import lab_core as L
from test_lab_text_c_common import C0, T, state

S = L.LabState.default()
TID = S.targets.targets[0].id
SLOPE = 505.0e6 / 20.0e-3
LAM_MIN = C0 / (2.1475e9 + 505.0e6)                       # shortest wavelength of the default sweep
V_OSC = 2 * math.pi * 0.2 * 3.0e-3                        # peak speed of the default oscillation (the researcher's 0.2 Hz case, 3 mm EXAMPLE amplitude)


def cond(sid, cid, st, extras=None):
    out = {c.cid: c for c in T.evaluate_conditions(sid, st, extras)}
    return out[cid]


def ifc(**kw):
    items = {"if_chain.enabled": True}
    items.update({f"if_chain.{k}": v for k, v in kw.items()})
    return state(items)


def cv_target(v, st=None):
    return state({f"targets[{TID}].motion": "constant_velocity", f"targets[{TID}].velocity_mps": v}, base=st)


# ================================================================================================== all conditions, all states
def test_every_condition_returns_a_wellformed_result_for_every_preset():
    seen = set()
    for name in L.preset_names():
        st = L.preset_state(name)
        for sid in ("S7", "S8", "S9"):
            res = T.evaluate_conditions(sid, st, {"segment_length": 64, "range_v": (-0.01, 0.01), "amplitude_v": 0.01, "noise_sigma_v": 1e-3, "n_train": 4, "n_guard": 1, "pfa": 1e-4})
            assert [r.cid for r in res] == [c.cid for c in T.conditions(sid)]
            for r in res:
                assert r.status in T.CONDITION_STATUSES and r.message and r.label == "SYNTHETIC", (name, r.cid)
                assert r.value is None or math.isfinite(float(r.value)), (name, r.cid, r.value)
                seen.add(r.status)
        for sid in ("S7", "S8", "S9"):
            for q in T.equation_values(sid, st, {"range_v": (-0.01, 0.01), "amplitude_v": 0.01, "n_train": 4, "n_guard": 1, "pfa": 1e-4}):
                assert q.status in ("EVALUATED", "NOT_EVALUATED") and (q.value is None) == (q.status == "NOT_EVALUATED"), (name, q.qid)
                assert q.value is None or math.isfinite(q.value), (name, q.qid)
    assert seen == set(T.CONDITION_STATUSES) - {"NOT_EVALUATED"}                                # the presets exercise the other statuses (NOT_EVALUATED needs a missing extra: next test)


def test_a_missing_extra_is_not_evaluated_never_invented():
    for sid, cid in (("S7", "S7-C8"), ("S8", "S8-C2"), ("S8", "S8-C3"), ("S8", "S8-C4"), ("S8", "S8-C8"), ("S9", "S9-C8")):
        st = state({"dsp.route": "range_doppler"}) if cid == "S9-C8" else S
        r = cond(sid, cid, st)
        assert r.status == "NOT_EVALUATED" and ("extra" in r.message or "needs" in r.message), cid
        assert r.value is None


def test_the_html_helpers_escape_and_list_every_row():
    res = T.evaluate_conditions("S7", ifc(), {"segment_length": 512})
    h = T.conditions_html(res)
    assert h.count("<tr>") == 1 + len(res) and "S7-C3" in h and "SATISFIED" in h
    q = T.equation_values("S8", S)
    hq = T.quantities_html(q)
    assert hq.count("<tr>") == 1 + len(q) and "lsb_v" in hq
    bad = T.ConditionResult("X", "S7", "<b>name</b>", "f", (), "hard", "EXACT", "VIOLATED", None, None, "", "a < b & c")
    assert "<b>name</b>" not in T.conditions_html([bad]) and "&lt;b&gt;name&lt;/b&gt;" in T.conditions_html([bad]) and "a &lt; b &amp; c" in T.conditions_html([bad])


# ================================================================================================== scope 7
def test_s7_design_and_pass_band_conditions():
    assert cond("S7", "S7-C1", S).status == "NOT_APPLICABLE"                                      # the chain is off by default
    assert cond("S7", "S7-C1", ifc()).status == "SATISFIED"
    bad = cond("S7", "S7-C1", ifc(lpf_family="rc", lpf_order=2))                                   # an RC filter has order 1: the engine refuses the design
    assert bad.status == "VIOLATED" and "order" in bad.message and bad.severity == "hard"
    assert cond("S7", "S7-C2", ifc()).status == "NOT_APPLICABLE"
    assert cond("S7", "S7-C2", ifc(hpf_enabled=True)).status == "SATISFIED"
    hl = cond("S7", "S7-C2", ifc(hpf_enabled=True, hpf_fc_hz=900.0, lpf_fc_hz=800.0))
    assert hl.status == "VIOLATED" and (hl.value, hl.limit) == (900.0, 800.0)


def test_s7_beat_inside_the_pass_band_uses_the_nominal_largest_beat():
    fb = 2 * SLOPE * (1.5 + 3.0e-3) / C0 + 2 * V_OSC / LAM_MIN                                      # |2 S R_max / c| + |f_D|max
    ok = cond("S7", "S7-C3", ifc(lpf_fc_hz=800.0))
    assert ok.status == "SATISFIED" and ok.value == pytest.approx(fb, rel=1e-12) and ok.limit == 800.0 and ok.unit == "Hz"
    low = cond("S7", "S7-C3", ifc(lpf_fc_hz=100.0))
    assert low.status == "VIOLATED" and low.value == pytest.approx(fb, rel=1e-12)
    att = -10 * math.log10(1 + (fb / 100.0) ** 4)                                                   # Butterworth order 2 (the default family and order) at the beat
    assert f"{att:.3g} dB" in low.message
    nt = state({f"targets[{TID}].enabled": False}, base=ifc())
    assert cond("S7", "S7-C3", nt).status == "NOT_EVALUATED"
    cw = state({"generator.kind": "cw", "dsp.route": "cw_displacement"}, base=ifc())
    assert cond("S7", "S7-C3", cw).value == pytest.approx(2 * V_OSC / (C0 / 2.1475e9), rel=1e-12)       # CW: only the Doppler line (f_max = f_0)


def test_s7_settling_conditions_are_the_engine_descriptive_metrics():
    t1 = math.log(100.0) / (2 * math.pi * 10.0)                                                     # first-order high-pass of 10 Hz: 1 % settling 73.3 ms
    r = cond("S7", "S7-C4", ifc(hpf_enabled=True))
    assert r.status == "SATISFIED" and r.value == pytest.approx(t1, rel=1e-6) and r.limit == pytest.approx(25.0)
    short = state({"record.n_samples": 16}, base=ifc(hpf_enabled=True))                           # 8 ms of record
    assert cond("S7", "S7-C4", short).status == "VIOLATED"
    q = cond("S7", "S7-C5", ifc())
    assert q.status == "SATISFIED" and q.limit == pytest.approx(T.SETTLE_FRACTION_OF_CHIRP * 20e-3)
    slow = cond("S7", "S7-C5", ifc(lpf_fc_hz=100.0))
    assert slow.status == "VIOLATED" and slow.value > slow.limit
    assert cond("S7", "S7-C5", state({"generator.kind": "cw", "dsp.route": "cw_displacement"}, base=ifc())).status == "NOT_APPLICABLE"


def test_s7_sampler_protection_and_ac_coupling_conditions():
    assert cond("S7", "S7-C6", ifc(lpf_fc_hz=800.0)).status == "SATISFIED"
    hi = cond("S7", "S7-C6", ifc(lpf_fc_hz=1500.0))
    assert hi.status == "VIOLATED" and hi.limit == 1000.0 and hi.severity == "advisory"
    assert cond("S7", "S7-C6", state({"adc.enabled": False}, base=ifc())).status == "NOT_APPLICABLE"
    cw = {"generator.kind": "cw", "dsp.route": "cw_displacement"}
    ac = cond("S7", "S7-C7", state(cw, base=ifc(hpf_enabled=True)))                                 # CW: 10 Hz first-order high-pass against the 0.2 Hz oscillation (baseband phasor)
    assert ac.status == "VIOLATED" and ac.value == pytest.approx(-10 * math.log10(1 + (10.0 / 0.2) ** 2), abs=1e-9)
    free = cond("S7", "S7-C7", state(cw, base=ifc(hpf_enabled=True, hpf_fc_hz=0.05)))
    assert free.status == "SATISFIED" and free.value == pytest.approx(-10 * math.log10(1 + (0.05 / 0.2) ** 2), abs=1e-9) and free.limit == pytest.approx(T.HALF_POWER_DB)
    assert cond("S7", "S7-C7", state({f"targets[{TID}].motion": "static", **cw}, base=ifc(hpf_enabled=True))).status == "NOT_APPLICABLE"
    # a sawtooth carries the motion as phase modulation of the BEAT: the lines are at f_b +- k f_m and the same 10 Hz corner leaves them (fix pass, ped-A1c-B2)
    f_b = 2 * SLOPE * 1.5 / C0                                                                      # the nominal beat of the default target (mean range 1.5 m), 252.7 Hz
    saw = cond("S7", "S7-C7", ifc(hpf_enabled=True))
    assert saw.status == "SATISFIED" and saw.value == pytest.approx(-10 * math.log10(1 + (10.0 / (f_b - 0.2)) ** 2), abs=1e-6) and saw.value > -0.05
    assert "phase modulation of the beat" in saw.message
    assert cond("S7", "S7-C7", ifc(hpf_enabled=True, hpf_fc_hz=2.0 * f_b)).status == "VIOLATED"        # a corner ABOVE the beat does attenuate it (and its motion lines): the predicate sees it


def test_s7_quasi_stationarity_of_the_spectrogram_segment():
    rate = 2 * (2 * math.pi * 0.2) ** 2 * 3.0e-3 / LAM_MIN                                          # peak |df/dt| of the Doppler line of the oscillating target
    for seg, ok in ((2048, True), (50000, False)):
        r = cond("S7", "S7-C8", S, {"segment_length": seg})
        q = rate * (seg / 2000.0) ** 2
        assert r.value == pytest.approx(q, rel=1e-12) and (r.status == "SATISFIED") == ok and r.limit == 0.5 and (q <= 0.5) == ok
    assert cond("S7", "S7-C8", state({f"targets[{TID}].motion": "static"}), {"segment_length": 64}).status == "NOT_APPLICABLE"


# ================================================================================================== scope 8
def test_s8_nyquist_and_saturation_conditions():
    fb = 2 * SLOPE * (1.5 + 3.0e-3) / C0 + 2 * V_OSC / LAM_MIN
    r = cond("S8", "S8-C1", S)
    assert r.status == "SATISFIED" and r.value == pytest.approx(fb, rel=1e-12) and r.limit == 1000.0
    fold = cond("S8", "S8-C1", state({"record.fs_hz": 400.0}))
    assert fold.status == "VIOLATED" and fold.limit == 200.0 and fold.severity == "hard"
    assert cond("S8", "S8-C1", state({"adc.enabled": False})).status == "NOT_APPLICABLE"
    d = 1.0 / 4096.0                                                                                # 12 bit, V_ref 0.5, bipolar: FS = 1 V
    up = (2047 + 0.5) * d
    lo = (-2048 - 0.5) * d
    ok = cond("S8", "S8-C2", S, {"range_v": (-0.1, 0.1)})
    assert ok.status == "SATISFIED" and ok.value == pytest.approx(min(20 * math.log10(up / 0.1), 20 * math.log10(lo / -0.1)), abs=1e-9)
    clip = cond("S8", "S8-C2", S, {"range_v": (-0.1, 0.6)})
    assert clip.status == "VIOLATED" and clip.value == pytest.approx(20 * math.log10(up / 0.6), abs=1e-9) and clip.value < 0 and clip.severity == "hard"
    # the synthetic 10-bit examples (unipolar): a signal of 1 V clips the 1.1 V converter above 1.1 V and not the 5 V one
    v5 = state({"adc.n_bits": 10, "adc.v_ref_v": 5.0, "adc.input_range": "unipolar"})
    v11 = state({"adc.n_bits": 10, "adc.v_ref_v": 1.1, "adc.input_range": "unipolar"})
    assert cond("S8", "S8-C2", v5, {"range_v": (0.0, 2.0)}).status == "SATISFIED"
    assert cond("S8", "S8-C2", v11, {"range_v": (0.0, 2.0)}).status == "VIOLATED" and cond("S8", "S8-C2", v11, {"range_v": (0.0, 1.0)}).status == "SATISFIED"


def test_s8_quantization_noise_model_conditions():
    d = 1.0 / 4096.0
    thr = 2.178                                                                                     # the 5 % threshold quoted by the engine (alpha = LSB / sigma)
    ok = cond("S8", "S8-C3", state({"adc.analog_noise_sigma_v": 0.5 * d}))
    assert ok.status == "SATISFIED" and ok.value == pytest.approx(2.0, rel=1e-12) and ok.limit == pytest.approx(thr, abs=1e-3)
    bad = cond("S8", "S8-C3", state({"adc.analog_noise_sigma_v": 0.1 * d}))
    assert bad.status == "VIOLATED" and bad.value == pytest.approx(10.0, rel=1e-12)
    assert cond("S8", "S8-C3", S, {"noise_sigma_v": 0.5 * d}).status == "SATISFIED"                    # the extra is used when the state declares no noise
    assert cond("S8", "S8-C3", state({"adc.analog_noise_sigma_v": 0.5 * d}), {"noise_sigma_v": 1.0}).value == pytest.approx(2.0, rel=1e-12)    # the declared state value wins
    for amp, status in ((0.01, "VIOLATED"), (0.4, "SATISFIED"), (0.6, "VIOLATED")):
        r = cond("S8", "S8-C4", S, {"amplitude_v": amp})
        assert r.status == status, amp
    lo = cond("S8", "S8-C4", S, {"amplitude_v": 0.01})
    assert "OUT_OF_VALIDITY" in lo.message and "overload" in cond("S8", "S8-C4", S, {"amplitude_v": 0.6}).message
    assert cond("S8", "S8-C4", S, {"amplitude_v": 0.4}).value == pytest.approx(6.0206 * 12 + 1.7609 + 20 * math.log10(0.4 / 0.5), abs=2e-3)     # 10 log10((A^2/2)/(D^2/12)) with A below full scale 0.5 V


def test_s8_nonideality_conditions():
    j = state({"adc.jitter_sigma_s": 1e-6})
    coarse = cond("S8", "S8-C5", j)
    assert coarse.status == "VIOLATED" and (coarse.value, coarse.limit) == (1.0, 4.0) and "oversampl" in coarse.message
    early = cond("S8", "S8-C5", state({"record.oversample": 4}, base=j))
    t_min = L.min_t0_for_guard_s(state({"record.oversample": 4}, base=j))
    assert early.status == "VIOLATED" and early.limit == pytest.approx(t_min) and early.value == 0.0 and t_min > 0
    late = cond("S8", "S8-C5", state({"record.oversample": 4, "record.t0_s": t_min + 1e-9}, base=j))
    assert late.status == "SATISFIED"
    edge = cond("S8", "S8-C5", state({"record.oversample": 4, "record.t0_s": t_min - 1e-9}, base=j))
    assert edge.status == "VIOLATED"                                                                # one nanosecond below the guard time
    assert cond("S8", "S8-C5", S).status == "NOT_APPLICABLE"
    fb = 2 * SLOPE * (1.5 + 3.0e-3) / C0 + 2 * V_OSC / LAM_MIN
    a1 = cond("S8", "S8-C6", state({"adc.aperture_t_a_s": 1e-3}))
    assert a1.status == "SATISFIED" and a1.value == pytest.approx(fb * 1e-3, rel=1e-12) and a1.limit == 1.0
    a2 = cond("S8", "S8-C6", state({"adc.aperture_t_a_s": 5e-3}))
    assert a2.status == "VIOLATED" and a2.value == pytest.approx(fb * 5e-3, rel=1e-12) and a2.value > 1.0
    assert cond("S8", "S8-C6", S).status == "NOT_APPLICABLE"


def test_s8_unipolar_bias_and_enob_reference_conditions():
    uni = state({"adc.n_bits": 10, "adc.v_ref_v": 5.0, "adc.input_range": "unipolar"})
    nb = cond("S8", "S8-C7", uni)
    assert nb.status == "VIOLATED" and "negative half" in nb.message and nb.limit == 2.5
    ok = cond("S8", "S8-C7", state({"adc.offset_v": 2.5}, base=uni))
    assert ok.status == "SATISFIED" and ok.value == 2.5
    assert cond("S8", "S8-C7", S).status == "NOT_APPLICABLE"                                        # bipolar
    big = cond("S8", "S8-C8", S, {"amplitude_v": 0.4})
    assert big.status == "SATISFIED" and big.value == pytest.approx(0.8, rel=1e-12)
    small = cond("S8", "S8-C8", S, {"amplitude_v": 0.1})
    assert small.status == "VIOLATED" and small.value == pytest.approx(0.2, rel=1e-12) and "noise-equivalent" in small.message


# ================================================================================================== scope 9
def test_s9_route_waveform_pairing_is_a_hard_condition():
    for kind in L.WAVEFORM_KINDS:
        for route in ("none",) + tuple(sorted(set(T.ROUTES_BY_WAVEFORM["cw"] + T.ROUTES_BY_WAVEFORM["sawtooth"] + T.ROUTES_BY_WAVEFORM["sfcw"]))):
            r = cond("S9", "S9-C1", state({"generator.kind": kind, "dsp.route": route}))
            want = "NOT_APPLICABLE" if route == "none" else ("SATISFIED" if route in T.ROUTES_BY_WAVEFORM[kind] else "VIOLATED")
            assert r.status == want and r.severity == "hard", (kind, route)
    assert "routes available" in cond("S9", "S9-C1", state({"generator.kind": "cw", "dsp.route": "range_doppler"})).message


def test_s9_range_band_and_doppler_limits():
    r_lim = C0 * 2000.0 / (4 * SLOPE)
    ok = cond("S9", "S9-C2", S)
    assert ok.status == "SATISFIED" and ok.limit == pytest.approx(r_lim, rel=1e-12) and ok.value == pytest.approx(1.503, rel=1e-12)
    far = cond("S9", "S9-C2", state({f"targets[{TID}].range_m": 10.0}))
    assert far.status == "VIOLATED" and far.value == pytest.approx(10.003, rel=1e-12) and far.value > far.limit
    assert cond("S9", "S9-C2", state({"generator.kind": "cw", "dsp.route": "cw_displacement"})).status == "NOT_APPLICABLE"
    v_lim = LAM_MIN / (4 * 20e-3)
    ok = cond("S9", "S9-C3", S)
    assert ok.status == "SATISFIED" and ok.limit == pytest.approx(v_lim, rel=1e-12) and ok.value == pytest.approx(V_OSC, rel=1e-12)
    fast = cond("S9", "S9-C3", cv_target(2.0))
    assert fast.status == "VIOLATED" and fast.value == 2.0 and fast.severity == "hard"
    just = cond("S9", "S9-C3", cv_target(v_lim * 0.999))
    assert just.status == "SATISFIED"
    over = cond("S9", "S9-C3", cv_target(v_lim * 1.001))
    assert over.status == "VIOLATED"                                                                # the limit is sharp (strict inequality at lambda / (4 T))
    cw = state({"generator.kind": "cw", "dsp.route": "cw_displacement"})                            # CW: slow time = one sample, T = 1 / f_s = 0.5 ms
    assert cond("S9", "S9-C3", cw).limit == pytest.approx((C0 / 2.1475e9) / (4 * 5e-4), rel=1e-12)


def test_s9_migration_unwrap_and_observation_conditions():
    cell = C0 / (2 * SLOPE * (34 / 2000.0))
    mig = cond("S9", "S9-C4", S)
    # an oscillating target never travels farther than its peak-to-peak 2 x_r, however long the interval: min(v_peak M T_rep, 2 x_r) = min(V_OSC x 25 s, 6 mm) = 6 mm  (the old formula
    # multiplied the PEAK speed by the interval and printed 0.27 cells for a 0.006 m excursion; for the scaled default scene it printed 5.7 cells for a 0.36-cell oscillation: ped-A1c-B1)
    assert mig.status == "SATISFIED" and mig.value == pytest.approx(min(V_OSC * 1250 * 20e-3, 2 * 3.0e-3) / cell, rel=1e-9) and mig.limit == 1.0
    assert mig.value == pytest.approx(2 * 3.0e-3 / cell, rel=1e-9) and V_OSC * 1250 * 20e-3 > 2 * 3.0e-3
    # a large oscillation of 0.3 m amplitude at 0.2 Hz: the excursion is bounded by 2 x_r = 0.6 m (not v_peak x 25 s = 9.4 m) and exceeds the cell: VIOLATED with that value
    big = cond("S9", "S9-C4", state({f"targets[{TID}].osc_amplitude_m": 0.3}))
    assert big.status == "VIOLATED" and big.value == pytest.approx(0.6 / cell, rel=1e-9)
    # a SHORT interval (one second, 50 repetitions): the peak speed governs, v_peak M T_rep < 2 x_r for x_r = 0.3 m
    short = cond("S9", "S9-C4", state({f"targets[{TID}].osc_amplitude_m": 0.3, "record.n_samples": 2000}))
    assert short.value == pytest.approx(2 * math.pi * 0.2 * 0.3 * 50 * 20e-3 / cell, rel=1e-9) and 2 * math.pi * 0.2 * 0.3 * 1.0 < 0.6
    assert cond("S9", "S9-C4", cv_target(0.5)).status == "VIOLATED"
    cvv = cond("S9", "S9-C4", cv_target(0.5))
    assert cvv.value == pytest.approx(0.5 * 1250 * 20e-3 / cell, rel=1e-9)                              # a constant velocity keeps |v| M T_rep
    assert cond("S9", "S9-C4", state({"dsp.route": "stft_ridge"})).status == "NOT_APPLICABLE"
    uw = cond("S9", "S9-C5", S)
    assert uw.status == "SATISFIED" and uw.limit == pytest.approx(LAM_MIN / (4 * 20e-3), rel=1e-12)
    assert cond("S9", "S9-C5", cv_target(2.0)).status == "VIOLATED"
    assert cond("S9", "S9-C5", state({"dsp.route": "range_doppler"})).status == "NOT_APPLICABLE"     # no phase is unwrapped on that route
    ob = cond("S9", "S9-C6", S)
    assert ob.status == "SATISFIED" and ob.value == pytest.approx(25.0 * 0.2, rel=1e-12) and ob.limit == 5.0
    for n_samples, per in ((20000, 2.0), (30000, 3.0), (40000, 4.0)):
        r = cond("S9", "S9-C6", state({"record.n_samples": n_samples}))
        assert r.value == pytest.approx(per) and r.status == "VIOLATED", n_samples                   # 5 periods are recommended, 3 is the minimum of the engine
        assert DM.observation_conditions(n_samples / 2000.0, 0.02, 0.2).periods_status != "ADEQUATE"
    assert cond("S9", "S9-C6", state({f"targets[{TID}].motion": "static"})).status == "NOT_APPLICABLE"


def test_s9_sfcw_distortion_cfar_stft_and_keep_window_conditions():
    sf = state({"generator.kind": "sfcw", "dsp.route": "sfcw_profile"})
    lam0 = C0 / 2.1475e9
    r = cond("S9", "S9-C7", sf)
    assert r.status == "SATISFIED" and r.value == pytest.approx(2 * V_OSC / lam0 * 100 * 0.5e-3, rel=1e-12) and r.limit == 0.25
    fast = cond("S9", "S9-C7", cv_target(3.0, sf))
    assert fast.status == "VIOLATED" and fast.value == pytest.approx(2 * 3.0 / lam0 * 100 * 0.5e-3, rel=1e-12)
    assert cond("S9", "S9-C7", S).status == "NOT_APPLICABLE"
    rd = state({"dsp.route": "range_doppler"})
    n_cells = (2 * (4 + 2) + 1) * (2 * (4 + 2) + 1) - 5 * 5                                          # 144 training cells
    good = cond("S9", "S9-C8", rd, {"n_train": (4, 4), "n_guard": (2, 2), "pfa": 1e-6})
    alpha = n_cells * (1e-6 ** (-1 / n_cells) - 1)
    assert good.status == "SATISFIED" and good.value == pytest.approx(10 * math.log10(alpha / (-math.log(1e-6))), rel=1e-9) and good.limit == 3.0
    few = cond("S9", "S9-C8", rd, {"n_train": (1, 1), "n_guard": (0, 0), "pfa": 1e-6})                # 8 training cells
    a8 = 8 * (1e-6 ** (-1 / 8) - 1)
    assert few.status == "VIOLATED" and few.value == pytest.approx(10 * math.log10(a8 / (-math.log(1e-6))), rel=1e-9) and few.value > 3.0
    assert cond("S9", "S9-C8", rd, {"n_train": 4, "pfa": 2.0}).status == "VIOLATED"                    # P_fa outside (0, 1): the engine refuses, the condition reports it
    assert cond("S9", "S9-C8", S, {"n_train": 4, "pfa": 1e-4}).status == "NOT_APPLICABLE"
    st = state({"dsp.route": "stft_ridge", "dsp.stft_segment_length": 1024, "dsp.stft_hop": 256})
    rate = 2 * (2 * math.pi * 0.2) ** 2 * 3.0e-3 / LAM_MIN
    q = cond("S9", "S9-C9", st)
    assert q.value == pytest.approx(rate * (1024 / 2000.0) ** 2, rel=1e-12) and q.status == "SATISFIED"
    assert cond("S9", "S9-C9", S).status == "NOT_APPLICABLE" and cond("S9", "S9-C9", S, {"segment_length": 40000}).status == "VIOLATED"
    k = cond("S9", "S9-C10", S)
    assert k.status == "SATISFIED" and k.value == 34.0                                               # (0.019 - 0.002) s x 2 kHz
    assert cond("S9", "S9-C10", state({"dsp.keep_stop_s": 0.05})).status == "VIOLATED"               # beyond the repetition
    assert cond("S9", "S9-C10", state({"dsp.keep_start_s": 0.0, "dsp.keep_stop_s": 0.003})).status == "VIOLATED"       # 6 samples
    assert cond("S9", "S9-C10", state({"dsp.keep_start_s": None})).status == "VIOLATED"
    assert cond("S9", "S9-C10", state({"generator.kind": "cw", "dsp.route": "cw_displacement"})).status == "NOT_APPLICABLE"


# ================================================================================================== evaluated equation quantities
def _q(sid, st=S, extras=None):
    return {q.qid: q for q in T.equation_values(sid, st, extras)}


def test_s8_quantities_are_the_closed_forms_of_the_state():
    q = _q("S8", extras={"range_v": (-0.1, 0.3), "amplitude_v": 0.4})
    d = 1.0 / 4096.0
    assert q["sample_period_s"].value == 5e-4 and q["nyquist_hz"].value == 1000.0
    assert q["lsb_v"].value == pytest.approx(d, rel=1e-15) and q["full_scale_v"].value == 1.0 and q["code_count"].value == 4096
    assert (q["code_min"].value, q["code_max"].value) == (-2048, 2047)
    assert q["noise_power_v2"].value == pytest.approx(d * d / 12, rel=1e-14) and q["noise_psd_v2_per_hz"].value == pytest.approx(d * d / (6 * 2000.0), rel=1e-14)
    assert q["sqnr_full_scale_db"].value == pytest.approx(10 * math.log10(1.5 * 4 ** 12), abs=1e-10)
    assert q["no_overload_amplitude_v"].value == pytest.approx(0.5 - d / 2, rel=1e-12)
    assert q["range_utilization"].value == pytest.approx(0.4, rel=1e-12)
    up = (2047 + 0.5) * d
    assert q["headroom_db"].value == pytest.approx(min(20 * math.log10(up / 0.3), 20 * math.log10((2048.5 * d) / 0.1)), abs=1e-9)
    assert q["sqnr_sine_db"].value == pytest.approx(10 * math.log10((0.4 ** 2 / 2) / (d * d / 12)), abs=1e-10)
    assert q["enob_sinad_form"].value == pytest.approx((q["sqnr_sine_db"].value - 1.76) / 6.02, abs=2e-3)       # exact constants: 1.7609 and 6.0206
    assert all(x.equation for x in q.values()) and all(x.source for x in q.values())
    none = _q("S8")
    assert none["range_utilization"].status == "NOT_EVALUATED" and none["sqnr_sine_db"].status == "NOT_EVALUATED"
    off = _q("S8", state({"adc.enabled": False}))
    assert off["lsb_v"].status == "NOT_EVALUATED" and "disabled" in off["lsb_v"].note


def test_s8_ten_bit_examples_and_impairment_quantities():
    for vref, lsb in ((5.0, 5.0 / 1024), (1.1, 1.1 / 1024)):
        q = _q("S8", state({"adc.n_bits": 10, "adc.v_ref_v": vref, "adc.input_range": "unipolar"}))
        assert q["lsb_v"].value == pytest.approx(lsb, rel=1e-14) and q["full_scale_v"].value == vref and q["code_count"].value == 1024
        assert (q["code_min"].value, q["code_max"].value) == (0, 1023)
        assert q["sqnr_full_scale_db"].value == pytest.approx(61.967, abs=1e-3)
    fb = 2 * SLOPE * 1.503 / C0 + 2 * V_OSC / LAM_MIN
    qj = _q("S8", state({"adc.jitter_sigma_s": 1e-6, "adc.aperture_t_a_s": 1e-3}))
    assert qj["jitter_snr_db"].value == pytest.approx(-20 * math.log10(2 * math.pi * fb * 1e-6), abs=1e-9)
    assert qj["aperture_gain"].value == pytest.approx(math.sin(math.pi * fb * 1e-3) / (math.pi * fb * 1e-3), rel=1e-12)


def test_s7_quantities_are_the_engine_filter_numbers():
    q = _q("S7")
    assert q["lpf_mag_db_at_fb"].status == "NOT_EVALUATED" and "disabled" in q["lpf_mag_db_at_fb"].note
    fb = 2 * SLOPE * 1.503 / C0 + 2 * V_OSC / LAM_MIN
    assert q["fb_max_hz"].value == pytest.approx(fb, rel=1e-12) and q["alias_of_fb_hz"].value == pytest.approx(fb, rel=1e-12)             # fb < f_s/2: no folding
    st = ifc(lpf_family="butterworth", lpf_order=3, lpf_fc_hz=300.0, hpf_enabled=True, hpf_fc_hz=0.1)
    q = _q("S7", st)
    assert q["lpf_mag_db_at_fb"].value == pytest.approx(-10 * math.log10(1 + (fb / 300.0) ** 6), abs=1e-9)
    assert q["lpf_t1pct_s"].value > 0 and q["lpf_noise_bandwidth_hz"].value == pytest.approx(300.0 * (math.pi / 6) / math.sin(math.pi / 6), rel=1e-10)
    assert q["hpf_mag_db_at_fm"].value == pytest.approx(-10 * math.log10(1 + (0.1 / 0.2) ** 2), abs=1e-9)
    # group delay of an n-th order Butterworth at (almost) DC is 1 / (omega_c sin(pi / 2n)); at the beat it is larger than at DC for a Butterworth below its corner
    nofb = _q("S7", state({f"targets[{TID}].enabled": False}, base=ifc(lpf_order=3, lpf_fc_hz=300.0)))
    assert nofb["fb_max_hz"].status == "NOT_EVALUATED"
    folded = _q("S7", state({"record.fs_hz": 400.0}, base=ifc(lpf_fc_hz=150.0)))
    assert folded["alias_of_fb_hz"].value == pytest.approx(400.0 - fb if fb > 200 else fb, rel=1e-9)                                       # f_b = 253 Hz folds to f_s - f_b = 147 Hz


def test_s9_quantities_chirp_cw_and_sfcw():
    q = _q("S9")
    n_kept, t_keep = 34, 34 / 2000.0
    assert q["range_cell_m"].value == pytest.approx(C0 / (2 * SLOPE * t_keep), rel=1e-12)
    assert q["range_bin_spacing_m"].value == pytest.approx(C0 * 2000.0 / (2 * SLOPE * 1024), rel=1e-12)                                      # n_fft = 1024 of the default state
    assert q["range_bin_spacing_m"].value < q["range_cell_m"].value / 20                                                                     # the grid is much finer than the cell: padding, not resolution
    assert q["r_max_m"].value == pytest.approx(C0 * 2000.0 / (4 * SLOPE), rel=1e-12) and q["bandwidth_effective_hz"].value == pytest.approx(SLOPE * t_keep, rel=1e-12)
    assert q["doppler_cell_hz"].value == pytest.approx(1 / (1250 * 20e-3), rel=1e-12) and q["velocity_cell_mps"].value == pytest.approx(LAM_MIN / (2 * 1250 * 20e-3), rel=1e-12)
    assert q["v_unambiguous_mps"].value == pytest.approx(LAM_MIN / (4 * 20e-3), rel=1e-12) and q["f_d_unambiguous_hz"].value == pytest.approx(25.0)
    assert q["f_d_max_hz"].value == pytest.approx(2 * V_OSC / LAM_MIN, rel=1e-12)
    assert q["beta_rad"].value == pytest.approx(4 * math.pi * 3e-3 / LAM_MIN, rel=1e-12) and q["periods_observed"].value == pytest.approx(5.0)
    assert q["frequency_resolution_hz"].value == pytest.approx(0.04, rel=1e-12)
    assert (q["window_coherent_gain"].value, q["window_enbw_bins"].value) == (0.5, 1.5) and q["window_loss_db"].value == pytest.approx(10 * math.log10(1.5), abs=1e-12)
    rect = _q("S9", state({"dsp.window": "rectangular"}))
    assert (rect["window_coherent_gain"].value, rect["window_enbw_bins"].value, rect["window_loss_db"].value) == (1.0, 1.0, 0.0)
    cw = _q("S9", state({"generator.kind": "cw", "dsp.route": "cw_displacement"}))
    assert cw["range_cell_m"].status == "NOT_EVALUATED" and "no sweep" in cw["range_cell_m"].note
    assert cw["doppler_cell_hz"].value == pytest.approx(2000.0 / 50000, rel=1e-12) and cw["v_unambiguous_mps"].value == pytest.approx((C0 / 2.1475e9) / (4 / 2000.0), rel=1e-12)
    sf = _q("S9", state({"generator.kind": "sfcw", "dsp.route": "sfcw_profile"}))
    assert sf["sfcw_range_cell_m"].value == pytest.approx(C0 / (2 * 100 * 5.05e6), rel=1e-12) and sf["sfcw_unambiguous_m"].value == pytest.approx(C0 / (2 * 5.05e6), rel=1e-12)
    cf = _q("S9", state({"dsp.route": "range_doppler"}), {"n_train": (4, 4), "n_guard": (2, 2), "pfa": 1e-6})
    assert cf["cfar_training_cells"].value == 144 and cf["cfar_alpha"].value == pytest.approx(144 * (1e-6 ** (-1 / 144) - 1), rel=1e-12)
    assert "cfar_alpha" not in _q("S9", S, {"n_train": 4, "pfa": 1e-6})                                                                          # only on the range_doppler route


def test_the_evaluated_quantities_move_with_the_controls_in_the_taught_direction():
    base = _q("S9")
    more_bw = _q("S9", state({"generator.bandwidth_hz": 2 * 505.0e6, "generator.k_v_hz_per_v": 202.0e6}))
    assert more_bw["range_cell_m"].value == pytest.approx(0.5 * base["range_cell_m"].value, rel=1e-12)                                          # double the sweep: half the cell
    padded = _q("S9", state({"dsp.n_fft": 8192}))
    assert padded["range_cell_m"].value == base["range_cell_m"].value and padded["range_bin_spacing_m"].value == pytest.approx(base["range_bin_spacing_m"].value / 8, rel=1e-12)   # zero padding: grid only
    longer = _q("S9", state({"record.n_samples": 100000}))
    assert longer["doppler_cell_hz"].value == pytest.approx(0.5 * base["doppler_cell_hz"].value, rel=1e-3) and longer["frequency_resolution_hz"].value == pytest.approx(0.02, rel=1e-12)
    assert _q("S8", state({"adc.n_bits": 10}))["lsb_v"].value == pytest.approx(4 * _q("S8")["lsb_v"].value, rel=1e-14)                              # two bits fewer: LSB x 4
    assert _q("S8", state({"adc.n_bits": 10}))["sqnr_full_scale_db"].value == pytest.approx(_q("S8")["sqnr_full_scale_db"].value - 40 * math.log10(2), abs=1e-9)
    assert _q("S8", state({"record.fs_hz": 4000.0}))["nyquist_hz"].value == 2000.0


# ================================================================================================== boundaries and structure (added after the first mutation run)
def test_boundaries_of_the_inequalities_are_the_stated_ones():
    # S7-C2 is strict: equal corners leave no pass band
    assert cond("S7", "S7-C2", ifc(hpf_enabled=True, hpf_fc_hz=800.0, lpf_fc_hz=800.0)).status == "VIOLATED"
    # S8-C8: exactly half of the full-scale amplitude is accepted (A_fs = 0.5 V for the default converter)
    assert cond("S8", "S8-C8", S, {"amplitude_v": 0.25}).status == "SATISFIED" and cond("S8", "S8-C8", S, {"amplitude_v": 0.2499}).status == "VIOLATED"
    # S9-C10: 8 samples are enough, 7 are not (0.004 s and 0.0035 s at 2 kHz)
    assert cond("S9", "S9-C10", state({"dsp.keep_start_s": 0.0, "dsp.keep_stop_s": 0.004})).status == "SATISFIED"
    assert cond("S9", "S9-C10", state({"dsp.keep_start_s": 0.0, "dsp.keep_stop_s": 0.0035})).status == "VIOLATED"
    assert cond("S9", "S9-C10", state({"dsp.keep_start_s": 0.0, "dsp.keep_stop_s": 0.02})).status == "SATISFIED"                      # stop = T_rep is allowed
    assert cond("S9", "S9-C10", state({"dsp.keep_start_s": 0.0, "dsp.keep_stop_s": 0.0200001})).status == "VIOLATED"
    # S9-C7 criterion |f_D| N T_step < 1/4: v = 0.25 lambda_0 / (2 N T_step) is the edge
    sf = state({"generator.kind": "sfcw", "dsp.route": "sfcw_profile"})
    v_edge = 0.25 * (C0 / 2.1475e9) / (2 * 100 * 0.5e-3)
    assert cond("S9", "S9-C7", cv_target(0.9 * v_edge, sf)).status == "SATISFIED" and cond("S9", "S9-C7", cv_target(1.1 * v_edge, sf)).status == "VIOLATED"
    # S9-C2 reads the range a constant-velocity target reaches inside the record: R_0 + v (t_0 + T_obs)
    cv = cv_target(2.0, state({f"targets[{TID}].range_m": 1.5}))
    assert cond("S9", "S9-C2", cv).value == pytest.approx(1.5 + 2.0 * 25.0, rel=1e-12)
    ap = cv_target(-0.02, state({f"targets[{TID}].range_m": 1.5}))                                                                 # an approaching target: the largest range is the start
    assert cond("S9", "S9-C2", ap).value == pytest.approx(1.5, rel=1e-12)
    # S8-C1 and S7-C6 compare with f_s / 2, not f_s
    assert cond("S8", "S8-C1", state({"record.fs_hz": 600.0})).limit == 300.0 and cond("S7", "S7-C6", ifc(lpf_fc_hz=400.0), ).limit == 1000.0


def test_validity_sentences_carry_id_severity_basis_formula_and_the_meaning_of_a_violation():
    for sid in ("S7", "S8", "S9"):
        for c, s in zip(T.conditions(sid), T.scope_text(sid).validity):
            assert s.startswith(c.cid + " (" + c.severity + ", " + c.basis + ") " + c.name + ": " + c.formula + ". " + c.explanation), c.cid
    assert [c.cid for c in T.conditions("S9") if c.severity == "hard"] == ["S9-C1", "S9-C2", "S9-C3", "S9-C5", "S9-C10"]
    assert [c.cid for c in T.conditions("S8") if c.severity == "hard"] == ["S8-C1", "S8-C2", "S8-C5"]
    assert [c.cid for c in T.conditions("S7") if c.severity == "hard"] == ["S7-C1"]


def test_record_geometry_is_display_arithmetic_of_the_state():
    g = T.record_geometry(S)
    assert g["t_obs_s"] == 25.0 and g["t_rep_s"] == 0.02 and g["n_repetitions"] == 1250 and g["samples_per_repetition"] == 40 and g["samples_per_kept_window"] == 34
    cw = T.record_geometry(state({"generator.kind": "cw", "dsp.route": "cw_displacement"}))
    assert cw["t_rep_s"] is None and cw["n_repetitions"] is None and cw["samples_per_repetition"] is None
    sf = T.record_geometry(state({"generator.kind": "sfcw", "dsp.route": "sfcw_profile"}))
    assert sf["t_rep_s"] == pytest.approx(100 * 0.5e-3) and sf["n_repetitions"] == 500
    assert T.record_geometry(state({"dsp.keep_start_s": None}))["samples_per_kept_window"] is None

def test_the_lowest_oscillation_frequency_and_the_dense_grid_threshold_are_the_ones_tested():
    # two oscillating targets: the AC-coupling condition is judged on the LOWEST mechanical frequency (the one the high-pass hurts most)
    t2 = L.TargetSpec(id="t2", name="fast", motion="oscillating", range_m=2.5, osc_amplitude_m=1e-3, osc_frequency_hz=5.0)
    two = L.add_target(ifc(hpf_enabled=True, hpf_fc_hz=1.0), t2)                                    # sawtooth: the range band and Doppler limits below
    cwb = state({"generator.kind": "cw", "dsp.route": "cw_displacement"}, base=ifc(hpf_enabled=True, hpf_fc_hz=1.0))
    two_cw = L.add_target(cwb, t2)                                                                  # CW: the baseband reading of the AC-coupling condition
    r = cond("S7", "S7-C7", two_cw)
    assert r.status == "VIOLATED" and r.value == pytest.approx(-10 * math.log10(1 + (1.0 / 0.2) ** 2), abs=1e-9)             # 0.2 Hz, not 5 Hz
    only_fast = L.remove_target(two_cw, TID)
    r5 = cond("S7", "S7-C7", only_fast)
    assert r5.status == "SATISFIED" and r5.value == pytest.approx(-10 * math.log10(1 + (1.0 / 5.0) ** 2), abs=1e-9)
    # the peak speed of the fastest target decides the Doppler limits, the sweep reach of the farthest one decides the range band
    assert cond("S9", "S9-C3", two).value == pytest.approx(2 * math.pi * 5.0 * 1e-3, rel=1e-12)                           # the fastest of the two decides
    assert cond("S9", "S9-C2", two).value == pytest.approx(2.501, rel=1e-12)
    # jitter needs an oversampling factor of at least 4: 2 and 3 are refused, 4 is not
    j = state({"adc.jitter_sigma_s": 1e-6})
    for ov, ok in ((1, False), (2, False), (3, False), (4, True)):
        r = cond("S8", "S8-C5", state({"record.oversample": ov}, base=j))
        assert (r.limit == 4.0 and r.value == float(ov)) == (not ok), ov

# ================================================================================================== A1c fix pass: AC coupling physics, alias protection, S9 AC coupling
def _hp_through(z, fs, fc_hz):
    """A first-order Butterworth high-pass of a complex record (real coefficients: I and Q see the same filter), the start-up second dropped."""
    from scipy import signal
    b, a = signal.butter(1, fc_hz, "highpass", fs=fs)
    return signal.lfilter(b, a, z)[int(fs):]


def test_ac_coupling_removes_a_baseband_motion_phasor_but_not_the_motion_on_a_beat_independent_scipy_oracle():
    """ped-A1c-B2. Independent oracle (scipy, no lab code): a phase modulation beta sin(2 pi f_m t) of (a) a DC phasor (CW only: an SFCW record is NOT one, see test_lab_text_c_sfcw_hp.py) and (b) a beat tone at f_b, through a 10 Hz high-pass.
    (a) the lines at +-f_m are scaled by |H_HP(f_m)| = 1 / sqrt(1 + (10/0.2)^2) (-33.98 dB: the predicate's value); (b) the modulation of the phase of the beat is unchanged
    (the lines at f_b +- f_m see |H_HP| = 1 to 4 digits).  TOLERANCES: (a) the line amplitude ratio equals |H| to 1e-3 relative (the lines are 5 whole periods apart in a 20 s record: leakage is
    zero for an integer number of periods); (b) 0.5 % of beta (derived: |H(f_b +- f_m)| differs from 1 by (fc/f_b)^2 / 2 = 8e-4 and the phase slope adds the same order)."""
    fs, dur, fm, beta, fc = 2000.0, 21.0, 0.2, 0.3018, 10.0
    t = np.arange(int(dur * fs)) / fs
    mod = beta * np.sin(2 * np.pi * fm * t)
    z_dc = np.exp(1j * mod)                                                                    # (a) CW: a baseband phasor
    z_dc_out = _hp_through(z_dc, fs, fc)
    tt = t[int(fs):]
    n = int(20 * fs)                                                                            # 20 s: an integer number (4) of mechanical periods
    def line(z, f):
        return abs(np.sum(z[:n] * np.exp(-2j * np.pi * f * tt[:n]))) / n
    ratio = line(z_dc_out, fm) / line(z_dc[int(fs):], fm)
    h = 1.0 / math.sqrt(1.0 + (fc / fm) ** 2)
    assert ratio == pytest.approx(h, rel=1e-3)
    pred = cond("S7", "S7-C7", state({"generator.kind": "cw", "dsp.route": "cw_displacement"}, base=ifc(hpf_enabled=True)))
    assert pred.status == "VIOLATED" and 10 ** (pred.value / 20.0) == pytest.approx(ratio, rel=1e-3)      # the predicate's number IS the measured attenuation of the motion line
    fb = 2 * SLOPE * 1.5 / C0                                                                  # (b) the swept waveform: the motion rides on the beat
    z_b = np.exp(1j * (2 * np.pi * fb * t + mod))
    z_b_out = _hp_through(z_b, fs, fc)
    ph = np.unwrap(np.angle(z_b_out * np.exp(-2j * np.pi * fb * tt)))
    ph -= np.mean(ph)
    amp = 2.0 * abs(np.sum(ph[:n] * np.exp(-2j * np.pi * fm * tt[:n]))) / n                     # amplitude of the f_m component of the phase
    assert amp == pytest.approx(beta, rel=5e-3)
    saw = cond("S7", "S7-C7", ifc(hpf_enabled=True))
    assert saw.status == "SATISFIED" and 10 ** (saw.value / 20.0) == pytest.approx(1.0, abs=1e-3)       # consistent with the measured |H| = 1 at the motion lines


def test_the_ac_coupling_condition_of_scope_9_flags_the_researchers_case_behind_a_ten_hertz_high_pass():
    """ui-A1c-F08: the 0.2 Hz CW case behind a 10 Hz high-pass was shown with every predicate satisfied while the displacement amplitude was 5.6 mm for 3 mm."""
    cw = {"generator.kind": "cw", "dsp.route": "cw_sidebands"}
    r = cond("S9", "S9-C11", state(cw, base=ifc(hpf_enabled=True)))
    assert r.status == "VIOLATED" and r.value == pytest.approx(-10 * math.log10(1 + (10.0 / 0.2) ** 2), abs=1e-9) and r.severity == "advisory"
    assert cond("S9", "S9-C11", state(cw, base=ifc(hpf_enabled=True, hpf_fc_hz=0.01))).status == "SATISFIED"
    assert cond("S9", "S9-C11", state({"generator.kind": "cw", "dsp.route": "stft_ridge"}, base=ifc(hpf_enabled=True))).status == "VIOLATED"
    assert cond("S9", "S9-C11", ifc(hpf_enabled=True)).status == "SATISFIED"                            # a sawtooth on its displacement route: the motion rides on the beat, a 10 Hz corner leaves it
    assert cond("S9", "S9-C11", state({"dsp.route": "range_doppler"}, base=ifc(hpf_enabled=True))).status == "NOT_APPLICABLE"
    assert cond("S9", "S9-C11", S).status == "NOT_APPLICABLE"                                           # no high-pass


def test_s7_alias_source_attenuation_is_the_scipy_magnitude_at_fs_minus_fb():
    """ped-A1c-M1. The component at f_s - f_b folds onto the beat f_b; the predicate reports how much the low-pass attenuates it MORE than the beat itself. Oracle: scipy.signal.freqs of the
    analogue Butterworth prototype (no lab code)."""
    from scipy import signal
    fb = 2 * SLOPE * (1.5 + 3.0e-3) / C0 + 2 * V_OSC / LAM_MIN                                      # nominal largest beat of the default scene
    fs = 2000.0
    for fc, order in ((800.0, 2), (150.0, 2), (150.0, 4)):
        st = ifc(lpf_fc_hz=fc, lpf_order=order)
        r = cond("S7", "S7-C9", st)
        w, hh = signal.freqs(*signal.butter(order, 2 * np.pi * fc, "low", analog=True), worN=2 * np.pi * np.array([fb, fs - fb]))
        db = 20 * np.log10(np.abs(hh))
        assert r.value == pytest.approx(db[0] - db[1], abs=1e-6) and r.limit == 20.0 and r.severity == "advisory" and r.basis == "POLICY"
        assert (r.status == "SATISFIED") == (db[0] - db[1] >= 20.0)
    # at an 800 Hz corner the corner sits below f_s/2 = 1000 Hz (S7-C6 SATISFIED) but the component that folds onto the largest beat is attenuated by less than 20 dB: C9 is the honest one
    assert cond("S7", "S7-C6", ifc(lpf_fc_hz=800.0)).status == "SATISFIED" and cond("S7", "S7-C9", ifc(lpf_fc_hz=800.0)).status == "VIOLATED"
    assert cond("S7", "S7-C9", ifc(lpf_fc_hz=150.0, lpf_order=4)).status == "SATISFIED"
    # f_b,max at or above f_s / 2: the beat itself folds (S8-C1), no component 'folds onto it' in this sense
    assert cond("S7", "S7-C9", state({"record.fs_hz": 400.0}, base=ifc())).status == "NOT_APPLICABLE"
    assert cond("S7", "S7-C9", state({"adc.enabled": False}, base=ifc())).status == "NOT_APPLICABLE"


def test_the_oversample_caveat_is_part_of_the_anti_alias_messages():
    """ped-A1c-M2: at record oversample 1 the chain acts on samples at the ADC rate and cannot demonstrate aliasing; the text says so, and stops saying it at oversample 4."""
    one = cond("S7", "S7-C6", ifc(lpf_fc_hz=800.0))
    assert "oversample = 1" in one.message and "cannot show aliasing" in one.message
    four = cond("S7", "S7-C6", state({"record.oversample": 4}, base=ifc(lpf_fc_hz=800.0)))
    assert "oversample" not in four.message
    assert "oversample = 1" in cond("S7", "S7-C9", ifc(lpf_fc_hz=800.0)).message
    objective = T.SCOPE_7.objective
    assert "oversample to 4 or more" in objective and "oversample = 1" in objective


def test_the_nyquist_condition_is_strict_at_equality():
    """ped-A1c-m5: f_b,max = f_s / 2 is NOT accepted (a real tone there has a phase-dependent amplitude; checked numerically in test_lab_text_c_equations.py)."""
    fb = 2 * SLOPE * (1.5 + 3.0e-3) / C0 + 2 * V_OSC / LAM_MIN
    eq = cond("S8", "S8-C1", state({"record.fs_hz": 2.0 * fb}))
    assert eq.value == pytest.approx(fb, rel=1e-12) and eq.limit == pytest.approx(fb, rel=1e-12) and eq.status == "VIOLATED"
    assert cond("S8", "S8-C1", state({"record.fs_hz": 2.0 * fb * 1.0001})).status == "SATISFIED"
