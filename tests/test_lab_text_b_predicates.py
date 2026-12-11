"""A1b - the validity predicates, the control effects and the readouts of fmcwsim/lab_text_b.py: each predicate evaluated on lab states against an independent closed form, against the live
lab_core.validate (named refusals) and against the engine objects (far-field threshold, noise band flag, noise record refusal); the declared `reads` of every predicate against the fields it really
reads; the control effects against the live invalidation graph of lab_core. SYNTHETIC."""
import dataclasses
import math

import numpy as np
import pytest

from test_lab_ui_common import L, U  # noqa: F401  (puts the repository on sys.path)
from fmcwsim import ext_mixer as em
from fmcwsim import ext_reference as er
from fmcwsim import iq as iqm
from fmcwsim import lab_chain as LC
from fmcwsim import lab_text_b as T
from fmcwsim import motion_scene as ms
from fmcwsim import rx_chain as rc
from fmcwsim import rx_noise as rn
from fmcwsim import rx_noise_time as rnt
from fmcwsim import wave_spectrum as ws
from test_lab_text_b_equations import lab_noise, scaled_saw_static, EPS, C0

BLOCKS = ("B4", "B5", "B6")
DEF = L.default_state()
SCALED = L.default_state("scaled_educational")


def res(block, state):
    return {r.pid: r for r in T.evaluate_validity(block, state)}


def setf(st, **kw):
    return L.set_fields(st, {k.replace("__", "."): v for k, v in kw.items()})


# ====================================================================================================== structure and statuses
def test_predicates_are_declared_with_the_fields_they_read():
    ids = [p.pid for b in BLOCKS for p in T.validity_predicates(b)]
    assert len(ids) == len(set(ids)) == 15 and set(ids) == set(T.PREDICATE_BY_ID)
    for b in BLOCKS:
        for p in T.validity_predicates(b):
            assert p.pid.startswith("V" + b[1]) and p.name and p.formula and p.meaning and p.basis in T.BASES and p.reads
            assert len(set(p.reads)) == len(p.reads)
            assert p.statement().startswith(p.name) and "basis: " + p.basis in p.statement()
    with pytest.raises(L.LabRefusal) as e:
        T.validity_predicates("B1")
    assert e.value.parameter == "block"
    with pytest.raises(L.LabRefusal) as e:
        T.evaluate_validity("B4", {"not": "a state"})
    assert e.value.parameter == "state"
    with pytest.raises(L.LabRefusal) as e:
        dataclasses.replace(T.validity_predicates("B4")[0], basis="CERTIFIED")
    assert e.value.parameter == "basis"


def test_results_follow_the_project_pattern():
    for b in BLOCKS:
        for r in T.evaluate_validity(b, DEF):
            assert r.label == "SYNTHETIC" and r.status in er.CHECK_STATUSES and isinstance(r.rows, tuple) and r.reads == T.PREDICATE_BY_ID[r.pid].reads
            assert r.units["value"] and r.kinds["predicate"] == "indicator" and "OK is not a validity certificate" in r.conventions["predicates"] and "SYNTHETIC" in r.validity_note
            with pytest.raises(dataclasses.FrozenInstanceError):
                r.status = "OK"
            if not r.applicable:
                assert r.status == "NOT_EVALUATED" and r.rows == () and r.message
            for row in r.rows:
                assert row.status in er.CHECK_STATUSES and row.relation in ("<", "<=", ">", ">=") and isinstance(row, T.PredicateRow)
    assert T.worst_status([]) == "NOT_EVALUATED"
    assert T.worst_status(["OK", "MARGINAL", "OK"]) == "MARGINAL" and T.worst_status(["OK", "NOT_EVALUATED", "MARGINAL"]) == "NOT_EVALUATED"
    assert T.worst_status(["OK", "VIOLATED", "NOT_EVALUATED"]) == "VIOLATED" and T.worst_status(["OK"]) == "OK"


def test_rel_status_equals_the_reference_scenario_semantics():
    vals = [0.0, 0.2, 0.5, 0.99, 1.0, 2.0, 2.9999, 3.0, 4.0, 5.0, 7.5, 100.0, math.nan, math.inf]
    for limit in (1.0, 3.0, 5.0):
        for v in vals:
            for rel in ("<", ">="):
                want = er._rel_check("x", v, limit, rel, "u", "s", margin=(5.0 if rel == ">=" and limit == 3.0 else None)).status
                got = T.rel_status(v, limit, rel, 5.0 if rel == ">=" and limit == 3.0 else None)
                assert got == want, (v, limit, rel)
            assert T.rel_status(v, limit, "<=") == er._rel_check("x", v, limit, "<=", "u", "s").status
    assert T.rel_status(1.0, 1.0, ">") == "VIOLATED" and T.rel_status(1.0 + 1e-12, 1.0, ">") == "OK"
    with pytest.raises(L.LabRefusal) as e:
        T.rel_status(1.0, 1.0, "==")
    assert e.value.parameter == "relation"


# ====================================================================================================== scope 4 predicates
def test_default_scene_scope4_values_against_closed_forms():
    r = res("B4", DEF)
    t1 = DEF.targets.targets[0]
    c = DEF.propagation.c_mps
    assert r["V4-RANGE"].status == "OK" and r["V4-RANGE"].rows[0].value == pytest.approx(1.5 - 3e-3, rel=4 * EPS)
    v = 2 * math.pi * 0.2 * 3e-3
    assert r["V4-SPEED"].rows[0].value == pytest.approx(v / c, rel=8 * EPS) and r["V4-SPEED"].status == "OK"
    assert r["V4-PERIODS"].rows[0].value == pytest.approx(0.2 * 50000 / 2000.0, rel=4 * EPS) and r["V4-PERIODS"].rows[0].limit == er.MIN_PERIODS == 3.0 and r["V4-PERIODS"].status == "OK"
    lam_min = c / (2.1475e9 + 505e6)
    assert r["V4-UNWRAP"].rows[0].value == pytest.approx(4 * math.pi * v * 0.02 / lam_min, rel=16 * EPS) and r["V4-UNWRAP"].rows[0].limit == math.pi
    f_hi = 2.6525e9 * (c + v) / (c - v)
    lam_hi = c / f_hi
    thr = max(2 * 0.22 ** 2 / lam_hi, 10 * lam_hi)
    row = r["V4-FARFIELD"].rows[0]
    assert row.subject == "t1/rx" and row.limit == pytest.approx(thr, rel=16 * EPS) and row.value == pytest.approx(1.497, rel=4 * EPS) and row.status == "OK"
    assert thr == pytest.approx(10 * lam_hi)                                              # for 0.22 m at 2.65 GHz the 10-wavelength floor dominates (0.86 m < 1.13 m)
    assert r["V4-DIRECTION"].status == "NOT_EVALUATED" and not r["V4-DIRECTION"].applicable and "no pattern" in r["V4-DIRECTION"].message
    assert [x.pid for x in T.evaluate_validity("B4", DEF)] == [p.pid for p in T.validity_predicates("B4")]


def test_range_and_speed_predicates_agree_with_the_laboratory_refusals():
    cv = setf(DEF, **{"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": -0.1})          # R(t) = 1.5 - 0.1 t reaches -1.0 m at t = 25 s
    r = res("B4", cv)["V4-RANGE"]
    assert r.status == "VIOLATED" and r.rows[0].value == pytest.approx(-1.0, abs=1e-12) and "L-RANGE-NEGATIVE" in L.validate(cv).ids()
    ok = setf(cv, **{"targets[t1].velocity_mps": 0.01})
    assert res("B4", ok)["V4-RANGE"].status == "OK" and "L-RANGE-NEGATIVE" not in L.validate(ok).ids()
    short = setf(cv, **{"record__n_samples": 1000})                                                           # 0.5 s: R = 1.45 m at the end
    assert res("B4", short)["V4-RANGE"].status == "OK" and "L-RANGE-NEGATIVE" not in L.validate(short).ids()
    fast = setf(SCALED, **{"targets[t1].range_m": 5000.0, "targets[t1].osc_amplitude_m": 1000.0, "targets[t1].osc_frequency_hz": 1000.0})        # v_pk = 2 pi x 1000 x 1000 = 6.3e6 m/s >> c = 1000
    rr = res("B4", fast)["V4-SPEED"]
    assert rr.status == "VIOLATED" and rr.rows[0].value > 1.0 and "L-VELOCITY" in L.validate(fast).ids()
    assert res("B4", SCALED)["V4-SPEED"].status == "OK" and "L-VELOCITY" not in L.validate(SCALED).ids()
    # a disabled target is not part of the scene: no row, not applicable
    off = setf(DEF, **{"targets[t1].enabled": False})
    assert res("B4", off)["V4-RANGE"].rows == () and not res("B4", off)["V4-RANGE"].applicable


def test_observation_and_unwrap_predicates_against_the_reference_scenario_checks():
    short = setf(DEF, **{"record__n_samples": 5000})                                                          # 2.5 s: 0.5 period of the 0.2 Hz oscillation
    r = res("B4", short)["V4-PERIODS"]
    assert r.rows[0].value == pytest.approx(0.5) and r.status == "VIOLATED"
    four = setf(DEF, **{"record__n_samples": 20000})                                                          # 10 s = 2 periods: still below the 3 required
    assert res("B4", four)["V4-PERIODS"].status == "VIOLATED"
    marginal = setf(DEF, **{"record__n_samples": 32000})                                                      # 16 s: 3.2 periods: inside 3, below the recommended 5
    assert res("B4", marginal)["V4-PERIODS"].status == "MARGINAL"
    # unwrap: the check of ext_reference for the same numbers: 4 pi v_max T_s / lambda < pi
    # the unwrap check of ext_reference for the same kind of scene: 4 pi v_max T_s / lambda < pi (the reference scenario exists and carries that check)
    chk = {c.name: c for c in er.reference_scenario("cw", architecture="iq", scene="single", scale="lab").checks}; assert "unwrap_phase_step" in chk
    cw = setf(DEF, **{"generator__kind": "cw", "generator__f0_hz": 2.4e9, "generator__phase_model": "vco", "record__fs_hz": 40.0, "record__n_samples": 1000})
    row = res("B4", cw)["V4-UNWRAP"].rows[0]
    assert row.value == pytest.approx(4 * math.pi * 2 * math.pi * 0.2 * 3e-3 * (1 / 40.0) / (C0 / 2.4e9), rel=16 * EPS)        # CW: the slow-time interval is 1 / f_s
    slow = setf(cw, **{"record__fs_hz": 0.5, "record__n_samples": 16})                                         # 2 s between samples: 4 pi v T / lambda = 0.76 rad ... grows with T
    assert res("B4", slow)["V4-UNWRAP"].rows[0].value == pytest.approx(row.value * 80.0, rel=1e-12)
    assert res("B4", slow)["V4-UNWRAP"].rows[0].value < math.pi
    very_slow = setf(slow, **{"targets[t1].osc_frequency_hz": 50.0, "targets[t1].osc_amplitude_m": 0.01})
    assert res("B4", very_slow)["V4-UNWRAP"].status == "VIOLATED"


def test_far_field_threshold_equals_the_engine_threshold():
    st = setf(DEF, **{"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": 3.0, "targets[t1].range_m": 2.0, "record__n_samples": 4000})
    scene, _effs = LC.build_scene(st, rx_factors=False)
    ant = LC.build_receive_antenna(st)
    sr = ms.simulate(scene, np.array([0.1, 0.2, 0.5]))
    port = ms.receive(sr, ant, LC.build_receive_chain(st), tx_aperture_size_m=None).port
    eng = float(np.nanmax(port.far_field_min_range_m))                                      # max(2 d^2 / lambda(f_hi), 10 lambda(f_hi)) of the engine
    row = res("B4", st)["V4-FARFIELD"].rows[0]
    # the engine takes f_hi = f_max (c + |v|)/(c - |v|) with the Stage 3 f_max = f0 + B and the peak speed of the scene: the identical definition
    assert row.limit == pytest.approx(eng, rel=1e-9)
    assert row.limit == pytest.approx(max(2 * 0.22 ** 2 / (C0 / (2.6525e9 * (C0 + 3.0) / (C0 - 3.0))), 10 * C0 / (2.6525e9 * (C0 + 3.0) / (C0 - 3.0))), rel=16 * EPS)
    near = setf(st, **{"targets[t1].range_m": 0.5})
    assert res("B4", near)["V4-FARFIELD"].status == "VIOLATED"
    # a target inside the far-field floor is flagged by the engine as well
    sc2, _ = LC.build_scene(near, rx_factors=False)
    p2 = ms.receive(ms.simulate(sc2, np.array([0.1])), ant, LC.build_receive_chain(near)).port
    assert bool(p2.far_field_rx[0, 0]) is False
    # no aperture declared: NOT_EVALUATED, never inferred from the gain
    none = setf(st, **{"rx__aperture_size_m": None})
    assert res("B4", none)["V4-FARFIELD"].status == "NOT_EVALUATED" and "never inferred from the gain" in res("B4", none)["V4-FARFIELD"].message
    # a transmit pattern adds the transmit aperture as a second row
    tx_p = setf(st, **{"tx__pattern": "rectangular_aperture", "tx__pattern_width_m": 0.30, "tx__pattern_height_m": 0.10})
    subj = [x.subject for x in res("B4", tx_p)["V4-FARFIELD"].rows]
    assert subj == ["t1/rx", "t1/tx"] and res("B4", tx_p)["V4-FARFIELD"].rows[1].limit > res("B4", st)["V4-FARFIELD"].rows[0].limit
    assert [x.subject for x in res("B5", tx_p)["V5-FARFIELD"].rows] == ["t1/rx"]                      # scope 5 looks at the receive aperture only


def test_direction_predicate_follows_the_pattern_validity():
    st = setf(DEF, **{"rx__pattern": "rectangular_aperture", "targets[t1].azimuth_deg": 30.0})
    r = res("B4", st)["V4-DIRECTION"]
    assert r.status == "OK" and r.rows[0].subject == "t1/rx" and r.rows[0].value == 30.0 and "L-PATTERN-DIRECTION" not in L.validate(st).ids()
    back = setf(st, **{"targets[t1].azimuth_deg": 120.0})
    assert res("B4", back)["V4-DIRECTION"].status == "VIOLATED" and "L-PATTERN-DIRECTION" in L.validate(back).ids()                # the same finding as the laboratory
    assert res("B5", back)["V5-DIRECTION"].status == "VIOLATED"
    both = setf(back, **{"tx__pattern": "circular_aperture"})
    assert {x.subject for x in res("B4", both)["V4-DIRECTION"].rows} == {"t1/rx", "t1/tx"}
    small = setf(st, **{"rx__pattern_width_m": 0.01, "rx__pattern_height_m": 0.01})                              # smaller than one wavelength: the pattern cannot be built
    assert res("B4", small)["V4-DIRECTION"].rows[0].status == "NOT_EVALUATED" and "L-PATTERN-APERTURE" in L.validate(small).ids()


# ====================================================================================================== scope 5 predicates
def test_noise_band_predicate_against_the_engine_flag():
    assert res("B5", DEF)["V5-BAND"].status == "NOT_EVALUATED" and not res("B5", DEF)["V5-BAND"].applicable
    st = setf(DEF, **{"rx__noise_enabled": True})
    r = res("B5", st)["V5-BAND"]
    assert r.status == "VIOLATED" and r.rows[0].value == 1000.0 and r.rows[0].limit == pytest.approx(505e6, rel=1e-12)
    ok = setf(st, **{"rx__noise_bandwidth_hz": 600e6})
    assert res("B5", ok)["V5-BAND"].status == "OK"
    cw = setf(st, **{"generator__kind": "cw", "generator__phase_model": "vco"})
    assert res("B5", cw)["V5-BAND"].rows[0].limit == 0.0 and res("B5", cw)["V5-BAND"].status == "OK"
    # the engine: a scaled sawtooth sweeps 4 kHz; B_n below it flags instants as out of band, B_n above it flags none
    scene, cfg = scaled_saw_static()
    ant = None
    from fmcwsim import receiver as rx
    ant = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
    chain = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage("phase stage", 1.0, insertion_phase_rad=1.0)))
    t = np.arange(0, 98) / 8000.0
    fc = 0.5 * (1000.0 + 5000.0)
    for bn, expect_flag in ((1000.0, True), (3500.0, True), (4400.0, False)):
        noise = rn.NoiseConfig(bn, 290.0, (rn.StageNoise.active_nf("LNA", 3.0), rn.StageNoise.passive("phase stage", 290.0)), passband_center_hz=fc)
        r4 = em.build_stage4(scene, t, ant, chain, noise)
        assert bool(np.any(r4.noise_result.signal_outside_band)) is expect_flag, bn
    # the same classification by the predicate on a lab state with the same waveform numbers (excursion f_max - f0 = 4 kHz)
    sstate = setf(SCALED, **{"rx__noise_enabled": True, "rx__noise_bandwidth_hz": 3500.0})
    assert res("B5", sstate)["V5-BAND"].rows[0].limit == pytest.approx(4000.0) and res("B5", sstate)["V5-BAND"].status == "VIOLATED"
    assert res("B5", setf(sstate, **{"rx__noise_bandwidth_hz": 4400.0}))["V5-BAND"].status == "OK"


def test_chain_gain_predicate_and_the_engine_domain():
    r = res("B5", DEF)["V5-GAIN"]
    assert [x.subject for x in r.rows] == ["LNA", "cable", "LNA+cable", "R_ref"] and r.status == "OK"
    assert r.rows[0].limit == rc.STAGE_GAIN_DB_MAX == 300.0 and r.rows[2].limit == rc.CUMULATIVE_GAIN_DB_MAX == 600.0
    assert r.rows[2].value == pytest.approx(17.0, abs=1e-12)
    xf = setf(DEF, **{"rx__matching_r_out_ohm": 200.0})
    assert [x.subject for x in res("B5", xf)["V5-GAIN"].rows][-1] == "R_out"
    # the engine refuses what the limits name; the lab field bounds (|gain| <= 100 dB) are tighter, so a lab state cannot reach them
    with pytest.raises(ValueError):
        rc.RxStage.from_db("x", 301.0)
    with pytest.raises(L.LabRefusal):
        setf(DEF, **{"rx__lna_gain_db": 301.0})
    big = setf(DEF, **{"rx__lna_gain_db": 100.0, "rx__cable_loss_db": 0.0})
    assert res("B5", big)["V5-GAIN"].status == "OK" and res("B5", big)["V5-GAIN"].rows[2].value == pytest.approx(100.0)


# ====================================================================================================== scope 6 predicates
def test_sum_term_predicate_against_the_laboratory_refusal():
    for st in (DEF, SCALED, setf(SCALED, **{"record__fs_hz": 40000.0}), setf(SCALED, **{"record__fs_hz": 10000.0}), setf(DEF, **{"record__fs_hz": 5.0e10})):
        tot = setf(st, **{"mixer__output": "total"})
        r = res("B6", tot)["V6-SUM"]
        refused = "L-MIXER-TOTAL-UNRESOLVED" in L.validate(tot).ids()
        assert (r.status == "VIOLATED") == refused, (st.scale, st.record.fs_hz, r.rows[0].value, r.rows[0].limit)
        assert not res("B6", st)["V6-SUM"].applicable                                      # not requested: not applicable
    s = res("B6", setf(SCALED, **{"mixer__output": "total", "record__fs_hz": 40000.0}))["V6-SUM"].rows[0]
    c, g = 1000.0, SCALED.generator
    v_pk = 2 * math.pi * 2.0 * 0.03
    f_hi = g.f_max_hz * (c + v_pk) / (c - v_pk)
    assert s.limit == pytest.approx(2 * (g.f_max_hz + f_hi), rel=16 * EPS) and s.value == 40000.0 and s.status == "OK"
    lab = res("B6", setf(DEF, **{"mixer__output": "total"}))["V6-SUM"].rows[0]
    assert lab.value == 2000.0 and lab.limit > 1.0e10                                       # a GHz carrier needs a > 10 GHz grid: not resolvable at 2 kHz


def test_beat_predicate_against_a_closed_form_and_the_nyquist_limit():
    r = res("B6", DEF)["V6-BEAT"]
    S = 505e6 / 20e-3
    f0 = 2.1475e9
    lam0 = C0 / f0
    want = 2 * S * (1.5 + 3e-3) / C0 + 2 * (2 * math.pi * 0.2 * 3e-3) / lam0
    assert r.rows[0].value == pytest.approx(want, rel=1e-9) and r.rows[0].limit == 1000.0 and r.status == "OK"
    lo = setf(DEF, **{"record__fs_hz": 400.0, "record__n_samples": 8000})
    assert res("B6", lo)["V6-BEAT"].status == "VIOLATED"
    assert res("B6", setf(DEF, **{"generator__kind": "sfcw", "generator__phase_model": "vco"}))["V6-BEAT"].status == "NOT_EVALUATED"
    cw = setf(DEF, **{"generator__kind": "cw", "generator__phase_model": "vco"})
    assert res("B6", cw)["V6-BEAT"].rows[0].value == pytest.approx(2 * (2 * math.pi * 0.2 * 3e-3) / lam0, rel=1e-9)         # a CW beat is the Doppler shift only
    # the same number as the laboratory's own nominal-beat indicator
    assert r.rows[0].value == pytest.approx(L._beat_max_hz(DEF), rel=1e-12)


def test_mixer_and_iq_domain_predicates_follow_the_engine_limits():
    m = res("B6", DEF)["V6-MIXER"]
    assert [x.subject for x in m.rows] == ["g^2", "R_IF", "theta_LO"] and m.rows[0].value == pytest.approx(0.25) and m.status == "OK"
    cg = setf(DEF, **{"mixer__model": "conversion_gain", "mixer__sum_to_difference_ratio": 2.0})
    assert [x.subject for x in res("B6", cg)["V6-MIXER"].rows][:2] == ["G_c", "rho"] and res("B6", cg)["V6-MIXER"].rows[1].limit == 1000.0
    iq0 = res("B6", DEF)["V6-IQ"]
    assert iq0.status == "OK" and [x.subject for x in iq0.rows] == ["gain mismatch", "phase error", "offset I", "offset Q"]
    bad = setf(DEF, **{"mixer__iq_gain_error": 0.1, "mixer__iq_phase_error_rad": 0.3, "mixer__iq_dc_offset_i_v": 2.0})
    rows = res("B6", bad)["V6-IQ"].rows
    assert rows[0].value == pytest.approx(abs(20 * math.log10(1.1)), rel=16 * EPS) and rows[1].value == 0.3 and rows[2].value == 2.0
    for e, p in ((99.0, 0.0), (-0.99, 1.5)):                                             # the largest values the lab accepts: the engine accepts them too
        st = setf(DEF, **{"mixer__iq_gain_error": e, "mixer__iq_phase_error_rad": p})
        assert res("B6", st)["V6-IQ"].status == "OK"
        iqm.IQConfig(e, p)
    with pytest.raises(ValueError):
        iqm.IQConfig(0.0, math.pi / 2)                                                       # the engine limit |phi_e| < pi / 2 is what the predicate states
    real = setf(DEF, **{"mixer__architecture": "real"})
    assert not res("B6", real)["V6-IQ"].applicable


def test_noise_record_predicate_against_the_engine_refusal():
    base = setf(SCALED, **{"rx__noise_enabled": True, "mixer__noise_mode": "envelope", "mixer__noise_stage4_budget": True, "rx__noise_bandwidth_hz": 1000.0, "generator__kind": "cw",
                           "generator__phase_model": "vco", "mixer__noise_additive_density_v2_hz": 0.0})
    assert not res("B6", DEF)["V6-NOISE"].applicable
    fs, n = base.record.fs_hz, base.record.n_samples
    df = fs / n
    r = res("B6", base)["V6-NOISE"]
    assert [x.subject for x in r.rows] == ["budget band", "budget envelope"] and r.rows[0].value == pytest.approx(1000.0 / df, rel=4 * EPS) and r.rows[0].limit == 8.0 == rnt.MIN_BAND_BINS and r.status == "OK"
    # the engine: a flat band centred on f_ref refuses a record with fewer than MIN_BAND_BINS bins and accepts one with more
    for n_bins, ok in ((4.0, False), (20.0, True)):
        st = setf(base, **{"rx__noise_bandwidth_hz": n_bins * df})
        row = res("B6", st)["V6-NOISE"].rows[0]
        assert (row.status != "VIOLATED") == ok
        psd = rnt.FlatBandNoisePSD(1e-9, 1000.0 - n_bins * df / 2, 1000.0 + n_bins * df / 2, 50.0)
        if ok:
            rnt.realize_envelope_noise(psd, fs, n, 1)
        else:
            with pytest.raises(rnt.NoiseTimeRefusal) as e:
                rnt.realize_envelope_noise(psd, fs, n, 1)
            assert e.value.parameter == "n"
    # the budget not declared in the receiver block: the laboratory refuses it by name and the predicate says NOT_EVALUATED on that row
    nob = setf(base, **{"rx__noise_enabled": False})
    assert "L-NOISE-BUDGET" in L.validate(nob).ids() and res("B6", nob)["V6-NOISE"].rows[0].status == "NOT_EVALUATED"
    # the additive band: below f_s / 2 and at least 8 bins; without a band the density cannot be realized (L-NOISE-BAND)
    add = setf(SCALED, **{"mixer__noise_mode": "envelope", "mixer__noise_additive_density_v2_hz": 1e-9, "mixer__noise_additive_band_hz": 3000.0, "generator__kind": "cw",
                          "generator__phase_model": "vco"})
    ra = res("B6", add)["V6-NOISE"]
    assert [x.subject for x in ra.rows] == ["additive band", "additive bins"] and ra.rows[0].limit == 4000.0 and ra.rows[0].status == "OK"
    wide = setf(add, **{"mixer__noise_additive_band_hz": 4000.0})
    assert res("B6", wide)["V6-NOISE"].rows[0].status == "VIOLATED" and "L-NOISE-NYQUIST" in L.validate(wide).ids()
    noband = setf(add, **{"mixer__noise_additive_band_hz": None})
    assert res("B6", noband)["V6-NOISE"].rows[0].status == "NOT_EVALUATED" and "L-NOISE-BAND" in L.validate(noband).ids()
    # noise requested without any source
    nosrc = setf(SCALED, **{"mixer__noise_mode": "envelope", "mixer__noise_additive_density_v2_hz": 0.0})
    assert not res("B6", nosrc)["V6-NOISE"].applicable and "L-NOISE-SOURCE" in L.validate(nosrc).ids()


# ====================================================================================================== the declared reads
def _states():
    base = [DEF, SCALED]
    out = list(base)
    out.append(setf(DEF, **{"generator__kind": "cw", "generator__phase_model": "vco"}))
    out.append(setf(DEF, **{"generator__kind": "sfcw", "generator__phase_model": "vco"}))
    out.append(setf(DEF, **{"generator__kind": "triangle"}))
    out.append(setf(DEF, **{"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": 0.01}))
    out.append(setf(DEF, **{"targets[t1].motion": "static"}))
    out.append(setf(DEF, **{"rx__noise_enabled": True, "rx__matching_r_out_ohm": 200.0, "rx__aperture_size_m": None}))
    out.append(setf(DEF, **{"rx__pattern": "rectangular_aperture", "tx__pattern": "rectangular_aperture", "tx__pattern_width_m": 0.3, "tx__pattern_height_m": 0.2}))
    out.append(setf(DEF, **{"rx__pattern": "circular_aperture", "tx__pattern": "circular_aperture", "tx__pattern_diameter_m": 0.3, "targets[t1].azimuth_deg": 10.0}))
    out.append(setf(DEF, **{"mixer__output": "total"}))
    out.append(setf(DEF, **{"mixer__model": "conversion_gain", "mixer__sum_to_difference_ratio": 2.0}))
    out.append(setf(SCALED, **{"mixer__noise_mode": "envelope", "mixer__noise_stage4_budget": True, "rx__noise_enabled": True, "mixer__noise_additive_density_v2_hz": 1e-9,
                               "mixer__noise_additive_band_hz": 500.0, "generator__kind": "cw", "generator__phase_model": "vco"}))
    out.append(setf(DEF, **{"mixer__architecture": "real"}))
    return out


def test_every_predicate_reads_only_declared_fields_and_every_declared_field_is_read():
    states = _states()
    for p in T.PREDICATE_BY_ID.values():
        union = set()
        for st in states:
            seen = set(p.evaluate(st).seen)
            assert seen <= set(p.reads), (p.pid, sorted(seen - set(p.reads)))               # nothing is read that is not declared
            union |= seen
        assert union == set(p.reads), (p.pid, sorted(set(p.reads) - union))                  # nothing is declared that is never read
    # reading is deterministic and side-effect free: the state is untouched and a second evaluation gives the same result
    st = states[7]
    a, b = T.evaluate_validity("B5", st), T.evaluate_validity("B5", st)
    assert [(x.pid, x.status, x.rows) for x in a] == [(x.pid, x.status, x.rows) for x in b]


def test_predicate_results_change_with_the_fields_they_read():
    """Sensitivity: for each predicate, perturbing a declared field of a suitable state changes the rows (a predicate that ignored a field it declares would fail here)."""
    cases = {
        "V4-RANGE": ({"targets[t1].range_m": 2.0}, DEF), "V4-SPEED": ({"propagation__c_mps": 1.0e6}, DEF), "V4-PERIODS": ({"record__fs_hz": 4000.0}, DEF),
        "V4-UNWRAP": ({"generator__chirp_s": 0.04}, DEF), "V4-FARFIELD": ({"rx__aperture_size_m": 0.5}, DEF), "V4-DIRECTION": ({"targets[t1].azimuth_deg": 40.0}, setf(DEF, rx__pattern="rectangular_aperture")),
        "V5-FARFIELD": ({"rx__aperture_size_m": 0.5}, DEF), "V5-BAND": ({"rx__noise_bandwidth_hz": 2000.0}, setf(DEF, rx__noise_enabled=True)), "V5-GAIN": ({"rx__lna_gain_db": 30.0}, DEF),
        "V5-DIRECTION": ({"targets[t1].azimuth_deg": 40.0}, setf(DEF, rx__pattern="rectangular_aperture")), "V6-SUM": ({"record__fs_hz": 4000.0}, setf(DEF, mixer__output="total")),
        "V6-BEAT": ({"record__fs_hz": 4000.0}, DEF), "V6-MIXER": ({"mixer__lo_amplitude_v": 0.7}, DEF), "V6-IQ": ({"mixer__iq_gain_error": 0.05}, DEF),
        "V6-NOISE": ({"rx__noise_bandwidth_hz": 2000.0}, setf(SCALED, rx__noise_enabled=True, mixer__noise_mode="envelope", mixer__noise_stage4_budget=True, generator__kind="cw", generator__phase_model="vco")),
    }
    assert set(cases) == set(T.PREDICATE_BY_ID)
    for pid, (change, st) in cases.items():
        before = T.PREDICATE_BY_ID[pid].evaluate(st)
        after = T.PREDICATE_BY_ID[pid].evaluate(setf(st, **change))
        assert before.rows != after.rows, pid


def test_validity_html_is_escaped_and_complete():
    results = T.evaluate_validity("B5", setf(DEF, **{"rx__noise_enabled": True}))
    h = T.validity_html(results)
    assert h.count("<tr>") == 1 + len(results) and "lab-check-VIOLATED" in h and "lab-check-NOT_EVALUATED" in h
    assert "<script" not in h and "<=" not in T.validity_html(T.evaluate_validity("B4", DEF)).replace("&lt;=", "")        # a relation sign in a row is escaped, never raw markup
    x = dataclasses.replace(results[0], name="a <b> & c", message="<i>x</i>", rows=())
    hh = T.validity_html([x])
    assert "a &lt;b&gt; &amp; c" in hh and "<b>" not in hh and "&lt;i&gt;x&lt;/i&gt;" in hh


# ====================================================================================================== control effects against the live graph
def test_control_effects_resolve_and_follow_the_live_invalidation():
    for b in BLOCKS:
        keys = [(e.block, e.path) for e in T.control_effects(b)]
        assert len(keys) == len(set(keys))
        for e in T.control_effects(b):
            inv_i = T.effect_invalidation(e.path, "integrated")
            inv_s = T.effect_invalidation(e.path, "isolated")
            assert e.block in inv_i and e.block in inv_s and inv_i == L.invalidated_blocks(e.path.replace("targets[*]", "targets[t1]"), "integrated")
            assert set(inv_s) <= set(inv_i) or set(inv_s) <= set(L.BLOCKS)
            if e.block != b:
                assert b not in inv_i, (b, e.path)                                           # a field of a LATER block does not invalidate this scope
    # the claims of the texts about reach
    for p in ("targets[*].enabled", "targets[*].range_m", "targets[*].velocity_mps", "targets[*].osc_amplitude_m", "targets[*].reflection_mag", "targets[*].rcs_m2"):
        inv = T.effect_invalidation(p)                                                       # the target list is the shared scene: it feeds B3 ... B9, so the echo is gone from every later scope
        assert {"B4", "B5", "B6", "B7", "B8", "B9"} <= set(inv) and "B1" not in inv
        # VAL fix ui-VAL-F03: only 'enabled' also reaches B2 (one readout row per ENABLED target: pattern factor, EIRP toward it); a range, a speed, an amplitude do not
        assert ("B2" in inv) == p.endswith(".enabled"), p
    assert "B4" in T.effect_invalidation("rx.pattern") and "B4" in T.effect_invalidation("rx.pol_factor")                                 # scope 5 text: B4 reads the receive pattern / PLF
    assert "B5" not in T.effect_invalidation("mixer.noise_seed") and "B6" in T.effect_invalidation("mixer.noise_seed")                   # the seed does not invalidate the receiver
    assert T.effect_invalidation("rx.noise_enabled")[0] == "B5" and T.effect_invalidation("rx.noise_bandwidth_hz")[0] == "B5"
    assert T.effect_invalidation("mixer.iq_dc_offset_i_v")[0] == "B6" and "B5" not in T.effect_invalidation("mixer.iq_dc_offset_i_v")
    c = T.control_effect("targets[t1].range_m")
    assert c is T.control_effect("targets[*].range_m") and c.block == "B4"
    assert T.control_effect("mixer.noise_seed", "B5").block == "B6" and T.control_effect("mixer.noise_seed", "B6").block == "B6" and T.control_effect("mixer.noise_seed", "B5") is not T.control_effect("mixer.noise_seed", "B6")
    with pytest.raises(L.LabRefusal) as e:
        T.control_effect("generator.f0_hz")
    assert e.value.parameter == "generator.f0_hz"
    with pytest.raises(L.LabRefusal):
        T.control_effects("B2")


def test_every_control_of_the_scene_blocks_that_the_scope_names_is_described():
    """The controls of the task specification are all described: scope 4 (range, RCS, reflection coefficient, motion, mean range, velocity, amplitude, frequency, phase), scope 5 (gain, antenna
    parameters, noise activation, temperature, noise figure, bandwidth, seed), scope 6 (real / I/Q, conversion gain, LO, imbalance, offsets)."""
    have4 = {e.path.split(".")[1] for e in T.control_effects("B4")}
    assert {"enabled", "motion", "range_m", "velocity_mps", "osc_amplitude_m", "osc_frequency_hz", "osc_phase_rad", "reflection_mag", "reflection_phase_rad", "rcs_m2", "azimuth_deg",
            "elevation_deg"} == have4
    have5 = {e.path for e in T.control_effects("B5")}
    for p in ("rx.gain_dbi", "rx.law", "rx.aperture_size_m", "rx.noise_enabled", "rx.antenna_temperature_k", "rx.lna_noise_figure_db", "rx.noise_bandwidth_hz", "mixer.noise_seed", "rx.pattern", "rx.pol_factor"):
        assert p in have5
    have6 = {e.path for e in T.control_effects("B6")}
    for p in ("mixer.architecture", "mixer.conversion_gain_db", "mixer.lo_amplitude_v", "mixer.lo_phase_rad", "mixer.iq_gain_error", "mixer.iq_phase_error_rad", "mixer.iq_dc_offset_i_v",
              "mixer.iq_dc_offset_q_v", "mixer.output", "mixer.rx_delay_s", "mixer.lo_delay_s"):
        assert p in have6
    # C2b (gap pin changed, build_lab/C2b/IMPLEMENTATION_NOTES.md section 6): leakage IS a lab parameter since C1 (mixer.leakage_enabled, leak_*, feed*): every one of its fields is described
    assert {p for p in have6 if "leak" in p or ".feed" in p} == {f"mixer.{n}" for n in L.MixerParams.specs() if n.startswith(("leak", "feed"))}
    # every field of the mixer block that reaches the engine (not noise detail of other blocks) has an effect text or is a documented omission
    mixer_fields = {f"mixer.{n}" for n in L.MixerParams.specs()}
    assert mixer_fields - have6 == set()


# ====================================================================================================== readouts through fmcwsim objects
def test_band_centre_equals_the_carrier_of_the_baseband_representation():
    for st in (DEF, SCALED, setf(DEF, generator__kind="cw", generator__phase_model="vco"), setf(DEF, generator__kind="sfcw", generator__phase_model="vco"), setf(DEF, generator__kind="triangle")):
        w = LC.build_waveform(st)
        assert T.band_centre_hz(st) == pytest.approx(ws.baseband_carrier(w), rel=4 * EPS), st.generator.kind


def test_oscillation_figures_against_the_engine_case_and_closed_forms():
    f = T.oscillation_figures(DEF)
    assert set(f) == {"t1"} and set(f["t1"]) == {"peak_speed_mps", "peak_acceleration_mps2", "peak_doppler_hz", "phase_excursion_rad", "wavelength_m", "period_s", "max_slow_time_period_s"}
    lam = C0 / 2.4e9
    d = f["t1"]
    assert d["wavelength_m"][0] == pytest.approx(lam, rel=4 * EPS) and d["period_s"][0] == pytest.approx(5.0)
    assert d["peak_speed_mps"][0] == pytest.approx(2 * math.pi * 0.2 * 3e-3, rel=4 * EPS) and d["peak_acceleration_mps2"][0] == pytest.approx((2 * math.pi * 0.2) ** 2 * 3e-3, rel=8 * EPS)
    assert d["phase_excursion_rad"][0] == pytest.approx(4 * math.pi * 3e-3 / lam, rel=8 * EPS) and d["peak_doppler_hz"][0] == pytest.approx(2 * d["peak_speed_mps"][0] / lam, rel=8 * EPS)
    assert d["max_slow_time_period_s"][0] == pytest.approx(lam / (4 * d["peak_speed_mps"][0]), rel=8 * EPS)
    assert all(isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], str) for v in d.values())
    two = L.add_target(DEF, L.TargetSpec(id="t2", motion="static", range_m=3.0))
    assert set(T.oscillation_figures(two)) == {"t1"}                                         # a static target has no oscillation figures
    assert T.oscillation_figures(setf(DEF, **{"targets[t1].enabled": False})) == {}
    assert T.oscillation_figures(setf(DEF, **{"targets[t1].osc_amplitude_m": 0.0})) == {}
    cv = setf(DEF, **{"targets[t1].motion": "constant_velocity"})
    assert T.oscillation_figures(cv) == {}
    s = T.oscillation_figures(SCALED)["t1"]                                                  # the scaled scene: c = 1000 m/s, carrier at the band centre 3 kHz
    assert s["wavelength_m"][0] == pytest.approx(1000.0 / 3000.0, rel=4 * EPS)


def test_image_rejection_readout_against_the_engine_and_the_closed_form():
    assert T.image_rejection(setf(DEF, mixer__architecture="real")) is None
    ideal = T.image_rejection(DEF)
    assert ideal["image_free"] is True and ideal["isr"] == 0.0 and ideal["irr_db"] == math.inf
    st = setf(DEF, **{"mixer__iq_gain_error": iqm.gain_error_from_db(0.1), "mixer__iq_phase_error_rad": math.radians(1.0)})
    r = T.image_rejection(st)
    assert r["isr_db"] == pytest.approx(-39.614, abs=1e-3) and r["irr_db"] == pytest.approx(-r["isr_db"], rel=4 * EPS) and r["image_free"] is False
    assert r["isr"] == pytest.approx(10 ** (r["isr_db"] / 10), rel=1e-12)


def test_module_public_names_and_metadata():
    for name in ("SCOPE_4", "SCOPE_5", "SCOPE_6", "SCOPE_TEXTS", "SCOPE_IDS", "PLOT_IDS", "scope_text", "plot_text", "all_plot_texts", "scope_header_widget", "plot_explanation_widget",
                 "ValidityPredicate", "PredicateRow", "PredicateResult", "VALIDITY_PREDICATES", "validity_predicates", "evaluate_validity", "worst_status", "validity_html", "rel_status",
                 "ControlEffect", "CONTROL_EFFECTS", "control_effects", "control_effect", "effect_invalidation", "Experiment", "EXPERIMENTS", "experiments_html",
                 "oscillation_figures", "image_rejection", "band_centre_hz", "check_all"):
        assert hasattr(T, name), name
    assert T.LABEL == "SYNTHETIC" and "clutter is DEFERRED" in T.VALIDITY_NOTE and "SIGNED" not in T.SCOPE
    assert T.CONVENTIONS["signs"] == L.CONVENTIONS["signs"] and T.CHECK_STATUSES == er.CHECK_STATUSES
    assert T.SCOPE_TEXTS["B4"] is T.SCOPE_4 and T.SCOPE_TEXTS["B5"] is T.SCOPE_5 and T.SCOPE_TEXTS["B6"] is T.SCOPE_6
    # the module imports without ipywidgets: only the two widget helpers need it (checked by their delegation to lab_ui)
    import inspect
    src = inspect.getsource(T)
    assert "import ipywidgets" not in src

# ====================================================================================================== the stated condition is the evaluated one
PRED_GOLD = {                                                                                  # pid -> (name, formula) as written in the data
    "V4-RANGE": ("range stays non-negative", "R(t) >= 0 for every t of the record"),
    "V4-SPEED": ("speed below c", "|v|max / c < 1, |v|max = |v| or 2 pi f_m x_r"),
    "V4-PERIODS": ("several mechanical periods observed", "f_m T_obs >= 3 (5 recommended), T_obs = n / f_s"),
    "V4-UNWRAP": ("slow-time phase step below pi", "4 pi |v|max T_slow / lambda < pi, i.e. |v|max T_slow < lambda / 4"),
    "V4-FARFIELD": ("targets in the far field of the declared apertures", "R >= max(2 d^2 / lambda(f_hi), 10 lambda(f_hi))"),
    "V4-DIRECTION": ("target directions inside the pattern validity", "the direction (azimuth, elevation) lies in the validity half-space of every selected pattern"),
    # B2x (B2p-REV-01): d is the larger of the declared size and the selected receive pattern's largest dimension (lab_text_b._aperture_sizes); the gold states exactly that
    "V5-FARFIELD": ("targets in the far field of the receive aperture", "R >= max(2 d^2 / lambda(f_hi), 10 lambda(f_hi)), d = max(rx.aperture_size_m, largest dimension of the receive pattern)"),
    "V5-BAND": ("noise band contains the swept band", "B_n >= f_max - f_min of the generator"),
    "V5-GAIN": ("chain gain and impedance domain", "|G_k,dB| <= 300, |sum G_dB| <= 600, 1e-9 <= R <= 1e12 ohm"),
    "V5-DIRECTION": ("target directions inside the receive pattern validity", "the direction lies in the validity half-space of the receive pattern"),
    "V6-SUM": ("sum component resolved by the grid", "f_s x dense factor > 2 (f_max + f_hi)"),
    "V6-BEAT": ("beat below the Nyquist frequency", "S tau_max + |f_D|max < f_s / 2"),
    "V6-MIXER": ("mixer parameter domain", "(k_m A_LO / 2)^2 normal float; |G_c,dB| <= 300; rho <= 1000; R_IF in [1e-9, 1e12] ohm; |theta_LO| <= 2 pi"),
    "V6-IQ": ("I/Q imbalance domain", "|20 log10(1 + eps)| <= 40 dB, |phi_e| < pi / 2, |offset| <= 1000 V"),
    "V6-NOISE": ("noise record resolves the declared band", "B / (f_s / n) >= 8 bins; envelope: B_n + f_s / n <= f_s; additive band < f_s / 2"),
}
ROWS_GOLD = {                                                                                  # (subject, relation, unit, limit) of the rows on the default state
    "V4-RANGE": [("t1", ">=", "m", 0.0)], "V4-SPEED": [("t1", "<", "1", 1.0)], "V4-PERIODS": [("t1", ">=", "periods", 3.0)], "V4-UNWRAP": [("t1", "<", "rad", math.pi)],
    "V5-GAIN": [("LNA", "<=", "dB", 300.0), ("cable", "<=", "dB", 300.0), ("LNA+cable", "<=", "dB", 600.0), ("R_ref", "<=", "ohm", 1.0e12)],
    "V6-MIXER": [("g^2", ">=", "V^2/V^2", 2.2250738585072014e-308), ("R_IF", "<=", "ohm", 1.0e12), ("theta_LO", "<=", "rad", 2 * math.pi)],
    "V6-IQ": [("gain mismatch", "<=", "dB", iqm.GAIN_MISMATCH_DB_MAX), ("phase error", "<", "rad", math.pi / 2), ("offset I", "<=", "V", iqm.DC_OFFSET_MAX_V), ("offset Q", "<=", "V", iqm.DC_OFFSET_MAX_V)],
    "V6-BEAT": [("scene", "<", "Hz", 1000.0)], "V4-FARFIELD": [("t1/rx", ">=", "m", None)],
}


def test_the_stated_formula_and_the_evaluated_rows_are_the_documented_ones():
    for pid, (name, formula) in PRED_GOLD.items():
        p = T.PREDICATE_BY_ID[pid]
        assert (p.name, p.formula) == (name, formula), pid
    assert set(PRED_GOLD) == set(T.PREDICATE_BY_ID)
    for b in BLOCKS:
        for r in T.evaluate_validity(b, DEF):
            if r.pid in ROWS_GOLD:
                got = [(x.subject, x.relation, x.unit, x.limit) for x in r.rows]
                want = ROWS_GOLD[r.pid]
                assert len(got) == len(want), r.pid
                for g, w in zip(got, want):
                    assert g[:3] == w[:3] and (w[3] is None or g[3] == pytest.approx(w[3], rel=1e-12)), (r.pid, g, w)
    # the relations of the rows of the other predicates (evaluated where they apply)
    assert [(x.relation, x.unit) for x in res("B4", setf(DEF, rx__pattern="rectangular_aperture"))["V4-DIRECTION"].rows] == [("<=", "deg")]
    assert [(x.relation, x.unit) for x in res("B5", setf(DEF, rx__noise_enabled=True))["V5-BAND"].rows] == [(">=", "Hz")]
    assert [(x.relation, x.unit) for x in res("B6", setf(DEF, mixer__output="total"))["V6-SUM"].rows] == [(">", "Hz")]
    noisy = setf(SCALED, rx__noise_enabled=True, mixer__noise_mode="envelope", mixer__noise_stage4_budget=True, generator__kind="cw", generator__phase_model="vco", mixer__noise_additive_density_v2_hz=0.0)
    assert [(x.relation, x.unit) for x in res("B6", noisy)["V6-NOISE"].rows] == [(">=", "bins"), ("<=", "Hz")]
