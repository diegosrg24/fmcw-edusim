"""E6 (3) -- analog anti-alias analysis of the scenes the accepted Stage 6 refuses (moving, oscillating, SFCW): f_b,max with the Doppler term, the
beyond-range echo bands, the transition-beat bands, the SFCW step-transition burst, the alias table and the stated limits. SYNTHETIC.

Oracles (independent of fmcwsim/ext_if.py): the per-target beat arrays and in_transition flags of the ACCEPTED Stage 5 mixer (through E5), numpy
folding (fmod), scipy.signal / scipy.integrate for the chain, closed forms. Every tolerance is DERIVED in a comment or labelled EMPIRICAL.
"""
import math

import numpy as np
import pytest
import scipy.integrate as spi
import scipy.signal as sps

import test_ext_e5_common as C5
import test_ext_e6_common as E
from fmcwsim import ext_if as ei
from fmcwsim import ext_mixer as em
from fmcwsim import if_aaf as aaf
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import mixer_leakage as ml
from fmcwsim import motion_target as mt
from fmcwsim import stage6 as st6

MODEL = {"sawtooth": "vco", "triangle": "vco", "cw": None, "sfcw": "coherent"}
CH = cas.IFChain(hpf=flt.design("butterworth", 1, 50.0, kind="highpass"), lpf=flt.design("butterworth", 4, 1500.0), gain_v=1.0)
SPEC = st6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 1500.0))


def run(kind, specs=None, n=6400, dt=E.DT / 4, iq=None, **kw):
    cfg = E.scaled_cfg(kind, E.MS_CV if specs is None else specs, iq=iq, model=MODEL[kind], **kw)
    return cfg, em.simulate(cfg, E.scaled_t(n, dt))


def fold(f, fs):
    r = np.fmod(f, fs)
    return np.where(r >= 0.5 * fs, fs - r, r)


def comp_by(comps, prefix):
    return [c for c in comps if c.name.startswith(prefix)]


# ==================================================================================== f_b,max with the Doppler term
@pytest.mark.parametrize("kind", ["sawtooth", "triangle", "cw", "sfcw"])
def test_fb_max_dominates_every_beat_of_the_record_and_includes_the_doppler_term(kind):
    n, dt = (8000, 2.0e-6) if kind == "sfcw" else (6400, E.DT / 4)
    specs = [C5.MS(C5.CV(0.05, 0.2), 1.0, 1.0), C5.MS(C5.CV(0.12, -0.15), 0.6, 1.0)] if kind == "sfcw" else E.MS_CV
    cfg, r = run(kind, specs, n, dt)
    comps, fbm, dopp, taus, sband = ei.aaf_scene_components(r, SPEC)
    beat = np.abs(np.asarray(r.beat_frequency_hz))
    intr = np.asarray(r.targets.in_transition, dtype=bool)
    ok = ~intr & ~np.asarray(r.uncertain)[None, :] & np.isfinite(beat)
    assert fbm.fb_max_hz >= np.max(beat[ok]) * (1.0 - 1e-12)              # the DERIVED bound dominates the beats of the accepted Stage 5
    # Doppler term: the accepted 2 v f / (c - v) with the SCENE's propagation speed c (the accepted doppler_max_hz hard-codes the speed of light)
    vmax = {"target0": 0.2, "target1": 0.15}
    c = E.C_S
    f_rf = {"sawtooth": 5000.0, "triangle": 5000.0, "cw": 1000.0, "sfcw": 1000.0 + 7 * 500.0}[kind]
    for k, v in vmax.items():
        assert dopp[k] == pytest.approx(2.0 * v * f_rf / (c - v), rel=1e-12)
        f_d_meas = np.max(np.abs(np.asarray(r.doppler_frequency_hz)[int(k[-1])]))
        assert f_d_meas <= dopp[k]
        if kind == "cw":                                                       # constant carrier: the receding exact value is attained
            assert f_d_meas >= dopp[k] * (c - v) / (c + v) * (1.0 - 1e-9)
    assert fbm.doppler_term_hz == pytest.approx(max(dopp.values()), rel=1e-12) and fbm.doppler_term_hz > 0.0
    assert fbm.nyquist_rate_min_hz == pytest.approx(2.0 * fbm.fb_max_hz)


def test_oscillating_target_doppler_bound_uses_the_peak_speed():
    case, cfg, r = E.lab_result(T=15.0, dt=0.025)
    comps, fbm, dopp, taus, sband = ei.aaf_scene_components(r, st6.AAFSpec(fs_hz=4.0, band_of_interest_hz=(0.0, 1.5)))
    tr = case.trajectory
    expect = 2.0 * tr.max_speed * 2.4e9 / (E.C0 - tr.max_speed)             # exact model, the larger (approaching) sign
    assert dopp["target0"] == pytest.approx(expect, rel=1e-12)
    meas = np.max(np.abs(r.doppler_frequency_hz[0]))
    assert meas <= dopp["target0"] and meas >= 0.99 * dopp["target0"] * (E.C0 - tr.max_speed) / (E.C0 + tr.max_speed)     # attained (receding sign)
    assert fbm.fb_max_hz == pytest.approx(expect, rel=1e-12)                 # CW: |f_D|max only
    assert sband is None and any(c.source == "sum_region" for c in comps)


# ==================================================================================== beyond-range bands and transition bands vs Stage 5
@pytest.mark.parametrize("kind", ["sawtooth", "triangle"])
def test_beyond_range_band_contains_the_beat_of_the_far_moving_target(kind):
    cfg, r = run(kind)
    roi = st6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 1500.0), range_of_interest_m=0.6)
    comps, fbm, dopp, taus, sband = ei.aaf_scene_components(r, roi)
    far = comp_by(comps, "target1 beyond")
    assert len(far) == 1 and not comp_by(comps, "target0 beyond")             # only the target beyond the range of interest
    c = far[0]
    beat = np.abs(np.asarray(r.beat_frequency_hz)[1])
    intr = np.asarray(r.targets.in_transition, dtype=bool)[1]
    ok = ~intr & np.isfinite(beat) & ~np.asarray(r.uncertain)
    ramp = ok & (beat > 0.5 * c.f_lo_hz)
    idle = ok & ~ramp                                       # before the first echo ramp arrives (idle of the previous repetition): Doppler only
    assert np.all(beat[idle] <= dopp["target1"]) and ramp.sum() > 1000
    assert np.all(beat[ramp] >= c.f_lo_hz * (1.0 - 1e-12)) and np.all(beat[ramp] <= c.f_hi_hz * (1.0 + 1e-12))
    # the band is not vacuous: its width is of the order of the measured spread plus the declared Doppler allowance
    assert c.f_hi_hz - c.f_lo_hz >= np.ptp(beat[ramp]) and c.f_hi_hz - c.f_lo_hz <= np.ptp(beat[ramp]) + 2.0 * dopp["target1"] + 0.02 * c.f_hi_hz
    if kind == "triangle":
        # up and down ramps have beats -S D + f_D and +S D + f_D: both magnitudes lie in the band (the up-ramp and the down-ramp samples are present)
        w = r.t_s
        assert (np.asarray(r.beat_frequency_hz)[1][ok] > 0).any() and (np.asarray(r.beat_frequency_hz)[1][ok] < 0).any()
    # fb_max with a range of interest covers the in-range target only (DERIVED, not the far one): it must dominate the near target's beat
    assert fbm.fb_max_hz >= np.max(np.abs(np.asarray(r.beat_frequency_hz)[0][~np.asarray(r.targets.in_transition, dtype=bool)[0]])) * (1 - 1e-12)


def test_sawtooth_transition_band_contains_the_in_transition_beats_of_stage5():
    cfg, r = run("sawtooth", n=9000)                        # 9000 x 1.9 us = 17 ms: the ramp reset at T_c = 10 ms is inside
    comps, fbm, dopp, taus, sband = ei.aaf_scene_components(r, SPEC)
    intr = np.asarray(r.targets.in_transition, dtype=bool)
    assert intr.any()
    for i in range(2):
        c = comp_by(comps, f"target{i} transition")[0]
        b = np.abs(np.asarray(r.beat_frequency_hz)[i][intr[i] & np.isfinite(r.beat_frequency_hz[i])])
        assert b.size > 10
        # the accepted 6.5 constructor: idle (2.25 ms) >= |D| so the end-of-ramp transition sweeps [B - S |D|, B]; every Stage 5 in-transition beat
        # of the END-OF-RAMP transition (|f| > B / 2) is inside; the start-of-ramp part [0, S |D|] is in band (not listed)
        hi = b[b > 2000.0]
        assert hi.size > 0 and np.all(hi >= c.f_lo_hz * (1 - 1e-9)) and np.all(hi <= c.f_hi_hz * (1 + 1e-9))
        assert c.duration_s <= 2.2e-3 and c.source == "transition_beat" and c.repetition_s == pytest.approx(12.25e-3)


def test_sfcw_step_transition_band_and_duration_match_the_stage5_in_transition_beats():
    specs = [C5.MS(C5.CV(0.05, 0.2), 1.0, 1.0), C5.MS(C5.CV(0.12, -0.15), 0.6, 1.0)]
    cfg, r = run("sfcw", specs, 9000, 2.0e-6)              # 18 ms > the 16-ms repetition: the wrap step f_7 -> f_0 occurs
    comps, fbm, dopp, taus, sband = ei.aaf_scene_components(r, SPEC)
    df, N = 500.0, 8
    assert sband == (pytest.approx(df), pytest.approx((N - 1) * df))
    intr = np.asarray(r.targets.in_transition, dtype=bool)
    t = np.asarray(r.t_s)
    for i in range(2):
        c = comp_by(comps, f"target{i} step")[0]
        b = np.abs(np.asarray(r.beat_frequency_hz)[i][intr[i] & np.isfinite(r.beat_frequency_hz[i])])
        # the in-transition beat is |f_{s+1} - f_s| (plus the tiny Doppler offset): the single step df and the wrap (N - 1) df both occur
        assert np.all(b >= c.f_lo_hz - 1e-3 * df) and np.all(b <= c.f_hi_hz + 1e-3 * df)
        assert np.any(np.abs(b - df) < dopp[f"target{i}"] + 1e-3 * df) and np.any(np.abs(b - (N - 1) * df) < dopp[f"target{i}"] + 1e-3 * df)
        # duration: the length of a run of in_transition samples equals |D| to one sample
        run_idx = np.flatnonzero(intr[i])
        br = np.flatnonzero(np.diff(run_idx) > 1)
        starts = np.concatenate([[run_idx[0]], run_idx[br + 1]])
        ends = np.concatenate([run_idx[br], [run_idx[-1]]])
        inner = (ends - starts)[1:-1] + 1
        # |D| = tau_rx - tau_lo + tau_i(t) drifts with the motion over the record: the runs lie in [D(t_0), D(t_end)] to one sample
        d_lo, d_hi = (taus[f"target{i}"][0] + E.TAU_RX - E.TAU_LO), (taus[f"target{i}"][1] + E.TAU_RX - E.TAU_LO)
        assert np.all(inner * 2.0e-6 >= d_lo - 2.0 * 2.0e-6) and np.all(inner * 2.0e-6 <= d_hi + 2.0 * 2.0e-6), (inner[:4] * 2e-6, d_lo, d_hi)
        assert c.duration_s == pytest.approx(d_hi, rel=1e-12) and c.repetition_s == pytest.approx(2.0e-3)


# ==================================================================================== the alias table
def test_alias_table_rows_fold_the_bands_like_an_independent_numpy_fold():
    cfg, r = run("sawtooth")
    roi = st6.AAFSpec(fs_hz=1200.0, band_of_interest_hz=(0.0, 500.0), range_of_interest_m=0.6)
    res = ei.aaf_analysis(r, CH, roi)
    assert res.alias_table.fs_hz == 1200.0 and len(res.alias_table.rows) == len(res.components)
    for row, c in zip(res.alias_table.rows, res.components):
        f = np.linspace(c.f_lo_hz, c.f_hi_hz, 4001)
        folded = fold(f, 1200.0)
        iv = row.alias_intervals_hz
        assert np.all([any(a - 1e-9 <= x <= z + 1e-9 for a, z in iv) for x in folded])           # every folded frequency lies in the reported images
        in_band = np.any((folded >= 0.0) & (folded <= 500.0))
        assert row.lands_in_band == bool(in_band) or c.is_burst
        hi = f[f >= 600.0]
        if hi.size and not c.is_burst:
            assert row.aliased_into_band == bool(np.any((fold(hi, 1200.0) <= 500.0)))
        g = cas.chain_response(CH, np.array([c.f_lo_hz])).mag_db[0] if c.is_tone else None
        if g is not None:
            b, a = E.scipy_chain_tf(CH)
            _, h = sps.freqs(b, a, worN=E.TWO_PI * np.array([c.f_lo_hz]))
            assert abs(row.gain_db - 20.0 * math.log10(abs(h[0]))) <= 1e-6 + 1e-9 * abs(row.gain_db)
    # the white-noise fold fraction of the chain: independent quadrature of |H|^2 (scipy)
    b, a = E.scipy_chain_tf(CH)
    f = lambda x: abs(sps.freqs(b, a, worN=[E.TWO_PI * x])[1][0]) ** 2
    tail = spi.quad(f, 600.0, 2.0e5, limit=400)[0] + spi.quad(f, 2.0e5, 1.0e8, limit=400)[0]
    tot = spi.quad(f, 0.0, 600.0, limit=400)[0] + tail
    assert res.fold.fold_fraction == pytest.approx(tail / tot, rel=1e-5)
    assert len(res.not_covered) >= 5 and all(isinstance(s, str) for s in res.not_covered)
    assert res.label == "SYNTHETIC" and res.fb_max.doppler_term_hz > 0.0


def test_leakage_feedthrough_and_sum_rows_use_the_accepted_stage5_fields():
    leak = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 1.0e-9),), feedthrough=(ml.FeedthroughPath("lo", 0.05, 0.2),))
    cfg, r = run("cw", [C5.MS(C5.CV(0.3, 0.2), 1.0, 1.0)], n=2000, dt=E.DT / 2, leakage=leak)
    comps, fbm, dopp, taus, sband = ei.aaf_scene_components(r, SPEC)
    names = [c.name for c in comps]
    assert any(n.startswith("leak0") for n in names) and any(n.startswith("feed0") for n in names) and "sum region" in names
    s = [c for c in comps if c.name == "sum region"][0]
    assert s.f_lo_hz == pytest.approx(2000.0 - dopp["target0"], rel=1e-12) and s.f_hi_hz == pytest.approx(2000.0 + dopp["target0"], rel=1e-12)
    fe = [c for c in comps if c.name.startswith("feed0")][0]
    assert fe.f_lo_hz == fe.f_hi_hz == 1000.0 and fe.amplitude_v == pytest.approx(np.max(np.abs(r.signal.feedthrough_amplitude_v)))


# ==================================================================================== refusals
def test_refusals_name_their_parameter():
    cfg, r = run("cw", [C5.MS(C5.CV(0.3, 0.2), 1.0, 1.0)], n=1000, dt=E.DT / 2)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.aaf_scene_components(r, object())
    assert ex.value.parameter == "aaf"
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.aaf_scene_components(r, st6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 1500.0), include_transition=True))
    assert ex.value.parameter == "aaf"
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.aaf_scene_components(object(), SPEC)
    assert ex.value.parameter == "result"
    cfg_iq, r_iq = run("cw", [C5.MS(C5.CV(0.3, 0.2), 1.0, 1.0)], n=1000, dt=E.DT / 2, iq=C5.IQ_IDEAL)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.aaf_scene_components(r_iq, SPEC)
    assert ex.value.parameter == "architecture"
    # SFCW with |D| >= T_step (target at 1 m: |D| = 2.15 ms > 2 ms): the burst is not derived beyond one dwell
    cfg, r = run("sfcw", E.MS_CV, 2000, 4.0e-6)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.aaf_scene_components(r, SPEC)
    assert ex.value.parameter == "aaf"
    # the accepted 6.5 refusals propagate (band of interest beyond f_s / 2); a nameless one is re-raised WITH a named parameter (review F6)
    cfg, r = run("sawtooth")
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.aaf_analysis(r, CH, st6.AAFSpec(fs_hz=400.0, band_of_interest_hz=(0.0, 1500.0)))
    assert ex.value.parameter == "aaf" and isinstance(ex.value.__cause__, ValueError)


def test_a_nameless_error_of_an_accepted_65_constructor_is_refused_with_the_named_parameter_aaf():
    """Review F6. Scaled sawtooth (T_idle = 2.25 ms, T_c = 10 ms) with a static target at 1.2 m: tau = 2 R / c = 2.4 ms, D = tau + tau_rx - tau_lo =
    2.55 ms > T_idle > 0, the case if_aaf.transition_beat documents as 'not derived' (a bare ValueError in the accepted block). The extension must
    refuse it NAMED, keep the message and chain the cause (never a silent fallback, never a bare ValueError)."""
    cfg, r = run("sawtooth", [C5.MS(C5.STATIC(1.2), 1.0, 1.0)])
    tau = 2.0 * 1.2 / E.C_S
    D = tau + E.TAU_RX - E.TAU_LO
    assert 2.25e-3 < D < 10.0e-3                                                   # 0 < T_idle < |D| < T_c (independent arithmetic)
    for call in (lambda: ei.aaf_scene_components(r, SPEC), lambda: ei.aaf_analysis(r, CH, SPEC)):
        with pytest.raises(ei.ExtIFRefusal) as ex:
            call()
        assert ex.value.parameter == "aaf" and "transition_beat" in str(ex.value) and "not derived" in str(ex.value)
        assert isinstance(ex.value.__cause__, ValueError) and not isinstance(ex.value.__cause__, ei.ExtIFRefusal)
    # the same scene with the transition excluded by the caller is analysed (the refusal is about the transition row only)
    comps, fbm, dopp, taus, sband = ei.aaf_scene_components(r, st6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 1500.0), include_transition=False))
    assert not comp_by(comps, "target0 transition")


def test_the_named_aaf_wrapper_keeps_named_errors_and_other_exceptions_unchanged():
    class Named(ValueError):
        parameter = "x"

    def f_named():
        raise Named("already named")

    def f_other():
        raise KeyError("not a ValueError")

    with pytest.raises(Named):
        ei._named_aaf(f_named)
    with pytest.raises(KeyError):
        ei._named_aaf(f_other)
    assert ei._named_aaf(lambda a, b=2: a + b, 1, b=3) == 4



