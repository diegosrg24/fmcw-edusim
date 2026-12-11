"""E8b-1 - SFCW range processing of the digitalized I/Q record (fmcwsim/dsp_sfcw.py). Independent tests. SYNTHETIC.

Scene (EXAMPLE, see test_ext_e8b_common): f0 = 1 kHz, df = 50 Hz, N = 16 steps, T_step = 40 ms, c = 1000 m/s; cell c/(2 N df) =
0.625 m, unambiguous range 10 m. The Stage 6 route refuses I/Q + SFCW, so the record is the Stage 5 I/Q difference field quantized by
the Stage 7.1 ideal ADC pair (12 bit, Delta = 2^-11 V) and wrapped by dsp_record.from_adc_output.

Oracles (none share code with dsp_sfcw): the Stage 5 output itself (accepted reference) read through an independent test-side dwell
selection (x_ref_v is the PRE-quantization field, used only after the estimate), closed-form z_k = a exp(-j 4 pi f_k R / c + j theta),
direct numpy summation of the IDFT, scipy.signal.windows + scipy.optimize.brentq for the -3 dB widths, dsp_spectrum.two_tone_analysis
(accepted) for the two-target peak structure.

Tolerances. RIGOROUS (DERIVED): the dwell mean of a quantized channel differs from the mean of the unquantized one by <= Delta/2 per
channel, hence |z_k - z_k,ideal| <= EPS_Q = hypot(Delta/2, Delta/2); a windowed average with weights summing to the normalization
changes by <= EPS_Q at EVERY profile bin. Peak position: a uniform perturbation <= EPS_Q of |p| (peak A, quadratic around the peak
|p| ~ A (1 - 2 pi^2 Var_w nu^2), Var_w = variance of the step index under the weights) moves its maximum by at most
nu_s = sqrt(EPS_Q / (pi^2 A Var_w)) cycles/step, i.e. c nu_s / (2 df) in range (valid while nu_s N << 1, asserted).
"""
import dataclasses
import math

import numpy as np
import pytest
import scipy.optimize
import scipy.signal.windows as sw

import test_ext_e8b_common as C
from fmcwsim import dsp_record as R
from fmcwsim import dsp_sfcw as SF
from fmcwsim import dsp_spectrum as SP
from fmcwsim import dsp_window as WIN
from fmcwsim import mixer_delay as md

TS = C.TS
N, T, DF, F0, CS = C.SF_N, C.SF_T, C.SF_DF, C.SF_F0, C.C_S
EPS_Q = C.delta_err()                                  # 3.45e-4 V
PLAN = SF.SfcwPlan.from_waveform(C.SF_W, phase_convention="continuous", settle_s=C.SF_SETTLE, max_range_m=C.SF_RMAX, c_mps=CS)
_CACHE = {}


def rec_of(key, *targets, **kw):
    if key not in _CACHE:
        _CACHE[key] = C.sfcw_record(list(targets), **kw)
    return _CACHE[key]


def rec1(r=3.0):
    return rec_of(("one", r), TS(r))


def weights_of(name, n=N):
    return np.ones(n) if name == "rectangular" else np.asarray(WIN.make_window(name, n))


def var_w(w):
    k = np.arange(w.size)
    m = np.sum(k * w) / np.sum(w)
    return float(np.sum(w * (k - m) ** 2) / np.sum(w))


def peak_shift_bound_m(z_ideal, w, eps=EPS_Q, plan=PLAN, M=16384):
    """RIGOROUS shift bound of the profile maximum under a uniform perturbation <= eps of |p| (see the module docstring): the measured
    maximum x_s satisfies |p_ideal(x_s)| >= |p_ideal|max - 2 eps, so it lies in the super-level set of the IDEAL profile (computed on a
    dense grid, contiguous around its peak, plus one grid step). Returns the largest distance to the ideal peak in metres."""
    z = np.where(np.isfinite(z_ideal), z_ideal, 0.0)
    mag = np.abs(np.fft.fft(z * w, M)[(-np.arange(M)) % M]) / np.sum(w)
    i0 = int(np.argmax(mag))
    thr = mag[i0] - 2.0 * eps
    lo = hi = 0
    while mag[(i0 + hi + 1) % M] >= thr and hi < M // 2:
        hi += 1
    while mag[(i0 - lo - 1) % M] >= thr and lo < M // 2:
        lo += 1
    return plan.c_mps * (max(lo, hi) + 1) / M / (2.0 * plan.df_hz)


def direct_profile(z, used, w, M):
    """Independent direct summation p[m] = sum_k w_k z_k exp(+j 2 pi k m / M) / sum_used w_k (explicit loops over m)."""
    ww = np.where(used, w, 0.0)
    k = np.arange(z.size)
    zz = np.where(used, z, 0.0)
    return np.array([np.sum(ww * zz * np.exp(2j * np.pi * k * m / M)) for m in range(M)]) / np.sum(ww)


def sfcw_amplitude(r):
    """|z| of a single stationary target from the Stage 5 field at a settled instant (the accepted reference)."""
    z = C.sfcw_stage5([TS(r)], t=np.array([0.030])).complex_difference_v
    return float(abs(z[0]))


# ===================================================================================== 1. signed convention (Stage 5)
@pytest.mark.parametrize("r", [1.0, 2.5, 4.0])
def test_signed_convention_phase_slope_across_steps(r):
    """Independent signed test BEFORE any formula: the unwrapped phase of the Stage 5 settled step values has slope -4 pi df R / c per
    step (negative). |increment| = 0.2 pi R < pi for R < 5 m, so np.unwrap is unambiguous. Tolerance 1e-8 rad: phases up to 2 pi f t
    ~ 7e3 rad carry <= 1e-12 rad rounding (eps x phase), margin > 1e3."""
    z = C.ideal_steps(rec_of(("one", r), TS(r)))
    slope = np.polyfit(np.arange(N), np.unwrap(np.angle(z)), 1)[0]
    assert slope < 0.0 and SF.STEP_PHASE_SIGN == -1 and SF.IDFT_SIGN == +1
    assert abs(slope - (-4.0 * math.pi * DF * r / CS)) <= 1e-8


def test_settled_value_closed_form_and_convention_independent():
    """Stage 5 settled z_k = a exp(-j 2 pi f_k tau + j theta_c) for ALL THREE generator conventions (same a, same theta_c to rounding),
    and the second sweep equals the first (stationary): the convention does not enter the settled value (DERIVED, module docstring)."""
    r, tau = 3.0, 6.0e-3
    ref = None
    for model in ("continuous", "coherent", "reset"):
        rec = C.sfcw_record([TS(r)], model=model)
        for sweep in (0, 1):
            z = C.ideal_steps(rec, sweep=sweep)
            fk = F0 + DF * np.arange(N)
            a, th = abs(z[0]), np.angle(z[0] * np.exp(2j * np.pi * fk[0] * tau))
            closed = a * np.exp(-2j * np.pi * fk * tau + 1j * th)
            assert np.max(np.abs(z - closed)) <= 1e-9 * a
            if ref is None:
                ref = z
            assert np.max(np.abs(z - ref)) <= 1e-9 * a
    assert abs(th - (-math.pi / 3.0)) <= 1e-9 or abs(abs(th) - math.pi / 3.0) <= 1e-9   # chain insertion phase pi/3 (EX_CHAIN)


@pytest.mark.parametrize("model", ["continuous", "coherent", "reset"])
def test_cross_dwell_phase_formulas_match_stage5(model):
    """In the first tau of each dwell (echo of the PREVIOUS dwell; sweep wrap included: j = 16, 17) the Stage 5 phase increments
    between consecutive samples equal those of cross_dwell_phase_rad (DERIVED) to 1e-9 rad, and the phase is NOT constant in the dwell
    (increments > 0.05 rad): the dwell phase offset is not removable there."""
    tau = 2.0 * 3.0 / CS
    z = C.sfcw_stage5([TS(3.0)], model=model).complex_difference_v
    t = C.sfcw_t()
    for j in list(range(1, 16)) + [16, 17]:
        k = j % N
        fprev, fcur = F0 + DF * ((j - 1) % N), F0 + DF * k
        u = t - j * T
        sel = np.flatnonzero((u > 1e-6) & (u < tau - 1e-6))
        f = np.array([SF.cross_dwell_phase_rad(model, fprev, fcur, u[i], tau, T, t[i]) for i in sel])
        d1 = np.angle(np.exp(1j * np.diff(np.angle(z[sel]))))
        d2 = np.angle(np.exp(1j * np.diff(f)))
        assert np.max(np.abs(np.angle(np.exp(1j * (d1 - d2))))) <= 1e-9
        assert np.max(np.abs(d2)) > 0.05
    th_settled = np.angle(z[np.flatnonzero((t - 3 * T > 0.013) & (t - 3 * T < T))[0]] * np.exp(2j * np.pi * (F0 + 3 * DF) * tau))
    i0 = np.flatnonzero((t - 3 * T > 1e-6) & (t - 3 * T < tau - 1e-6))[0]
    th_trans = np.angle(z[i0]) - SF.cross_dwell_phase_rad(model, F0 + 2 * DF, F0 + 3 * DF, t[i0] - 3 * T, tau, T, t[i0])
    assert abs(np.angle(np.exp(1j * (th_trans - th_settled)))) <= 1e-9       # the same constant theta_c


def test_cross_dwell_refusals():
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.cross_dwell_phase_rad("bogus", 1.0, 2.0, 0.0, 0.0, 1.0)
    assert e.value.parameter == "convention"
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.cross_dwell_phase_rad("coherent", 1.0, 2.0, 0.0, 0.0, 1.0)
    assert e.value.parameter == "t_abs_s"


# ======================================================================================================= 2. the plan
def test_plan_relations_and_refusals():
    p = PLAN
    assert p.phase_convention == "continuous" and p.n_steps == N
    assert p.unambiguous_range_m == CS / (2 * DF) == 10.0
    assert p.resolution_cell_m == CS / (2 * N * DF) == 0.625
    assert p.synthetic_bandwidth_hz == N * DF == 800.0
    assert p.t_sweep_s == N * T == pytest.approx(0.64, abs=1e-15)
    assert p.coupling_bias_m_per_mps == pytest.approx(T * (F0 + (N - 1) * DF / 2) / DF, rel=1e-15) == pytest.approx(1.1, rel=1e-12)
    assert SF.SfcwPlan(F0, DF, N, T, "vco", 0.013, 6.0, CS).phase_convention == "continuous"
    base = dict(f0_hz=F0, df_hz=DF, n_steps=N, t_step_s=T, phase_convention="reset", settle_s=0.013, max_range_m=6.0, c_mps=CS)
    for bad, par in (({"phase_convention": "bogus"}, "phase_convention"), ({"phase_convention": None}, "phase_convention"),
                     ({"settle_s": 0.0119}, "settle_s"),               # tau_max = 12 ms: the previous dwell still echoes
                     ({"settle_s": 0.0125, "extra_delay_s": 0.001}, "settle_s"),
                     ({"settle_s": 0.03, "tail_guard_s": 0.01}, "settle_s"),
                     ({"max_range_m": 10.0}, "max_range_m"), ({"max_range_m": float("nan")}, "max_range_m"),
                     ({"n_steps": 1}, "n_steps"), ({"n_steps": True}, "n_steps"), ({"df_hz": -1.0}, "df_hz"),
                     ({"f0_hz": 0.0}, "f0_hz"), ({"t_step_s": float("inf")}, "t_step_s"), ({"c_mps": -3.0}, "c_mps"),
                     ({"tail_guard_s": -1.0}, "tail_guard_s"), ({"extra_delay_s": -1e-3}, "extra_delay_s"),
                     ({"min_samples_per_dwell": 0}, "min_samples_per_dwell"), ({"t_origin_s": float("nan")}, "t_origin_s")):
        with pytest.raises(SF.SfcwRefusal) as e:
            SF.SfcwPlan(**{**base, **bad})
        assert e.value.parameter == par, (bad, e.value.parameter)
    # a settle of exactly tau_max is accepted (the boundary of the rule), one ulp-scale below is not
    SF.SfcwPlan(**{**base, "settle_s": 2 * 6.0 / CS})
    with pytest.raises(SF.SfcwRefusal):
        SF.SfcwPlan(**{**base, "settle_s": 2 * 6.0 / CS - 1e-6})
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.SfcwPlan.from_waveform(object(), phase_convention="reset", settle_s=0.0, max_range_m=1.0)
    assert e.value.parameter == "waveform"
    msg = None
    try:
        SF.SfcwPlan(**{**base, "settle_s": 0.005})
    except SF.SfcwRefusal as ex:
        msg = str(ex)
    assert "reset" in msg and "NOT removable" in msg          # the refusal states why, with the declared convention's transition


# ============================================================================================ 3. selection and step vector
def test_step_vector_matches_independent_selection():
    rec = rec1(3.0)
    sv = SF.extract_step_vector(rec, PLAN)
    ref = C.ideal_steps(rec)
    assert sv.used.all() and sv.sweep_number == 0 and sv.combine == "first_complete" and sv.is_iq
    assert np.max(np.abs(sv.z - ref)) <= EPS_Q                              # RIGOROUS bound of the dwell means
    sel = sv.selection
    assert sel.n_dwells == 2 * N and sel.n_used == 2 * N and sel.n_excluded == 0
    assert sel.counts["used"] == 32 and sel.samples_per_dwell_min == sel.samples_per_dwell_max == 27   # u = 13.5 .. 39.5 ms
    assert sel.n_boundary_samples == 0 and tuple(sel.sweep_numbers) == (0, 1)
    assert sv.scatter_floor_v == pytest.approx(math.sqrt(2.0 * C.SF_ADC.step_v ** 2 / 12.0), rel=1e-15)
    assert not sv.scatter_exceeds_floor
    assert np.max(sv.scatter) <= C.delta_err() + 1e-12                       # a settled dwell scatters only by quantization
    assert not sv.z.flags.writeable and not sv.used.flags.writeable


def test_second_sweep_and_mean_over_sweeps():
    rec = rec1(3.0)
    a = SF.extract_step_vector(rec, PLAN, combine="sweep_index", sweep_index=1)
    b = SF.extract_step_vector(rec, PLAN, combine="sweep_index", sweep_index=0)
    assert a.sweep_number == 1
    assert np.max(np.abs(a.z - C.ideal_steps(rec, sweep=1))) <= EPS_Q
    assert np.max(np.abs(a.z - b.z)) <= 2 * EPS_Q                            # stationary scene: identical up to quantization
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.extract_step_vector(rec, PLAN, combine="mean")
    assert e.value.parameter == "assume_stationary"
    m = SF.extract_step_vector(rec, PLAN, combine="mean", assume_stationary=True)
    assert np.all(m.n_rows == 2) and np.max(np.abs(m.z - 0.5 * (C.ideal_steps(rec, sweep=0) + C.ideal_steps(rec, sweep=1)))) <= EPS_Q
    for kw, par in (({"combine": "sweep_index"}, "sweep_index"), ({"combine": "sweep_index", "sweep_index": 5}, "sweep_index"),
                    ({"combine": "first_complete", "sweep_index": 1}, "sweep_index"), ({"combine": "bogus"}, "combine"),
                    ({"iq_policy": "bogus"}, "iq_policy"), ({"combine": "sweep_index", "sweep_index": 1.5}, "sweep_index")):
        with pytest.raises(SF.SfcwRefusal) as e:
            SF.extract_step_vector(rec, PLAN, **kw)
        assert e.value.parameter == par


def test_gapped_and_partial_dwells_are_counted_never_filled():
    full = rec1(3.0)
    short = rec_of(("short", 400), TS(3.0), n=400)               # 0.4 s: dwells 0 .. 9 whole, dwell 10 has no sample
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.range_profile(short, PLAN)
    assert e.value.parameter == "steps"
    sv = SF.extract_step_vector(short, PLAN, allow_gapped=True)
    assert sv.used.sum() == 10 and not sv.used[10:].any()
    assert np.all(np.isnan(sv.z[10:])) and np.all(np.abs(sv.z[:10] - C.ideal_steps(short)[:10]) <= EPS_Q)
    assert sv.selection.counts["used"] == 10 and sv.selection.counts["not_covered"] == 6
    part = rec_of(("short", 410), TS(3.0), n=410)                 # ends inside dwell 10's window: partial coverage
    sv2 = SF.extract_step_vector(part, PLAN, allow_gapped=True)
    assert sv2.selection.counts["partial_coverage"] == 1 and sv2.selection.counts["used"] == 10 and sv2.selection.counts["not_covered"] == 5
    p = SF.range_profile(short, PLAN, allow_gapped=True, window="rectangular", n_fft=64)
    assert p.is_gapped and p.n_steps_used == 10 and np.all(p.weights[10:] == 0.0)
    ideal = np.where(np.arange(N) < 10, C.ideal_steps(short), 0.0)
    ref = direct_profile(np.nan_to_num(ideal), np.arange(N) < 10, np.ones(N), 64)
    assert np.max(np.abs(p.profile - ref)) <= EPS_Q                      # exactly the gapped aperture: the missing steps are not interpolated
    assert any("GAPPED" in c for c in p.conditions) and any("excluded" in r for r in p.reasons_not_certified)
    assert p.resolution_cell_m == PLAN.resolution_cell_m          # nominal cell; the gapped width is the -3 dB width, reported separately
    assert p.mainlobe_width_3db_m > SF.range_profile(full, PLAN, window="rectangular").mainlobe_width_3db_m   # fewer steps -> wider


def test_warm_up_and_saturation_exclusion():
    rec = rec1(3.0)
    st = dataclasses.replace(rec.input_status, n_warm_up=100)         # 100 leading samples declared warm-up (2.5 dwells)
    wr = dataclasses.replace(rec, input_status=st)
    sv = SF.extract_step_vector(wr, PLAN, combine="first_complete")   # sweep 0 has warm-up dwells; sweep 1 is complete
    assert sv.sweep_number == 1 and sv.used.all()
    assert sv.selection.counts["warm_up"] == 3                        # dwells 0, 1 (window 53..80) and 2 (window 93..120 contains sample 93 < 100)
    assert sv.selection.n_warm_up_applied == 100 and "first n_warm_up samples" in sv.selection.warm_up_assumption
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.extract_step_vector(wr, PLAN, combine="sweep_index", sweep_index=0)
    assert e.value.parameter == "steps"
    unknown = dataclasses.replace(rec, input_status=dataclasses.replace(rec.input_status, n_warm_up=None))
    s2 = SF.extract_step_vector(unknown, PLAN)
    assert s2.selection.n_warm_up_applied is None and "UNKNOWN" in s2.selection.warm_up_assumption and not s2.input_certified
    # saturation: V_ref = 0.5 V < the 0.669 V amplitude -> the dwells whose I or Q exceeds the range hold saturated samples
    from fmcwsim import adc
    sat = C.sfcw_record([TS(3.0)], adc_cfg=adc.ADCConfig(12, 0.5))
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.extract_step_vector(sat, PLAN)
    assert e.value.parameter == "steps"
    sv3 = SF.extract_step_vector(sat, PLAN, allow_gapped=True)
    ns = sv3.selection.counts["saturated"]
    assert 0 < ns < 2 * N and sv3.selection.counts["used"] + ns == 2 * N
    flagged = sat.saturated["i"] | sat.saturated["q"]
    expect_used = np.array([not np.any(flagged[(sat.t_s >= k * T + C.SF_SETTLE) & (sat.t_s < (k + 1) * T)]) for k in range(N)])
    assert 0 < expect_used.sum() < N and np.array_equal(sv3.used, expect_used)      # independent per-dwell rule
    assert np.all(np.isnan(sv3.z[~sv3.used])) and not sv3.input_certified


def test_blind_to_ground_truth_and_input_types():
    rec = rec1(3.0)
    p0 = SF.range_profile(rec, PLAN, window="hann", n_fft=64)
    alt = dataclasses.replace(rec, x_ref_v={k: np.zeros_like(v) + 7.0 for k, v in rec.x_ref_v.items()})   # ground truth altered
    none = R.from_arrays(rec.samples, rec.fs, float(rec.t_s[0]))                                          # ground truth absent
    for other in (alt, none):
        p1 = SF.range_profile(other, PLAN, window="hann", n_fft=64)
        assert np.array_equal(p0.profile, p1.profile) and np.array_equal(p0.range_axis_m, p1.range_axis_m)
    for bad in (rec.samples, {"samples": 1}, None, C.sfcw_stage5([TS(3.0)])):
        with pytest.raises(SF.SfcwRefusal) as e:
            SF.range_profile(bad, PLAN)
        assert e.value.parameter == "record"
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.range_profile(rec, "plan")
    assert e.value.parameter == "plan"


# ================================================================================================ 4. the range profile
@pytest.mark.parametrize("window", ["rectangular", "hann", "hamming", "blackman"])
def test_profile_matches_direct_idft_of_ideal_steps(window):
    """|p_module - p_direct(ideal z_k)| <= EPS_Q at EVERY bin (rigorous: weights are nonnegative and normalised to sum 1)."""
    rec = rec1(3.0)
    M = 128
    p = SF.range_profile(rec, PLAN, window=window, n_fft=M)
    w = weights_of(window)
    ref = direct_profile(C.ideal_steps(rec), np.ones(N, bool), w, M)
    assert np.max(np.abs(p.profile - ref)) <= EPS_Q
    assert p.n_fft == M and p.zero_padding_factor == M / N and p.zero_padding_improves_resolution is False
    assert np.allclose(p.range_axis_m, CS * np.arange(M) / (2 * M * DF), rtol=1e-15, atol=0)
    assert p.bin_spacing_m == CS / (2 * M * DF)
    assert p.sum_weights == pytest.approx(float(np.sum(w)), rel=1e-15)


def test_single_target_peak_range_and_amplitude():
    r = 3.0
    a = sfcw_amplitude(r)
    zi = C.ideal_steps(rec1(r))
    for window in ("rectangular", "hann"):
        p = SF.range_profile(rec1(r), PLAN, window=window, n_fft=256)
        pk = SF.profile_peaks(p)
        assert pk[0].range_m == pytest.approx(r, abs=peak_shift_bound_m(zi, weights_of(window)))
        assert abs(pk[0].amplitude_v - a) <= EPS_Q
        assert abs(pk[0].range_m - r) < 1e-4                                 # observed: the bound is far from tight
        assert not pk[0].ghost_candidate and pk[0].magnitude_db_re_max == 0.0
    # sign convention: the peak sits at +R, NOT at the mirror c/(2 df) - R (the IDFT sign is +1)
    assert abs(pk[0].range_m - (PLAN.unambiguous_range_m - r)) > 3.5


def test_profile_peak_detection_options_and_refusals():
    p = SF.range_profile(rec1(3.0), PLAN, window="rectangular", n_fft=256)
    coarse = SF.profile_peaks(p, refine=False)
    assert coarse[0].range_m == p.range_axis_m[coarse[0].bin_index] and coarse[0].bin_index == int(np.argmax(np.abs(p.profile)))
    assert len(SF.profile_peaks(p, max_peaks=2)) == 2
    assert len(SF.profile_peaks(p, threshold_db=-6.0)) == 1                      # sidelobes (-13 dB) are below the threshold
    assert SF.profile_peaks(p, threshold_db=-40.0)[0].range_m == SF.profile_peaks(p)[0].range_m
    for kw, par in (({"threshold_db": 3.0}, "threshold_db"), ({"max_peaks": 0}, "max_peaks"), ({"max_peaks": True}, "max_peaks")):
        with pytest.raises(SF.SfcwRefusal) as e:
            SF.profile_peaks(p, **kw)
        assert e.value.parameter == par
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.profile_peaks(np.zeros(4))
    assert e.value.parameter == "profile"
    for kw, par in (({"window": "bogus"}, "window"), ({"n_fft": 8}, "n_fft"), ({"n_fft": 20.5}, "n_fft")):
        with pytest.raises(SF.SfcwRefusal) as e:
            SF.range_profile(rec1(3.0), PLAN, **kw)
        assert e.value.parameter == par
    small = SF.SfcwPlan(F0, DF, 4, T, "reset", 0.013, 6.0, CS)
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.range_profile(rec1(3.0), small, window="hann", combine="sweep_index", sweep_index=0, allow_gapped=True)
    assert e.value.parameter == "window"


def _brentq_width(w, cell_m):
    """Independent -3 dB width of |W(nu)|/W(0) (nu cycles per step) -> metres: 2 nu_3dB * c/(2 df)."""
    k = np.arange(w.size)
    f = lambda nu: abs(np.sum(w * np.exp(-2j * np.pi * nu * k))) / np.sum(w) - 1.0 / math.sqrt(2.0)
    nu3 = scipy.optimize.brentq(f, 1e-6, 1.0 / w.size, xtol=1e-15)
    return 2.0 * nu3 * CS / (2.0 * DF)


@pytest.mark.parametrize("window,ref", [("rectangular", np.ones(N)), ("hann", sw.hann(N, sym=False)),
                                         ("hamming", sw.hamming(N, sym=False))])
def test_resolution_quantities_and_zero_padding(window, ref):
    """Cell c/(2 N df) is the spacing of the unpadded profile; the -3 dB width is window dependent (scipy window + brentq oracle, 1e-9 rel)
    and does NOT change with zero padding; the bin spacing is only a grid. A fine-grid measurement of the half-power width of the
    profile of ideal z_k (linear interpolation, EMPIRICAL 1e-3 relative) agrees."""
    rec = rec1(3.0)
    p16 = SF.range_profile(rec, PLAN, window=window)
    p512 = SF.range_profile(rec, PLAN, window=window, n_fft=512)
    expected = _brentq_width(ref, PLAN.resolution_cell_m)
    assert p16.mainlobe_width_3db_m == pytest.approx(expected, rel=1e-9)
    assert p512.mainlobe_width_3db_m == p16.mainlobe_width_3db_m                  # zero padding does not narrow the lobe
    assert p16.resolution_cell_m == p512.resolution_cell_m == CS / (2 * N * DF)
    assert p512.bin_spacing_m == p16.bin_spacing_m / 32
    assert p16.enbw_cells == pytest.approx(N * np.sum(ref ** 2) / np.sum(ref) ** 2, rel=1e-12)
    # EMPIRICAL measurement on the fine profile of an ideal single line: half-power width by linear interpolation
    M = 8192
    z = np.exp(-2j * np.pi * np.arange(N) * 0.3)                                  # ideal line, nu = 0.3 -> R = c nu / (2 df) * ... unit amplitude
    prof = np.abs(np.fft.fft(z * ref, M)[(-np.arange(M)) % M]) / np.sum(ref)
    i0 = int(np.argmax(prof))
    thr = 1.0 / math.sqrt(2.0)
    j = i0
    while prof[(j + 1) % M] >= thr:
        j += 1
    x_hi = j + (prof[j % M] - thr) / (prof[j % M] - prof[(j + 1) % M])
    i = i0
    while prof[(i - 1) % M] >= thr:
        i -= 1
    x_lo = i - (prof[i % M] - thr) / (prof[i % M] - prof[(i - 1) % M])
    width_m = (x_hi - x_lo) * CS / (2 * M * DF)
    assert width_m == pytest.approx(expected, rel=1e-3)


def test_unambiguous_range_fold_and_window_before_padding():
    """A target beyond c/(2 df) = 10 m folds: at R = 12 m the peak is at 2 m. The plan (max_range 9.9 m, settle 25 ms >= 19.8 ms, so the
    dwell value stays constant for the 24 ms round trip) is valid; the unambiguous range is the property of df, not of the processing."""
    plan = SF.SfcwPlan(F0, DF, N, T, "coherent", 0.025, 9.9, CS)
    rec = rec_of(("far", 12.0), TS(12.0))
    p = SF.range_profile(rec, plan, window="rectangular", n_fft=256)
    pk = SF.profile_peaks(p)[0]
    zi = C.ideal_steps(rec, settle=0.025)
    assert pk.range_m == pytest.approx(2.0, abs=peak_shift_bound_m(zi, np.ones(N), plan=plan))
    assert p.unambiguous_range_m == 10.0 and p.range_axis_m[-1] < 10.0
    assert p.signed_range_axis_m[0] == 0.0 and p.signed_range_axis_m[-1] < 0.0                       # periodic: upper half is negative range
    # windowing happens at length N BEFORE padding: the padded profile of Hann equals the padded DFT of (w z), not of a longer window
    ph = SF.range_profile(rec1(3.0), PLAN, window="hann", n_fft=64)
    zk = C.ideal_steps(rec1(3.0))
    ref = direct_profile(zk, np.ones(N, bool), sw.hann(N, sym=False), 64)
    assert np.max(np.abs(ph.profile - ref)) <= EPS_Q


# =============================================================================================== 5. real channel
def test_real_channel_refused_by_default_and_mirror_policy():
    real = rec_of(("real", 3.0), TS(3.0), iq=None)
    assert not real.is_iq
    for fn in (SF.range_profile, SF.extract_step_vector):
        with pytest.raises(SF.SfcwRefusal) as e:
            fn(real, PLAN)
        assert e.value.parameter == "record"
    p = SF.range_profile(real, PLAN, window="rectangular", n_fft=256, iq_policy="real_mirror")
    M = 256
    assert np.max(np.abs(p.profile[(-np.arange(M)) % M] - np.conj(p.profile))) <= 1e-12          # conjugate symmetry (exact for real z_k)
    assert p.ghost_free_range_m == PLAN.unambiguous_range_m / 2 == 5.0 and any("REAL record" in c for c in p.conditions)
    # oracle: the IDEAL real step vector Re z_k through the direct IDFT; the module (one real channel, error <= Delta/2 <= EPS_Q) agrees at
    # every bin to EPS_Q (RIGOROUS). The two lines have A / 2 each, shifted by their mutual leakage (a ~3 % interference at 2 nu N ~ 10 bins)
    ideal = np.real(C.ideal_steps(real))
    pref = direct_profile(ideal.astype(complex), np.ones(N, bool), np.ones(N), M)
    assert np.max(np.abs(p.profile - pref)) <= EPS_Q
    pk = SF.profile_peaks(p)
    a_half = 0.5 * sfcw_amplitude(3.0)
    rs = sorted(q.range_m for q in pk[:2])
    assert rs == pytest.approx([3.0, 7.0], abs=0.02)             # EMPIRICAL 0.02 m: the interference bias observed is 0.006 m
    assert [q.ghost_candidate for q in sorted(pk[:2], key=lambda q: q.range_m)] == [False, True]
    assert abs(pk[0].amplitude_v - a_half) <= 0.04 * a_half      # EMPIRICAL 4 %: the leakage of the mirror line into the peak is ~3 %
    # the ambiguity itself: a target at 7 m (beyond c/(4 df)) gives the same pair of lines {3 m, 7 m}
    plan2 = SF.SfcwPlan(F0, DF, N, T, "reset", 0.025, 9.0, CS)
    r7 = rec_of(("real", 7.0), TS(7.0), iq=None)
    q7 = SF.profile_peaks(SF.range_profile(r7, plan2, window="rectangular", n_fft=256, iq_policy="real_mirror"))
    r3 = SF.profile_peaks(SF.range_profile(real, plan2, window="rectangular", n_fft=256, iq_policy="real_mirror"))
    assert sorted(q.range_m for q in q7[:2]) == pytest.approx(sorted(q.range_m for q in r3[:2]), abs=0.05)   # EMPIRICAL 0.05 m


# ===================================================================================== 6. range-Doppler coupling (Stage 5)
def _peak_of(z, w, M=4096):
    """Independent dense IDFT peak of a step vector (direct summation on a fine grid then parabolic refinement)."""
    k = np.arange(z.size)
    nu = np.arange(M) / M
    mag = np.abs(np.exp(2j * np.pi * np.outer(nu, k)) @ (w * z)) / np.sum(w)
    i = int(np.argmax(mag))
    y0, y1, y2 = mag[i - 1], mag[i], mag[(i + 1) % M]
    off = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return (i + off) / M, float(y1)


@pytest.mark.parametrize("v", [0.5, -0.5])
def test_range_doppler_coupling_against_stage5(v):
    """A moving target (Stage 5 exact moving model, I/Q) is displaced by +v T (f0 + k_w df)/df from the range at the centroid instant.
    Step 1: module peak (from the 16-bit record) vs the independent peak of the ideal z_k: only quantization (curvature bound).
    Step 2: that ideal peak vs the first-order formula: budget = scale c/(c+v) (exact delay 2R/(c+v), DERIVED) + amplitude-taper
    shift 2 |v| T |dlnA/dk| Var_w (a_k ~ 1/R(t)^2 changes the centroid; dlnA/dk measured from the ideal |z_k|) + 2 x the step-1 bound.
    The bias itself (0.56 m) is far above the budget, so a wrong sign / f_c / T_step is detected."""
    from fmcwsim import adc
    R0 = 3.0
    rec = C.sfcw_record([TS(R0, v)], adc_cfg=adc.ADCConfig(16, 1.0))
    eps = C.delta_err(adc.ADCConfig(16, 1.0))
    for window in ("rectangular", "hann"):
        w = weights_of(window)
        p = SF.range_profile(rec, PLAN, window=window, n_fft=512)
        pk = SF.profile_peaks(p)[0]
        zi = C.ideal_steps(rec)
        nu, amp = _peak_of(zi, w)
        r_ideal = CS * nu / (2 * DF)
        b1 = peak_shift_bound_m(zi, w, eps=eps)
        assert abs(pk.range_m - r_ideal) <= b1
        # first-order prediction
        kw = p.weight_centroid_step
        assert kw == pytest.approx(float(np.sum(np.arange(N) * w) / np.sum(w)), rel=1e-12)
        t_c = SF.reference_time_s(PLAN, 0, kw)
        r_tc = R0 + v * t_c
        bias = SF.range_doppler_coupling_bias_m(v, PLAN, kw)
        assert bias == pytest.approx(v * T * (F0 + kw * DF) / DF, rel=1e-14) and p.coupling_bias_m_per_mps * v == pytest.approx(bias, rel=1e-12)
        pred = r_tc + bias
        slope_lna = np.polyfit(np.arange(N), np.log(np.abs(zi)), 1)[0]
        taper = 2.0 * abs(v) * T * abs(slope_lna) * var_w(w)
        budget = abs(v) / CS * abs(pred) + taper + 2 * b1
        assert abs(r_ideal - pred) <= budget, (window, r_ideal, pred, budget)
        assert abs(bias) > 20 * budget                       # the effect under test dominates the neglected terms
        assert np.sign(pk.range_m - r_tc) == np.sign(v)      # receding (v > 0) appears FARTHER than its range at t_c
    assert SF.defocus_edge_phase_rad(v, PLAN) == pytest.approx(4 * math.pi * DF * abs(v) * T * (N / 2) ** 2 / CS, rel=1e-14)
    assert SF.defocus_edge_phase_rad(0.0, PLAN) == 0.0


def test_coupling_helpers_arithmetic_and_refusals():
    assert SF.range_doppler_coupling_bias_m(2.0, PLAN) == pytest.approx(2.0 * 1.1, rel=1e-12)
    assert SF.range_doppler_coupling_bias_m(-1.0, PLAN) == pytest.approx(-1.1, rel=1e-12)
    assert SF.range_doppler_coupling_bias_m(0.0, PLAN) == 0.0
    # distortion criterion |f_D| N T < 1/4 (lit_b, MODEL): v_lim = c / (8 f_c N T) = 1000 / (8 x 1375 x 0.64)
    assert PLAN.velocity_limit_mps == pytest.approx(1000.0 / (8 * 1375.0 * 0.64), rel=1e-12)
    assert SF.doppler_distortion_ratio(PLAN.velocity_limit_mps, PLAN) == pytest.approx(0.25, rel=1e-12)
    assert SF.doppler_distortion_ratio(-0.5, PLAN) == pytest.approx(2 * 0.5 * 1375.0 / 1000.0 * 0.64, rel=1e-12)
    assert SF.doppler_distortion_ratio(-0.5, PLAN) > 0.25
    assert SF.doppler_distortion_ratio(0.0, PLAN) == 0.0
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.doppler_distortion_ratio(None, PLAN)
    assert e.value.parameter == "velocity_mps"
    assert any("m/s, i.e. |f_D| N T_step < 1/4" in c for c in SF.range_profile(rec1(3.0), PLAN).conditions)
    assert SF.reference_time_s(PLAN) == pytest.approx(7.5 * T + (0.013 + T) / 2, rel=1e-14)
    assert SF.reference_time_s(PLAN, 2) - SF.reference_time_s(PLAN, 0) == pytest.approx(2 * N * T, rel=1e-12)
    for fn, arg in ((SF.range_doppler_coupling_bias_m, "x"), (SF.defocus_edge_phase_rad, None)):
        with pytest.raises(SF.SfcwRefusal) as e:
            fn(arg, PLAN)
        assert e.value.parameter == "velocity_mps"
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.range_doppler_coupling_bias_m(1.0, "plan")
    assert e.value.parameter == "plan"
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.reference_time_s(PLAN, 1.5)
    assert e.value.parameter == "sweep_index"


# ================================================================================================= 7. multiple targets
def _two_target_case(r1, r2):
    from fmcwsim import adc
    rec = rec_of(("two", r1, r2), TS(r1), TS(r2), adc_cfg=adc.ADCConfig(13, 2.0))     # |z1 + z2| up to 1.3 V: V_ref = 2 V, same Delta
    z1 = C.ideal_steps(rec_of(("one", r1), TS(r1)))
    z2 = C.ideal_steps(rec_of(("one", r2), TS(r2)))
    assert np.max(np.abs(C.ideal_steps(rec) - (z1 + z2))) <= 1e-9              # superposition in Stage 5 (linear scene, ideal field)
    # relative phase at the aperture centre k_c = 7.5 (linear interpolation of the unwrapped relative phase of the two lines)
    rel = np.unwrap(np.angle(z2 * np.conj(z1)))
    phi_c = 0.5 * (rel[7] + rel[8])
    ratio = abs(z2[0]) / abs(z1[0])
    nu1, nu2 = 2 * DF * r1 / CS, 2 * DF * r2 / CS
    return rec, nu1, nu2, phi_c, ratio


@pytest.mark.parametrize("r1,r2,expect", [(3.0, 4.5, 2), (3.0, 3.3636, 1), (3.0, 3.2, 2), (3.0, 3.625, 2)])   # in phase / opposite phase / quadrature-like
def test_two_targets_peak_structure_vs_two_tone_oracle(r1, r2, expect):
    """Number and positions of the profile maxima against dsp_spectrum.two_tone_analysis (accepted two-tone oracle, closed-form
    Dirichlet kernel; tones of the conjugate sequence, relative phase referenced to the aperture centre, amplitude ratio from the
    single-target Stage 5 fields). Rectangular window, threshold 0.5 of the highest peak = the oracle's min_peak_ratio. Positions agree
    to 0.03 bin of 1/N (EMPIRICAL: oracle grid 1/256 bin with parabolic refinement + ~3e-4 V quantization)."""
    rec, nu1, nu2, phi_c, ratio = _two_target_case(r1, r2)
    delta = (nu2 - nu1) * N
    orc = SP.two_tone_analysis(delta, -phi_c, N, amp_ratio=ratio, window=None, min_peak_ratio=0.5, span_bins=3.0)
    M = 512
    p = SF.range_profile(rec, PLAN, window="rectangular", n_fft=M)
    thr_db = 20.0 * math.log10(0.5) + 1e-9
    pk = SF.profile_peaks(p, threshold_db=thr_db, refine=True)
    if expect is not None:
        assert orc.n_maxima == expect
    assert len(pk) == orc.n_maxima
    mid = 0.5 * (nu1 + nu2) * N
    pos = sorted(PLAN.df_hz * 2 * q.range_m / CS * N - mid for q in pk)
    assert pos == pytest.approx(sorted(orc.maxima_bins), abs=0.03)


def test_two_targets_hann_merges_what_rectangular_resolves():
    """Window trade-off on the same scene (R = 3, 4.5): rectangular resolves (2 peaks above -6 dB), Hann (wider lobe) does not."""
    rec, *_ = _two_target_case(3.0, 4.5)
    rect = SF.profile_peaks(SF.range_profile(rec, PLAN, window="rectangular", n_fft=512), threshold_db=-6.0)
    hann = SF.profile_peaks(SF.range_profile(rec, PLAN, window="hann", n_fft=512), threshold_db=-6.0)
    assert len(rect) == 2 and len(hann) == 1
    assert 3.0 - 0.1 < sorted(q.range_m for q in rect)[0] < 3.0 + 0.1


# ======================================================================================= 8. delays and IF settling
def test_receiver_delay_range_offset_and_declared_extra_delay():
    """A net receiver delay tau_rx - tau_lo shifts every target by c (tau_rx - tau_lo) / 2 (range offset, not removable by the processor)
    and lengthens the transition: with tau_rx = 6 ms the round trip 12 ms + 6 ms exceeds the 13 ms settle, so the plan MUST declare
    extra_delay_s (refused otherwise) and use a longer settle."""
    delays = md.DelayConfig(0.006, 0.0)
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.SfcwPlan(F0, DF, N, T, "continuous", 0.013, 6.0, CS, extra_delay_s=0.006)
    assert e.value.parameter == "settle_s"
    plan = SF.SfcwPlan(F0, DF, N, T, "continuous", 0.019, 6.0, CS, extra_delay_s=0.006)
    rec = rec_of(("delay", 6.0), TS(6.0), delays=delays)
    z = SF.extract_step_vector(rec, plan).z
    ref = C.ideal_steps(rec, settle=0.019)
    assert np.max(np.abs(z - ref)) <= EPS_Q
    pk = SF.profile_peaks(SF.range_profile(rec, plan, window="rectangular", n_fft=256))[0]
    zref = ref
    assert pk.range_m == pytest.approx(6.0 + CS * 0.006 / 2.0, abs=peak_shift_bound_m(zref, np.ones(N)))
    # an undeclared delay contaminates the window: the plan (settle 13 ms) sees transition samples, the dwell scatter exposes it
    bad = SF.extract_step_vector(rec, PLAN)
    assert bad.scatter_exceeds_floor and np.max(bad.scatter) > 10 * np.max(SF.extract_step_vector(rec, plan).scatter)


def test_if_filter_transient_needs_the_declared_settle():
    """A one-pole low-pass (a = exp(-Ts/tau_f), tau_f = 2 ms, Ts = 1 ms: an independent digital stand-in for an IF filter, applied with
    scipy.signal.lfilter to the unquantized Stage 5 field; NOT a Stage 6 block, which has no I/Q + SFCW route) smears each dwell start.
    After the mixer transition (tau = 6 ms) the output error is <= 2 A a^m (m = samples since the transition ended; the step of the
    input is at most 2 A): with settle = 25 ms (m >= 19) the dwell means equal the ideal ones to EPS_Q + 2 A a^19 (DERIVED); with the
    13 ms settle (m = 7) the error is far larger, which the dwell scatter indicator exposes."""
    import scipy.signal
    z = C.xref(rec1(3.0))
    a = math.exp(-1.0e-3 / 2.0e-3)
    y = scipy.signal.lfilter([1.0 - a], [1.0, -a], z)
    rec = R.from_arrays(y, C.SF_FS, C.SF_T0)
    amp = sfcw_amplitude(3.0)
    good_plan = SF.SfcwPlan(F0, DF, N, T, "continuous", 0.025, 6.0, CS)
    sv = SF.extract_step_vector(rec, good_plan)
    ref = C.ideal_steps(rec1(3.0), settle=0.025)
    assert np.max(np.abs(sv.z - ref)) <= 2 * amp * a ** 19
    bad = SF.extract_step_vector(rec, PLAN)
    assert np.max(np.abs(bad.z - C.ideal_steps(rec1(3.0)))) > 10 * 2 * amp * a ** 19
    assert np.max(bad.scatter) > 10 * np.max(sv.scatter)
    # (no floor: plain arrays carry no Delta) -> the indicator is not evaluated, the scatter values are the evidence
    assert sv.scatter_floor_v is None and not sv.scatter_exceeds_floor and not sv.input_certified
    p = SF.range_profile(rec, good_plan, window="rectangular", n_fft=256)
    assert SF.profile_peaks(p)[0].range_m == pytest.approx(3.0, abs=peak_shift_bound_m(ref, np.ones(N), eps=2 * amp * a ** 19 + 1e-12))


# ==================================================================================== 9. result objects and status
def test_result_contract_and_status_carried():
    rec = rec1(3.0)
    p = SF.range_profile(rec, PLAN, window="hann", n_fft=64)
    assert p.label == "SYNTHETIC" and "SFCW" in p.scope and p.validity_note and set(SF.UNITS) >= {"profile", "range_axis_m"}
    for f in ("profile", "range_axis_m", "signed_range_axis_m", "weights"):
        assert not getattr(p, f).flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.n_fft = 3
    assert p.input_status is rec.input_status and p.input_certified is rec.input_certified is False
    assert p.reasons_not_certified == tuple(rec.input_status.reasons_not_certified)
    assert set(p.units) >= set(p.kinds) - {"selection", "peak_range_m", "peak_amplitude_v"}
    assert p.kinds["profile"] == "estimate" and p.kinds["resolution_cell_m"] == "parameter" and p.kinds["coupling_bias_m_per_mps"] == "model_prediction"
    assert p.conventions["convention"].startswith("'continuous'")
    assert p.step_vector.selection.policy and "never filled" in p.step_vector.selection.policy
    assert np.array_equal(p.magnitude, np.abs(p.profile))
    assert any("convention-independent" in c for c in p.conditions) and any("stationary" in c for c in p.conditions)
    pk = SF.profile_peaks(p)[0]
    assert pk.label == "SYNTHETIC" and pk.range_m > 0
    # every convention reads the same record identically (the declared convention does not enter the settled value)
    prof = {c: SF.range_profile(rec, SF.SfcwPlan(F0, DF, N, T, c, 0.013, 6.0, CS), window="hann", n_fft=64).profile for c in SF.PHASE_CONVENTIONS}
    assert np.array_equal(prof["continuous"], prof["coherent"]) and np.array_equal(prof["coherent"], prof["reset"])


# ============================================================================== 10. FIX PASS (review of E8b: F1, F2, F4)
# F1 / F2: the settled window of the chain starts at max(2 R_max/c + tau_rx, tau_lo) (DERIVED: the echo at the mixer at dwell-local time
# u left the transmitter at u - tau - tau_rx; the LO is the transmitter delayed by tau_lo; both are of the present dwell iff u exceeds both
# delays), NOT at 2 R_max/c + |tau_rx - tau_lo| (the net-delay rule, exact only when one delay is zero).
R_MAX_FIX = 3.0                                           # tau = 6 ms (c = 1000 m/s); the target at 3 m (|z| = 0.67 V) does not saturate the 1 V ADC
PAIRS = [(0.009, 0.003), (0.008, 0.012), (0.004, 0.005), (0.007, 0.014)]   # (tau_rx, tau_lo): need 15 / 14 / 10 / 14 ms, net rule 12 / 10 / 7 / 13 ms
# offsets c (rx - lo)/2 = +3 / -2 / -0.5 / -3.5 m: the last one moves the 3 m target below 0 (folds to 9.5 m)


def pair_plan(rx, lo, settle, **kw):
    return SF.SfcwPlan(F0, DF, N, T, "continuous", settle, R_MAX_FIX, CS, rx_delay_s=rx, lo_delay_s=lo, **kw)


@pytest.mark.parametrize("rx,lo", PAIRS)
def test_settle_rule_with_both_delays_nonzero_against_stage5(rx, lo):
    """F1. Independent rule max(2 R_max/c + tau_rx, tau_lo) against the Stage 5 field (delays rx, lo in `DelayConfig`): (i) a plan whose
    settle_s is below the rule is REFUSED naming settle_s even though it satisfies the old net rule 2 R_max/c + |rx - lo|; (ii) at the
    rule the dwell means equal the settled ones (test-side selection of the pre-quantization field) to EPS_Q; (iii) the net-only plan (accepted: its
    rule is exact only if one delay is zero) reads a contaminated window, exposed by the dwell scatter; (iv) the peak sits at
    R + c (rx - lo)/2 (folded by c/(2 df) = 10 m when negative), the offset the conditions state."""
    tau = 2.0 * R_MAX_FIX / CS
    need = max(tau + rx, lo)
    net_rule = tau + abs(rx - lo)
    assert net_rule < need                                              # the cases chosen: the old rule is insufficient
    for bad_settle in (need * 0.999, net_rule, need - 1e-4):
        with pytest.raises(SF.SfcwRefusal) as e:
            pair_plan(rx, lo, bad_settle)
        assert e.value.parameter == "settle_s" and "tau_lo" in str(e.value)
    plan = pair_plan(rx, lo, need)                                      # exactly the rule: accepted
    assert plan.tau_max_s == need and plan.pair_declared and plan.extra_delay_s == pytest.approx(abs(rx - lo), rel=1e-12)
    rec = rec_of(("pair", rx, lo), TS(R_MAX_FIX), delays=md.DelayConfig(rx, lo))
    sv = SF.extract_step_vector(rec, plan)
    ref = C.ideal_steps(rec, settle=need)
    assert np.max(np.abs(sv.z - ref)) <= EPS_Q and not sv.scatter_exceeds_floor
    # the net-only declaration with the old rule's settle: accepted by the plan, WRONG on the record (documented limitation)
    net_only = SF.SfcwPlan(F0, DF, N, T, "continuous", net_rule, R_MAX_FIX, CS, extra_delay_s=abs(rx - lo))
    assert net_only.rx_delay_s == 0.0 and net_only.range_offset_m is None
    sv_net = SF.extract_step_vector(rec, net_only)
    assert np.max(np.abs(sv_net.z - ref)) > 100 * EPS_Q and sv_net.scatter_exceeds_floor
    # range offset c (rx - lo)/2, folded into [0, 10) m
    off = CS * (rx - lo) / 2.0
    assert plan.range_offset_m == pytest.approx(off, rel=1e-12)
    expect = (R_MAX_FIX + off) % PLAN.unambiguous_range_m
    pk = SF.profile_peaks(SF.range_profile(rec, plan, window="rectangular", n_fft=256))[0]
    assert pk.range_m == pytest.approx(expect, abs=peak_shift_bound_m(ref, np.ones(N)))
    cond = [c for c in SF.range_profile(rec, plan, window="hann").conditions if "DECLARED tau_rx" in c]
    assert len(cond) == 1 and "c (tau_rx - tau_lo) / 2" in cond[0] and f"{off:+.6g} m" in cond[0] and "NOT corrected" in cond[0]
    assert "folds" in cond[0]


def test_delay_declaration_refusals_and_conditions():
    """F1 / F2: the pair and the net value must agree (or the net one be omitted); each declaration form has its own condition text in the
    profile; the signed offset exists only for the pair (None for the net value, 0.0 when nothing is declared)."""
    with pytest.raises(SF.SfcwRefusal) as e:
        pair_plan(0.009, 0.003, 0.02, extra_delay_s=0.0123)           # net is 6 ms
    assert e.value.parameter == "extra_delay_s"
    assert pair_plan(0.009, 0.003, 0.02, extra_delay_s=0.006).extra_delay_s == pytest.approx(0.006, rel=1e-12)   # the same thing declared twice
    assert pair_plan(0.005, 0.005, 0.02).range_offset_m == 0.0                              # equal delays: no offset, rule tau + 5 ms
    with pytest.raises(SF.SfcwRefusal) as e:
        pair_plan(0.005, 0.005, 0.0109)                                                     # 6 ms + 5 ms = 11 ms
    assert e.value.parameter == "settle_s"
    for kw, par in (({"rx_delay_s": -1e-3}, "rx_delay_s"), ({"lo_delay_s": float("nan")}, "lo_delay_s"), ({"rx_delay_s": True}, "rx_delay_s")):
        with pytest.raises(SF.SfcwRefusal) as e:
            SF.SfcwPlan(F0, DF, N, T, "continuous", 0.02, R_MAX_FIX, CS, **kw)
        assert e.value.parameter == par
    rec = rec1(3.0)
    zero = SF.range_profile(rec, PLAN, window="hann").conditions
    assert PLAN.range_offset_m == 0.0 and any("no receiver / LO delay declared" in c for c in zero)
    net = SF.SfcwPlan(F0, DF, N, T, "continuous", 0.019, 6.0, CS, extra_delay_s=0.006)
    cn = [c for c in SF.range_profile(rec_of(("delay", 6.0), TS(6.0), delays=md.DelayConfig(0.006, 0.0)), net).conditions if "net receiver" in c]
    assert len(cn) == 1 and "sign and size not known" in cn[0] and "+-3 m" in cn[0] and "one of the two delays is zero" in cn[0]
    assert "tau_lo" in SF.VALIDITY_NOTE and "never corrected" in SF.VALIDITY_NOTE
    wf = SF.SfcwPlan.from_waveform(C.SF_W, phase_convention="reset", settle_s=0.02, max_range_m=R_MAX_FIX, c_mps=CS, rx_delay_s=0.009, lo_delay_s=0.003)
    assert wf.tau_max_s == pytest.approx(0.015, rel=1e-12) and wf.range_offset_m == pytest.approx(3.0, rel=1e-12) and wf.phase_convention == "reset"


# F4: survivors of the reviewer's mutants R5, R7, R9, R11.
def test_dwell_scatter_is_the_rms_about_the_dwell_mean():
    """R5. scatter_k = sqrt(mean |x - mean x|^2) over the samples of the window, against an independent per-dwell numpy computation on the
    quantized samples; the transition-contaminated record (undeclared 6 ms delay, 13 ms settle) is used because there the rms and the mean
    absolute deviation differ by far more than rounding (asserted, so the test discriminates)."""
    rec = rec_of(("delay", 6.0), TS(6.0), delays=md.DelayConfig(0.006, 0.0))
    sv = SF.extract_step_vector(rec, PLAN)
    t, x = rec.t_s, rec.samples
    rms, mad = np.zeros(N), np.zeros(N)
    for k in range(N):
        sel = (t >= k * T + C.SF_SETTLE) & (t < (k + 1) * T)
        xs = x[sel]
        rms[k] = math.sqrt(np.sum(np.abs(xs - np.mean(xs)) ** 2) / xs.size)
        mad[k] = np.sum(np.abs(xs - np.mean(xs))) / xs.size
    assert np.max(np.abs(sv.scatter - rms)) <= 1e-12 * np.max(rms)
    assert np.max(np.abs(rms - mad)) > 1e-3 * np.max(rms)               # rms != mean absolute deviation here


def test_min_samples_per_dwell_boundary_is_inclusive():
    """R7. The window of PLAN holds 27 samples per dwell (u = 13.5 .. 39.5 ms): a dwell with exactly min_samples_per_dwell samples is USED,
    with one sample less than required it is 'too_few_samples' and (never filled) the step vector is refused."""
    rec = rec1(3.0)
    ok = SF.extract_step_vector(rec, dataclasses.replace(PLAN, min_samples_per_dwell=27))
    assert ok.used.all() and ok.selection.samples_per_dwell_min == 27
    with pytest.raises(SF.SfcwRefusal) as e:
        SF.extract_step_vector(rec, dataclasses.replace(PLAN, min_samples_per_dwell=28))
    assert e.value.parameter == "steps" and "'too_few_samples': 32" in str(e.value) and "'used': 0" in str(e.value)


def test_samples_on_a_dwell_boundary_are_dropped_and_counted():
    """R9. Plain-array record, f_s = 1024 Hz, T_step = 1/16 s (64 samples per dwell, dyadic: the boundaries are exact grid instants),
    piecewise-constant dwell values v_j = (1 + j)(1 + 0.5 j), settle 0. Every sample ON a boundary (n = 64 k: u = 0 exactly) and one sample
    1 ulp BEFORE the boundary 2 T (its floor division still says dwell 1: u = T - 1.4e-17 s) carry a poison value 1e3 (1 + j). They are ambiguous (the
    rounding of t / T decides the dwell), dropped from every dwell and counted: every dwell mean equals v_j to rounding and
    n_boundary_samples = 8 (n = 0, 64, ..., 448)."""
    fs, Tq, Ns = 1024.0, 1.0 / 16.0, 4
    plan = SF.SfcwPlan(1000.0, 50.0, Ns, Tq, "continuous", 0.0, 0.0, CS, min_samples_per_dwell=1)
    v = (1.0 + np.arange(2 * Ns)) * (1.0 + 0.5j)
    x = np.repeat(v, 64).astype(complex)
    x[::64] = 1.0e3 * (1.0 + 1.0j)
    t = np.arange(x.size, dtype=float) / fs
    t[128] = np.nextafter(t[128], 0.0)
    rec = R.from_arrays(x, fs, 0.0, t_s=t)
    sv = SF.extract_step_vector(rec, plan, combine="sweep_index", sweep_index=0)
    assert sv.selection.n_boundary_samples == 8 and sv.used.all()
    assert np.max(np.abs(sv.z - v[:Ns])) <= 1e-13 * np.max(np.abs(v))
    assert sv.selection.samples_per_dwell_min == sv.selection.samples_per_dwell_max == 63        # 64 samples minus the one dropped at the dwell start (n = 64 j)
    sv1 = SF.extract_step_vector(rec, plan, combine="sweep_index", sweep_index=1)
    assert np.max(np.abs(sv1.z - v[Ns:])) <= 1e-13 * np.max(np.abs(v))


def test_mean_over_sweeps_with_unequal_row_counts():
    """R11. combine='mean' divides each step by the number of sweeps that USED it: with the first 100 samples declared warm-up, steps 0..2
    exist only in sweep 1 (n_rows = 1) and the others in both (n_rows = 2). Independent oracle: the test-side means of the pre-quantization
    dwell values (stationary scene: the sweeps agree), to EPS_Q (a division by the number of rows would halve steps 0..2)."""
    rec = rec1(3.0)
    wr = dataclasses.replace(rec, input_status=dataclasses.replace(rec.input_status, n_warm_up=100))
    sv = SF.extract_step_vector(wr, PLAN, combine="mean", assume_stationary=True)           # every step is used in at least one sweep
    s0, s1 = C.ideal_steps(rec, sweep=0), C.ideal_steps(rec, sweep=1)
    assert np.array_equal(sv.n_rows, [1, 1, 1] + [2] * (N - 3)) and sv.used.all()
    assert np.max(np.abs(sv.z[:3] - s1[:3])) <= EPS_Q
    assert np.max(np.abs(sv.z[3:] - 0.5 * (s0[3:] + s1[3:]))) <= EPS_Q
    assert np.min(np.abs(sv.z)) > 0.5 * np.min(np.abs(s1))

