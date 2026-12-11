"""Extension E8c: fmcwsim/dsp_motion.py - FMCW repeated-chirp route (sawtooth and triangle): range-bin slow-time phase, effective wavelength, window time correction, indicators.

Scenes (EXAMPLES, scaled propagation speed c = 1000 m/s): sawtooth f0 = 1 kHz, B = 4 kHz, T_c = 10 ms, T_rep = 12.25 ms, f_s = 8 kHz (S = 4e5 Hz/s); triangle T_rep = 20 ms. The kept
fast-time window is j = 20 ... 79 (60 samples, Hann: sigma_w^2 = 1.84e-6 s^2). Oracles: the accepted Stage 5 mixers on constant-velocity targets; the E3b motion scene
(retarded-time echo of an oscillating target; its Stage 3 phasor is the ideal complex baseband beat); exact rationals for the effective wavelength; scipy windows for sigma_w^2.
Ground truth enters only AFTER the estimate. Tolerances: DERIVED (justification beside) or EMPIRICAL.
"""
import math
from fractions import Fraction as Fr

import numpy as np
import pytest
import scipy.signal.windows as sw

import test_ext_e8c_common as C
from fmcwsim import dsp_motion as M
from fmcwsim import adc
from fmcwsim import dsp_record as R
from fmcwsim import dsp_slowtime as ST
from fmcwsim import dsp_tf as TF
from fmcwsim import motion_scene as ms
from fmcwsim import if_cascade as CAS
from fmcwsim import iq as iqm
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import motion_target as mt
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import stage7 as S7

EPS = C.EPS
FS = C.FS_IF
CS = C.C_S
WS = C.SAW
CFG_S = WS.cfg
S_SAW = CFG_S.B / CFG_S.Tc
TREP_S = WS.T_rep
KEEP = (2.5e-3, 10.0e-3)
WT = C.TRI
CFG_T = WT.cfg
TREP_T = WT.T_rep
KEEP_UP = (2.5e-3, 10.0e-3)
KEEP_DN = (12.5e-3, 20.0e-3)


def window_variance_s2(n=60, fs=FS):
    w = sw.get_window("hann", n, fftbins=True)
    k = np.arange(n)
    return float(np.sum(w * (k - n / 2.0) ** 2) / np.sum(w)) / fs ** 2         # periodic Hann: symmetric about n / 2


def carrier_saw(rt):
    return CFG_S.f0 + S_SAW * float(rt.time_s[0] - rt.chirp_start_s[0])


def e3b_saw(x_r, f_m, nrep, r_mean=0.9, phi=0.9):
    spec = mt.MotionTargetSpec(mt.SinusoidalTrajectory(r_mean, x_r, f_m, phi, 0.0))
    cfg = ms.MotionSceneConfig(WS, None, None, 1.0, (spec,), "exact", None, 0.0, CS)
    t = np.arange(nrep * C.MS_SAW) / FS
    sc = ms.simulate(cfg, t)
    z = np.asarray(sc.stage3.phasor)
    bad = ~np.isfinite(z)
    loc = np.flatnonzero(bad) % C.MS_SAW
    assert not np.any((loc >= 20) & (loc < 80))                                  # only the segment-boundary instants are masked: none inside the kept window
    return R.from_arrays(np.where(bad, 0.0, z), FS, 0.0), cfg, spec


@pytest.fixture(scope="module")
def saw_osc():
    return e3b_saw(0.03, 2.0, 220)                                               # 5.4 periods of 2 Hz in 220 chirps (2.7 s); beta_eff ~ 1.05 rad


@pytest.fixture(scope="module")
def saw_const():
    return {v: C.stage5_fmcw(WS, C.MS_SAW, v, 32, iq=True) for v in (0.05, -0.05)}


# ======================================================================================================= effective wavelength
@pytest.mark.parametrize("fc,s,r", [(3500.0, 4.0e5, 0.9), (3500.0, -4.0e5, 0.9), (2.4e9, 1.0e12, 3.0), (9.0e9, 2.0e13, 20.0)])
def test_effective_wavelength_equals_c_over_the_exact_phase_derivative(fc, s, r):
    c = CS if fc < 1e5 else C.C_LIGHT
    lam = M.effective_wavelength_fmcw(fc, s, r, c_mps=c)
    # the oracle differentiates the exact Stage 3.3 phase phi = -2 pi [f tau - S tau^2 / 2] (tau = 2 R / c) with exact rationals: phi / pi is quadratic in R, so the central difference
    # is exact, and lambda_eff = -4 pi / (d phi / dR) = -4 / (d (phi / pi) / dR)
    f_c, s_, r_, c_ = Fr(fc), Fr(s), Fr(r), Fr(c)

    def phi_over_pi(rr):
        tau = 2 * rr / c_
        return -2 * f_c * tau + s_ * tau * tau

    h_ = Fr(1, 10 ** 6)
    lam_or = float(Fr(-4) / ((phi_over_pi(r_ + h_) - phi_over_pi(r_ - h_)) / (2 * h_)))
    assert lam == pytest.approx(lam_or, rel=1e-14)
    # numeric differentiation (independent of the closed form): phase at R +- h in double precision
    h = 1e-6 * max(r, 1.0)

    def phi(rr):
        tt = 2.0 * rr / c
        return -2.0 * math.pi * (fc * tt - s * tt * tt / 2.0)

    dphi = (phi(r + h) - phi(r - h)) / (2.0 * h)
    assert lam == pytest.approx(-4.0 * math.pi / dphi, rel=1e-6)
    assert lam != pytest.approx(c / fc, rel=1e-9)                                # the naive carrier wavelength is NOT the effective one when S tau is not negligible
    with pytest.raises(M.MotionRefusal) as ei:
        M.effective_wavelength_fmcw(100.0, 1.0e6, 10.0, c_mps=CS)                # f_c - S tau < 0
    assert ei.value.parameter == "carrier_hz_at_window_centre"


# ======================================================================================================= constant velocity (Stage 5)
@pytest.mark.parametrize("v", [0.05, -0.05])
def test_stage5_constant_velocity_sawtooth_slope_and_sign_with_effective_vs_naive_wavelength(saw_const, v):
    """The slow-time phase of the range bin gives x_hat with slope v c / (c + v) (exact reflection-range slope, E3a). With the naive wavelength c / f_c the slope is wrong by 21 %.
    With lambda_eff = c / (f_c - S tau) the error is the range-Doppler coupling of the range estimate: the apparent range c |f_D| / (2 S) shifts S tau by |f_D| (the target moves
    during the record: the first-order dependence of lambda_eff on R cancels about the mean range, the second order is (S |v| T_obs / (c f_eff))^2). DERIVED budget:
    2 |f_D| / f_eff + 2 (S |v| T_obs / (c f_eff))^2."""
    z, t, bad = saw_const[v]
    assert not np.any((bad >= 20) & (bad < 80))
    rec = R.from_arrays(z, FS, 0.0)
    rt = TF.range_time_map(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024)
    fc = carrier_saw(rt)
    common = dict(t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024, dc="none")
    eff = M.displacement_from_fmcw(rec, carrier_hz_at_window_centre=fc, **common)
    naive = M.displacement_from_fmcw(rec, wavelength_m=CS / fc, **common)
    v_eff = v * CS / (CS + v)
    slope = lambda r: float(np.polyfit(r.t_s, r.displacement_m, 1)[0])            # noqa: E731
    f_eff = CS / eff.wavelength_m
    f_d = 2.0 * v * fc / CS
    t_obs = eff.t_s[-1] - eff.t_s[0]
    budget = 2.0 * abs(f_d) / f_eff + 2.0 * (S_SAW * abs(v) * t_obs / (CS * f_eff)) ** 2
    assert abs(slope(eff) / v_eff - 1.0) <= budget
    assert slope(naive) / slope(eff) == pytest.approx(naive.wavelength_m / eff.wavelength_m, rel=1e-9)        # same phases, x_hat is proportional to the declared wavelength
    assert abs(slope(naive) / v_eff - 1.0) > 100.0 * budget and abs(slope(naive) / v_eff - 1.0) > 0.15
    assert (eff.displacement_m[-1] > eff.displacement_m[0]) == (v > 0)           # sign: receding -> the displacement increases
    assert eff.route == "FMCW_SLOW_TIME_SAWTOOTH" and eff.wavelength_source.startswith("DERIVED") and naive.wavelength_source == "DECLARED"
    assert eff.indicators.migration_status == "WITHIN_CELL" and eff.indicators.slope_hz_per_s == S_SAW and eff.indicators.t_rep_s == TREP_S
    assert np.max(np.abs(np.diff(eff.t_s) - TREP_S)) <= 64 * EPS * eff.t_s[-1]    # the corrected time axis is still the uniform T_rep grid
    assert eff.input_certified is False and any("certified" in w for w in eff.warnings)     # a plain-array record: never promoted


def test_the_effective_wavelength_uses_the_refined_apparent_range_not_the_fft_grid(saw_const):
    z, t, bad = saw_const[0.05]
    rec = R.from_arrays(z, FS, 0.0)
    rt = TF.range_time_map(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024)
    res = M.displacement_from_fmcw(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024, dc="none",
                                   carrier_hz_at_window_centre=carrier_saw(rt))
    pk = TF.range_peak_track(rt, method="dtft_root")
    r_med = float(np.median(pk.range_m))
    assert f"R = {r_med:.6g} m" in res.wavelength_source and "refined apparent range" in res.wavelength_source
    assert res.wavelength_m == pytest.approx(M.effective_wavelength_fmcw(carrier_saw(rt), S_SAW, r_med, c_mps=CS), rel=1e-12)
    assert abs(res.indicators.bin_range_m - r_med) <= rt.range_resolution_m                  # the bin is the grid value, the refined range lies within a cell


# ======================================================================================================= oscillating target (E3b)
def test_e3b_oscillating_sawtooth_displacement_after_the_window_time_correction_matches_the_exact_phase_oracle(saw_osc):
    rec, cfg, spec = saw_osc
    tr = spec.trajectory
    x_r, f_m, r_m = tr.amplitude_m, tr.frequency_hz, tr.range_mean_m
    rt = TF.range_time_map(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024)
    fc = carrier_saw(rt)
    kw = dict(t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024, dc="none", carrier_hz_at_window_centre=fc)
    res = M.displacement_from_fmcw(rec, **kw)
    raw = M.displacement_from_fmcw(rec, time_correction=False, **kw)
    ind = res.indicators
    f_eff = CS / res.wavelength_m
    # the window time correction: S sigma_w^2 / f_eff with sigma_w^2 from the scipy periodic Hann (oracle) - DERIVED from the chirp-Doppler quadratic phase -4 pi S tau' of the beat
    assert ind.window_variance_s2 == pytest.approx(window_variance_s2(), rel=1e-12)
    assert ind.time_correction_s == pytest.approx(S_SAW * window_variance_s2() / f_eff, rel=1e-12) and ind.time_correction_s > 0.0
    assert np.max(np.abs((res.t_s - raw.t_s) - ind.time_correction_s)) <= 8 * EPS * res.t_s[-1] and np.array_equal(raw.displacement_m, res.displacement_m)
    # evaluation AFTER the estimate (ground truth in a separate object): exact Stage 3.3 beat phase at the window-centre instant with the E3b delay, scaled with lambda_eff
    gt = ms.ground_truth(cfg, raw.t_s)
    tau = np.asarray(gt.delay_s)[0]
    x_loc = raw.t_s - rt.chirp_start_s
    phi = -2.0 * math.pi * ((CFG_S.f0 + S_SAW * x_loc) * tau - S_SAW * tau ** 2 / 2.0)
    pred = -(res.wavelength_m / (4.0 * math.pi)) * (phi - phi.mean())
    v_t = np.asarray(gt.radial_velocity_mps)[0]
    err_raw = np.max(np.abs(res.displacement_m - pred))
    e_cor = res.displacement_m - (pred + v_t * ind.time_correction_s)                  # x_hat(t_c) = R(t_c + dt): the first-order motion shift
    err_cor = float(np.max(np.abs(e_cor - np.mean(e_cor))))
    # leading neglected term (DERIVED): the window-weighted average of the MOTION phase curvature, 1/2 x_r omega^2 sigma_w^2 (in metres)
    lead = 0.5 * x_r * (2.0 * math.pi * f_m) ** 2 * window_variance_s2()
    assert err_raw > 10.0 * err_cor                                            # the correction removes more than 90 % of the discrepancy (observed 1.0e-4 m -> 7e-6 m)
    assert err_cor <= 3.0 * lead + 1e-9                                        # EMPIRICAL factor 3 over the derived leading term (observed 1.6)
    # the recovered displacement against the TRUE motion at the reflection instants: the quadratic range-video phase leaves a first-order scale distortion kappa x_r^2
    tau2 = np.asarray(ms.ground_truth(cfg, res.t_s).delay_s)[0]
    d_r = np.asarray(tr.displacement(res.t_s - tau2 / 2.0))                             # the motion at the REFLECTION instants of the corrected reception instants
    kappa = S_SAW / (CS * f_eff)
    e = res.displacement_m - (d_r - d_r.mean())
    assert np.max(np.abs(e)) <= kappa * x_r ** 2 + 3.0 * lead + 1e-9
    assert ind.scale_variation_rel == pytest.approx(2.0 * S_SAW * ind.excursion_pp_m / (CS * f_eff), rel=1e-12)
    assert ind.excursion_pp_m == pytest.approx(2.0 * x_r, rel=2.0 * ind.scale_variation_rel + 1e-3)
    assert ind.migration_status == "WITHIN_CELL" and ind.excursion_over_cell == pytest.approx(2.0 * x_r / ind.range_cell_m, rel=0.02)
    assert ind.range_cell_m == pytest.approx(CS / (2.0 * S_SAW * 60.0 / FS), rel=1e-12)
    assert res.ambiguity_status == "OBSERVED_STEPS_BELOW_LIMIT" and res.speed_ratio < 0.1 and ind.doppler_status == "UNKNOWN_BOUND"


def _exact_chirp_line_shift_ratio(n, n_fft, window="hann"):
    """Oracle (E8TM-03), independent of the module: the exact phase of the windowed DFT bin of a line of offset Delta = pi / n_fft rad per sample (half a grid step of the
    zero-padded FFT) carrying a small chirp q u^2, divided by q sigma_w^2: central difference in q of arg sum_k w_k exp(j (Delta u_k + q u_k^2)) (u in samples about the
    window centre n / 2; the weights are symmetric about it). The phase is odd in q, so the central difference is exact to O(q^2) ~ 1e-12."""
    w = sw.get_window(window, n, fftbins=True)
    u = np.arange(n) - n / 2.0
    sig2 = float(np.sum(w * u * u) / np.sum(w))
    q = 1.0e-6
    ph = lambda qq: float(np.angle(np.sum(w * np.exp(1j * (math.pi / n_fft * u + qq * u * u)))))     # noqa: E731
    return (ph(q) - ph(-q)) / (2.0 * q * sig2)


@pytest.mark.parametrize("n_fft", [60, 120, 240, 1024])
def test_offbin_time_correction_loss_equals_the_exact_windowed_dft_phase_of_a_chirp_line(n_fft):
    w = sw.get_window("hann", 60, fftbins=True)
    loss = M._offbin_time_correction_loss(w, 30.0, n_fft)
    assert loss == pytest.approx(1.0 - _exact_chirp_line_shift_ratio(60, n_fft), abs=1e-8)       # DERIVED first order is exact for a pure chirp line: the oracle differs by O(q^2) ~ 1e-12
    assert 0.0 <= loss                                                                          # the loss grows as the line moves off the bin
    if n_fft == 60:
        assert loss == pytest.approx(0.2397, abs=5e-4)                                          # half a native bin: ~24 % (values of the exact oracle)
    if n_fft == 1024:
        assert loss < 1e-3


def test_time_correction_off_bin_condition_is_stated_in_the_warnings_and_the_indicator(saw_const):
    z, t, bad = saw_const[0.05]
    rec = R.from_arrays(z, FS, 0.0)
    kw = dict(t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, dc="none", wavelength_m=0.2857)
    coarse = M.displacement_from_fmcw(rec, **kw)                                                # default n_fft: no padding beyond the window length
    fine = M.displacement_from_fmcw(rec, n_fft=1024, **kw)
    n = 60
    rt = TF.range_time_map(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS)
    nf_c = int(rt.profiles.n_fft)
    assert nf_c >= n and rt.matrix.n_fast == n
    expect_c = 1.0 - _exact_chirp_line_shift_ratio(n, nf_c)
    assert coarse.indicators.time_correction_offbin_loss_max == pytest.approx(expect_c, abs=1e-8)
    assert fine.indicators.time_correction_offbin_loss_max == pytest.approx(1.0 - _exact_chirp_line_shift_ratio(n, 1024), abs=1e-8)
    assert coarse.indicators.time_correction_offbin_loss_max > 0.02 and fine.indicators.time_correction_offbin_loss_max < 0.02
    assert any("EXACT ONLY WITH THE BEAT LINE ON THE SELECTED BIN" in x for x in coarse.warnings)
    assert not any("EXACT ONLY WITH THE BEAT LINE" in x for x in fine.warnings)
    assert "time_correction_offbin_loss_max" in coarse.indicators.note
    off = M.displacement_from_fmcw(rec, time_correction=False, **kw)                            # no correction applied: nothing to qualify
    assert not any("EXACT ONLY WITH THE BEAT LINE" in x for x in off.warnings)


def test_e3b_oscillating_sawtooth_fit_recovers_frequency_amplitude_and_phase(saw_osc):
    rec, cfg, spec = saw_osc
    tr = spec.trajectory
    rt = TF.range_time_map(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024)
    res = M.displacement_from_fmcw(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024, dc="none",
                                   carrier_hz_at_window_centre=carrier_saw(rt))
    fit = M.fit_oscillation(res, f_bracket_hz=(1.5, 2.6), t_ref_s=0.0)         # phase referred to the trajectory's t_ref = 0
    assert fit.periods == pytest.approx(5.4, rel=0.01) and fit.conditions.periods_status == "ADEQUATE" and fit.status == "EVALUATED"
    f_eff = CS / res.wavelength_m
    v_pk = 2.0 * math.pi * tr.frequency_hz * tr.amplitude_m
    fd_max = 2.0 * v_pk * (CFG_S.f0 + S_SAW * 6.25e-3) / CS
    kappa = S_SAW / (CS * f_eff)
    assert abs(fit.f_hz - tr.frequency_hz) <= 2.0e-5 * tr.frequency_hz                   # EMPIRICAL (observed 4e-6): the distortion terms are of relative order kappa x_r = 4e-3 but orthogonal to the line over whole periods
    assert abs(fit.amplitude_m / tr.amplitude_m - 1.0) <= 2.0 * fd_max / f_eff        # the apparent-range (coupling) error of lambda_eff: |f_D|max / f_eff, x 2 (observed 5e-4)
    delay = 2.0 * math.pi * tr.frequency_hz * tr.range_mean_m / CS                      # quasi-static delay of the echo: the phase of the recovered motion is advanced by R / c
    dphi = float(np.angle(np.exp(1j * (fit.phase_rad - (tr.phase_rad - delay)))))
    assert abs(dphi) <= kappa * tr.amplitude_m / 5.0                                  # EMPIRICAL (observed 2.1e-4 rad = kappa x_r / 20): the quadratic-phase distortion kappa x_r leaks into the phase only through the fractional period (5.4)
    assert fit.beta_rad == pytest.approx(4.0 * math.pi * fit.amplitude_m / res.wavelength_m, rel=1e-12)


def test_range_migration_indicator_flags_an_excursion_larger_than_the_range_cell():
    rec, cfg, spec = e3b_saw(0.1, 1.0, 410)                                    # pp = 0.2 m > cell 0.1667 m
    rt = TF.range_time_map(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024)
    res = M.displacement_from_fmcw(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024, dc="none",
                                   carrier_hz_at_window_centre=carrier_saw(rt), on_ambiguous="flag")
    ind = res.indicators
    assert ind.migration_status == "MIGRATES" and ind.excursion_over_cell > 1.0 and ind.excursion_over_cell == pytest.approx(0.2 / ind.range_cell_m, rel=0.15)
    assert ind.magnitude_ratio > 1.05 and ind.slowtime_migration.status == "MIGRATES"
    assert "stop-and-hop" in ind.note and "scale_variation_rel" in ind.note


@pytest.mark.parametrize("ramp,keep,slope", [("triangle_up", KEEP_UP, +1.0), ("triangle_down", KEEP_DN, -1.0)])
def test_e3b_oscillating_triangle_up_and_down_ramps_recover_the_same_motion(ramp, keep, slope):
    x_r, f_m, r_m, phi = 0.03, 2.0, 0.9, 0.9
    spec = mt.MotionTargetSpec(mt.SinusoidalTrajectory(r_m, x_r, f_m, phi, 0.0))
    cfg = ms.MotionSceneConfig(WT, None, None, 1.0, (spec,), "exact", None, 0.0, CS)
    nrep = 135
    t = np.arange(nrep * C.MS_TRI) / FS
    z = np.asarray(ms.simulate(cfg, t).stage3.phasor)
    bad = ~np.isfinite(z)
    assert set((np.flatnonzero(bad) % C.MS_TRI).tolist()) <= {0, 80}
    rec = R.from_arrays(np.where(bad, 0.0, z), FS, 0.0)
    s = slope * CFG_T.B / CFG_T.Tc
    rt = TF.range_time_map(rec, t_rep_s=TREP_T, t_keep_start_s=keep[0], t_keep_stop_s=keep[1], slope_hz_per_s=s, c_mps=CS, n_fft=1024)
    xc = float(rt.time_s[0] - rt.chirp_start_s[0])
    fc = CFG_T.f0 + CFG_T.B * (1.0 if slope < 0 else 0.0) + s * (xc - (CFG_T.Tc if slope < 0 else 0.0))        # transmit frequency at the window centre of the analysed ramp
    kw = dict(t_rep_s=TREP_T, t_keep_start_s=keep[0], t_keep_stop_s=keep[1], slope_hz_per_s=s, c_mps=CS, n_fft=1024, dc="none", carrier_hz_at_window_centre=fc, ramp=ramp)
    res = M.displacement_from_fmcw(rec, **kw)
    assert res.route == "FMCW_SLOW_TIME_" + ramp.upper() and res.indicators.ramp == ramp and (res.indicators.time_correction_s > 0) == (slope > 0)
    gt = ms.ground_truth(cfg, res.t_s)                                          # evaluation, after the estimate
    tau = np.asarray(gt.delay_s)[0]
    d_r = np.asarray(spec.trajectory.displacement(res.t_s - tau / 2.0))
    f_eff = CS / res.wavelength_m
    kappa = abs(s) / (CS * f_eff)
    lead = 0.5 * x_r * (2.0 * math.pi * f_m) ** 2 * window_variance_s2()
    assert np.max(np.abs(res.displacement_m - (d_r - d_r.mean()))) <= kappa * x_r ** 2 + 3.0 * lead + 1e-9
    fit = M.fit_oscillation(res, f_bracket_hz=(1.5, 2.6))
    assert abs(fit.f_hz - f_m) <= 2.0e-4 * f_m and abs(fit.amplitude_m / x_r - 1.0) <= 4.0e-3 and fit.status == "EVALUATED"
    assert res.wavelength_m == pytest.approx(M.effective_wavelength_fmcw(fc, s, float(res.indicators.bin_range_m), c_mps=CS), rel=0.02)        # same function, refined range within 2 %


# ======================================================================================================= real channel, refusals, series
def test_real_fmcw_record_needs_the_declared_beat_sign_and_the_wrong_sign_reverses_the_displacement():
    v = 0.05
    zr, t, bad = C.stage5_fmcw(WS, C.MS_SAW, v, 32, iq=False)
    zi, _, _ = C.stage5_fmcw(WS, C.MS_SAW, v, 32, iq=True)
    kw = dict(t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024, dc="none")
    reci, recr = R.from_arrays(zi, FS, 0.0), R.from_arrays(zr, FS, 0.0)
    rt = TF.range_time_map(reci, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024)
    fc = carrier_saw(rt)
    with pytest.raises(M.MotionRefusal) as ei:
        M.displacement_from_fmcw(recr, carrier_hz_at_window_centre=fc, **kw)
    assert ei.value.parameter == "beat_sign"
    ref = M.displacement_from_fmcw(reci, carrier_hz_at_window_centre=fc, **kw)
    good = M.displacement_from_fmcw(recr, carrier_hz_at_window_centre=fc, beat_sign=-1, **kw)       # S > 0 and 2 S R / c > |f_D|: f_b < 0
    assert any("DECLARED beat_sign" in w for w in good.warnings)
    sl = lambda r: float(np.polyfit(r.t_s, r.displacement_m, 1)[0])            # noqa: E731
    assert sl(good) == pytest.approx(sl(ref), rel=5e-3)                          # EMPIRICAL: the mirror line of the real record perturbs the bin phase at the 1e-3 level (E8a measured 1.7e-4 m)
    assert sl(good) > 0
    # E8TM-05: the WRONG declaration (+1 on an up ramp, f_b = -S tau + f_D < 0 because |f_D| << S tau) is REFUSED instead of silently reversing the displacement: the line is at
    # |f_b| = S tau ~ 700 Hz but the recovered motion has |f_D|max = 2 v / lambda ~ 0.3 Hz, so f_b cannot have the sign of S (DERIVED); the former negative control (the reversed
    # displacement, an exact conjugation) is kept in test_ext_e8a_rangetime for dsp_tf
    with pytest.raises(M.MotionRefusal) as ei:
        M.displacement_from_fmcw(recr, carrier_hz_at_window_centre=fc, beat_sign=+1, **kw)
    assert ei.value.parameter == "beat_sign" and "declare beat_sign = -1" in str(ei.value)


@pytest.mark.parametrize("slope,declared,bin_hz,fd_hz,refused", [
    (4.0e5, -1, 700.0, 0.3, False),          # correct declaration (-sign S): never refused
    (4.0e5, +1, 700.0, 0.3, True),           # contradicting declaration, |f_D| < |f_b|: impossible
    (4.0e5, +1, 700.0, 699.9, True),         # just below the line frequency
    (4.0e5, +1, 700.0, 700.0, False),        # |f_D| = |f_b| (S tau -> 0): the only way f_b can have the sign of S: accepted (a hypothesis, flagged elsewhere)
    (4.0e5, +1, 700.0, 900.0, False),
    (-4.0e5, -1, 700.0, 0.3, True),          # down ramp: the expected sign is +1
    (-4.0e5, +1, 700.0, 0.3, False)])
def test_real_record_beat_sign_consistency_rule_is_the_derived_necessary_condition(slope, declared, bin_hz, fd_hz, refused):
    if refused:
        with pytest.raises(M.MotionRefusal) as ei:
            M._check_real_beat_sign(declared, slope, bin_hz, fd_hz)
        assert ei.value.parameter == "beat_sign"
    else:
        M._check_real_beat_sign(declared, slope, bin_hz, fd_hz)


def test_fmcw_parameter_refusals_name_the_parameter(saw_const):
    z, t, bad = saw_const[0.05]
    rec = R.from_arrays(z, FS, 0.0)
    base = dict(t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024, dc="none")
    cases = [(dict(base, wavelength_m=0.36, carrier_hz_at_window_centre=3500.0), "wavelength_m"), (dict(base), "wavelength_m"),
             (dict(base, wavelength_m=0.36, ramp="triangle_down"), "slope_hz_per_s"), (dict(base, wavelength_m=0.36, ramp="zigzag"), "ramp"),
             (dict(base, wavelength_m=0.36, time_correction=1), "time_correction"), (dict(base, wavelength_m=-1.0), "wavelength_m"),
             (dict(base, wavelength_m=0.36, t_keep_start_s=9e-3, t_keep_stop_s=5e-3), None)]     # an empty / reversed keep window: the dsp_slowtime refusal passes through
    for kw, param in cases:
        with pytest.raises(M.MotionRefusal) as ei:
            M.displacement_from_fmcw(rec, **kw)
        if param is not None:
            assert ei.value.parameter == param, (kw, ei.value)
    kw = dict(base, wavelength_m=0.36)
    kw["slope_hz_per_s"] = 0.0
    with pytest.raises(M.MotionRefusal) as e2:
        M.displacement_from_fmcw(rec, **kw)
    assert e2.value.parameter == "slope_hz_per_s"
    bad_decl = dict(base, wavelength_m=0.36, declared_max_speed_mps=10.0)                      # >= lambda / (4 T_rep) = 7.3 m/s
    with pytest.raises(M.MotionRefusal) as e3:
        M.displacement_from_fmcw(rec, **bad_decl)
    assert e3.value.parameter == "declared_max_speed_mps"
    ok = M.displacement_from_fmcw(rec, **dict(base, wavelength_m=0.36, declared_max_speed_mps=1.0))
    assert ok.indicators.doppler_status == "UNAMBIGUOUS_UNDER_DECLARED_BOUND" and ok.indicators.speed_limit_mps == pytest.approx(0.36 / (4.0 * TREP_S), rel=1e-12)


def test_generic_slow_time_series_route_and_the_uniform_time_axis_rule():
    """The same chain from a SlowTimeSeries (also the entry for an SFCW per-sweep series with its effective wavelength). Analytic series: z_m = exp(-j 4 pi d_m / lambda)."""
    lam, trep = 0.3, 0.02
    m = np.arange(250)
    d = 0.004 * np.sin(2.0 * math.pi * 0.5 * m * trep + 0.4)
    series = ST.slow_time_series_from_array(np.exp(-1j * 4.0 * math.pi * d / lam), trep)
    res = M.displacement_from_slow_time(series, wavelength_m=lam, dc="none")
    assert np.max(np.abs(res.displacement_m - (d - d.mean()))) <= 4.0 * 252 * EPS * lam
    assert res.route == "SLOW_TIME_SERIES" and res.dt_s == trep and res.t_s[1] - res.t_s[0] == pytest.approx(trep, rel=1e-12)
    res2 = M.displacement_from_slow_time(series, wavelength_m=lam, dc="none", time_s=10.0 + m * trep)
    assert res2.t0_s == 10.0
    fit = M.fit_oscillation(res2, f_bracket_hz=(0.3, 0.8), t_ref_s=0.0)
    assert abs(fit.f_hz - 0.5) <= 4.0 * math.sqrt(EPS) * (50.0 / 250 / 4.0)
    nonuni = 10.0 + m * trep
    nonuni[100:] += 0.003
    with pytest.raises(M.MotionRefusal) as ei:
        M.displacement_from_slow_time(series, wavelength_m=lam, dc="none", time_s=nonuni)
    assert ei.value.parameter == "time_s" and "nothing is interpolated" in str(ei.value)
    with pytest.raises(M.MotionRefusal) as e2:
        M.displacement_from_slow_time(np.exp(-1j * d), wavelength_m=lam)
    assert e2.value.parameter == "series"





# ======================================================================================================= Stage 7 codes and levels
@pytest.fixture(scope="module")
def stage7_stationary():
    st4 = s4.Stage4Config(stage3=s3.Stage3Config(WS, C.TXC, C.ANT, 0.3, (s3.TargetSpec(1.0, 0.0),), c=CS, delay_model="exact"), antenna=C.ANT_SA, chain=C.EX_CHAIN, noise=None)
    cfg5 = s5.Stage5Config(st4, C.MULT, iqm.IQConfig(), md.DelayConfig(), ml.LeakageConfig())
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=cfg5)
    return S7.simulate(cfg, FS, 40 * C.MS_SAW, 0.0, adc.ADCConfig(12, 8.0), masked_policy="flag", declared_fb_max_hz=900.0)


def test_stage7_quantized_levels_are_the_input_the_flags_are_carried_and_the_error_is_delta_bounded(stage7_stationary):
    """A stationary target through the accepted Stage 5-7 chain (12-bit ADC, Delta = 2^-8 V): x_hat must be zero up to the quantization of the bin value. Deterministic bound (DERIVED):
    the bin value is sum w e / sum w of per-sample errors |e| <= Delta / sqrt(2), so |e_bin| <= Delta / sqrt(2) and the phase error is <= asin(|e_bin| / |z_bin|);
    two phases enter x_hat (sample and mean): <= 2 lambda / (4 pi) asin(Delta / (sqrt(2) |z|min)). The Stage 7 flags (certified) are carried, never promoted."""
    r7 = stage7_stationary
    kw = dict(t_rep_s=TREP_S, t_keep_start_s=2.0625e-3, t_keep_stop_s=10.0e-3, slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024, dc="none")
    rt = TF.range_time_map(r7, t_rep_s=TREP_S, t_keep_start_s=2.0625e-3, t_keep_stop_s=10.0e-3, slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024)
    res = M.displacement_from_fmcw(r7, carrier_hz_at_window_centre=carrier_saw(rt), **kw)
    delta = adc.ADCConfig(12, 8.0).step_v
    assert res.input_certified is True and res.input_status == rt.input_status and res.input_status.nyquist_status == "SATISFIED"
    amin = float(np.min(res.magnitude_v))
    assert np.max(np.abs(res.displacement_m)) <= 2.0 * res.wavelength_m / (4.0 * math.pi) * math.asin(delta / (math.sqrt(2.0) * amin))
    assert res.noise_status == "NOT_EVALUATED" and "declare noise_variance_v2" in res.noise_reason and res.n == 40
    # a declared per-sample fast-time noise variance is converted to the range bin by sigma_bin^2 = s^2 sum(w^2) / sum(w)^2 (scipy window oracle) and enters the phase-noise model
    s2 = 1.0e-4
    res2 = M.displacement_from_fmcw(r7, carrier_hz_at_window_centre=carrier_saw(rt), noise_variance_v2=s2, **kw)
    w = sw.get_window("hann", 63, fftbins=True)                                                  # kept window j = 17 ... 79: 63 samples
    sig_bin2 = s2 * float(np.sum(w * w)) / float(np.sum(w)) ** 2
    a = float(np.median(res2.magnitude_v))
    assert res2.noise_status == "EVALUATED"
    assert res2.displacement_noise_std_m == pytest.approx(res2.wavelength_m / (4.0 * math.pi) * math.sqrt(sig_bin2 / (2.0 * a * a)), rel=1e-12)
    # E8TM-01: the unwrap (margin, threshold, warning) must use the SAME range-bin noise as the displacement noise model, not the raw per-sample variance
    assert res2.unwrap.noise.noise_variance_v2 == pytest.approx(sig_bin2, rel=1e-12)
    assert res2.unwrap.noise.snr_linear == res2.noise.snr_linear == pytest.approx(a * a / sig_bin2, rel=1e-12)
    assert res2.unwrap.noise.snr_linear / (a * a / s2) == pytest.approx(float(np.sum(w)) ** 2 / float(np.sum(w * w)), rel=1e-12)      # the raw per-sample SNR differs by the window gain sum(w)^2 / sum(w^2)
    with pytest.raises(M.MotionRefusal):                                                         # a masked Stage 7 sample inside the kept window is refused by the Stage 8 builder, parameter passed through
        M.displacement_from_fmcw(r7, carrier_hz_at_window_centre=3000.0, **dict(kw, t_keep_start_s=0.0, t_keep_stop_s=10.0e-3))




def test_circle_fit_offset_on_a_range_bin_absorbs_the_amplitude_modulation_and_says_so(saw_osc):
    """LIMIT (documented, measured): the circle fit assumes a constant |a|. The E3b bin has max/min |z| = 1.15 (range law over the excursion) and NO static return; dc='fit' still returns an
    offset of ~ 8 % of the radius and an amplitude error of ~ 3 % (vs 5e-4 with dc='none'); the radial residual (0.3 % of the radius) does not reveal it, so the result carries a WARNING."""
    rec, cfg, spec = saw_osc
    tr = spec.trajectory
    rt = TF.range_time_map(rec, t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024)
    kw = dict(t_rep_s=TREP_S, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S_SAW, c_mps=CS, n_fft=1024, carrier_hz_at_window_centre=carrier_saw(rt))
    none = M.displacement_from_fmcw(rec, dc="none", **kw)
    fitr = M.displacement_from_fmcw(rec, dc="fit", **kw)
    a_none = M.fit_oscillation(none, f_bracket_hz=(1.5, 2.6)).amplitude_m / tr.amplitude_m - 1.0
    a_fit = M.fit_oscillation(fitr, f_bracket_hz=(1.5, 2.6)).amplitude_m / tr.amplitude_m - 1.0
    assert none.indicators.magnitude_ratio == pytest.approx(1.15, abs=0.03)
    assert abs(a_none) <= 2e-3 and 1e-2 <= abs(a_fit) <= 1e-1                                     # EMPIRICAL (observed 5.2e-4 and 3.4e-2)
    assert fitr.dc.status == "IDENTIFIED" and 0.03 <= abs(fitr.dc_offset) / fitr.dc.radius <= 0.15 and fitr.dc.residual_rms / fitr.dc.radius < 0.01
    assert any("CONSTANT |a|" in w for w in fitr.warnings) and not any("CONSTANT |a|" in w for w in none.warnings)
