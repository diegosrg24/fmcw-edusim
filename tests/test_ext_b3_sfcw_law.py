"""PB3 -- the phase law of the SFCW profile bin, the effective wavelength, the signed test on the accepted Stage 5 module, conventions. SYNTHETIC EXAMPLES.

DERIVED in fmcwsim/dsp_sfcw_motion.py (module docstring (a)-(d)); here each statement is checked against INDEPENDENT oracles:
  * numpy direct summation of the step vector with scipy windows (no FFT, no fmcwsim.dsp_window, no dsp_sfcw): the FIXED-bin phase is
    arg p[m] = theta - 4 pi (f0 + k_w df) R / c + 2 pi k_w m / M (+ pi in a sidelobe where the real kernel K < 0), independent of the straddle of the target between bins;
  * the PEAK-tracking readout (bin = the target position) has the sensitivity -4 pi f0 / c, the band centre f0 + (N-1) df / 2 is neither;
  * the accepted Stage 5 SFCW I/Q scene (constant-velocity target, receding v > 0 and approaching v < 0): the sign and the scale of the recovered displacement, with the unwrap
    count reported;
  * the settled dwell value does not depend on the generator's phase convention ('continuous', 'coherent', 'reset').
Tolerances are DERIVED beside each assertion or labelled EMPIRICAL.
"""
import math

import numpy as np
import pytest

import test_ext_b3_common as K
import test_ext_e8c_common as C8
from fmcwsim import adc
from fmcwsim import dsp_record as R
from fmcwsim import dsp_sfcw as SF
from fmcwsim import dsp_sfcw_motion as SM
from fmcwsim import ext_chain as ec
from fmcwsim import iq as iqm
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import waveform as wf

EPS = K.EPS
WINDOWS = ("rectangular", "hann", "hamming", "blackman")
EXACT_WINDOWS = ("rectangular", "hann", "blackman")          # symmetric about their centroid (the periodic Hann / Blackman have w[0] = 0); the periodic Hamming is not


def plan_for(n, df, f0=2.1475e9, t_step=0.5e-3, c=K.C0):
    return SF.SfcwPlan(f0, df, n, t_step, "coherent", 1.0e-6, 1.0, c, min_samples_per_dwell=1)


def law_tol(phase_max):
    """DERIVED rounding budget: the exponent phases (up to |phase_max| rad) are evaluated with relative error ~ 4 eps and summed with positive weights: 64 eps (|phase_max| + 1)."""
    return 64.0 * EPS * (phase_max + 1.0)


# ============================================================================================================ the phase law of a fixed bin
def test_the_periodic_hamming_window_obeys_the_law_to_its_derived_third_moment_term():
    """The periodic Hamming has an unpaired w[0]: arg p[m] - law = atan2(Im S, Re S) with S = sum w e^{-j alpha (k - k_w)}; the first non-vanishing term of the cumulant expansion is
    (alpha^3 / 6) mu3 / K (mu3 = third central moment of the weights, K = Re S / sum w): DERIVED; the O(alpha^5) remainder is covered by the EMPIRICAL factor 1.5 (observed ratio < 1.05)."""
    n, df, f0 = 100, 5.05e6, 2.1475e9
    p = plan_for(n, df, f0)
    M = 4 * n
    w = K.np_window("hamming", n)
    kw = float(np.sum(np.arange(n) * w) / np.sum(w))
    mu3 = float(np.sum(w * (np.arange(n) - kw) ** 3) / np.sum(w))
    assert abs(mu3) > 1.0                                               # the window is genuinely asymmetric about its centroid
    rng = np.random.default_rng(7)
    ratios = []
    for _ in range(12):
        m = int(rng.integers(3, M // 4))
        off = rng.uniform(0.2, 1.8)                                      # |x - m| in padded bins (0.05 ... 0.45 cell)
        sgn = rng.choice([-1.0, 1.0])
        x = m + sgn * off
        r = x * p.c_mps / (2.0 * M * p.df_hz)
        pm = K.direct_bin(K.step_vector(p, r, 0.0), m, M, "hamming")
        d = float(K.wrap(np.angle(pm) - SM.bin_phase_law_rad(p, r, m, M, "hamming")))
        alpha = 2.0 * math.pi * (x - m) / M
        kern = float(np.real(np.sum(w * np.exp(-1j * alpha * (np.arange(n) - kw))) / np.sum(w)))
        pred = (alpha ** 3 / 6.0) * mu3 / kern * (-1.0) ** 0                # sign: S = K - j (alpha^3/6)... see the check below: only |.| is asserted
        assert abs(d) <= 1.5 * abs(pred) + 1e-12, (d, pred)
        ratios.append(abs(d) / abs(pred))
    assert 0.5 < max(ratios) <= 1.5                                       # the bound is informative (not vacuous)


@pytest.mark.parametrize("name", EXACT_WINDOWS)
@pytest.mark.parametrize("n,df,f0", [(100, 5.05e6, 2.1475e9), (8, 500.0, 1000.0), (33, 2.0e6, 5.8e9)])
def test_fixed_bin_phase_equals_the_derived_law_inside_the_main_lobe(name, n, df, f0):
    """arg p[m] = theta - 4 pi (f0 + k_w df) R / c + 2 pi k_w m / M against direct numpy summation (scipy periodic windows), for targets up to 0.45 cell from the bin."""
    p = plan_for(n, df, f0)
    M = 4 * n
    rng = np.random.default_rng(12345 + n)
    theta = 0.7
    worst = 0.0
    for _ in range(12):
        m = int(rng.integers(3, M // 4))
        off = rng.uniform(-0.45, 0.45) * M / n                              # bins of the padded grid: |off| < 0.45 cell
        x = m + off
        r = x * p.c_mps / (2.0 * M * p.df_hz)
        zk = K.step_vector(p, r, theta)
        pm = K.direct_bin(zk, m, M, name)
        law = SM.bin_phase_law_rad(p, r, m, M, name) + theta
        d = float(K.wrap(np.angle(pm) - law))
        worst = max(worst, abs(d))
        assert abs(d) <= law_tol(4.0 * math.pi * (f0 + n * df) * r / p.c_mps), (name, n, m, off, d)
    assert worst >= 0.0


@pytest.mark.parametrize("name", ("rectangular", "hann"))
def test_phase_does_not_depend_on_the_straddle_inside_the_main_lobe_and_flips_by_pi_in_the_first_sidelobe(name):
    """arg p[m'] - arg p[m] = 2 pi k_w (m' - m) / M for every bin of the main lobe (the straddle only changes |p|); in the first sidelobe the real kernel K < 0 and the phase jumps by pi.
    The sign of K is read from the independent direct sum: K = Re[e^{+j alpha k_w} sum w e^{-j alpha k}] / sum w with alpha = 2 pi (x - m) / M."""
    n, M = 100, 800
    p = plan_for(n, 5.05e6)
    r = 3.0 * p.c_mps / (2.0 * M * p.df_hz) * (M / 8.0) * 0.123 + 1.234                   # an arbitrary range, x = 2 M df R / c in bins
    x = 2.0 * M * p.df_hz * r / p.c_mps
    zk = K.step_vector(p, r, 0.3)
    kw = K.centroid_np(name, n)
    w = K.np_window(name, n)
    k = np.arange(n)
    base_bin = int(round(x))
    ref_phase = float(np.angle(K.direct_bin(zk, base_bin, M, name)))
    seen_main, seen_side = 0, 0
    edge_bins = (1.0 if name == "rectangular" else 2.0) * M / n                           # first null, bins of the padded grid
    for m in range(base_bin - int(3.2 * M / n), base_bin + int(3.2 * M / n) + 1):
        if m == base_bin:
            continue
        alpha = 2.0 * math.pi * (x - m) / M
        kern = float(np.real(np.exp(1j * alpha * kw) * np.sum(w * np.exp(-1j * alpha * k))) / np.sum(w))
        if abs(kern) < 1e-3:
            continue                                                                          # too close to a null: the sign is not robust
        got = float(K.wrap(np.angle(K.direct_bin(zk, m, M, name)) - ref_phase))
        want = float(K.wrap(2.0 * math.pi * kw * (m - base_bin) / M + (math.pi if kern < 0.0 else 0.0) - (math.pi if (np.real(np.exp(1j * 2 * math.pi * (x - base_bin) / M * kw) * np.sum(w * np.exp(-1j * 2 * math.pi * (x - base_bin) / M * k))) < 0) else 0.0)))
        assert abs(float(K.wrap(got - want))) <= 1e-10, (name, m, kern, got, want)
        if abs(x - m) < edge_bins:
            seen_main += 1
        else:
            seen_side += 1
    assert seen_main >= 5 and seen_side >= 2          # both the main lobe and sidelobe bins were exercised


@pytest.mark.parametrize("name", ("rectangular", "hann", "hamming", "blackman"))
def test_fixed_bin_sensitivity_is_c_over_f_w_and_the_peak_tracking_sensitivity_is_c_over_f0(name):
    """d arg p[m] / dR at a FIXED bin is -4 pi f_w / c with f_w = f0 + k_w df (k_w = N/2 for the periodic hann / hamming / blackman, (N-1)/2 rectangular), and it equals
    -4 pi / lambda_eff of the module. Reading the profile AT the target position (peak tracking, x = x_t: direct summation at the fractional bin) has the sensitivity -4 pi f0 / c.
    The band centre f0 + (N-1) df / 2 is the reference of neither (differs by df / 2 for the periodic windows, a relative 1e-3 here, and k_w df for the peak-tracking one)."""
    n = 100
    p = plan_for(n, 5.05e6)
    M = 400
    k = np.arange(n)
    w = K.np_window(name, n)
    kw = float(np.sum(k * w) / np.sum(w))
    f_w = p.f0_hz + kw * p.df_hz
    r0, h = 3.1415, 1.0e-4
    m = int(round(2.0 * M * p.df_hz * r0 / p.c_mps))
    ph = lambda r: np.angle(K.direct_bin(K.step_vector(p, r), m, M, name))                # noqa: E731
    slope = float(K.wrap(ph(r0 + h) - ph(r0 - h))) / (2.0 * h)
    tol_s = 1e-8 if name in EXACT_WINDOWS else 1e-4          # the periodic Hamming obeys the law to its third-moment term (previous test): EMPIRICAL 1e-4 on the slope (observed 3e-6)
    assert slope == pytest.approx(-4.0 * math.pi * f_w / p.c_mps, rel=tol_s)
    lam = SM.effective_wavelength_sfcw(p, name)
    assert lam == pytest.approx(p.c_mps / f_w, rel=1e-14) and slope == pytest.approx(-4.0 * math.pi / lam, rel=tol_s)
    assert SM.weight_centroid_step(name, n) == pytest.approx(kw, rel=1e-14)
    # peak tracking: the bin follows the target (fractional position x_t = 2 M df R / c)
    def tracked(r):
        x_t = 2.0 * M * p.df_hz * r / p.c_mps
        return np.angle(K.direct_bin(K.step_vector(p, r), x_t, M, name))
    slope_pk = float(K.wrap(tracked(r0 + h) - tracked(r0 - h))) / (2.0 * h)
    assert slope_pk == pytest.approx(-4.0 * math.pi * p.f0_hz / p.c_mps, rel=1e-8)
    # the band centre is not the reference
    assert p.f_centre_hz == p.f0_hz + 0.5 * (n - 1) * p.df_hz
    assert f_w - p.f_centre_hz == pytest.approx((kw - 0.5 * (n - 1)) * p.df_hz, rel=1e-10, abs=1e-3)         # always the offset of the weight centroid from the band centre
    if name in ("hann", "blackman"):                                                                     # symmetric periodic windows (w[0] = 0): centroid N / 2
        assert f_w - p.f_centre_hz == pytest.approx(0.5 * p.df_hz, rel=1e-12)
        assert abs(p.c_mps / p.f_centre_hz / lam - 1.0) == pytest.approx(0.5 * p.df_hz / p.f_centre_hz, rel=1e-3)
    elif name == "rectangular":
        assert f_w == pytest.approx(p.f_centre_hz, rel=1e-15)
    else:                                                                                                # the periodic Hamming: the unpaired w[0] moves the centroid below N / 2
        assert 0.0 < f_w - p.f_centre_hz < 0.5 * p.df_hz
    assert abs(f_w / p.f0_hz - 1.0) > 0.1           # a peak-phase reader using f0 would mis-scale the displacement by 11 % (laboratory-like band)


def test_the_wavelength_helper_is_independent_of_the_straddle_of_a_moving_target():
    """Over 40 positions within +-0.4 cell of one bin the phase increment between two ranges is the same -4 pi dR / lambda_eff (the straddle only changes the amplitude)."""
    n, M = 100, 400
    p = plan_for(n, 5.05e6)
    lam = SM.effective_wavelength_sfcw(p, "hann")
    dr = 2.0e-3
    base = 2.2
    m = int(round(2.0 * M * p.df_hz * base / p.c_mps))
    r_bin = m * p.c_mps / (2.0 * M * p.df_hz)
    for off in np.linspace(-0.4, 0.4, 40) * p.resolution_cell_m:
        a = np.angle(K.direct_bin(K.step_vector(p, r_bin + off + dr), m, M, "hann"))
        b = np.angle(K.direct_bin(K.step_vector(p, r_bin + off), m, M, "hann"))
        assert float(K.wrap(a - b)) == pytest.approx(-4.0 * math.pi * dr / lam, rel=1e-6)          # rounding: 1e-13 rad of a 0.2 rad increment


def test_the_taper_centroid_includes_the_amplitude_and_the_helper_validates_its_input():
    n = 100
    a = 1.0 / (2.1475e9 + np.arange(n) * 5.05e6)                    # a_k ~ 1 / f_k (the radar equation of the laboratory-like band)
    kg = SM.weight_centroid_step("hann", n, a)
    assert kg == pytest.approx(K.centroid_np("hann", n, a), rel=1e-14)
    assert kg < SM.weight_centroid_step("hann", n) and kg > 0.0
    shift = kg - n / 2
    # first-order: shift = (d ln a / dk) sigma_w^2 = -(df / f_c) sigma_w^2 with sigma_w^2 the variance of the Hann weights about N/2 (numpy)
    w = K.np_window("hann", n)
    var = float(np.sum(w * (np.arange(n) - n / 2) ** 2) / np.sum(w))
    assert shift == pytest.approx(-(5.05e6 / 2.4e9) * var, rel=0.02)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.weight_centroid_step("hann", n, a[:-1])
    assert e.value.parameter == "step_amplitudes"
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.weight_centroid_step("kaiser", n)
    assert e.value.parameter == "window"


# ============================================================================================= signed test: accepted Stage 5 module
SC_T, SC_N, SC_DF, SC_F0 = 2.0e-3, 8, 500.0, 1000.0
SC_W = wf.example_sfcw_scaled(SC_T)
SC_FS = 2000.0
SC_T0 = SC_T / 8.0                                                    # samples at u = 0.25, 0.75, 1.25, 1.75 ms of every dwell


def stage5_record(r_ref, v, n_sweeps=110, bits=14):
    """Digitalized record of the ACCEPTED Stage 5 I/Q mixer (stage5.simulate, constant-velocity target, 'coherent' SFCW) through an ideal ADC pair."""
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(SC_W, C8.TXC, C8.ANT, 0.003, (s3.TargetSpec(r_ref, v),), c=C8.C_S, delay_model="exact", phase_model="coherent"),
                         antenna=C8.ANT_SA, chain=C8.EX_CHAIN, noise=None)
    cfg = s5.Stage5Config(c4, C8.MULT, iqm.IQConfig(), md.DelayConfig(), ml.LeakageConfig())
    n = n_sweeps * SC_N * 4
    t = SC_T0 + np.arange(n) / SC_FS
    z = np.asarray(s5.simulate(cfg, t).complex_difference_v)
    assert np.all(np.isfinite(z))
    vref = 1.5 * float(np.max(np.abs(z)))
    acfg = adc.ADCConfig(bits, vref)
    rec = R.from_adc_output((adc.quantize(z.real, acfg), adc.quantize(z.imag, acfg)), SC_FS, SC_T0)
    return rec, z, acfg


def sc_plan():
    return SF.SfcwPlan.from_waveform(SC_W, phase_convention="coherent", settle_s=1.0e-3, max_range_m=0.9 * 0.5, c_mps=C8.C_S, min_samples_per_dwell=1)


@pytest.mark.parametrize("v", (+0.1, -0.1))
def test_stage5_constant_velocity_scene_sign_scale_and_unwrap(v):
    """ACCEPTED Stage 5 (stage5.simulate): a target receding (v > 0) or approaching (v < 0) at 10 cm/s over 110 sweeps (1.76 s) moves 0.176 m (1.4 cells, lambda_eff / 2 = 0.167 m): the
    total phase excursion 4 pi dR / lambda_eff = 6.6 rad exceeds 2 pi, so the explicit unwrap performs at least one 2 pi correction; the recovered displacement has the sign of v and the
    slope v (the oracle slope is the closed-form v). The target stays inside the Hann main lobe (2 cells) of the selected bin.
    Budget of the maximum deviation from the exact retarded-time truth (DERIVED, each term beside it): quantization (asin bound, 14 bit), the exact delay 2R/(c+v) of the Stage 3
    model against the first-order phase (relative v / c of the displacement: v/c x total excursion), the neglected taper centroid shift of the weights (time_axis uses the measured
    taper: first-order cumulant, the residual is the second order, bounded by the observed < 1e-3 of the excursion: EMPIRICAL 1e-3 labelled), the first-order time correction."""
    r_ref = 0.25 if v > 0 else 0.45
    rec, z, acfg = stage5_record(r_ref, v)
    res = SM.displacement_from_sfcw(rec, sc_plan(), window="hann", n_fft=64, dc="none", centroid="measured_taper")
    x = np.asarray(res.displacement_m)
    t = np.asarray(res.t_s)
    assert res.unwrap_n_corrections >= 1 and res.displacement.ambiguity_status == "OBSERVED_STEPS_BELOW_LIMIT"
    # closed-form truth: R(t_r), c (t - t_r) = R(t_r), R(t) = r_ref + v t  ->  t_r = (t - r_ref / c) / (1 + v / c)
    t_r = (t - r_ref / C8.C_S) / (1.0 + v / C8.C_S)
    truth = r_ref + v * t_r
    truth = truth - truth.mean()
    slope = float(np.polyfit(t, x, 1)[0])
    assert np.sign(slope) == np.sign(v) and slope == pytest.approx(v, rel=5e-3)
    exc = abs(v) * (t[-1] - t[0])
    lam = res.wavelength_m
    quant = K.quant_phase_bound_m(acfg.step_v, float(np.min(np.abs(np.asarray(res.z_bin_v)))), lam)
    budget = quant + abs(v) / C8.C_S * exc + 1.0e-3 * exc
    err = float(np.max(np.abs(x - truth)))
    assert err <= budget, (err, budget, quant)
    assert err > 0.0
    # the wavelength is the derived one (not c / f0, not the band centre): the slope would be off by 11 % / 3 %
    assert abs(slope / v - 1.0) < 0.01 < abs(C8.C_S / SC_F0 / lam - 1.0)
    assert res.input_certified is False and res.displacement.route == "SLOW_TIME_SERIES"


def test_a_wrong_effective_wavelength_would_be_detected_by_the_stage5_scene():
    """Control of the oracle: with the naive lambda = c / f0 or the band-centre wavelength the slope is off by more than the tolerance of the previous test."""
    rec, z, acfg = stage5_record(0.4, 0.0625, n_sweeps=60)
    res = SM.displacement_from_sfcw(rec, sc_plan(), window="hann", n_fft=64, dc="none")
    t = np.asarray(res.t_s)
    x = np.asarray(res.displacement_m)
    slope = float(np.polyfit(t, x, 1)[0])
    naive_f0 = slope * (C8.C_S / SC_F0) / res.wavelength_m
    naive_centre = slope * (C8.C_S / sc_plan().f_centre_hz) / res.wavelength_m
    assert abs(naive_f0 - 0.0625) > 0.05 * 0.0625 and abs(naive_centre - 0.0625) > 0.02 * 0.0625


# ====================================================================================================== convention independence
@pytest.mark.parametrize("conv", ("continuous", "coherent", "reset"))
def test_the_settled_dwell_values_and_the_recovered_motion_do_not_depend_on_the_phase_convention(conv):
    """The three generator conventions give the same settled z_k (E8b, DERIVED): the displacement recovered from the E5 lab SFCW analog output (plain-array records, no ADC: an ADC would
    turn a 2e-8 V rounding difference of the absolute phases into a one-LSB flip of a code) is the same up to that rounding. DERIVED bound: the bin value differs by at most
    max_k |z_k - z'_k|, so the phase by at most asin(max |dz| / min |z|) per sweep and the displacement series (two such terms, the reference removal) by 2 (lambda / 4 pi) times it.
    The analog differences are those of the E5 fields (test-side; observed 1.6e-7 relative, the rounding of 2 pi f t at |t| up to 4 s); the claim tested is the equality of the
    recoveries within that rounding, with the SAME plan except for the declared convention."""
    n = 8000                                                  # 80 sweeps = 4 s (0.8 period): enough for the equality of two recoveries
    ref, _ = K.lab_run("single", n=n, conv="coherent")
    run, _ = K.lab_run("single", n=n, conv=conv)
    za, zb = np.asarray(ref.mixer.z_v), np.asarray(run.mixer.z_v)
    p_ref, p = K.lab_plan("coherent"), K.lab_plan(conv)
    a = SM.displacement_from_sfcw(R.from_arrays(za, K.LAB_FS, K.LAB_T0), p_ref, dc="none")
    b = SM.displacement_from_sfcw(R.from_arrays(zb, K.LAB_FS, K.LAB_T0), p, dc="none")
    assert a.n_sweeps_used == b.n_sweeps_used >= 70 and a.bin_index == b.bin_index
    rel = float(np.max(np.abs(za - zb)) / np.min(np.abs(za)))
    assert rel < 1.0e-5                                       # EMPIRICAL sanity of the analog agreement (observed 1.6e-7)
    bound = 2.0 * (a.wavelength_m / (4.0 * math.pi)) * math.asin(rel)
    diff = float(np.max(np.abs(np.asarray(a.displacement_m) - np.asarray(b.displacement_m))))
    assert diff <= bound + 1e-15, (diff, bound)
    assert b.plan.phase_convention == conv
