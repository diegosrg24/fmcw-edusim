"""Extension E8c: fmcwsim/dsp_motion.py - sinusoid fit, amplitude spectrum of the recovered motion, Jacobi-Anger sidebands, separate uncertainty quantities. SYNTHETIC.

Oracles (none sharing code with the module): mpmath Bessel functions; scipy.signal.windows / scipy.fft for the window kernel and the interpolation bias; a finite-difference
Fisher matrix (in a re-parametrised model where the phase is defined at t_ref directly, so the covariance algebra of the module is checked, not repeated); the first-order
line-noise model of a least-squares comb on orthogonal lines. Tolerances are DERIVED (justification beside) or labelled EMPIRICAL / POLICY.
"""
import math

import mpmath as mp
import numpy as np
import pytest
import scipy.fft as sfft
import scipy.signal.windows as sw

import test_ext_e8c_common as C
from fmcwsim import dsp_motion as M
from fmcwsim import dsp_range as RG
from fmcwsim import dsp_record as R
from fmcwsim import dsp_tone as T

EPS = C.EPS
LAM = C.LAM_LAB
FM, PHI = 0.2, 0.7
FS = 10.0


def record(x_r, *, n=300, dc=0.0, sigma=None, seed=1, psi0=0.3, amp=1.0, fs=FS, phi=PHI, f=FM, lam=LAM):
    t = np.arange(n) / fs
    z = C.iq_from_displacement(C.osc(t, x_r, f, phi), lam, amp=amp, psi0=psi0, dc=dc)
    if sigma:
        z = C.add_noise(z, sigma, np.random.default_rng(seed))
    return R.from_arrays(z, fs, 0.0), t


def displacement(x_r, **kw):
    rec, t = record(x_r, **kw)
    return M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none", noise_variance_v2=(kw.get("sigma") or 0.0) ** 2 or None)


def beta_of(x_r, lam=LAM):
    return 4.0 * math.pi * x_r / lam


# ================================================================================================================ spectrum
def test_spectrum_reads_the_amplitude_in_metres_and_the_resolution_is_1_over_tobs_independent_of_padding():
    res = displacement(20.0e-3)
    for window in ("rectangular", "hann", "blackman"):
        sp = M.motion_spectrum(res, window=window)
        assert sp.resolution_hz == pytest.approx(1.0 / res.t_obs_s, rel=1e-12) and sp.bin_spacing_hz == sp.resolution_hz
        assert sp.pad_factor == 8.0 and sp.n_fft == 8 * res.n and sp.grid_spacing_hz == pytest.approx(sp.resolution_hz / 8.0, rel=1e-12)
        assert sp.freq_hz[0] == 0.0 and sp.freq_hz[-1] == pytest.approx(0.5 * FS, rel=1e-12) and sp.amplitude_m.shape == sp.freq_hz.shape
        assert "RESOLUTION stays 1/T_obs" in sp.zero_padding_statement
        # whole number of periods (6): the line is bin-centred (bin 6 of 300 samples), x_hat has zero mean: amplitude and frequency are read exactly (DFT oracle, scipy)
        w = sw.get_window(window, res.n, fftbins=True)
        ref = sfft.rfft(res.displacement_m * w, 8 * res.n)
        ref = 2.0 * np.abs(ref) / np.sum(w)
        ref[0] /= 2.0                                                            # dsp_spectrum does not double the DC and Nyquist bins
        ref[-1] /= 2.0
        assert np.max(np.abs(sp.amplitude_m - ref)) <= 16.0 * EPS * math.log2(8 * res.n) * 20.0e-3 * 4.0
        # the interpolated peak against the MAXIMUM of the exact windowed spectrum of the real tone (tone + its image at -f), found on a 256x padded scipy grid: the parabolic interpolation
        # differs from that maximum by at most twice the deterministic single-line bias bound (the image only bends the local shape slightly)
        fine = 2.0 * np.abs(sfft.rfft(res.displacement_m * w, 256 * res.n)) / np.sum(w)
        ff = np.arange(fine.size) * FS / (256 * res.n)
        sel = (ff > 0.5 * FM) & (ff < 2.0 * FM)
        jm = int(np.argmax(np.where(sel, fine, 0.0)))
        assert abs(sp.peak_hz - ff[jm]) <= 2.0 * sp.interpolation_bias_bound_hz + 2.0 * (FS / (256 * res.n))
        assert abs(sp.peak_amplitude_m - fine[jm]) <= 1.0e-4 * 20.0e-3
        # the maximum itself is displaced from the true line by the image at -f: |W(x)| for x in 11 ... 13 bins (scipy kernel) bounds its relative size
        kern = np.abs(sfft.fft(w, 64 * res.n))
        image = float(np.max(kern[int(10.9 * 64):int(13.1 * 64)])) / kern[0]
        assert abs(sp.peak_amplitude_m - 20.0e-3) <= 20.0e-3 * (image + 1e-4)                  # the image adds at most its relative kernel value to the amplitude
        assert sp.interpolation_bias_bound_hz == pytest.approx(RG.parabolic_bias_bound_bins(window, n=res.n, grid_step_bins=1.0 / 8.0) * sp.resolution_hz, rel=1e-12)


def test_off_bin_tone_interpolation_error_is_inside_the_deterministic_bound_and_scalloping_is_corrected():
    n = 263                                                           # 5.26 periods: the line sits 0.26 bin off the bins of the unpadded DFT and 0.24 bin off the 2x grid
    res = displacement(20.0e-3, n=n)
    for window in ("hann", "hamming", "blackman"):
        sp = M.motion_spectrum(res, window=window, n_fft=2 * n)         # coarse padding x2: the grid is 0.5 bin
        w = sw.get_window(window, n, fftbins=True)
        fine = 2.0 * np.abs(sfft.rfft(res.displacement_m * w, 256 * n)) / np.sum(w)
        ff = np.arange(fine.size) * FS / (256 * n)
        jm = int(np.argmax(np.where((ff > 0.5 * FM) & (ff < 2.0 * FM), fine, 0.0)))
        assert abs(sp.peak_hz - ff[jm]) <= 2.0 * sp.interpolation_bias_bound_hz + 2.0 * (FS / (256 * n))      # vs the maximum of the exact windowed spectrum (tone + image), 256x padded
        raw_err = abs(sp.peak_grid_amplitude_m - fine[jm]) / fine[jm]
        cor_err = abs(sp.peak_amplitude_m - fine[jm]) / fine[jm]
        assert raw_err > 1e-3 and cor_err <= 0.1 * raw_err + 2e-4      # the scalloping loss of the 2x grid is removed by the exact kernel at the interpolated offset (EMPIRICAL 2e-4 floor: offset error x kernel slope)
        assert sp.peak_status == "EVALUATED" and sp.interpolation == "log"
    spn = M.motion_spectrum(res, window="hann", interpolation="none")
    assert spn.peak_status == "COARSE_ONLY" and spn.peak_hz == spn.peak_grid_hz and spn.peak_amplitude_m >= spn.peak_grid_amplitude_m


def test_zero_padding_does_not_resolve_two_lines_closer_than_the_cell_and_a_longer_record_does():
    fs, f1 = 10.0, 1.0

    def two_lines(n):
        t = np.arange(n) / fs
        x = np.sin(C.TWO_PI * f1 * t) + np.sin(C.TWO_PI * (f1 + 0.5 * fs / 200) * t + 0.4)       # separation 0.5 bin of a 200-sample record
        return R.from_arrays(x, fs, 0.0)

    def n_maxima(sp):
        a = sp.amplitude_m
        sel = (sp.freq_hz > 0.5 * f1) & (sp.freq_hz < 2.0 * f1)
        a = a[sel]
        pk = (a[1:-1] > a[:-2]) & (a[1:-1] > a[2:]) & (a[1:-1] > 0.5 * np.max(a))                  # main-lobe maxima above half of the highest (sidelobe ripples excluded)
        return int(np.count_nonzero(pk))

    for pad in (1, 8, 64):
        sp = M.motion_spectrum(two_lines(200), window="rectangular", n_fft=200 * pad)
        assert n_maxima(sp) == 1                                    # one maximum whatever the padding
    sp4 = M.motion_spectrum(two_lines(800), window="rectangular", n_fft=800 * 8)       # the same lines with a 4 x longer record: separation 2 bins
    assert n_maxima(sp4) == 2                                         # separation 2 bins of the longer record: the rectangular-window sinc of one line is zero at the other
    assert sp4.resolution_hz == pytest.approx(fs / 800) and 0.5 * fs / 200 / sp4.resolution_hz == pytest.approx(2.0)


def test_harmonic_content_of_a_non_sinusoidal_motion_and_of_an_uncompensated_static_return():
    n, t = 300, np.arange(300) / FS
    d = C.osc(t, 20.0e-3, FM, PHI) + C.osc(t, 2.0e-3, 2.0 * FM, 0.3)             # a 10 % second harmonic in the MOTION
    z = C.iq_from_displacement(d, LAM, psi0=0.3)
    res = M.displacement_from_cw_iq(R.from_arrays(z, FS, 0.0), wavelength_m=LAM, dc="none")
    sp = M.motion_spectrum(res, window="hann", n_harmonics=5)
    h2 = sp.harmonics[0]
    assert h2.order == 2 and h2.status == "ABOVE_FLOOR" and h2.amplitude_m == pytest.approx(2.0e-3, rel=2e-3)    # 2e-3: Hann leakage of the 6-bin-apart lines is < 1e-4
    assert h2.ratio_db == pytest.approx(20.0 * math.log10(0.1), abs=0.05) and h2.frequency_hz == pytest.approx(2.0 * sp.peak_hz, rel=1e-12)
    kern = np.abs(sfft.fft(sw.get_window("hann", 300, fftbins=True), 64 * 300))
    leak = float(np.max(kern[int(4.0 * 64):int(9.0 * 64)])) / kern[0]                     # Hann kernel 4 ... 9 bins from a line (the harmonics read a window of +-1 bin around k f)
    assert all(h.amplitude_m <= (22.0e-3) * leak + 1e-9 for h in sp.harmonics[1:])      # noise-free: only the window leakage of the two lines is left
    # an uncompensated static return makes the RECOVERED motion non-sinusoidal: the second harmonic is an artefact of the recovery
    # first order in the static return D (relative to the line amplitude a = 1): phase error e(th) = Im(D' exp(j beta sin th)), D' = D exp(-j psi0); its odd harmonics are
    # Re(D') 2 J_k(beta) sin(k th) (sin(beta sin th) = 2 sum J_(2k+1) sin((2k+1) th)), so the RECOVERED motion acquires a 3rd harmonic of amplitude lambda / (4 pi) |Re D'| 2 |J_3(beta)|
    dcv = 0.05 + 0.02j
    zc = C.iq_from_displacement(C.osc(t, 20.0e-3, FM, PHI), LAM, psi0=0.3, dc=dcv)
    bad = M.displacement_from_cw_iq(R.from_arrays(zc, FS, 0.0), wavelength_m=LAM, dc="none")
    good = M.displacement_from_cw_iq(R.from_arrays(zc, FS, 0.0), wavelength_m=LAM, dc=dcv)
    hb = M.motion_spectrum(bad, window="hann", n_harmonics=3).harmonics[1]
    hg = M.motion_spectrum(good, window="hann", n_harmonics=3).harmonics[1]
    pred = LAM / (4.0 * math.pi) * abs((dcv * np.exp(-0.3j)).real) * 2.0 * abs(C.jn(3, beta_of(20.0e-3)))
    assert hb.order == 3 and abs(hb.amplitude_m / pred - 1.0) <= 0.2        # 20 %: the second-order terms in |D| = 0.054 (MODEL); observed 9 %
    assert hg.amplitude_m <= 22.0e-3 * leak + 1e-9 and hb.amplitude_m > 10.0 * hg.amplitude_m                # compensated: only the window leakage of the fundamental is left


def test_harmonics_above_nyquist_are_not_evaluated_and_a_noise_only_line_is_below_the_floor():
    fs = 2.4                                                          # 12 samples per period of 0.2 Hz: Nyquist 1.2 Hz
    t = np.arange(60) / fs
    x = 5.0e-3 * np.sin(C.TWO_PI * FM * t + 0.3) + 1.0e-4 * np.random.default_rng(3).standard_normal(60)
    sp = M.motion_spectrum(R.from_arrays(x, fs, 0.0), window="hann", n_harmonics=8)
    top = sp.harmonics[-1]
    assert top.order == 8 and top.status == "NOT_EVALUATED" and "Nyquist" in top.reason and math.isnan(top.amplitude_m)
    t2 = np.arange(300) / FS
    x2 = 5.0e-3 * np.sin(C.TWO_PI * FM * t2 + 0.3) + 1.0e-4 * np.random.default_rng(3).standard_normal(300)
    sp2 = M.motion_spectrum(R.from_arrays(x2, FS, 0.0), window="hann", n_harmonics=3)
    assert sp2.harmonics[0].status == "BELOW_FLOOR" and sp2.harmonics[1].status == "BELOW_FLOOR" and math.isfinite(sp2.noise_floor_median_m)
    assert sp2.harmonics[0].amplitude_m < M.HARMONIC_FLOOR_FACTOR * sp2.noise_floor_median_m


def test_spectrum_refusals():
    res = displacement(20.0e-3)
    for kw, p in ((dict(window="kaiser"), "window"), (dict(interpolation="cubic"), "interpolation"), (dict(n_harmonics=0), "n_harmonics"), (dict(n_fft=10), "n_fft")):
        with pytest.raises(M.MotionRefusal) as ei:
            M.motion_spectrum(res, **kw)
        assert ei.value.parameter == p
    with pytest.raises(M.MotionRefusal):
        M.motion_spectrum(R.from_arrays(np.ones(100, dtype=complex), 1.0))


# ================================================================================================================ fit + uncertainty
def test_default_bracket_comes_from_the_spectrum_peak_and_gives_the_same_fit():
    res = displacement(20.0e-3)
    a = M.fit_oscillation(res)
    b = M.fit_oscillation(res, f_bracket_hz=(a.bracket_hz[0], a.bracket_hz[1]))
    assert "spectral peak" in a.bracket_source and b.bracket_source == "DECLARED bracket"
    assert a.f_hz == b.f_hz and a.amplitude_m == b.amplitude_m and a.phase_rad == b.phase_rad
    assert a.bracket_hz[1] - a.bracket_hz[0] == pytest.approx(3.0 / 30.0, rel=1e-9)             # +- 1.5 bins of 1/30 Hz


def test_a_bracket_that_the_estimate_hits_flags_the_fit_and_invalid_brackets_are_refused():
    res = displacement(20.0e-3)
    fit = M.fit_oscillation(res, f_bracket_hz=(0.1, 0.2005))
    assert fit.status == "SUSPECT" and any("bracket edge" in w for w in fit.warnings)
    for br, p in (((0.3, 0.1), "f_bracket_hz"), ((0.1,), "f_bracket_hz"), ("a", "f_bracket_hz"), ((6.0, 8.0), "f_bracket_hz")):
        with pytest.raises(M.MotionRefusal) as ei:
            M.fit_oscillation(res, f_bracket_hz=br)
        assert ei.value.parameter == p
    with pytest.raises(M.MotionRefusal) as e2:
        M.fit_oscillation(res, n_params=2)
    assert e2.value.parameter == "n_params"


def test_crb_frequency_equals_dsp_tone_exact_and_phase_variance_at_t_ref_matches_the_reparametrised_finite_difference_oracle():
    sigma_c = math.sqrt(1.0e-4)
    res = displacement(20.0e-3, sigma=sigma_c, seed=11)
    fit0 = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    sx = res.displacement_noise_std_m
    exact = math.sqrt(T.crb_frequency_exact("real", fit0.amplitude_m, sx ** 2, FS, 300, fit0.f_hz, fit0.theta0_rad, True))
    assert fit0.uncertainty.crb_std_f_hz == pytest.approx(exact, rel=1e-12) and fit0.crb.crb_std_hz == pytest.approx(exact, rel=1e-12)
    for t_ref in (0.0, 12.0, -9.0):
        fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28), t_ref_s=t_ref)
        k = np.arange(300.0)
        # model with the phase defined at t_ref: x = A sin(2 pi f (k / fs - t_ref) + phi_ref) + c = A cos(2 pi f (k / fs) + theta_ref) + c, theta_ref = phi_ref - 2 pi f t_ref - pi / 2
        # but (phi_ref, f) are then the parameters: build the Jacobian in (A, phi_ref, f) directly by finite differences
        a, f, phi_ref = fit.amplitude_m, fit.f_hz, fit.phase_rad

        def model(p):
            return p[0] * np.sin(C.TWO_PI * p[2] * (k / FS - t_ref) + p[1]) + p[3]

        p0 = np.array([a, phi_ref, f, 0.0])
        hs = np.array([1e-6 * a, 1e-6, 1e-6 * f, 1e-6 * a])
        cols = []
        for i in range(4):
            dp = np.zeros(4)
            dp[i] = hs[i]
            cols.append((model(p0 + dp) - model(p0 - dp)) / (2.0 * hs[i]))
        g = np.vstack(cols)
        inv = np.linalg.inv(g @ g.T / sx ** 2)
        assert fit.uncertainty.crb_std_phase_rad == pytest.approx(math.sqrt(inv[1, 1]), rel=2e-3)
        assert fit.uncertainty.crb_std_amplitude_m == pytest.approx(math.sqrt(inv[0, 0]), rel=2e-3)
        assert fit.uncertainty.crb_std_f_hz == pytest.approx(math.sqrt(inv[2, 2]), rel=2e-3)
    # the phase uncertainty grows with the distance of t_ref from the middle of the record (the f - phi covariance), and is smallest at the centre
    s = [M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28), t_ref_s=tr).uncertainty.crb_std_phase_rad for tr in (res.t0_s + 0.5 * res.t_obs_s, res.t0_s, 100.0)]
    assert s[0] < s[1] < s[2]


def test_uncertainty_quantities_are_separate_and_the_estimator_one_is_not_evaluated_without_a_noise_variance():
    sigma_c = math.sqrt(1.0e-4)
    res = displacement(20.0e-3, sigma=sigma_c, seed=2)
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    sp = M.motion_spectrum(res, window="hann")
    u = M.motion_uncertainty(fit, sp)
    assert u.frequency_resolution_hz == pytest.approx(1.0 / 30.0, rel=1e-12) and u.bin_spacing_hz == pytest.approx(1.0 / 30.0, rel=1e-12)
    assert u.grid_spacing_hz == pytest.approx(1.0 / 240.0, rel=1e-12) and u.pad_factor == 8.0 and u.interpolation_bias_bound_hz == sp.interpolation_bias_bound_hz
    assert u.step_limit_displacement_m == pytest.approx(LAM / 4.0) and u.absolute_ambiguity_m == pytest.approx(LAM / 2.0)
    assert abs(u.period_s - 5.0) <= 5.0 * u.crb_std_f_hz / FM ** 2 and abs(u.periods - 6.0) <= 5.0 * 30.0 * u.crb_std_f_hz         # the period is 1 / f_hat: 5 sigma_CRB of f propagated
    assert len({u.frequency_resolution_hz, u.grid_spacing_hz, u.crb_std_f_hz, u.interpolation_bias_bound_hz}) == 4        # four different numbers: nothing is merged
    assert u.crb_std_f_hz < 1e-3 * u.frequency_resolution_hz                       # the estimator std is orders of magnitude below the physical resolution (high SNR)
    assert "different" in u.different_quantities and u.kinds["crb"] == "model_prediction" and u.kinds["resolution"] == "deterministic_value"
    assert fit.uncertainty.grid_spacing_hz is None and fit.uncertainty.interpolation_bias_bound_hz is None              # no spectrum: not invented
    assert fit.uncertainty.peak_bias_bound_hz is None and u.peak_bias_bound_hz == sp.peak_bias_bound_hz and math.isfinite(u.peak_bias_bound_hz)
    assert u.peak_bias_bound_hz > u.interpolation_bias_bound_hz > 0.0 and sp.kinds["peak_bias_bound"] == "bound"      # the real-record bound adds the leakage term to the single-line one
    # no noise information: NOT_EVALUATED with the reason, the other quantities remain
    rec, _ = record(20.0e-3)
    quiet = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none")
    assert quiet.noise_status == "NOT_EVALUATED"
    fq = M.fit_oscillation(quiet, f_bracket_hz=(0.15, 0.28))
    assert fq.uncertainty.estimator_status == "NOT_EVALUATED" and "no CRB" in fq.uncertainty.estimator_reason and math.isnan(fq.uncertainty.crb_std_amplitude_m)
    assert fq.uncertainty.frequency_resolution_hz == pytest.approx(1.0 / 30.0, rel=1e-12) and fq.crb is None
    # a declared displacement-noise std enables it for a plain real record
    fr = M.fit_oscillation(R.from_arrays(np.asarray(quiet.displacement_m), FS, 0.0), f_bracket_hz=(0.15, 0.28), noise_std_m=1.0e-5)
    assert fr.uncertainty.estimator_status == "EVALUATED" and fr.wavelength_m is None and fr.beta_rad is None and fr.peak_doppler_hz is None
    with pytest.raises(M.MotionRefusal):
        M.motion_uncertainty("fit")


def test_three_independent_estimators_agree_on_a_noise_free_record_each_within_its_own_tolerance():
    res = displacement(20.0e-3)
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    sp = M.motion_spectrum(res, window="hann")
    rec, _ = record(20.0e-3)
    sb = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28))
    # E8TM-02: the spectral peak error is bounded by peak_bias_bound_hz (parabolic interpolation + first-order image / DC leakage), with NO ad hoc slack
    assert abs(fit.f_hz - FM) <= 1e-9 and abs(sb.f_hz - FM) <= 1e-9 and abs(sp.peak_hz - FM) <= sp.peak_bias_bound_hz
    assert fit.amplitude_m == pytest.approx(20.0e-3, rel=1e-9) and sb.x_r_m == pytest.approx(20.0e-3, rel=1e-6) and sp.peak_amplitude_m == pytest.approx(20.0e-3, rel=1e-3)


def _real_sinusoid(n, theta, mean, amp=1.0e-2, f=FM, fs=FS):
    t = np.arange(n) / fs
    x = amp * np.cos(2.0 * math.pi * f * t + theta) + mean
    return x - x.mean() if mean == 0.0 else x          # mean == 0.0: the recovered-displacement convention (sample mean removed); else a record with a constant


@pytest.mark.parametrize("window,ns", [("hann", (176, 189, 214, 251, 289, 333, 401, 600)), ("blackman", (230, 251, 289, 333, 401, 600)),
                                       ("rectangular", (120, 151, 189, 214, 251, 289, 401, 600))])
def test_peak_bias_bound_bounds_the_frequency_error_of_one_real_sinusoid_and_the_single_line_bound_does_not(window, ns):
    """E8TM-02: oracle = the TRUE frequency (known to the test), 3 phases x {mean removed, constant 4 mm} x record lengths of 3.5 - 12 periods of the 0.2 Hz laboratory case
    (fs = 10 Hz; the Blackman lines start at 4.6 periods = guard + 1 bins). peak_bias_bound_hz (interpolation + first-order image / DC leakage, DERIVED) bounds every error; the
    single-complex-line interpolation_bias_bound_hz alone is exceeded by up to x100 (the finding). It is informative: the largest error / bound ratio of the sweep is >= 0.3
    (EMPIRICAL: observed 0.83 - 0.97)."""
    ratio, exceeds = 0.0, 0.0
    for n in ns:
        for th in (0.0, 0.9, 2.1):
            for mean in (0.0, 4.0e-3):
                sp = M.motion_spectrum(R.from_arrays(_real_sinusoid(n, th, mean), FS, 0.0), window=window, n_harmonics=1)
                b, err = sp.peak_bias_bound_hz, abs(sp.peak_hz - FM)
                assert math.isfinite(b) and sp.peak_status == "EVALUATED" and b == pytest.approx(sp.interpolation_bias_bound_hz + sp.leakage_bias_bound_hz, rel=1e-12)
                assert err <= b, (window, n, th, mean, err, b)
                ratio = max(ratio, err / b)
                exceeds = max(exceeds, err / sp.interpolation_bias_bound_hz)
    assert ratio >= 0.3
    assert exceeds > 3.0                      # the single-line bound is NOT a bound for the real record (observed x30 - x100 at 3.5 - 5 periods)


def test_leakage_bound_against_the_exact_scipy_spectrum_maximum_and_its_refusals():
    n = 263                                                             # 5.26 periods of 0.2 Hz at 10 Hz
    x = _real_sinusoid(n, 0.9, 0.0)
    w = sw.get_window("hann", n, fftbins=True)
    fine = np.abs(sfft.rfft(x * w, 256 * n))                             # exact spectrum of tone + image + DC residue, 256x padded: its maximum is the quantity bounded by the leakage term
    ff = np.arange(fine.size) * FS / (256 * n)
    jm = int(np.argmax(np.where((ff > 0.5 * FM) & (ff < 2.0 * FM), fine, 0.0)))
    sp = M.motion_spectrum(R.from_arrays(x, FS, 0.0), window="hann", n_harmonics=1)
    shift = abs(ff[jm] - FM)
    assert shift <= sp.leakage_bias_bound_hz + FS / (256 * n)            # the grid of the oracle: one fine step
    assert shift >= 0.3 * sp.leakage_bias_bound_hz                      # informative (observed ratio 0.8)
    assert "image" in sp.peak_bias_note and "symmetric window" in sp.peak_bias_note
    # NOT_EVALUATED, never a silent number: an asymmetric window (periodic Hamming), a line too close to DC for the window, a coarse peak
    ham = M.motion_spectrum(R.from_arrays(x, FS, 0.0), window="hamming", n_harmonics=1)
    assert math.isnan(ham.leakage_bias_bound_hz) and math.isnan(ham.peak_bias_bound_hz) and "NOT_EVALUATED" in ham.peak_bias_note and "symmetric" in ham.peak_bias_note
    assert math.isfinite(ham.interpolation_bias_bound_hz)               # the single-line bound is still reported, as what it is
    short = M.motion_spectrum(R.from_arrays(_real_sinusoid(100, 0.9, 0.0), FS, 0.0), window="blackman", n_harmonics=1)      # 2 periods: f = 2 bins < guard + 1 = 4 bins
    assert math.isnan(short.peak_bias_bound_hz) and "DC lobe overlaps" in short.peak_bias_note
    coarse = M.motion_spectrum(R.from_arrays(x, FS, 0.0), window="hann", interpolation="none", n_harmonics=1)
    assert coarse.peak_status == "COARSE_ONLY" and math.isnan(coarse.peak_bias_bound_hz) and "COARSE_ONLY" in coarse.peak_bias_note


# ================================================================================================================ Jacobi-Anger
def tail_power_amp(beta, n_ord):
    """sum_{|m| > n_ord} |J_m(beta)| (mpmath, 40 digits): the sup-norm bound of the truncated part of the Jacobi-Anger series."""
    return float(sum(abs(mp.besselj(m, beta)) for m in range(n_ord + 1, n_ord + 60)))


def test_bessel_line_amplitudes_of_the_baseband_match_mpmath_noise_free():
    """z = exp(j psi0 - j beta sin th): lines at +- m f_m of amplitude a |J_m(beta)| (a = 1). Integer number of periods (6 in 300 samples): the harmonic columns exp(j 2 pi m k / 50)
    are exactly orthogonal, so the least-squares line m equals the DFT coefficient of the series; the truncation at order N leaves an error of at most sum_{|m|>N} |J_m|
    (DERIVED: sup-norm of the omitted terms, columns orthogonal) plus the frequency mismatch of the profile search (<= 1e-9 Hz: relative phase 2 pi m df T / 2 <= 1e-6 at m = 8)."""
    for x_r in (6.0e-3, 20.0e-3, 60.0e-3):
        beta = beta_of(x_r)
        rec, _ = record(x_r)
        n_ord = 22
        sb = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.18, 0.22), max_order=n_ord, noise_variance_v2=1e-14)
        tail = tail_power_amp(beta, n_ord)
        jmax = max(abs(C.jn(m_, beta)) for m_ in range(0, 6))
        tol_f_leak = C.TWO_PI * 1.0e-9 * 30.0 * jmax          # a frequency mismatch df of the profile search (<= 1e-9 Hz, EMPIRICAL; observed 6e-11) mixes the lines by <= 2 pi df T max|J|
        for m_ord in range(1, n_ord + 1):
            for sgn in (+1, -1):
                got = sb.line_magnitude_v[n_ord + sgn * m_ord]
                assert abs(got - abs(C.jn(m_ord, beta))) <= tail + tol_f_leak + 1e-12, (x_r, m_ord, sgn)
        assert abs(sb.f_hz - FM) <= 1e-9
        assert abs(sb.beta_rad - beta) <= 10.0 * tail + 1e-7, (x_r, sb.beta_rad - beta)
        assert sb.x_r_m == pytest.approx(sb.beta_rad * LAM / (4.0 * math.pi), rel=1e-14) and sb.kind == "iq" and sb.status == "IDENTIFIED"
        assert sb.amplitude_v == pytest.approx(1.0, abs=10.0 * tail + 1e-7)


def sigma_beta_model(beta, a, sigma_c2, n_samples, n_ord, use_carrier=False):
    """Independent magnitude-only Fisher information of (a, beta) from the lines +-m (m = 1 ... n_ord) of an orthogonal least-squares comb: each line amplitude has
    variance sigma_line^2 / 2 with sigma_line^2 = sigma_c^2 / N (circular complex noise of total variance sigma_c^2): sigma_beta^2 = [F^-1]_beta,beta (central differences)."""
    def lines(p):
        return np.array([p[0] * abs(float(mp.besselj(m, p[1]))) for m in range(1, n_ord + 1) for _ in (0, 1)]
                        + ([p[0] * abs(float(mp.besselj(0, p[1])))] if use_carrier else []))

    p0 = np.array([a, beta])
    cols = []
    for i, h in enumerate((1e-6 * a, 1e-6)):
        dp = np.zeros(2)
        dp[i] = h
        cols.append((lines(p0 + dp) - lines(p0 - dp)) / (2.0 * h))
    g = np.vstack(cols)
    return math.sqrt(np.linalg.inv(g @ g.T / (0.5 * sigma_c2 / n_samples))[1, 1])


def test_large_beta_sideband_estimate_with_noise_is_within_the_independent_magnitude_crb_scale_and_monte_carlo_variance_matches():
    x_r = 0.06                                                        # beta = 6.04: unwrap-free route for a large phase excursion
    beta = beta_of(x_r)
    sigma_c = math.sqrt(1.0e-4)
    n_ord = 14
    sb_beta = sigma_beta_model(beta, 1.0, sigma_c ** 2, 300, n_ord)
    errs = []
    m = 120
    for s in range(m):
        rec, _ = record(x_r, sigma=sigma_c, seed=500 + s)
        sb = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.17, 0.23), max_order=n_ord, noise_variance_v2=sigma_c ** 2)
        errs.append(sb.beta_rad - beta)
        assert sb.status in ("IDENTIFIED", "FLAGGED")
    errs = np.array(errs)
    se = math.sqrt(2.0 / (m - 1))
    assert abs(np.var(errs, ddof=1) / sb_beta ** 2 - 1.0) <= 4.0 * se + 0.1        # +0.1: the estimator averages the power of the +-m lines (not a separate LS of 28 lines): EMPIRICAL allowance
    assert abs(np.mean(errs)) <= 4.0 * sb_beta / math.sqrt(m)
    assert sb.significant_orders[:3] == (1, 2, 3) and max(sb.significant_orders) >= 9


def test_sidebands_are_immune_to_a_static_offset_that_the_circle_fit_cannot_identify():
    x_r = 0.009                                                       # beta = 0.91: arc 1.8 rad (circle fit still weak against the noise below)
    beta = beta_of(x_r)
    sigma_c = math.sqrt(1.0e-6)                                       # SNR 60 dB
    dcv = 0.5 + 0.3j
    rec, t = record(x_r, dc=dcv, sigma=sigma_c, seed=4)
    sb = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=sigma_c ** 2)
    sb0 = M.sideband_fit(record(x_r, sigma=sigma_c, seed=4)[0], wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=sigma_c ** 2)
    sg = sigma_beta_model(beta, 1.0, sigma_c ** 2, 300, 8)
    assert abs(sb.beta_rad - beta) <= 5.0 * sg
    assert abs(sb.beta_rad - sb0.beta_rad) <= 1e-6                  # EMPIRICAL: the offset sits only in the orthogonal m = 0 column (exact for the true f; the f search flatness leaves < 1e-6)
    assert abs(sb.line_complex[8]) > 0.5 and sb.status == "IDENTIFIED"          # the carrier line (index N = 8) holds the static return and is never used


def test_sideband_phase_is_known_modulo_pi_without_the_carrier_and_fully_with_it():
    sigma_c = math.sqrt(1.0e-6)
    for x_r, phi in ((0.02, 0.7), (0.02, -2.0), (0.0373, 1.2)):          # beta = 2.0, 2.0, 3.7 (J0 < 0)
        beta = beta_of(x_r)
        rec, _ = record(x_r, sigma=sigma_c, seed=8, phi=phi)
        sb = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=sigma_c ** 2)
        l1 = abs(C.jn(1, beta))
        sg_line = sigma_c / math.sqrt(300.0)
        sig_phi = sg_line / (2.0 * l1)                               # var(phi) = sigma_line^2 / (4 |L1|^2) (DERIVED: phi = arg(-L1 / L-1) / 2, each arg has variance sigma_line^2 / (2 |L|^2))
        d = (sb.phase_mod_pi_rad - phi + math.pi / 2.0) % math.pi - math.pi / 2.0
        assert sb.phase_status == "MOD_PI" and sb.phase_rad is None and abs(d) <= 5.0 * sig_phi
        sbc = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=sigma_c ** 2, use_carrier=True)
        sig_full = sg_line * math.sqrt(1.0 / (2.0 * l1 ** 2) + 1.0 / (2.0 * abs(C.jn(0, beta)) ** 2))      # var(arg L1) + var(arg L0)
        dd = float(np.angle(np.exp(1j * (sbc.phase_rad - phi))))
        assert sbc.phase_status == "FULL" and abs(dd) <= 5.0 * sig_full, (x_r, phi, dd, sig_full)
        # the carrier line (m = 0, DC removed) enters the magnitude fit as one more line of magnitude a |J_0(beta)|: beta stays within 5 sigma of the independent magnitude model
        assert abs(sbc.beta_rad - beta) <= 5.0 * sigma_beta_model(beta, 1.0, sigma_c ** 2, 300, 8, use_carrier=True), (x_r, sbc.beta_rad - beta)
        # E8TM-04: the mod-pi phase is referred to t_ref_s like the FULL phase: phi(t_ref) = phi(t[0]) + 2 pi f (t_ref - t[0]) (the motion sin(2 pi f t + phi) written about t_ref)
        for t_ref in (3.7, -1.3, 11.0):
            sr = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=sigma_c ** 2, t_ref_s=t_ref)
            assert sr.t_ref_s == t_ref and sr.f_hz == sb.f_hz and -math.pi / 2.0 < sr.phase_mod_pi_rad <= math.pi / 2.0
            internal = (sr.phase_mod_pi_rad - sb.phase_mod_pi_rad - 2.0 * math.pi * sb.f_hz * t_ref + math.pi / 2.0) % math.pi - math.pi / 2.0
            assert abs(internal) <= 1e-12 * (1.0 + abs(t_ref))                                  # exact algebra on the same fit (rounding of 2 pi f t_ref only)
            truth = phi + 2.0 * math.pi * FM * t_ref
            d_t = (sr.phase_mod_pi_rad - truth + math.pi / 2.0) % math.pi - math.pi / 2.0
            assert abs(d_t) <= 5.0 * sig_phi + 2.0 * math.pi * abs(t_ref) * 2.0e-6, (x_r, phi, t_ref, d_t)     # EMPIRICAL 2e-6 Hz for the frequency error of the comb fit at 60 dB (propagated by the lever arm t_ref)
            src = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=sigma_c ** 2, use_carrier=True, t_ref_s=t_ref)
            dm = (src.phase_rad - sr.phase_mod_pi_rad + math.pi / 2.0) % math.pi - math.pi / 2.0
            assert abs(dm) <= 5.0 * sig_full + 2.0 * math.pi * abs(t_ref) * 2.0e-6              # the FULL phase at the same t_ref agrees modulo pi


def test_the_laboratory_case_beta_0p3_needs_a_line_snr_for_its_second_order_and_is_refused_below_it():
    x_r = 3.0e-3
    beta = beta_of(x_r)
    assert abs(C.jn(2, beta) / C.jn(1, beta)) == pytest.approx(beta / 4.0, rel=0.02)    # the small-argument ratio J_2 / J_1 = beta / 4
    ok = M.sideband_fit(record(x_r, sigma=math.sqrt(1.0e-5), seed=2)[0], wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=1.0e-5)    # SNR 50 dB
    assert ok.significant_orders[:2] == (1, 2)
    assert abs(ok.beta_rad - beta) <= 5.0 * sigma_beta_model(beta, 1.0, 1.0e-5, 300, 8)
    with pytest.raises(M.MotionRefusal) as ei:                                         # SNR 20 dB: order 2 is 1.9 sigma_line
        M.sideband_fit(record(x_r, sigma=math.sqrt(1.0e-2), seed=2)[0], wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=1.0e-2)
    assert ei.value.parameter == "sidebands" and "not identifiable" in str(ei.value)


def test_truncation_is_flagged_when_the_outermost_order_is_still_significant():
    rec, _ = record(0.06)
    sb = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), max_order=6, noise_variance_v2=1e-8)
    assert sb.truncated and sb.status == "FLAGGED" and any("truncated" in r for r in sb.reasons)
    full = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.18, 0.22), max_order=22, noise_variance_v2=1e-8)
    assert not full.truncated and full.status == "IDENTIFIED"


@pytest.mark.parametrize("psi0,x_r", [(0.3, 0.0373), (0.0, 0.0373), (math.pi / 2.0, 0.0373)])
def test_real_channel_sidebands_give_the_amplitude_only_when_two_harmonics_of_a_parity_exist_and_no_sign(psi0, x_r):
    """x = Re z + D: harmonic k has amplitude 2 a |cos psi0| |J_k| (k even) or 2 a |sin psi0| |J_k| (k odd) (a real channel: psi0 is a nuisance). psi0 = 0 kills the odd lines
    (pair 2,4 remains), psi0 = pi / 2 kills the even ones (pair 1,3 remains). The sign / phase of the motion is NOT recoverable."""
    beta = beta_of(x_r)
    t = np.arange(300) / FS
    z = C.iq_from_displacement(C.osc(t, x_r, FM, PHI), LAM, psi0=psi0)
    xr = R.from_arrays(np.real(z) + 0.2, FS, 0.0)
    n_ord = 12
    sb = M.sideband_fit(xr, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), max_order=n_ord, noise_variance_v2=1e-14)
    tail = 2.0 * tail_power_amp(beta, n_ord)
    assert sb.kind == "real" and sb.phase_status == "NOT_EVALUATED" and sb.phase_rad is None and sb.phase_mod_pi_rad is None
    assert abs(sb.beta_rad - beta) <= 20.0 * tail + 1e-6, (psi0, sb.beta_rad - beta, sb.n_candidates)
    assert abs(sb.f_hz - FM) <= 1e-8 and sb.x_r_m == pytest.approx(sb.beta_rad * LAM / (4.0 * math.pi), rel=1e-14)     # EMPIRICAL 1e-8 (observed 1.5e-9 with a vanishing line family)
    for k in range(1, 7):
        par = abs(math.sin(psi0)) if k % 2 else abs(math.cos(psi0))
        assert abs(sb.line_magnitude_v[k - 1] - 2.0 * par * abs(C.jn(k, beta))) <= tail + 1e-9
    amps = sb.amplitude_v
    assert amps[0] == pytest.approx(2.0 * abs(math.sin(psi0)), abs=20.0 * tail + 1e-6) and amps[1] == pytest.approx(2.0 * abs(math.cos(psi0)), abs=20.0 * tail + 1e-6)


def test_real_channel_with_only_the_fundamental_is_refused_and_the_displacement_route_refuses_the_real_record_by_name():
    t = np.arange(300) / FS
    x = np.real(C.iq_from_displacement(C.osc(t, 3.0e-3, FM, PHI), LAM, psi0=0.3)) + 1.0e-2 * np.random.default_rng(6).standard_normal(300)       # per-sample variance 1e-4: line sigma 5.8e-4
    with pytest.raises(M.MotionRefusal) as ei:
        M.sideband_fit(R.from_arrays(x, FS, 0.0), wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=1e-4)
    assert ei.value.parameter == "sidebands" and "same parity" in str(ei.value)
    with pytest.raises(M.MotionRefusal) as e2:
        M.displacement_from_cw_iq(R.from_arrays(x, FS, 0.0), wavelength_m=LAM, dc="none")
    assert e2.value.parameter == "record"


def test_sideband_refusals_and_parameter_checks():
    rec, _ = record(0.02)
    cases = [(dict(f_bracket_hz=(0.1, 0.25)), "f_bracket_hz"), (dict(f_bracket_hz=(0.3, 0.2)), "f_bracket_hz"), (dict(f_bracket_hz=(0.15, 0.28), max_order=1), "max_order"),
             (dict(f_bracket_hz=(0.15, 0.28), max_order=30), "max_order"), (dict(f_bracket_hz=(0.15, 0.28), use_carrier=1), "use_carrier"),
             (dict(f_bracket_hz=(0.15, 0.28), noise_variance_v2=0.0), "noise_variance_v2"), (dict(f_bracket_hz=(0.004, 0.0075)), "observation_time")]
    for kw, p in cases:
        with pytest.raises(M.MotionRefusal) as ei:
            M.sideband_fit(rec, wavelength_m=LAM, **kw)
        assert ei.value.parameter == p, (kw, ei.value)
    with pytest.raises(M.MotionRefusal) as e2:
        M.sideband_fit(R.from_arrays(np.real(rec.samples), FS, 0.0), wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), use_carrier=True)
    assert e2.value.parameter == "use_carrier"
    # E8TM-07: the line-separation guard f_lo T_obs >= 2 is exercised on its own (T_obs = 30 s): f_lo T_obs = 1.0 and 1.8 are refused BY THAT GUARD (its own message, not the
    # later condition-number check), 2.0 passes it
    for lo, hi, lt in ((1.0 / 30.0, 1.5 / 30.0, 1.0), (0.06, 0.1, 1.8)):
        with pytest.raises(M.MotionRefusal) as e3:
            M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(lo, hi))
        assert e3.value.parameter == "observation_time" and f"f_lo T_obs = {lt:.3g}" in str(e3.value) and "neighbouring lines are not separated" in str(e3.value), str(e3.value)
    try:
        M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(2.0 / 30.0, 3.0 / 30.0))
    except M.MotionRefusal as e4:
        assert "neighbouring lines are not separated" not in str(e4)                       # it may be refused for another reason (sidebands, conditioning), never by the guard
    with pytest.raises(M.MotionRefusal):
        M.sideband_fit(np.ones(10), wavelength_m=LAM, f_bracket_hz=(0.15, 0.28))






