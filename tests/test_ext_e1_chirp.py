"""E1 chirp tests: sawtooth / triangle spectra against the Fresnel closed form (scipy.special.fresnel, tests/test_ext_e1_oracles.py),
the stationary-phase band density, band power, occupied bandwidth and the Fourier-series line spectra.

Records: <= 2^16 samples (the cases need B Tc up to 12800 with fs = 10 B; each file runs in seconds).
Tolerances are DERIVED (justification next to the assertion) or labelled EMPIRICAL (scaling DERIVED, constant measured here).
"""
import math

import numpy as np
import pytest

import test_ext_e1_oracles as O
from fmcwsim import wave_spectrum as ws
from fmcwsim import waveform as wf

F0, B = 20.0e3, 8.0e3


def saw_tb(tb, t_idle=0.0):
    return wf.SawtoothFMCW(F0, B, tb / B, t_idle)


# ------------------------------------------------------------------------------------------ Fresnel closed-form oracle
@pytest.mark.parametrize("tb", [200, 3200])
@pytest.mark.parametrize("fsr", [5, 10, 20])
def test_chirp_spectrum_matches_the_fresnel_closed_form(tb, fsr):
    # DFT bins f_k = k / Tc of ONE repetition, baseband at the band centre (f0 - f_c = -B/2): the sampled integrand g(t) satisfies
    # g(0) = g(Tc) at these bins, so the O(T) Euler-Maclaurin term vanishes and  sum g(nT) T = int g + (T^2/12)(g'(Tc) - g'(0)) + O(T^4),
    # |g'(Tc) - g'(0)| = 2 pi B  =>  error <= (pi / 6) B / fs^2 (leading term, DERIVED). The next term is relatively (pi B / fs)^2 / 12
    # (<= 3.3 % at fs = 5 B); measured ratio error / leading = 1.027, 1.0066, 1.0016 -> margin 1.05 (EMPIRICAL margin on a DERIVED term).
    Tc, fs = tb / B, fsr * B
    S = B / Tc
    n = round(fs * Tc)
    A = 1.7
    s = ws.signal_spectrum(saw_tb(tb), fs, representation="baseband", n_samples=n, amplitude_v=A)
    assert s.f_c_hz == F0 + B / 2
    xd = s.complex_amplitude_v * n / fs                       # DFT / fs
    xc = A * O.chirp_piece_integral(-B / 2 - s.freq_rel_hz, S, Tc)
    band = np.abs(s.freq_rel_hz) <= B / 2
    err = np.max(np.abs(xd - xc)[band])
    assert err <= 1.05 * A * (math.pi / 6.0) * B / fs ** 2
    assert err >= 0.9 * A * (math.pi / 6.0) * B / fs ** 2     # and the derived term IS the error (the test is not vacuous)


def test_band_edge_density_is_one_quarter_of_the_flat_level():
    # Fresnel closed form: at the band edge C, S -> 1/2 of their limits, |X|^2 = (1/4)(1/S): density of the energy fraction at the edge
    # is 1/4 of the stationary-phase level 1/S (DERIVED from C(0) = S(0) = 0, C(inf) = S(inf) = 1/2). Measured on the module spectrum.
    tb = 3200
    Tc = tb / B
    s = ws.signal_spectrum(saw_tb(tb), 10 * B, representation="baseband", n_samples=round(10 * B * Tc))
    k = int(np.argmin(np.abs(s.freq_rel_hz + B / 2)))
    flat = np.mean(s.psd_v2_per_hz[(s.freq_rel_hz > -0.3 * B) & (s.freq_rel_hz < 0.3 * B)])
    assert s.psd_v2_per_hz[k] / flat == pytest.approx(0.25, rel=0.05)      # 5 %: EMPIRICAL (ripple at the edge bin)


# ------------------------------------------------------------------------------------------ stationary-phase density
@pytest.mark.parametrize("tb", [800, 3200, 6400])
def test_flat_density_of_a_long_sawtooth(tb):
    # MODEL: one-sided RF density A^2 / (2 B) over [f0, f0 + B] (stationary phase). Mean over the middle 60 % of the band: relative
    # deviation <= 1.5 / (B Tc) (EMPIRICAL constant, measured 0.96 / 0.96 / 0.67 over B Tc = 800 .. 12800); ripple max/min within
    # 1 +- 2.5 / sqrt(B Tc) (EMPIRICAL constant; scaling DERIVED from the Fresnel asymptotics C(w) - 1/2 ~ sin(pi w^2 / 2) / (pi w),
    # w ~ sqrt(2 B Tc) at mid-band, measured constant 1.9-2.0).
    A = 0.8
    saw = saw_tb(tb)
    pred = ws.stationary_phase_prediction(saw, A)
    assert pred.density_v2_per_hz == pytest.approx(A * A / (2 * B), rel=1e-14) and pred.time_bandwidth_product == pytest.approx(tb)
    assert pred.ramp_power_fraction == 1.0 and pred.idle_line_power_fraction == 0.0
    s = ws.spectrum_of_chirp_repetition(saw, 80e3, 1, amplitude_v=A)
    mid = (s.freq_hz > F0 + 0.2 * B) & (s.freq_hz < F0 + 0.8 * B)
    rel = s.psd_v2_per_hz[mid].mean() / (A * A / (2 * B)) - 1.0
    assert abs(rel) <= 1.5 / tb
    ripple = 2.5 / math.sqrt(tb)
    ratio = s.psd_v2_per_hz[mid] / (A * A / (2 * B))
    assert ratio.max() < 1 + ripple and ratio.min() > 1 - ripple
    env = ws.spectrum_of_chirp_repetition(saw, 40e3, 1, representation="baseband", amplitude_v=A)     # 5 B: envelope density A^2 / B
    mid_e = (env.freq_rel_hz > -0.3 * B) & (env.freq_rel_hz < 0.3 * B)
    assert env.psd_v2_per_hz[mid_e].mean() / (A * A / B) == pytest.approx(1.0, abs=1.5 / tb + 0.01)   # 0.01: EMPIRICAL (skirts, fs = 5 B)


def test_stationary_phase_prediction_duty_and_refusals():
    saw = saw_tb(800, 0.025)                                 # T_idle: T_rep = 0.125 s, Tc = 0.1 s
    p = ws.stationary_phase_prediction(saw, 1.0)
    assert p.ramp_power_fraction == pytest.approx(0.8) and p.idle_line_power_fraction == pytest.approx(0.2)
    assert p.density_v2_per_hz == pytest.approx(0.8 / (2 * B))
    assert ws.stationary_phase_prediction(saw, 1.0, "envelope").density_v2_per_hz == pytest.approx(0.8 / B)
    for bad, par in [(wf.CWWaveform(1000.0), "waveform"), (wf.example_sfcw_scaled(), "waveform")]:
        with pytest.raises(ws.WaveSpectrumRefusal) as e:
            ws.stationary_phase_prediction(bad)
        assert e.value.parameter == par
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.stationary_phase_prediction(saw, 1.0, "audio")
    assert e.value.parameter == "representation"
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.stationary_phase_prediction(saw, -1.0)
    assert e.value.parameter == "amplitude_v"


def test_long_idle_segment_puts_T_idle_over_T_rep_of_the_power_near_f0():
    # (A narrow-line reading holds ONLY because 1 / T_idle = 40 Hz is small against B = 8 kHz here; see the next test for the opposite
    # case.) sawtooth with idle: the idle segment holds f0, so a fraction T_idle / T_rep = 0.2 of the power sits near f0 (kernel width
    # ~ 1 / T_idle = 40 Hz); the ramp adds a small amount in the same narrow band. Band +-200 Hz about f0 (EMPIRICAL tolerance 0.03:
    # the sinc tails of the 25 ms idle segment beyond 200 Hz carry ~ 1 / (pi^2 * 5) of that line, the ramp ~ 0.8 * 400 / 8000 / 4).
    saw = saw_tb(800, 0.025)
    s = ws.spectrum_of_chirp_repetition(saw, 80e3, 1)
    assert s.t_rep_s == pytest.approx(0.125) and s.integer_repetitions
    frac = ws.power_in_band(s, F0 - 200.0, F0 + 200.0).fraction_of_total
    assert abs(frac - 0.2) < 0.03
    assert any("idle" in n for n in s.validity_notes)


def test_idle_segment_is_a_gated_tone_spread_over_one_over_T_idle_not_a_narrow_line():
    # E1-F1/F2 fix. The idle segment holds f0 for T_idle = 2.25 ms: a GATED tone whose power fraction T_idle / T_rep = 0.1837 is spread
    # over a sinc^2 kernel of width ~ 1 / T_idle = 444 Hz (idle_kernel_width_hz). Here 1 / T_idle is NOT much smaller than the other widths
    # (B = 4 kHz), so the power is not in a narrow line. Record: 8 repetitions (resolution 10.2 Hz), pad 8 (grid 1.28 Hz).
    #  * the fraction inside +-20 Hz (about 2 resolution cells) is < half the predicted fraction (EMPIRICAL statement, measured 0.051 vs
    #    0.184: a narrow-line reading would give ~ 0.18);
    #  * the fraction inside +-1/T_idle is >= 0.9028 x the predicted fraction: 0.9028 = int_{-1}^{1} sinc^2(x) dx (quad, DERIVED, the share
    #    of a gated tone's power inside +-1/T_gate); the ramp's band-edge content only adds to it (measured 0.260 = 1.41 x predicted).
    from scipy import integrate
    saw = wf.SawtoothFMCW(F0S, BS, TCS, 2.25e-3)
    p = ws.stationary_phase_prediction(saw)
    assert p.idle_line_power_fraction == pytest.approx(2.25 / 12.25) and p.idle_kernel_width_hz == pytest.approx(1.0 / 2.25e-3)
    s = ws.spectrum_of_chirp_repetition(saw, 80e3, 8, pad_factor=8)
    narrow = ws.power_in_band(s, F0S - 20.0, F0S + 20.0).fraction_of_total
    wide = ws.power_in_band(s, F0S - p.idle_kernel_width_hz, F0S + p.idle_kernel_width_hz).fraction_of_total
    sinc2 = integrate.quad(lambda x: float(np.sinc(x)) ** 2, -1.0, 1.0)[0]
    assert sinc2 == pytest.approx(0.90282, abs=1e-5)
    assert narrow < 0.5 * p.idle_line_power_fraction
    assert wide >= sinc2 * p.idle_line_power_fraction
    assert any("1 / T_idle" in n for n in s.validity_notes)               # the note states the spread, not 'a line'
    assert ws.stationary_phase_prediction(saw_tb(800)).idle_kernel_width_hz is None       # no idle time -> no kernel


def test_stationary_phase_validity_status_is_machine_readable():
    # E1-F3 fix. Policy threshold MODEL_MIN_TIME_BANDWIDTH = 100 (EMPIRICAL): at B Tc = 100 the measured mid-band ripple of the exact
    # spectrum is 1 +0.190 / -0.169, inside the scaling 2.5 / sqrt(B Tc) = 0.25 (Fresnel asymptotics, scaling DERIVED), and the
    # mean-density error 0.011 < 1.5 / (B Tc) = 0.015; below it the status is NOT_EVALUATED. The boundary itself is applicable.
    assert ws.MODEL_MIN_TIME_BANDWIDTH == 100.0
    s = ws.spectrum_of_chirp_repetition(saw_tb(100), 80e3, 1)
    mid = (s.freq_hz > F0 + 0.2 * B) & (s.freq_hz < F0 + 0.8 * B)
    ratio = s.psd_v2_per_hz[mid] / (1.0 / (2 * B))
    assert ratio.max() < 1 + 2.5 / math.sqrt(100) and ratio.min() > 1 - 2.5 / math.sqrt(100)
    assert abs(ratio.mean() - 1.0) <= 1.5 / 100
    ok = ws.stationary_phase_prediction(wf.SawtoothFMCW(1000.0, 1000.0, 0.1))              # B Tc = 1000 * 0.1 = 100.0 exactly
    assert ok.time_bandwidth_product == 100.0 and ok.model_validity_status == "MODEL_APPLICABLE"
    assert ok.min_time_bandwidth_product == 100.0
    below = ws.stationary_phase_prediction(wf.SawtoothFMCW(1000.0, 1000.0, 0.0999))          # 99.9
    assert below.model_validity_status.startswith("NOT_EVALUATED") and "99.9" in below.model_validity_status
    assert below.model_validity_status in below.note
    far = ws.stationary_phase_prediction(wf.SawtoothFMCW(1000.0, 1000.0, 4e-4))             # B Tc = 0.4
    assert far.model_validity_status.startswith("NOT_EVALUATED") and far.time_bandwidth_product == pytest.approx(0.4)
    tri = ws.stationary_phase_prediction(wf.TriangleFMCW(1000.0, 1000.0, 0.01))             # B Tc = 10
    assert tri.model_validity_status.startswith("NOT_EVALUATED")
    assert ws.stationary_phase_prediction(saw_tb(800)).model_validity_status == "MODEL_APPLICABLE"


# ------------------------------------------------------------------------------------------ band power and occupied bandwidth
@pytest.mark.parametrize("tb", [200, 800, 3200])
def test_in_band_power_fraction_against_the_fresnel_integral(tb):
    # Oracle: integral of |X_c|^2 (Fresnel closed form, trapezoid on 2e6 points over +-fs/2) inside [-B/2, B/2] over its total. The module sums
    # PSD bins at spacing d = 1/(4 Tc) with both edge bins counted fully (centres on the edges): the difference is half a bin at each
    # edge x the edge density (1/4 of 1/B per hertz of the energy fraction): 2 * (d / 2) * (1 / (4 B)) = 1 / (16 B Tc)  (DERIVED);
    # margin x2 -> 1 / (8 B Tc). The out-of-band fraction ~ 0.2246 / sqrt(B Tc) (EMPIRICAL constant: edge skirts ~ 1/u^2 integrate to
    # 1 / (u0 ...) with u0 ~ sqrt(S); scaling DERIVED, constant measured: 0.2246 +- 0.0002 for B Tc = 100 .. 6400).
    Tc = tb / B
    S = B / Tc
    fs = 20 * B
    s = ws.signal_spectrum(saw_tb(tb), fs, representation="baseband", n_samples=round(fs * Tc), pad_factor=4)
    bp = ws.power_in_band(s, -B / 2, B / 2)
    f = np.linspace(-fs / 2, fs / 2, 2_000_001)
    P = np.abs(O.chirp_piece_integral(-B / 2 - f, S, Tc)) ** 2
    inb = (f >= -B / 2) & (f <= B / 2)
    oracle = np.trapezoid(P[inb], f[inb]) / np.trapezoid(P, f)
    assert abs(bp.fraction_of_total - oracle) <= 1.0 / (8.0 * tb)
    assert (1.0 - bp.fraction_of_total) * math.sqrt(tb) == pytest.approx(0.2246, abs=0.02)
    # Parseval: the sum of all bins is the total power
    assert ws.power_in_band(s, -1e12, 1e12).power_v2 == pytest.approx(s.total_power_v2, rel=1e-13)


@pytest.mark.parametrize("tb", [800, 3200])
@pytest.mark.parametrize("p", [0.9, 0.99])
def test_occupied_bandwidth_against_the_fresnel_cdf(tb, p):
    # The edges are quantiles of the cumulative PSD power; the oracle is the same quantile of the CONTINUUM |X_c|^2 (Fresnel), cumulative
    # trapezoid on 2e6 points over +-fs/2. Agreement is limited by the bin grid: |diff| <= grid_uncertainty_hz = fs / n_fft (DERIVED:
    # the edge is interpolated inside one bin).
    Tc = tb / B
    S = B / Tc
    fs = 20 * B
    s = ws.signal_spectrum(saw_tb(tb), fs, representation="baseband", n_samples=round(fs * Tc), pad_factor=4)
    ob = ws.occupied_bandwidth(s, p)
    f = np.linspace(-fs / 2, fs / 2, 2_000_001)
    P = np.abs(O.chirp_piece_integral(-B / 2 - f, S, Tc)) ** 2
    C = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(f))])
    C /= C[-1]
    lo, hi = np.interp(0.5 * (1 - p), C, f), np.interp(0.5 * (1 + p), C, f)
    assert abs(ob.f_low_hz - lo) <= ob.grid_uncertainty_hz and abs(ob.f_high_hz - hi) <= ob.grid_uncertainty_hz
    assert ob.fraction == p and ob.resolution_hz == pytest.approx(s.bin_spacing_hz)


@pytest.mark.parametrize("kind,tb,p", [("saw", 400, 0.9), ("saw", 1600, 0.9), ("saw", 6400, 0.9), ("saw", 1600, 0.99),
                                       ("saw", 6400, 0.99), ("tri", 1600, 0.9), ("tri", 3200, 0.9), ("tri", 1600, 0.99),
                                       ("tri", 3200, 0.99)])
def test_occupied_bandwidth_of_a_long_chirp_is_p_times_B(kind, tb, p):
    # Stationary-phase MODEL: flat density over B  =>  the (1-p)/2 quantiles are p B apart. The exact spectrum differs by the edge
    # structure of scale sqrt(S) = B / sqrt(B Tc) (Fresnel ripple and skirts): |OBW - p B| <= 0.5 sqrt(S) (EMPIRICAL constant 0.5: measured
    # |d| / sqrt(S) = 0.01 .. 0.25 over these cases; scaling DERIVED). Valid when the excluded tail mass (1-p)/2 exceeds the skirt mass
    # ~ 0.112 / sqrt(B Tc) per side: these cases satisfy it (p = 0.99 only for B Tc >= 1600).
    Tc = tb / B
    w = saw_tb(tb) if kind == "saw" else wf.TriangleFMCW(F0, B, Tc)
    s = ws.spectrum_of_chirp_repetition(w, 80e3, 1, pad_factor=8)
    ob = ws.occupied_bandwidth(s, p)
    sqrt_s = B / math.sqrt(tb)
    assert abs(ob.bandwidth_hz - p * B) <= 0.5 * sqrt_s
    assert 0.5 * (1 - p) > 0.112 / math.sqrt(tb) - 1e-12
    assert abs(ob.centre_hz - (F0 + B / 2)) <= 0.5 * sqrt_s


@pytest.mark.parametrize("tb", [400, 1600, 3200])
def test_triangle_mean_density(tb):
    # up and down ramps visit every frequency twice and interfere (fringes, min/max ratio 0 .. 2), but the many-bin mean is the model
    # level A^2 / (2 B): relative deviation measured 1.147 / (B Tc) at all three sizes (EMPIRICAL, tolerance 1.6 / (B Tc)).
    Tc = tb / B
    tri = wf.TriangleFMCW(F0, B, Tc)
    s = ws.spectrum_of_chirp_repetition(tri, 80e3, 1)
    assert s.repetition_periodic is True and s.t_rep_s == pytest.approx(2 * Tc)
    mid = (s.freq_hz > F0 + 0.2 * B) & (s.freq_hz < F0 + 0.8 * B)
    rel = s.psd_v2_per_hz[mid].mean() / ws.stationary_phase_prediction(tri).density_v2_per_hz - 1.0
    assert abs(rel) <= 1.6 / tb


# ------------------------------------------------------------------------------------------ line spectra
F0S, BS, TCS = 1.0e3, 4.0e3, 10e-3


def _check_lines(L, c_ref, nu_ref, *, factor=2.0, A=1.0):
    assert abs(O.frac_centered(L.nu - nu_ref)) < 1e-9
    err = np.max(np.abs(L.coefficient_v - c_ref))
    # self-convergence: error of the series at fs <= factor * (difference to the series at 2 fs); for an error ~ fs^-p, p >= 1,
    # e = est / (1 - 2^-p) <= 2 est (DERIVED); the tail of every ideal generator here decays as a power of the line index
    assert err <= factor * L.aliasing_estimate_v * (1 + 1e-9)
    assert L.total_power_v2 == pytest.approx(A * A, rel=1e-12)          # Parseval of the sampled period: mean |s|^2 = A^2 EXACTLY
    return err


@pytest.mark.parametrize("model,t_idle,fc,slope", [("vco", 2.25e-3, 2.9e3, 2.0), ("reset", 2.25e-3, 3.0e3, 1.0), ("vco", 0.0, 3.1e3, 2.0),
                                                   ("vco", 2.25e-3, 3.0e3, 2.0)])      # last: nu = +1/2 exactly (convention nu in (-1/2, 1/2])
def test_sawtooth_lines_match_the_fresnel_series_and_converge_with_the_derived_slope(model, t_idle, fc, slope):
    # Oracle: Fourier coefficients of the quasi-periodic envelope as sums of Fresnel pieces (tests/test_ext_e1_oracles.py), with the
    # phase advance per repetition nu re-derived there. Aliasing error ~ fs^-p with p = 2 when only the FREQUENCY jumps (phase continuous,
    # c_m ~ 1/m^2) and p = 1 when the PHASE jumps ('reset' model: c_m ~ 1/m): the ratio err(fs) / err(2 fs) -> 2^p (EMPIRICAL 8 %).
    A, phi0 = 1.7, 0.3
    saw = wf.SawtoothFMCW(F0S, BS, TCS, t_idle)
    errs = []
    for fs in (80e3, 160e3, 320e3):
        L = ws.line_spectrum(saw, fs, representation="envelope", f_c_hz=fc, model=model, phi0_rad=phi0, amplitude_v=A)
        nu, c = O.sawtooth_lines(F0S, BS, TCS, t_idle, fc, L.line_index, A=A, phi0=phi0, model=model)
        errs.append(_check_lines(L, c, nu, A=A))
        assert L.exactly_periodic == (abs(nu) < 1e-9) and not L.exact_analytic
        np.testing.assert_allclose(L.freq_rel_hz, (L.line_index + nu) / saw.T_rep, rtol=0, atol=1e-6)   # lines at (m + nu) / T_rep
    assert errs[0] / errs[1] == pytest.approx(2 ** slope, rel=0.08)
    assert errs[1] / errs[2] == pytest.approx(2 ** slope, rel=0.08)


def test_triangle_lines_match_the_fresnel_series_and_converge_as_fs_cubed():
    # Triangle: phase AND frequency continuous (the slope changes sign): c_m ~ 1/m^3 -> err ~ fs^-3, ratio 8 (EMPIRICAL 8 %)
    tri = wf.TriangleFMCW(F0S, BS, TCS)
    errs = []
    for fs in (80e3, 160e3, 320e3):
        L = ws.line_spectrum(tri, fs, representation="envelope", f_c_hz=3.3e3)
        nu, c = O.triangle_lines(F0S, BS, TCS, 3.3e3, L.line_index)
        errs.append(_check_lines(L, c, nu))
    assert errs[0] / errs[1] == pytest.approx(8.0, rel=0.08) and errs[1] / errs[2] == pytest.approx(8.0, rel=0.08)


def test_rf_line_spectrum_of_a_periodic_real_chirp():
    # f0 Tc + S Tc^2/2 = 30 whole cycles: the REAL signal is T_rep-periodic. One-sided amplitude of the real line m >= 1 is
    # |c_m + conj(c_-m)| of the ANALYTIC envelope (f_c = 0, oracle), DC is |c_0 + conj(c_0)| / 2.
    saw = wf.SawtoothFMCW(F0S, BS, TCS)
    for fs in (80e3, 160e3):
        L = ws.line_spectrum(saw, fs, representation="rf")
        m = L.line_index
        _, cp = O.sawtooth_lines(F0S, BS, TCS, 0.0, 0.0, m)
        _, cn = O.sawtooth_lines(F0S, BS, TCS, 0.0, 0.0, -m)
        ref = np.abs(cp + np.conj(cn))
        ref[0] /= 2.0
        cref = 0.5 * (cp + np.conj(cn))                               # complex coefficient of the real signal at +m / T_rep
        keep = m < m[-1]
        assert np.max(np.abs(L.coefficient_v[keep] - cref[keep])) <= 2.0 * L.aliasing_estimate_v * (1 + 1e-9)                                           # the Nyquist line is undoubled (ill-defined comparison)
        assert np.max(np.abs(L.amplitude_v[keep] - ref[keep])) <= 2.0 * L.aliasing_estimate_v * (1 + 1e-9)
        x = saw.signal(np.arange(L.samples_per_period) / fs, fs=fs)
        # Parseval of the sampled period (EXACT); mean cos^2 is 1/2 plus a 1e-4 second-harmonic term, so 0.5 would be wrong
        assert L.total_power_v2 == pytest.approx(np.mean(x * x), rel=1e-12)
        np.testing.assert_allclose(L.freq_hz, m / saw.T_rep, atol=1e-9)
        assert L.exactly_periodic and L.nu == 0.0


@pytest.mark.parametrize("fs,has_nyquist_line", [(10.0e3, True), (10.1e3, False)])
def test_rf_line_power_parseval_counts_the_nyquist_line_once(fs, has_nyquist_line):
    # E1-F5 fix (reviewer mutant R3: the undoubled Nyquist line was halved without any test noticing, because at fs > 2 f_max the
    # Nyquist content is ~ 0). Here fs = 2 x 5 kHz = 2 f_max is an ALIASING DEMONSTRATION (strict=False, labelled): the sampled sawtooth has
    # a large component at fs/2. Discrete Parseval of one sampled period (EXACT): sum of the one-sided line powers = mean(x^2), where the
    # Nyquist line (M even) is the single undoubled component a cos(pi n) of power a^2, and for M odd there is none. Oracle: numpy on the
    # generator's own samples (independent of the module): a_Nyq = |sum x[n] (-1)^n| / M. fs T_rep = 100 (even) / 101 (odd).
    saw = wf.SawtoothFMCW(F0S, BS, TCS)
    L = ws.line_spectrum(saw, fs, representation="rf", strict=False)
    M = L.samples_per_period
    assert M == (100 if has_nyquist_line else 101) and (M % 2 == 0) == has_nyquist_line
    x = saw.signal(np.arange(M) / fs, fs=fs, strict=False)
    assert L.total_power_v2 == pytest.approx(np.mean(x * x), rel=1e-12)
    if has_nyquist_line:
        a_nyq = abs(np.sum(x * (-1.0) ** np.arange(M))) / M
        assert a_nyq > 1e-2                                       # the test is not vacuous
        assert L.amplitude_v[-1] == pytest.approx(a_nyq, rel=1e-10) and L.line_power_v2[-1] == pytest.approx(a_nyq ** 2, rel=1e-10)
        assert L.line_index[-1] == M // 2
    else:
        assert L.line_index[-1] == (M - 1) // 2 and L.line_power_v2[-1] == pytest.approx(0.5 * L.amplitude_v[-1] ** 2, rel=1e-12)


def test_cw_line_is_analytic_and_matches_the_spectrum_peak():
    cw = wf.CWWaveform(1000.0)
    A, phi0 = 0.9, 0.7
    r = ws.line_spectrum(cw, representation="rf", amplitude_v=A, phi0_rad=phi0)
    assert r.exact_analytic and r.freq_hz[0] == 1000.0 and r.amplitude_v[0] == A and r.line_power_v2[0] == pytest.approx(A * A / 2)
    assert r.coefficient_v[0] == pytest.approx(0.5 * A * np.exp(1j * phi0))
    s = ws.signal_spectrum(cw, 20000.0, n_samples=2000, amplitude_v=A, phi0_rad=phi0)
    assert s.amplitude_spectrum_v.max() == pytest.approx(r.amplitude_v[0], rel=1e-12)
    # the coefficient phase is the carrier phase: the one-sided complex amplitude at the bin is 2 c = A exp(j phi0)
    k = int(np.argmax(s.amplitude_spectrum_v))
    assert s.complex_amplitude_v[k] == pytest.approx(A * np.exp(1j * phi0), abs=1e-12)
    e = ws.line_spectrum(cw, representation="envelope", f_c_hz=900.0, amplitude_v=A, phi0_rad=phi0, axis="rf_equivalent")
    assert e.freq_rel_hz[0] == 100.0 and e.freq_hz[0] == 1000.0 and e.coefficient_v[0] == pytest.approx(A * np.exp(1j * phi0))
    b = ws.line_spectrum(cw, representation="baseband")
    assert b.freq_rel_hz[0] == 0.0 and b.total_power_v2 == 1.0


def test_line_spectrum_refusals():
    saw = wf.SawtoothFMCW(F0S, BS, TCS, 2.25e-3)
    with pytest.raises(ws.WaveSpectrumRefusal) as e:                      # real signal not periodic: nu = 0.25 cycle
        ws.line_spectrum(saw, 80e3, representation="rf")
    assert e.value.parameter == "representation"
    with pytest.raises(ws.WaveSpectrumRefusal) as e:                      # fs T_rep = 612.5
        ws.line_spectrum(saw, 50e3, representation="envelope", f_c_hz=3e3)
    assert e.value.parameter == "fs_hz"
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.line_spectrum(saw, None, representation="envelope", f_c_hz=3e3)
    assert e.value.parameter == "fs_hz"
    with pytest.raises(ws.WaveSpectrumRefusal) as e:                      # envelope needs a carrier
        ws.line_spectrum(saw, 80e3, representation="envelope")
    assert e.value.parameter == "f_c_hz"
    with pytest.raises(ws.WaveSpectrumRefusal) as e:                      # envelope sampling condition: fs = 3 kHz <= 2 * 2 kHz
        ws.line_spectrum(wf.SawtoothFMCW(F0S, BS, TCS), 3000.0, representation="envelope", f_c_hz=3e3)
    assert e.value.parameter == "fs_hz"
    sf = wf.SteppedFrequencyWaveform(1003.0, 503.0, 8, 2.5e-3)             # f_k T_rep fractional parts differ: coherent phase advance not constant
    with pytest.raises(ws.WaveSpectrumRefusal) as e:
        ws.line_spectrum(sf, 80e3, representation="envelope", f_c_hz=2.5e3, model="coherent")
    assert e.value.parameter == "model"
    ok = ws.line_spectrum(sf, 80e3, representation="envelope", f_c_hz=2.5e3, model="continuous")     # continuous: constant advance
    assert ok.exactly_periodic is False and abs(ok.nu - 0.27) < 1e-9    # 8 f0 T + df T N (N-1)/2 = 55.27 cycles; f_c T_rep = 50
