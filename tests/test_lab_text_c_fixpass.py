"""A1c fix pass, teaching text of scopes 7-9 (fmcwsim/lab_text_c.py): every statement that the pedagogical review found false is checked against an INDEPENDENT oracle (scipy.special, numpy
closed forms, exact fractions), and the corrected sentence is pinned. SYNTHETIC.

Findings closed here: ped-A1c-M3 (a comb 'with no line at f_m'), M4 (the coupling is an offset, not a slope), m1 (scatter of the rms), m2 (peak versus peak-to-peak), m3 (group delay of order 1),
m4 (the attenuation above a corner is finite), m7 (the wavelength of the velocity cell), m9 (f_m from the line spacing), m10 (the carrier vanishes at beta = 2.405), ui-A1c-F05 (Bessel
normalisation), ui-A1c-F03 (e_n). The conditions B1 / B2 / M1 / M2 / m5 are exercised in test_lab_text_c_conditions.py.

TOLERANCES: closed forms of float64 expressions 1e-12; the sampled Bessel lines 1e-3 relative (a record of whole periods: the DFT of exp(j beta sin) at k f_m is exactly J_k(beta) up to
aliasing of J_(k + N m), < 1e-15 for beta = 0.3)."""
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import signal, special

from fmcwsim import lab_core as L
from test_lab_text_c_common import C0, T, all_strings, state


def _text(scope):
    return " ".join(all_strings(T.SCOPE_TEXTS[scope]))


def _plot(pid):
    return " ".join(all_strings(T.plot_text(pid)))


def test_the_doppler_comb_has_lines_at_plus_minus_fm_spaced_by_fm_and_the_text_says_so():
    """ped-A1c-M3 / m10. The Jacobi-Anger lines of exp(j beta sin(2 pi f_m t)) (researcher's CW case: beta = 4 pi x_r / lambda at 2.4 GHz, x_r = 3 mm) include k = +-1 at +-f_m."""
    lam = C0 / 2.4e9
    beta = 4 * math.pi * 3e-3 / lam
    assert beta == pytest.approx(0.3018, abs=2e-4)
    n, fm, fs = 4000, 0.2, 40.0                                                       # 20 s = 4 periods
    t = np.arange(n) / fs
    z = np.exp(1j * beta * np.sin(2 * math.pi * fm * t))
    spec = np.fft.fft(z) / n
    freqs = np.fft.fftfreq(n, 1 / fs)
    line = lambda f: abs(spec[int(np.argmin(np.abs(freqs - f)))])
    for k in (0, 1, -1, 2):
        assert line(k * fm) == pytest.approx(abs(special.jv(k, beta)), rel=1e-3, abs=1e-6), k
    assert line(fm) > 0.1 and line(-fm) > 0.1                                           # a line AT +-f_m exists
    s9 = _plot("s9_doppler")
    assert "no line is placed at f_m itself" not in s9
    assert "SPACING of the lines is f_m" in s9 and "carrier +- k f_m" in s9 and "not the Doppler of the target" in s9
    j0_zero = float(special.jn_zeros(0, 1)[0])
    assert j0_zero == pytest.approx(2.405, abs=1e-3) and "beta about 2.4 the carrier vanishes" in s9 and "beta << 1" in s9
    assert float(special.jv(1, 1.4)) > float(special.jv(0, 1.4)) - 0.2 and abs(special.jv(0, 2.0)) < abs(special.jv(1, 2.0))          # the carrier is not 'strong' once beta is of order 1-2
    assert "spacing of resolved sidebands does give f_m" in _plot("s9_motion_spectrum")
    assert "f_m from the line positions of the Doppler spectrum alone" not in _plot("s9_motion_spectrum")
    assert "lines at the multiples k f_m" not in _text("S9").lower() or "static line plus k f_m" in _text("S9")


def test_the_range_doppler_coupling_is_a_constant_offset_not_a_change_of_slope():
    """ped-A1c-M4. R_app(t) = R(t) - c f_D / (2 S) with f_D = -2 v / lambda constant: the fitted slope of R_app equals v, the difference R_app - R is the constant -c f_D / (2 S)."""
    c, S, lam, v, r0 = 1000.0, 4.0e5, 1.0, 0.1, 0.9
    t = np.linspace(0.0, 5.0, 101)
    r = r0 + v * t
    fd = -2.0 * v / lam
    r_app = r - c * fd / (2.0 * S)
    slope, _ = np.polyfit(t, r_app, 1)
    assert slope == pytest.approx(v, rel=1e-12) and np.ptp(r_app - r) < 1e-15 and (r_app - r)[0] == pytest.approx(0.00025, rel=1e-12)
    s9 = _plot("s9_position")
    assert "slope includes the coupling term" not in s9 and "slope v displaced by the constant coupling offset" in s9 and "does not change the slope" in s9


def test_the_scatter_of_the_rms_is_0_45_over_sqrt_n_and_of_the_mean_square_0_89_over_sqrt_n():
    """ped-A1c-m1, exact: for a uniform error E e^4 / (E e^2)^2 = (1/80) / (1/144) = 9/5, so the relative sd of the mean square of n independent errors is sqrt(9/5 - 1) / sqrt(n) = 0.894 / sqrt(n)
    and that of the rms half of it: 0.447 / sqrt(n)."""
    ratio = Fraction(1, 80) / Fraction(1, 144) ** 1
    assert ratio == Fraction(144, 80) == Fraction(9, 5)
    ms = math.sqrt(float(ratio - 1))
    assert ms == pytest.approx(0.894, abs=1e-3) and 0.5 * ms == pytest.approx(0.447, abs=1e-3)
    rng = np.random.default_rng(20261128)                                              # a Monte Carlo cross-check of the closed form: 20 000 records of 400 errors; 5-sigma band of the sample sd
    e = rng.uniform(-0.5, 0.5, size=(20000, 400))
    rel_ms = np.std(np.mean(e ** 2, axis=1)) / np.mean(e ** 2)
    rel_rms = np.std(np.sqrt(np.mean(e ** 2, axis=1))) / np.mean(np.sqrt(np.mean(e ** 2, axis=1)))
    assert rel_ms * math.sqrt(400) == pytest.approx(ms, rel=5.0 / math.sqrt(2 * 20000)) and rel_rms * math.sqrt(400) == pytest.approx(0.5 * ms, rel=5.0 / math.sqrt(2 * 20000))
    s8 = _plot("s8_error")
    assert "0.9 / sqrt(n) of its value" not in s8 and "0.89 / sqrt(n)" in s8 and "0.45 / sqrt(n)" in s8


def test_the_group_delay_of_a_first_order_filter_only_falls_and_higher_orders_peak():
    """ped-A1c-m3. tau_g(w) = sum_k -Re p_k / ((w - Im p_k)^2 + Re p_k^2) for the Butterworth poles (scipy): order 1 is monotone decreasing from DC, order 2 and 4 peak below the corner."""
    w = 2 * math.pi * np.linspace(1.0, 3000.0, 6000)
    def tau(order):
        _, p, _ = signal.butter(order, 2 * math.pi * 1000.0, "low", analog=True, output="zpk")
        return sum(-pk.real / ((w - pk.imag) ** 2 + pk.real ** 2) for pk in p)
    t1, t2, t4 = tau(1), tau(2), tau(4)
    assert np.all(np.diff(t1) < 0.0)                                                  # order 1: no peak
    assert np.argmax(t2) > 0 and 0.4 < (w[np.argmax(t2)] / (2 * math.pi)) / 1000.0 < 1.0 and t2.max() > t2[0] * 1.15
    assert np.argmax(t4) > 0 and 0.4 < (w[np.argmax(t4)] / (2 * math.pi)) / 1000.0 < 1.0
    assert "For order 2 and above" in _plot("s7_phase_delay") and "for order 1, the RC filter" in _plot("s7_phase_delay")


def test_the_attenuation_above_a_corner_is_finite_and_the_text_does_not_say_removes():
    """ped-A1c-m4. RC at twice its corner: -10 log10(1 + 4) = -6.99 dB; order-4 Butterworth: -10 log10(1 + 2^8) = -24.1 dB (closed forms)."""
    assert -10 * math.log10(1 + 2.0 ** 2) == pytest.approx(-7.0, abs=0.02) and -10 * math.log10(1 + 2.0 ** 8) == pytest.approx(-24.1, abs=0.05)
    interp = " ".join(T.SCOPE_7.interpretation)
    assert "removes that target from the range profile" not in interp and "makes the filter useless" not in interp
    assert "about 6 n dB per octave" in interp and "weakens the anti-alias protection" in interp and "-7 dB" in interp


def test_peak_and_peak_to_peak_doppler_excursions_are_distinguished():
    """ped-A1c-m2. The Doppler of R = R0 + x_r sin(2 pi f_m t) is -2 dR/dt / lambda = -(2/lambda) 2 pi f_m x_r cos(...): peak deviation 2 (2 pi f_m x_r)/lambda, peak-to-peak twice that."""
    fm, xr, lam = 2.0, 0.03, 0.2
    t = np.linspace(0, 1, 100001)
    fd = -2.0 * (xr * 2 * math.pi * fm * np.cos(2 * math.pi * fm * t)) / lam
    assert np.max(np.abs(fd)) == pytest.approx(3.77, abs=5e-3) and np.ptp(fd) == pytest.approx(7.54, abs=1e-2)
    assert "peak Doppler deviation is 2 (2 pi f_m x_r)/lambda" in _plot("s7_spectrogram") and "peak-to-peak excursion drawn on the plot is twice that" in _plot("s7_spectrogram")


def test_the_velocity_cell_rows_name_their_wavelength_and_the_cell_at_f0_is_larger_by_fmax_over_f0():
    """ped-A1c-m7. Delta v = lambda / (2 M T_rep) with lambda = c / f: the cell at the sweep start f_0 (longest wavelength) is larger than the one at f_max by f_max / f_0 (independent closed form)."""
    st = L.preset_state("ref_sawtooth_iq_single_scaled_if")
    q = {x.qid: x for x in T.equation_values("S9", st)}
    g = st.generator
    assert q["velocity_cell_f0_mps"].value / q["velocity_cell_mps"].value == pytest.approx(g.f_max_hz / g.f0_hz, rel=1e-12) and g.f_max_hz / g.f0_hz == pytest.approx(5.0)
    m = int(math.floor(st.record.t_obs_s / g.t_rep_s + 1e-9))
    assert q["velocity_cell_f0_mps"].value == pytest.approx((st.propagation.c_mps / g.f0_hz) / (2 * m * g.t_rep_s), rel=1e-12)
    assert "SHORTEST wavelength" in q["velocity_cell_mps"].note and "LONGEST wavelength" in q["velocity_cell_f0_mps"].note and "shortest wavelength" in q["v_unambiguous_mps"].note


def test_the_numbers_of_the_prose_name_their_preset_and_the_example_amplitude():
    """ped-A1c-m6: the 0.2 Hz oscillation is the researcher's case; 3 mm is an EXAMPLE amplitude; the scaled presets are 2 Hz and 30 mm."""
    for pid in ("s9_displacement", "s9_spectrogram", "s9_range_time", "s9_position"):
        txt = _plot(pid)
        assert "laboratory example" not in txt, pid
    d = _plot("s9_displacement")
    assert "ref_cw_iq_single_lab_if" in d and "EXAMPLE amplitude 3 mm" in d and "2 Hz and 30 mm" in d
    assert "preset ref_cw_iq_single_lab_if" in _plot("s9_spectrogram") and "EXAMPLE" in _plot("s9_range_time") and "EXAMPLE" in _plot("s9_position")


def test_the_s7_text_states_the_bessel_normalisation_and_the_e_n_limits():
    """ui-A1c-F05 / F03: only the -3 dB ('mag') Bessel normalisation is offered; e_n is a budget row, not a realization."""
    lim = " ".join(all_strings(T.SCOPE_7.limitations))
    assert "bessel_norm = 'delay'" in lim and "-3 dB ('mag') normalisation only" in lim
    assert "noise BUDGET" in lim and "does NOT contain an e_n realization" in lim
    assert "digital filter" in _text("S7") and "NB-C2 F5.3" in _text("S7")                  # the digital-filter equation is a reference: no control applies it (ped-A1c-m12)


def test_the_scope_9_objective_no_longer_claims_a_truth_comparison_for_every_plot():
    """ped-A1c-m9: only the motion estimates (position, displacement, oscillation) are compared with the simulated truth."""
    obj = T.SCOPE_9.objective
    assert "an estimate is always compared with the simulated truth" not in obj and "motion estimates (position, displacement, oscillation)" in obj
    assert "carry no truth overlay" in obj
