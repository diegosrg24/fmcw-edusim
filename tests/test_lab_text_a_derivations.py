"""A1a_text - every DERIVATION of scopes 1-3 (fmcwsim/lab_text_a.py) is checked numerically: each step that carries a number is reproduced by an INDEPENDENT oracle (scipy
quadrature and root finding, scipy.special, exact fractions, direct fmcwsim calls with an identical configuration). The numbers that the derivation text prints are parsed from the
text and compared with the computed values at the printed precision, so the prose and the mathematics cannot drift apart. SYNTHETIC."""
import math
import re
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate, optimize, special

from fmcwsim import antenna as an
from fmcwsim import antenna_pattern as ap
from fmcwsim import dsp_radar as dr
from fmcwsim import dsp_sfcw as sf
from fmcwsim import motion_target as mt
from fmcwsim import polarization as pol
from fmcwsim import radar_equation as rq
from fmcwsim import stage3 as s3
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import tx_chain as ch
from fmcwsim import wave_spectrum as ws
from fmcwsim import waveform as wf
from test_lab_text_a_common import EPS, T

SC = wf.example_scaled("sawtooth")
SCT = wf.example_scaled("triangle")
LAB = wf.example_lab_like()
C0 = tg.C0
DERIV = {d.title: d for s in T.SCOPE_TEXTS.values() for d in s.derivations}


def numbers_in(title):
    """Decimal numbers printed in the derivation text (inside or outside math), as strings."""
    return re.findall(r"-?\d+\.\d+", DERIV[title].body)


def printed_equal(text_number: str, value: float):
    """The printed number is the value rounded to the number of decimals printed (a sign is part of it)."""
    decimals = len(text_number.split(".")[1])
    assert round(value, decimals) == pytest.approx(float(text_number), abs=0.51 * 10 ** (-decimals)), (text_number, value)


# ====================================================================================================== scope 1
def d1_phase_of_a_linear_ramp():
    # (steps 2-3) the phase is the integral of the commanded frequency: quadrature of the engine's own frequency law against the closed form
    for tau in (0.0005, 0.004, 0.0099):
        f = lambda u: float(wf.inst_frequency(np.array([u]), SC)[0])
        integral, _ = integrate.quad(f, 0.0, tau, epsabs=1e-13, epsrel=1e-13)
        closed = SC.f0 * tau + 0.5 * SC.slope * tau ** 2
        assert integral == pytest.approx(closed, rel=1e-11)
        assert float(wf.phase_analytic(np.array([tau]), SC, "vco", 0.0)[0]) == pytest.approx(2 * math.pi * closed, rel=1e-12)
    # (step 4) the excess phase over the carrier ramp is pi S tau^2
    tau = np.linspace(0, SC.Tc, 50, endpoint=False)
    excess = wf.phase_analytic(tau, SC) - 2 * math.pi * SC.f0 * tau
    assert np.allclose(excess, math.pi * SC.slope * tau ** 2, rtol=1e-11, atol=1e-11)
    # (step 5) differentiating returns the frequency (central difference of a quadratic is exact up to rounding)
    h = 1e-5
    tt = np.linspace(2e-3, 8e-3, 20)
    fd = (wf.phase_analytic(tt + h, SC) - wf.phase_analytic(tt - h, SC)) / (2 * h) / (2 * math.pi)
    assert np.allclose(fd, wf.inst_frequency(tt, SC), rtol=0.0, atol=1e-6)
    # (step 6) the phase advance over one repetition and the contribution of the idle time
    adv = (wf.phase_analytic(np.array([SC.T_rep]), SC) - wf.phase_analytic(np.array([0.0]), SC))[0]
    assert adv == pytest.approx(2 * math.pi * (SC.f0 * SC.Tc + 0.5 * SC.B * SC.Tc + SC.f0 * SC.T_idle), rel=1e-12)
    idle = (wf.phase_analytic(np.array([SC.T_rep]), SC) - wf.phase_analytic(np.array([SC.Tc]), SC))[0]
    assert idle == pytest.approx(2 * math.pi * SC.f0 * SC.T_idle, rel=1e-12)


def d1_the_rf_signal_and_its_complex_envelope_are_the_same_signal():
    w = wf.make_waveform(SC)
    fs = 40e3
    t = np.arange(0, 2 * SC.T_rep, 1 / fs)
    tr = tx.Transmitter(w, tx.TxConfig(0, 0, 50.0), A_in=0.7)
    for fc in (0.0, 1000.0, 3000.0, 7777.7):
        # sampling guard: the envelope about f_c must be resolved; for the larger f_c use the larger rate
        rate = max(fs, 2.2 * max(abs(w.f_min - fc), abs(w.f_max - fc)))
        tt = np.arange(0, 2 * SC.T_rep, 1 / rate)
        env = tr.complex_envelope(tt, fc, fs=rate)
        back = tx.real_from_envelope(env, tt, fc)
        bound = 16 * EPS * (np.max(np.abs(w.phase(tt))) + 2 * math.pi * (w.f_max + fc) * np.max(tt))
        assert np.max(np.abs(back - tr.signal(tt, fs=rate))) <= bound                    # step 2: s = Re{envelope x carrier} for EVERY f_c
        assert np.allclose(np.abs(env), 0.7, rtol=1e-14)                                  # constant modulus A
    # step 3: the envelope's frequency is f(t) - f_c (derivative of the unwrapped phase inside a ramp, away from the reset)
    fc = 3000.0
    tt = np.arange(0, SC.Tc, 1 / fs)
    env = tr.complex_envelope(tt, fc, fs=fs)
    ph = np.unwrap(np.angle(env))
    f_env = np.gradient(ph, 1 / fs) / (2 * math.pi)
    inner = slice(3, -3)
    assert np.allclose(f_env[inner], tr.envelope_frequency(tt, fc)[inner], rtol=0.0, atol=2e-6 * w.f_max)


def d1_why_a_long_sweep_has_a_flat_spectrum_stationary_phase():
    def fresnel_energy_density(f, B, tau):
        """|X(f)|^2 of the unit-amplitude complex chirp exp(j pi (B/tau) t^2), |t| <= tau/2: the closed form with Fresnel integrals (Mahafza; derived and checked against quadrature below)."""
        z0 = math.sqrt(B * tau / 2.0)
        z1, z2 = z0 * (1 + 2 * f / B), z0 * (1 - 2 * f / B)
        s1, c1 = special.fresnel(z1)
        s2, c2 = special.fresnel(z2)
        return tau / (2 * B) * ((c1 + c2) ** 2 + (s1 + s2) ** 2)

    # the closed form against brute-force quadrature of the definition at a few frequencies (so that the oracle itself is verified)
    B, tau = 2000.0, 0.05                                                               # B tau = 100
    for f in (-700.0, 0.0, 400.0, 1300.0):
        re_, _ = integrate.quad(lambda t: math.cos(math.pi * B / tau * t * t - 2 * math.pi * f * t), -tau / 2, tau / 2, limit=2000, epsabs=1e-13)
        im_, _ = integrate.quad(lambda t: math.sin(math.pi * B / tau * t * t - 2 * math.pi * f * t), -tau / 2, tau / 2, limit=2000, epsabs=1e-13)
        assert fresnel_energy_density(f, B, tau) == pytest.approx(re_ ** 2 + im_ ** 2, rel=1e-8)
    # step 3 (plateau tau/B per hertz = energy density A^2 tau/B for the envelope) and the ripple of the mean, EMPIRICAL asymptote 3.5/sqrt(B tau) peak to peak
    for bt in (100.0, 1000.0, 10000.0):
        B, tau = 2000.0, bt / 2000.0
        f = np.linspace(-0.2 * B, 0.2 * B, 4001)                                           # the central 40 percent of the band (the ripple grows towards the edges)
        dens = fresnel_energy_density(f, B, tau)
        plateau = tau / B
        assert abs(np.mean(dens) / plateau - 1.0) <= 1.75 / math.sqrt(bt)                   # the mean is within half the peak-to-peak ripple of the plateau
        pp = (np.max(dens) - np.min(dens)) / plateau * math.sqrt(bt)
        assert 2.5 <= pp <= 3.5                                                             # EMPIRICAL: peak-to-peak ripple x sqrt(B tau) is 2.65 ... 3.02 here (lit_b: about 3.5 in-band; 2.5 policy scale of wave_spectrum)
    # step 1 / 4: the energy is tau (Parseval in time); the share inside the nominal band is about 92 percent at B tau = 10 and 98 percent at 100 (text of the plot explanation)
    for bt, expected in ((10.0, 0.923), (100.0, 0.977)):
        B, tau = 2000.0, bt / 2000.0
        f = np.linspace(-B / 2, B / 2, 400001)
        in_band = np.trapezoid(fresnel_energy_density(f, B, tau), f) if hasattr(np, "trapezoid") else np.trapz(fresnel_energy_density(f, B, tau), f)
        assert in_band / tau == pytest.approx(expected, abs=2e-3)                           # lit_b DERIVED values (3 digits)
    # step 5: the engine's own band-density model switches at B Tc = 100, exactly the threshold named in the text
    cfg_lo = wf.ChirpConfig(f0=1e3, B=4e3, Tc=0.0249, waveform="sawtooth", K_v=1e3)
    cfg_hi = wf.ChirpConfig(f0=1e3, B=4e3, Tc=0.0251, waveform="sawtooth", K_v=1e3)
    assert ws.stationary_phase_prediction(wf.make_waveform(cfg_lo)).model_validity_status.startswith("NOT_EVALUATED")
    assert ws.stationary_phase_prediction(wf.make_waveform(cfg_hi)).model_validity_status == "MODEL_APPLICABLE"
    assert ws.MODEL_MIN_TIME_BANDWIDTH == 100.0
    # step 4: the density per repetition: energy per sweep / (B T_rep) in W/Hz; the engine's duty factor
    cfg = wf.ChirpConfig(f0=1e3, B=4e3, Tc=0.05, T_idle=0.01, waveform="sawtooth", K_v=1e3)
    p = ws.stationary_phase_prediction(wf.make_waveform(cfg), amplitude_v=2.0)
    assert p.density_v2_per_hz == pytest.approx(4.0 / (2 * cfg.B) * cfg.Tc / cfg.T_rep, rel=1e-15)
    assert p.ramp_power_fraction + p.idle_line_power_fraction == pytest.approx(1.0, abs=1e-15)


def d1_nominal_range_resolution_c_over_2b():
    # exact arithmetic: c / (2 S Tc) with S = B / Tc is c / (2 B) for every rational input
    for c, B, Tc in ((299792458, 505_000_000, Fraction(1, 50)), (1000, 4000, Fraction(1, 100))):
        S = Fraction(B) / Tc
        assert Fraction(c) / (2 * S * Tc) == Fraction(c, 2 * B)
    # two targets one resolution cell apart differ by exactly one DFT bin 1/Tc in beat frequency (step 2-4)
    S, c = LAB.slope, C0
    lam = c / LAB.f0
    dR = float(dr.range_resolution_bandwidth(LAB.B, c))
    f1 = dr.beat_frequency(1.5, 0.0, S, lam, c)
    f2 = dr.beat_frequency(1.5 + dR, 0.0, S, lam, c)
    assert abs(f1 - f2) == pytest.approx(1.0 / LAB.Tc, rel=1e-12)
    # ... and tones one bin apart are orthogonal over the record (they fall in different DFT bins): their inner product over N samples is zero
    N = 4096
    n = np.arange(N)
    e1, e2 = np.exp(2j * np.pi * 37 * n / N), np.exp(2j * np.pi * 38 * n / N)
    assert abs(np.vdot(e1, e2)) < 1e-9 * N
    # step 5: independent of the carrier and of Tc at fixed B
    assert dr.range_resolution(LAB.slope, LAB.Tc, c) == pytest.approx(dr.range_resolution(2 * LAB.slope, LAB.Tc / 2, c), rel=1e-15)
    assert dr.range_resolution_bandwidth(LAB.B, c) == pytest.approx(0.2968242158, rel=1e-9)


def d1_stepped_frequency_synthetic_bandwidth_resolution_and_unambiguous_range():
    w = wf.example_sfcw_band_matched()                                                 # N 100, df 5.05 MHz, f0 2.1475 GHz (EXAMPLE)
    c = C0
    plan = sf.SfcwPlan.from_waveform(w, phase_convention="continuous", settle_s=1e-6, max_range_m=5.0, c_mps=c)
    fk = w.step_frequencies()
    k = np.arange(w.N)

    def profile(nu):                                                                    # Dirichlet kernel of the index-frequency nu (cycles per step)
        return abs(np.sum(np.exp(2j * np.pi * k * nu)))

    R = 3.0
    nu_R = -2 * w.df * R / c                                                           # step 2: index frequency of the echo phase -2 pi f_k tau
    # the phase of the echo across steps: -2 pi f_k tau = const - 2 pi k df tau
    tau = 2 * R / c
    ph = -2 * np.pi * fk * tau
    assert np.allclose(np.diff(ph) % (2 * np.pi), (-4 * np.pi * w.df * R / c) % (2 * np.pi), atol=1e-6)     # rounding of 2 pi f_k tau (eps 2e9 ...) : see tolerance below
    assert np.isclose(abs(np.sum(np.exp(1j * ph) * np.exp(-2j * np.pi * k * nu_R))), w.N, rtol=1e-6)
    # step 3: the first null of the kernel is at 1/N cycles per step, i.e. one resolution cell of range
    dR = plan.resolution_cell_m
    assert dR == pytest.approx(c / (2 * w.N * w.df), rel=1e-15)
    assert profile(2 * w.df * dR / c) < 1e-9 * w.N
    assert profile(0.5 * 2 * w.df * dR / c) > 0.5 * w.N                              # half a cell is NOT a null (the kernel is still large)
    # step 4: ranges R and R + c / (2 df) give the same index frequency modulo one cycle per step: the profile repeats
    Ru = plan.unambiguous_range_m
    assert Ru == pytest.approx(c / (2 * w.df), rel=1e-15)
    e1 = np.exp(-2j * np.pi * fk * 2 * R / c)
    e2 = np.exp(-2j * np.pi * fk * 2 * (R + Ru) / c)
    ratio = e2 / e1
    assert np.allclose(ratio, ratio[0], rtol=0.0, atol=2e-6)                         # the same constant phase for every step: rounding of f_k tau at 2 GHz x 20 ns (1e-9 cycles)
    # step 5: the bandwidth that matters is N df, not the span (N - 1) df
    assert plan.synthetic_bandwidth_hz == pytest.approx(w.N * w.df) and w.bandwidth == pytest.approx((w.N - 1) * w.df)
    assert w.synthetic_bandwidth == pytest.approx(plan.synthetic_bandwidth_hz)


# ====================================================================================================== scope 2
def d2_voltage_gain_power_gain_and_the_factor_20_against_10():
    g_db = 10 * math.log10(4.0)                                                        # step 4: +6.02 dB doubles the voltage and quadruples the power
    cfg = tx.TxConfig(g_db)
    assert cfg.amplitude_gain == pytest.approx(2.0, rel=1e-14) and cfg.power_gain == pytest.approx(4.0, rel=1e-14)
    w = wf.CWWaveform(1e3)
    a = tx.Transmitter(w, cfg, A_in=0.3)
    assert a.P_t / a.P_in == pytest.approx(cfg.power_gain, rel=1e-13)                  # steps 1-2: P_t / P_in = g^2 for one reference impedance
    for g in (-10.0, 0.0, 3.0, 13.0, 37.0):
        gv = 10 ** (g / 20)
        assert 10 * math.log10(gv ** 2) == pytest.approx(20 * math.log10(gv), rel=1e-13, abs=1e-13) == pytest.approx(g, rel=1e-13, abs=1e-13)   # step 3
    # step 5: with different impedances the amplitude gain alone is not the power gain (the lab states one impedance and refuses nothing here; shown by the arithmetic)
    R_in, R_load, g = 50.0, 75.0, 2.0
    assert (g * 1.0) ** 2 / (2 * R_load) / (1.0 ** 2 / (2 * R_in)) == pytest.approx(g ** 2 * R_in / R_load)


def d2_from_directivity_and_efficiency_to_the_eirp_where_power_is_created_and_where_it_is_not():
    lam, d = 0.1396, 0.44
    pat = ap.CircularAperturePattern(d, lam)
    # step 2-3: the solid angle by an independent quadrature of the analytic closed form (scipy), then D = 4 pi / Omega
    jinc2 = lambda th: (1.0 if th == 0.0 else (2 * special.j1(math.pi * d * math.sin(th) / lam) / (math.pi * d * math.sin(th) / lam))) ** 2
    omega, _ = integrate.quad(lambda th: jinc2(th) * 2 * math.pi * math.sin(th), 0.0, math.pi / 2, limit=500, epsabs=1e-14, epsrel=1e-12)
    D = 4 * math.pi / omega
    assert pat.directivity() == pytest.approx(D, rel=1e-9)
    eta = 0.8
    for D_dbi in (10 * math.log10(D),):
        chain = ch.TransmitChain(wf.CWWaveform(1e3), tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(D_dbi, eta), A_in=0.3)
        b = chain.budget()
        # steps 4-6: the EIRP is G_t P_t = eta D P_t and the intensity integrated over the sphere returns eta P_t
        assert b.eirp == pytest.approx(eta * D * b.P_t, rel=1e-13)
        radiated, _ = integrate.quad(lambda th: b.eirp / (4 * math.pi) * jinc2(th) * 2 * math.pi * math.sin(th), 0.0, math.pi / 2, limit=500, epsabs=1e-14, epsrel=1e-12)
        assert radiated == pytest.approx(eta * b.P_t, rel=1e-9)
        assert b.P_rad == pytest.approx(eta * b.P_t, rel=1e-15) and b.P_loss == pytest.approx((1 - eta) * b.P_t, rel=1e-13)
    # a higher directivity concentrates the same radiated power: P_rad does not depend on D
    p1 = ch.TransmitChain(wf.CWWaveform(1e3), tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(10.0, eta), A_in=0.3).budget()
    p2 = ch.TransmitChain(wf.CWWaveform(1e3), tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(30.0, eta), A_in=0.3).budget()
    assert p1.P_rad == p2.P_rad and p2.eirp == pytest.approx(100.0 * p1.eirp, rel=1e-12)


def d2_the_pattern_of_a_uniform_aperture_is_a_fourier_transform():
    lam = 0.1396
    for a in (0.2, 0.44, 1.0):
        pat = ap.RectangularAperturePattern(a, 0.3, lam)
        for u in (0.0, 0.05, 0.2, 0.5, 0.8):
            # step 2: E(u) = (1/a) int_{-a/2}^{a/2} exp(j 2 pi y u / lam) dy; the integrand's imaginary part is odd and integrates to zero
            E, _ = integrate.quad(lambda y: math.cos(2 * math.pi * y * u / lam), -a / 2, a / 2, epsabs=1e-14, epsrel=1e-13, limit=500)
            E /= a
            assert E == pytest.approx(float(np.sinc(a * u / lam)), abs=1e-12)
            direction = np.array([math.sqrt(1 - u * u), u, 0.0])
            # step 3: the power pattern of the engine is the square (the elevation factor is 1 on the azimuth cut)
            assert pat.power_pattern(direction) == pytest.approx(E ** 2, abs=1e-12)
        # step 4: first null at u = lambda / a
        null_dir = np.array([math.sqrt(1 - (lam / a) ** 2), lam / a, 0.0])
        assert pat.power_pattern(null_dir) < 1e-24
    # step 5: the circular aperture is a different integral: [2 J1(v)/v]^2, equal to 1 at the boresight and zero at v = 3.8317
    cp = ap.CircularAperturePattern(0.44, lam)
    v0 = float(special.jn_zeros(1, 1)[0])
    th0 = math.asin(v0 * lam / (math.pi * 0.44))
    assert cp.power_pattern(ap.direction_from_angles(th0, 0.0)) < 1e-20
    assert cp.power_pattern(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0, abs=1e-15)


def d2_half_power_width_and_first_side_lobe_of_the_two_idealised_patterns():
    x_h = optimize.brentq(lambda x: np.sinc(x) ** 2 - 0.5, 0.1, 0.9, xtol=1e-15)
    x1 = optimize.brentq(lambda x: math.tan(x) - x, 4.0, 4.7, xtol=1e-15)
    sll_rect = 20 * math.log10(abs(math.sin(x1) / x1))
    v_h = optimize.brentq(lambda v: (2 * special.j1(v) / v) ** 2 - 0.5, 0.5, 3.0, xtol=1e-15)
    v1 = float(special.jn_zeros(2, 1)[0])                                              # the maxima of 2 J1(v)/v are at the zeros of J2
    sll_circ = 20 * math.log10(abs(2 * special.j1(v1) / v1))
    # the printed numbers of the derivation text
    nums = {n: float(n) for n in numbers_in("Half-power width and first side lobe of the two idealised patterns")}
    printed_equal("0.442946", x_h)
    printed_equal("4.4934", x1)
    printed_equal("-13.26", sll_rect)
    printed_equal("1.61634", v_h)
    printed_equal("0.514497", v_h / math.pi)
    printed_equal("5.1356", v1)
    printed_equal("-17.57", sll_circ)
    printed_equal("0.886", 2 * x_h)                                                    # small-angle full width in units of lambda / a
    printed_equal("1.029", 2 * v_h / math.pi)
    for key in ("0.442946", "4.4934", "-13.26", "1.61634", "0.514497", "5.1356", "-17.57", "0.886", "1.029"):
        assert key in nums, key
    lam = 0.1396
    # engine against the roots (a large aperture so that the side lobes exist in real space: x1 lambda / (pi a) < 1 and v1 lambda / (pi d) < 1)
    big = 5 * lam
    assert ap.RectangularAperturePattern(big, big, lam).sidelobe_level_db("azimuth") == pytest.approx(sll_rect, abs=1e-6)
    assert ap.CircularAperturePattern(big, lam).sidelobe_level_db("azimuth") == pytest.approx(sll_circ, abs=1e-6)
    assert ap.RectangularAperturePattern(big, big, lam).beamwidth_3db("azimuth") == pytest.approx(2 * math.asin(x_h * lam / big), rel=1e-12)
    # step 6: a side lobe exists in real space only if x lambda / (pi a) < 1: the thresholds in wavelengths
    a_min_rect, d_min_circ = x1 / math.pi, v1 / math.pi
    assert a_min_rect == pytest.approx(1.4303, abs=1e-4) and d_min_circ == pytest.approx(1.6347, abs=1e-4)
    assert ap.CircularAperturePattern(1.55 * lam, lam).sidelobe_level_db("azimuth") is None                       # d = 1.55 lambda < 1.6347 lambda: no side lobe in real space
    assert ap.CircularAperturePattern(1.7 * lam, lam).sidelobe_level_db("azimuth") is not None
    assert ap.RectangularAperturePattern(1.4 * lam, 3 * lam, lam).sidelobe_level_db("azimuth") is None
    assert ap.RectangularAperturePattern(1.5 * lam, 3 * lam, lam).sidelobe_level_db("azimuth") is not None


def d2_polarization_loss_as_an_overlap_of_two_polarization_vectors():
    t = np.linspace(0.0, 1.0, 2001)[:-1]                                              # one period of exp(j w t), w = 2 pi
    def mean_square(j):                                                               # time-domain oracle: mean square of the open-circuit voltage Re{ c exp(j w t) }
        v = np.real(j * np.exp(2j * np.pi * t))
        return float(np.mean(v ** 2))
    def plf_time_domain(w, a):
        c = complex(np.dot(w, np.conj(a)))                                           # overlap of the unit vectors
        return mean_square(c) / mean_square(1.0 + 0j)                                # relative to a perfectly matched antenna (overlap 1)
    for psi in (0.0, 0.4, 1.0, math.pi / 2):
        w, a = np.array([1.0, 0.0], complex), np.array([math.cos(psi), math.sin(psi)], complex)
        assert plf_time_domain(w, a) == pytest.approx(math.cos(psi) ** 2, abs=1e-12)                      # step 3
        assert pol.polarization_loss_factor(pol.PolarizationState.linear(0.0), pol.PolarizationState.linear(psi)) == pytest.approx(math.cos(psi) ** 2, abs=1e-12)
    circ = np.array([1.0, 1j]) / math.sqrt(2.0)
    lin = np.array([1.0, 0.0], complex)
    assert plf_time_domain(circ, lin) == pytest.approx(0.5, abs=1e-12)                                       # step 4
    assert pol.polarization_loss_factor(pol.PolarizationState.circular("LHC"), pol.PolarizationState.linear(0.0)) == pytest.approx(0.5, abs=1e-12)
    assert abs(10 * math.log10(0.5) + 3.0103) < 1e-3                                                         # the printed -3 dB
    # the matched and the orthogonal circular states
    assert pol.polarization_loss_factor(pol.PolarizationState.circular("RHC"), pol.PolarizationState.circular("RHC")) == pytest.approx(1.0, abs=1e-12)
    assert pol.polarization_loss_factor(pol.PolarizationState.circular("RHC"), pol.PolarizationState.circular("LHC")) == pytest.approx(0.0, abs=1e-12)


# ====================================================================================================== scope 3
def d3_delay_of_a_target_in_motion_retarded_time():
    c = C0
    # steps 1-3: brentq on c (t - t_r) = R_ref + v (t_r - t_ref) against the closed form 2 R(t) / (c + v)
    for r0, v, tref, c_ in ((1.5, 3.0, 0.5, c), (10.0, -2.0, 0.0, c), (5.0, 100.0, 0.1, 1000.0)):
        for t in (0.2, 1.0, 2.9):
            root = optimize.brentq(lambda tr: c_ * (t - tr) - (r0 + v * (tr - tref)), t - 1.0, t, xtol=1e-18, rtol=4 * EPS)
            tau = 2 * (t - root)
            Rt = r0 + v * (t - tref)
            assert tau == pytest.approx(2 * Rt / (c_ + v), rel=1e-9)                    # brentq on t - t_r ~ 1e-8 s: rounding of t_r (eps t) limits to 1e-9 relative
            assert tg.round_trip_delay(Rt, c_) * c_ / (c_ + v) == pytest.approx(2 * Rt / (c_ + v), rel=1e-14)   # step 4: v -> 0 gives 2R/c and the quasi-static model is the first order
    # step 5: the oscillating target of the default scene: tau - 2R(t)/c ~ 2 R v / c^2 and tau itself swings by +-2 x_r / c
    traj = mt.SinusoidalTrajectory(1.5, 3e-3, 0.2, 0.8, 0.0)
    t = np.linspace(0.0, 10.0, 4001)
    sol = mt.solve_retarded_time(traj, t, c)
    quasi = 2 * sol.range_m / c
    assert np.max(np.abs(sol.delay_s - quasi)) < 2 * 1.5 * traj.max_speed / c ** 2 * 1.01 + 1e-20
    assert np.max(np.abs(sol.delay_s - quasi)) < 1e-18                                  # "about 1e-19 s"
    swing = (np.max(sol.delay_s) - np.min(sol.delay_s)) / 2
    assert swing == pytest.approx(2 * 3e-3 / c, rel=1e-3)                               # "about +-20 ps"
    assert 15e-12 < swing < 25e-12
    # the delay solved by the engine satisfies the retarded-time equation itself (step 1)
    assert np.max(np.abs(sol.residual_s)) <= np.max(sol.tolerance_s)


def d3_where_the_factor_2_belongs_and_where_it_does_not():
    w = wf.CWWaveform(2.1475e9)
    t_ = tx.Transmitter(w, tx.TxConfig(0, 0, 50.0), A_in=1.0)
    R, c = 1.5, C0
    echo = tg.Echo(t_, tg.PointTarget(R, 1.0), c)
    lam = c / 2.1475e9
    assert echo.tau == pytest.approx(2 * R / c, rel=1e-15)                              # step 1: one round trip
    t = np.array([1e-3])
    lag = float(echo.phase_lag(t)[0])
    assert (lag - 4 * math.pi * R / lam + math.pi) % (2 * math.pi) - math.pi == pytest.approx(0.0, abs=1e-7)    # step 2: 4 pi R / lambda mod 2 pi (rounding 8 eps 2.7e7 = 5e-8)
    dphi = float(tg.Echo(t_, tg.PointTarget(R + lam / 2, 1.0), c).phase_lag(t)[0]) - lag
    assert (dphi + math.pi) % (2 * math.pi) - math.pi == pytest.approx(0.0, abs=1e-7) or abs(abs(dphi) - 2 * math.pi) < 1e-7    # a half wavelength of range is one full cycle
    # step 3: the Doppler shift of the Stage 3 scene is 2 v / lambda (first order) with the sign of the project
    cfg = s3.Stage3Config(wf.CWWaveform(2.1475e9), tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0, (s3.TargetSpec(range_m=R, velocity_mps=2.0),), c=c)
    res = s3.simulate(cfg, np.array([0.001]))
    f_echo_minus_tx = -res.frequency_offsets_hz[0, 0]
    assert f_echo_minus_tx == pytest.approx(-2 * 2.0 / lam, rel=2.0 / c * 1.01)
    # steps 4-5: two spreading steps: Q_t falls 6.02 dB and Q_b 12.04 dB when R doubles
    chain = ch.TransmitChain(wf.make_waveform(LAB), tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.3)
    e1 = rq.RadarEquation(chain, tg.PointTarget(2.0, 0.7), 1.0, c)
    e2 = rq.RadarEquation(chain, tg.PointTarget(4.0, 0.7), 1.0, c)
    assert e1.power_density_at_target / e2.power_density_at_target == pytest.approx(4.0, rel=1e-13)
    assert e1.power_density_at_radar / e2.power_density_at_radar == pytest.approx(16.0, rel=1e-13)
    assert 10 * math.log10(e1.power_density_at_target / e2.power_density_at_target) == pytest.approx(6.0206, abs=1e-4)
    assert 10 * math.log10(e1.power_density_at_radar / e2.power_density_at_radar) == pytest.approx(12.0412, abs=1e-4)
    assert e1.power_density_at_radar / e1.power_density_at_target == pytest.approx(e1.rcs / (4 * math.pi * 2.0 ** 2), rel=1e-13)   # step 3 of the spreading argument
    # (the one-way time R/c is never an input of any of these quantities)


def d3_frequency_offset_and_phase_lag_of_an_echo_on_a_ramp():
    w = wf.make_waveform(LAB)
    R = 1.5
    cfg = s3.Stage3Config(w, tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0, (s3.TargetSpec(range_m=R),), c=C0)
    t = np.array([0.004, 0.011, 0.016])
    res = s3.simulate(cfg, t)
    tau = 2 * R / C0
    S = LAB.slope
    # step 2: f_echo - f_TX = -S tau (project sign; the engine's offset is f_TX - f_echo)
    assert np.allclose(-res.frequency_offsets_hz[0], -S * tau, rtol=0.0, atol=16 * EPS * w.f_max)
    # steps 3-4: the lag is the integral of the frequency over the delay (scipy quadrature of the engine's own law), = 2 pi (f tau - S tau^2 / 2), CW limit 2 pi f tau
    for ti, lag in zip(t, res.phase_lags_rad[0]):
        integral, _ = integrate.quad(lambda u: float(w.inst_frequency(np.array([u]))[0]), ti - tau, ti, epsabs=1e-3, epsrel=1e-14)
        expected = 2 * math.pi * integral
        diff = (lag - expected + math.pi) % (2 * math.pi) - math.pi
        assert abs(diff) < 1e-5                                                         # quad of a 2e9 Hz integrand over 1e-8 s: abs 1e-3 Hz s = 6e-3 rad is the requested epsabs; measured far below
        closed = 2 * math.pi * (float(w.inst_frequency(np.array([ti]))[0]) * tau - 0.5 * S * tau ** 2)
        assert abs((lag - closed + math.pi) % (2 * math.pi) - math.pi) < 1e-6
    cw = wf.CWWaveform(2.1475e9)
    assert 2 * math.pi * cw.f0 * tau == pytest.approx(4 * math.pi * R * cw.f0 / C0, rel=1e-15)
    # step 5: just after a reset the echo of the previous repetition is received: f_echo - f_TX = B - S tau
    t_reset = w.T_rep + 0.5 * tau
    res2 = s3.simulate(cfg, np.array([t_reset]))
    assert not res2.uncertain[0]
    assert -res2.frequency_offsets_hz[0, 0] == pytest.approx(LAB.B - S * tau, abs=32 * EPS * w.f_max)


def d3_doppler_from_the_retarded_time_law():
    c = C0
    v, r0 = 7.0, 3.0
    traj = mt.ConstantVelocityTrajectory(r0, v, 0.0)
    t = np.array([0.5, 1.0, 1.5])
    sol = mt.solve_retarded_time(traj, t, c)
    kappa = (c - v) / (c + v)
    assert np.allclose(sol.kappa, kappa, rtol=1e-12)                                    # step 2: d t_tx / dt
    # the derivative of t_tx = t - tau of the solved delay, by a central difference (independent of the closed form)
    h = 1e-3
    tp, tm = mt.solve_retarded_time(traj, t + h, c).delay_s, mt.solve_retarded_time(traj, t - h, c).delay_s
    dtau = (tp - tm) / (2 * h)
    assert np.allclose(1 - dtau, kappa, rtol=0.0, atol=1e-9)                              # rounding of tau (1e-8 s eps) over 2h: 1e-14 / 2e-3 -> 5e-12; 1e-9 is far above, DERIVED as 10 eps tau / h
    assert np.allclose(1 - dtau, kappa, rtol=0.0, atol=10 * EPS * float(np.max(sol.delay_s)) / h + 1e-13)
    # step 3-4: the echo frequency of the Stage 3 scene is kappa f_TX(t_tx); the shift is -(2 v / (c + v)) f_TX(t_tx), and first order -2 v / lambda
    w = wf.make_waveform(LAB)
    cfg = s3.Stage3Config(w, tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0, (s3.TargetSpec(range_m=r0, velocity_mps=v),), c=c)
    tt = np.array([0.004, 0.011])
    res = s3.simulate(cfg, tt)
    f_t = w.inst_frequency(tt)
    f_tx = w.inst_frequency(tt - res.delays_s[0])
    f_echo = f_t - res.frequency_offsets_hz[0]
    assert np.allclose(f_echo, kappa * f_tx, rtol=0.0, atol=64 * EPS * w.f_max)
    assert np.allclose(f_echo - f_tx, -2 * v / (c + v) * f_tx, rtol=0.0, atol=64 * EPS * w.f_max)
    # step 5: receding lowers the frequency; first order accurate to the relative size of v / c
    d_exact = dr.doppler_exact(v, f_tx, c)
    d_first = np.array([dr.doppler_from_velocity(v, c / f) for f in f_tx])
    assert np.all(d_exact < 0) and np.allclose(d_first / d_exact - 1.0, v / c, rtol=1e-6)


def d3_spreading_one_over_r_squared_each_way():
    chain = ch.TransmitChain(wf.make_waveform(LAB), tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.3)
    gamma, sigma_ref = 0.7 * np.exp(0.9j), 2.0
    ranges = np.array([1.5, 3.0, 12.0, 100.0])
    eirp = chain.budget().eirp
    sigma = abs(gamma) ** 2 * sigma_ref
    for R in ranges:
        eq = rq.RadarEquation(chain, tg.PointTarget(float(R), gamma), sigma_ref, C0)
        assert eq.power_density_at_target == pytest.approx(eirp / (4 * math.pi * R ** 2), rel=1e-13)                  # step 1
        assert eq.backscattered_power == pytest.approx(sigma * eq.power_density_at_target, rel=1e-13)                  # step 2
        assert eq.power_density_at_radar == pytest.approx(eq.backscattered_power / (4 * math.pi * R ** 2), rel=1e-13)  # step 3
        assert eq.power_density_at_radar == pytest.approx(eirp * sigma / ((4 * math.pi) ** 2 * R ** 4), rel=1e-13)
        assert eq.wave_amplitude_at_target == pytest.approx(math.sqrt(2 * eirp / (4 * math.pi * R ** 2)), rel=1e-13)  # step 4
    # step 5 / 4: log-log slopes -20 and -40 dB per decade, amplitudes 1/R and 1/R^2
    qt = np.array([rq.RadarEquation(chain, tg.PointTarget(float(R), gamma), sigma_ref, C0).power_density_at_target for R in (1.0, 10.0)])
    qb = np.array([rq.RadarEquation(chain, tg.PointTarget(float(R), gamma), sigma_ref, C0).power_density_at_radar for R in (1.0, 10.0)])
    assert 10 * math.log10(qt[1] / qt[0]) == pytest.approx(-20.0, abs=1e-9) and 10 * math.log10(qb[1] / qb[0]) == pytest.approx(-40.0, abs=1e-9)
    a1, a2 = (rq.RadarEquation(chain, tg.PointTarget(R, gamma), sigma_ref, C0) for R in (2.0, 4.0))
    assert a2.wave_amplitude_at_target / a1.wave_amplitude_at_target == pytest.approx(0.5, rel=1e-13)
    assert a2.wave_amplitude_at_radar / a1.wave_amplitude_at_radar == pytest.approx(0.25, rel=1e-13)
    # step 6: the formula diverges as R -> 0 and the engine refuses R = 0
    with pytest.raises(ValueError):
        rq.RadarEquation(chain, tg.PointTarget(0.0, gamma), sigma_ref, C0)


CHECKS = {
    "Phase of a linear ramp": d1_phase_of_a_linear_ramp,
    "The RF signal and its complex envelope are the same signal": d1_the_rf_signal_and_its_complex_envelope_are_the_same_signal,
    "Why a long sweep has a flat spectrum (stationary phase)": d1_why_a_long_sweep_has_a_flat_spectrum_stationary_phase,
    "Nominal range resolution c/(2B)": d1_nominal_range_resolution_c_over_2b,
    "Stepped frequency: synthetic bandwidth, resolution and unambiguous range": d1_stepped_frequency_synthetic_bandwidth_resolution_and_unambiguous_range,
    "Voltage gain, power gain and the factor 20 against 10": d2_voltage_gain_power_gain_and_the_factor_20_against_10,
    "From directivity and efficiency to the EIRP: where power is created and where it is not": d2_from_directivity_and_efficiency_to_the_eirp_where_power_is_created_and_where_it_is_not,
    "The pattern of a uniform aperture is a Fourier transform": d2_the_pattern_of_a_uniform_aperture_is_a_fourier_transform,
    "Half-power width and first side lobe of the two idealised patterns": d2_half_power_width_and_first_side_lobe_of_the_two_idealised_patterns,
    "Polarization loss as an overlap of two polarization vectors": d2_polarization_loss_as_an_overlap_of_two_polarization_vectors,
    "Delay of a target in motion (retarded time)": d3_delay_of_a_target_in_motion_retarded_time,
    "Where the factor 2 belongs, and where it does not": d3_where_the_factor_2_belongs_and_where_it_does_not,
    "Frequency offset and phase lag of an echo on a ramp": d3_frequency_offset_and_phase_lag_of_an_echo_on_a_ramp,
    "Doppler from the retarded-time law": d3_doppler_from_the_retarded_time_law,
    "Spreading: one over R squared each way": d3_spreading_one_over_r_squared_each_way,
}


def test_every_derivation_has_a_numerical_check_and_no_check_is_orphaned():
    assert set(CHECKS) == set(DERIV)
    assert len(DERIV) == 15


@pytest.mark.parametrize("title", sorted(CHECKS))
def test_derivation_is_verified_numerically(title):
    CHECKS[title]()


def test_the_offset_patterns_quoted_in_the_frequency_plot_text():
    """Plot b3.frequencies, item 5: triangle (+S tau on the down-ramp), stepped frequency (0 settled, -df in the first tau of a dwell, +(N-1) df at a new sweep), CW (0 / f_D),
    sawtooth reset (B - S tau for T_idle = 0): the educationally scaled scene (c = 1000 m/s), the engine's own Stage 3 offsets with the project sign f_echo - f_TX."""
    c, R = 1000.0, 0.3
    tau = 2 * R / c
    tr_cfg = s3.Stage3Config(wf.make_waveform(SCT), tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0, (s3.TargetSpec(range_m=R),), c=c)
    S = SCT.slope
    off = -s3.simulate(tr_cfg, np.array([0.005, 0.015])).frequency_offsets_hz[0]
    assert off[0] == pytest.approx(-S * tau, abs=1e-9) and off[1] == pytest.approx(+S * tau, abs=1e-9)
    w = wf.example_sfcw_scaled()                                                       # f0 1 kHz, df 500 Hz, N 8, T_step 2.5 ms
    sf_cfg = s3.Stage3Config(w, tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0, (s3.TargetSpec(range_m=R),), c=c)
    k, dwell = 3, w.T_step
    t = np.array([k * dwell + 0.5 * tau, k * dwell + 1.0e-3, w.T_rep + 0.5 * tau])
    off = -s3.simulate(sf_cfg, t).frequency_offsets_hz[0]
    assert off[0] == pytest.approx(-w.df, abs=1e-9)                                    # first tau of a dwell: the previous step's frequency is returning
    assert off[1] == pytest.approx(0.0, abs=1e-9)                                      # settled dwell: echo and transmission on the same frequency
    assert off[2] == pytest.approx((w.N - 1) * w.df, abs=1e-9)                         # start of a new sweep: the last step of the previous sweep is returning
    cw = s3.Stage3Config(wf.CWWaveform(1000.0), tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0, (s3.TargetSpec(range_m=R, velocity_mps=0.0), s3.TargetSpec(range_m=R, velocity_mps=2.0)), c=c)
    o = -s3.simulate(cw, np.array([0.01])).frequency_offsets_hz[:, 0]
    assert o[0] == pytest.approx(0.0, abs=1e-12) and o[1] == pytest.approx(-2 * 2.0 * 1000.0 / (c + 2.0), rel=1e-12)    # static: 0; moving: f_D = -2 v f / (c + v)
    saw0 =wf.make_waveform(wf.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, T_idle=0.0, waveform="sawtooth", K_v=1e3))
    sw_cfg = s3.Stage3Config(saw0, tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0, (s3.TargetSpec(range_m=R),), c=c)
    r = -s3.simulate(sw_cfg, np.array([saw0.T_rep + 0.5 * tau, 0.005])).frequency_offsets_hz[0]
    assert r[0] == pytest.approx(4e3 - saw0.cfg.slope * tau, abs=1e-9) and r[1] == pytest.approx(-saw0.cfg.slope * tau, abs=1e-9)         # a sawtooth WITHOUT idle time


def test_the_printed_constants_of_the_pattern_equations_are_the_true_roots():
    """The six-digit constants of the half-power equations (0.442946, 0.514497) and the side-lobe constants (4.493409, 5.135622) of lab_text_a, against scipy roots."""
    x_h = optimize.brentq(lambda x: np.sinc(x) ** 2 - 0.5, 0.1, 0.9, xtol=1e-15)
    v_h = optimize.brentq(lambda v: (2 * special.j1(v) / v) ** 2 - 0.5, 0.5, 3.0, xtol=1e-15)
    x1 = optimize.brentq(lambda x: math.tan(x) - x, 4.0, 4.7, xtol=1e-15)
    v1 = float(special.jn_zeros(2, 1)[0])
    assert (x_h, v_h / math.pi, x1, v1) == pytest.approx((0.442946, 0.514497, 4.493409, 5.135622), abs=6e-7)
    exprs = {e.key: e.expr for s in T.SCOPE_TEXTS.values() for e in s.equations}
    assert "0.442946" in exprs["rect_hpbw"] and "0.514497" in exprs["circ_hpbw"] and "4.493409" in exprs["rect_sidelobe"] and "5.135622" in exprs["circ_sidelobe"]
