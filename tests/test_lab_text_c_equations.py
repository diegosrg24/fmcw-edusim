"""A1c_text - every displayed equation and every stepwise derivation of scopes 7-9 is evaluated numerically against fmcwsim (and against an INDEPENDENT oracle: closed forms written
here, scipy.signal / scipy.integrate / scipy.special / scipy.stats, exact fractions, direct recurrences). A scope cannot gain an equation or a derivation without a numerical check:
`test_every_..._has_a_numeric_check` compares the registry with the text.

Tolerances. Every tolerance is DERIVED (the justification is written beside it) or labelled EMPIRICAL. Round-off tolerances: both sides are double-precision evaluations of the same
rational function, relative differences of a few 1e-13 are expected, 1e-9 is a generous bound that still exposes any wrong formula (a wrong exponent or factor 2 gives 1e-1 or more).
"""
import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.integrate as si
import scipy.optimize as so
import scipy.signal as ss
import scipy.special as sp
import scipy.stats as stats

from fmcwsim import adc as A
from fmcwsim import adc_nonideal as ANI
from fmcwsim import adc_range as AR
from fmcwsim import dsp_cfar as CF
from fmcwsim import dsp_motion as DM
from fmcwsim import dsp_phase as DPH
from fmcwsim import dsp_radar as DR
from fmcwsim import dsp_record as REC
from fmcwsim import dsp_sfcw as SF
from fmcwsim import dsp_slowtime as ST
from fmcwsim import dsp_spectrum as SP
from fmcwsim import dsp_tf as TF
from fmcwsim import dsp_window as DW
from fmcwsim import if_aaf as AAF
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as F
from fmcwsim import waveform as WF
from test_lab_text_c_common import C0, T, state

EQ = {}
DER = {}


def eq(scope, label):
    def deco(fn):
        EQ[(scope, label)] = fn
        return fn
    return deco


def der(scope, title):
    def deco(fn):
        DER[(scope, title)] = fn
        return fn
    return deco


def _db(x):
    return 20.0 * np.log10(np.abs(x))


def _cheb_t(n, x):
    x = np.asarray(x, dtype=float)
    return np.where(x <= 1.0, np.cos(n * np.arccos(np.minimum(x, 1.0))), np.cosh(n * np.arccosh(np.maximum(x, 1.0))))


def _theta_coeffs(n):
    """Reverse Bessel polynomial coefficients c_k = (2n-k)! / (2^(n-k) k! (n-k)!) as exact integers (k = 0 ... n)."""
    return [Fraction(math.factorial(2 * n - k), 2 ** (n - k) * math.factorial(k) * math.factorial(n - k)) for k in range(n + 1)]


def _bessel_h(n, x):
    """H(jx) = theta_n(0) / theta_n(jx) of the 'delay' normalisation (x = omega / omega_c)."""
    c = [float(v) for v in _theta_coeffs(n)]
    return c[0] / np.polyval(c[::-1], 1j * np.asarray(x, dtype=float))


# ================================================================================================== SCOPE 7
@eq("S7", "Chain transfer")
def _():
    f = np.logspace(0, 4, 41)
    chain = CAS.IFChain(hpf=F.design("butterworth", 1, 10.0, kind="highpass"), gain_v=2.0, lpf=F.design("butterworth", 3, 800.0))
    got = CAS.chain_response(chain, f).mag_db
    w = 2 * np.pi * f
    _, h1 = ss.freqs(*ss.butter(1, 2 * np.pi * 10.0, btype="high", analog=True), worN=w)
    _, h2 = ss.freqs(*ss.butter(3, 2 * np.pi * 800.0, analog=True), worN=w)
    assert np.max(np.abs(got - (20 * np.log10(2.0) + _db(h1) + _db(h2)))) < 1e-9                  # round-off bound (see module docstring)
    assert abs(got[0] - (20 * np.log10(2.0) + F.response(chain.hpf, [1.0]).mag_db[0] + F.response(chain.lpf, [1.0]).mag_db[0])) < 1e-9     # dB add


@eq("S7", "Butterworth and RC magnitude")
def _():
    fc = 250.0
    f = np.logspace(-1.5, 1.5, 61) * fc
    for n in range(1, 9):
        ref = -10.0 * np.log10(1.0 + (f / fc) ** (2 * n))
        assert np.max(np.abs(F.response(F.design("butterworth", n, fc), f).mag_db - ref)) < 1e-9, n
        assert abs(F.response(F.design("butterworth", n, fc), [fc]).mag_db[0] - 10 * np.log10(0.5)) < 1e-9          # corner = -3.0103 dB
    assert np.max(np.abs(F.response(F.design("rc", 1, fc), f).mag_db - (-10.0 * np.log10(1.0 + (f / fc) ** 2)))) < 1e-9
    # 6 n dB per octave far above the corner
    for n in (1, 3, 5):
        d = F.response(F.design("butterworth", n, fc), [200 * fc]).mag_db[0] - F.response(F.design("butterworth", n, fc), [400 * fc]).mag_db[0]
        assert abs(d - 6.0206 * n) < 1e-3, n          # (x^2n term dominates: relative size 1e-(4n) of the 1 added to it)


@eq("S7", "Chebyshev I magnitude")
def _():
    fc = 120.0
    f = np.logspace(-1.5, 1.2, 80) * fc
    for n in range(1, 8):
        for r in (0.5, 1.0, 3.0):
            eps = math.sqrt(10 ** (r / 10) - 1)
            ref = -10.0 * np.log10(1.0 + eps ** 2 * _cheb_t(n, f / fc) ** 2)
            got = F.response(F.design("chebyshev1", n, fc, ripple_db=r), f).mag_db
            assert np.max(np.abs(got - ref)) < 1e-8, (n, r)                                              # cosh of large arguments: relative 1e-16 of values up to 1e3 dB-scale
            assert abs(F.response(F.design("chebyshev1", n, fc, ripple_db=r), [fc]).mag_db[0] + r) < 1e-9    # the corner is the ripple edge: -r dB, not -3 dB


@eq("S7", "Bessel-Thomson transfer")
def _():
    fc = 300.0
    f = np.logspace(-1.5, 0.8, 50) * fc
    for n in range(1, 7):
        h = F.response(F.design("bessel", n, fc, bessel_norm="delay"), f).h
        assert np.max(np.abs(h - _bessel_h(n, f / fc))) < 1e-9, n
        gd0 = F.response(F.design("bessel", n, fc, bessel_norm="delay"), [1e-6 * fc]).group_delay_s[0]
        assert abs(gd0 * 2 * math.pi * fc - 1.0) < 1e-9, n                                                  # delay normalisation: tau_g(0) = 1/omega_c (error O((f/fc)^2) = 1e-12)
        x3 = so.brentq(lambda x: abs(_bessel_h(n, x)) - 1 / math.sqrt(2), 1e-3, 50.0, xtol=1e-14)         # the -3 dB point of the delay-normalised prototype
        hm = F.response(F.design("bessel", n, fc, bessel_norm="mag"), f).h
        assert np.max(np.abs(hm - _bessel_h(n, f / fc * x3))) < 1e-8, n                                     # 'mag': the same filter with the frequency axis scaled to put -3 dB at f_c
        assert abs(F.response(F.design("bessel", n, fc, bessel_norm="mag"), [fc]).mag_db[0] + 3.0102999566) < 1e-8


@eq("S7", "High-pass from low-pass")
def _():
    fc = 200.0
    f = np.logspace(-1.2, 1.2, 55) * fc
    for fam, n, rip in (("butterworth", 3, None), ("chebyshev1", 4, 1.0), ("bessel", 4, None), ("butterworth", 6, None)):
        hp = F.design(fam, n, fc, kind="highpass", ripple_db=rip)
        lp = F.design(fam, n, fc, kind="lowpass", ripple_db=rip)
        assert np.max(np.abs(F.response(hp, f).mag_db - F.response(lp, fc ** 2 / f).mag_db)) < 1e-8, (fam, n)
    _, h = ss.freqs(*ss.butter(3, 2 * np.pi * fc, btype="high", analog=True), worN=2 * np.pi * f)
    assert np.max(np.abs(F.response(F.design("butterworth", 3, fc, kind="highpass"), f).mag_db - _db(h))) < 1e-9
    assert len(F.design("butterworth", 3, fc, kind="highpass").zeros_rad_s) == 3 and np.all(F.design("butterworth", 3, fc, kind="highpass").zeros_rad_s == 0)


def _simulate_tone(filt, f_hz, q_signed=1.0, t_end=1.0, dt=2e-5):
    """Steady-state complex gain of a real filter at f_hz by an independent time-domain simulation (scipy.signal.lsim on the engine realization, first-order hold)."""
    ssr = F.state_space(filt)
    t = np.arange(0.0, t_end, dt)
    sysm = (ssr.A, ssr.B.reshape(-1, 1), ssr.C.reshape(1, -1), np.array([[ssr.D]]))
    w = 2 * math.pi * f_hz
    yi = ss.lsim(sysm, np.cos(w * t), t)[1]
    yq = ss.lsim(sysm, q_signed * np.sin(w * t), t)[1]
    sel = t > t_end - 0.2
    zin = (np.cos(w * t) + 1j * q_signed * np.sin(w * t))[sel]
    zout = (yi + 1j * yq)[sel]
    return np.mean(zout / zin), np.std(zout / zin)


@eq("S7", "Tone through the chain; group delay")
def _():
    lp = F.design("butterworth", 2, 100.0)
    f0 = 60.0
    h = F.response(lp, [f0]).h[0]
    # tolerance: the first-order hold replaces the sinusoid by its linear interpolant, a relative error of about (omega dt)^2 / 12 = 5e-6 for omega dt = 7.5e-3 -> 2e-5 (DERIVED)
    g_pos, spread = _simulate_tone(lp, f0, q_signed=+1.0)                         # z = exp(+j omega t)
    assert abs(g_pos - h) < 2e-5 and spread < 1e-4
    g_neg, _ = _simulate_tone(lp, f0, q_signed=-1.0)                              # z = exp(-j omega t): rotation sense kept, H(-f) = conj H(f)
    assert abs(g_neg - np.conj(h)) < 2e-5
    hm = F.response(lp, [-f0]).h[0]
    assert abs(hm - np.conj(h)) < 1e-12
    # group delay = -dPhi/domega: central difference of the engine phase (error O(delta^2 Phi''') ~ 1e-8 relative for delta = 1e-4 f)
    for filt, f in ((lp, 60.0), (F.design("chebyshev1", 3, 100.0, ripple_db=1.0), 40.0), (F.design("bessel", 4, 100.0), 80.0)):
        d = 1e-4 * f
        ph = F.response(filt, [f - d, f + d]).phase_rad
        assert abs(-(ph[1] - ph[0]) / (2 * math.pi * 2 * d) - F.response(filt, [f]).group_delay_s[0]) < 1e-6 * F.response(filt, [f]).group_delay_s[0]
    # a pure delay has a linear phase: phase delay = group delay
    tau = 0.003
    w = 2 * math.pi * np.array([10.0, 20.0, 30.0])
    assert abs(np.polyfit(w, np.unwrap(np.angle(np.exp(-1j * w * tau))), 1)[0] + tau) < 1e-12


@eq("S7", "Beat frequency of a target")
def _():
    s, r, v, lam = 2.525e10, 1.5, 0.003, 0.1396
    got = DR.beat_frequency(r, v, s, lam, C0)
    ref = float(-2 * Fraction(s) * Fraction(r) / Fraction(C0) - 2 * Fraction(v) / Fraction(lam))
    assert abs(got - ref) < 1e-9 * abs(ref)
    assert DR.range_from_beat_signed(DR.beat_frequency(r, 0.0, s, lam, C0), s, C0) == pytest.approx(r, rel=1e-12)
    assert DR.doppler_from_velocity(1.0, 0.1) < 0 < DR.doppler_from_velocity(-1.0, 0.1)           # v > 0 receding: f_D < 0
    assert DR.iq_line_frequency(123.0) == 123.0 and DR.observed_real_frequency(-123.0) == 123.0     # I/Q line at +f_b, a real channel shows |f_b|
    assert DR.beat_frequency(r, 0.0, -s, lam, C0) == pytest.approx(-DR.beat_frequency(r, 0.0, s, lam, C0), rel=1e-14)    # a down-ramp flips the sign of the range term


@eq("S7", "First-order step response and settling")
def _():
    fc = 100.0
    rc = F.design("rc", 1, fc)
    t = np.linspace(0, 0.05, 301)
    assert np.max(np.abs(F.step_response(rc, t) - (1 - np.exp(-2 * math.pi * fc * t)))) < 1e-12
    st = F.settling(rc)
    assert st.t_s_1pct_s == pytest.approx(math.log(100.0) / (2 * math.pi * fc), rel=1e-9) and st.t_s_1pct_s * fc == pytest.approx(0.733, abs=5e-4)
    assert st.t_s_2pct_s == pytest.approx(math.log(50.0) / (2 * math.pi * fc), rel=1e-9)
    assert F.step_response(rc, [1 / (2 * math.pi * fc)])[0] == pytest.approx(1 - math.exp(-1), rel=1e-12)           # 63.2 % at one time constant


@eq("S7", "White-noise bandwidth")
def _():
    fc = 90.0
    for n in range(1, 8):
        nb = F.noise_bandwidth(F.design("butterworth", n, fc))
        ref = fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))
        assert nb.one_sided_hz == pytest.approx(ref, rel=1e-10) and nb.two_sided_hz == pytest.approx(2 * ref, rel=1e-10), n
    nb3 = F.noise_bandwidth(F.design("butterworth", 3, fc)).one_sided_hz
    num = si.quad(lambda f: float(np.abs(ss.freqs(*ss.butter(3, 2 * np.pi * fc, analog=True), worN=[2 * np.pi * f])[1][0]) ** 2), 0, np.inf, limit=400)[0]
    assert num == pytest.approx(nb3, rel=1e-7)                                                                    # quadrature tolerance of quad (default epsrel 1.5e-8, bounded by 1e-7)
    assert F.noise_bandwidth(F.design("rc", 1, fc)).one_sided_hz == pytest.approx(math.pi / 2 * fc, rel=1e-12)
    assert F.noise_bandwidth(F.design("butterworth", 2, fc, kind="highpass")).one_sided_hz == math.inf             # an ideal high-pass has infinite white-noise bandwidth


def _alias(f, fs):
    return abs(f - fs * math.floor(f / fs + 0.5))


@eq("S7", "Aliasing by the sampler")
def _():
    rng = np.random.default_rng(7)
    fs = 1000.0
    for f in list(rng.uniform(0, 7.3 * fs, 200)) + [0.0, 250.0, 500.0, 750.0, 1300.0, 3000.0]:
        got = float(AAF.alias_frequency(f, fs).alias_hz)
        assert got == pytest.approx(_alias(f, fs), abs=1e-9), f
        assert 0.0 <= got <= fs / 2 + 1e-12
    assert float(AAF.alias_frequency(1300.0, fs).alias_hz) == pytest.approx(300.0, abs=1e-9)


@eq("S7", "Digital filter after the sampler")
def _():
    b, a = (0.2,), (1.0, -0.8)
    rng = np.random.default_rng(3)
    x = rng.standard_normal(500)
    y = np.zeros_like(x)
    for k in range(len(x)):                                                                                       # the difference equation, written out
        y[k] = b[0] * x[k] - sum(a[i] * y[k - i] for i in range(1, len(a)) if k - i >= 0)
    assert np.max(np.abs(AAF.digital_filter(b, a, x) - y)) < 1e-12
    fs, k = 1000.0, np.arange(400)
    x_hi = np.cos(2 * math.pi * 1300.0 * k / fs + 0.4)
    x_lo = np.cos(2 * math.pi * _alias(1300.0, fs) * k / fs + 0.4)                                                  # the sequence of the alias is the same sequence
    assert np.max(np.abs(x_hi - x_lo)) < 1e-9
    assert np.max(np.abs(AAF.digital_filter(b, a, x_hi) - AAF.digital_filter(b, a, x_lo))) < 1e-8                  # the digital filter cannot tell the two apart
    omega = 2 * math.pi * 100.0 / fs                                                                               # steady-state gain |B(e^jW) / A(e^jW)|
    kk = np.arange(3000)
    ys = AAF.digital_filter(b, a, np.cos(omega * kk))[-500:]
    basis = np.column_stack([np.cos(omega * kk[-500:]), np.sin(omega * kk[-500:])])
    coef = np.linalg.lstsq(basis, ys, rcond=None)[0]                                                                # least-squares amplitude and phase of the steady state (the transient decays as 0.8^2500)
    gain = 0.2 / (1 - 0.8 * np.exp(-1j * omega))
    assert complex(coef[0], -coef[1]) == pytest.approx(gain, abs=1e-12)                                              # y = Re{H e^{j W k}}, H(e^{jW}) = B / A at z = e^{jW}


@eq("S7", "Spectrogram cell and quasi-stationarity")
def _():
    fs, n = 1000.0, 600
    rec = REC.from_arrays(np.exp(1j * 2 * math.pi * 100.0 * np.arange(n) / fs), fs, 0.0)
    L_, H_ = 64, 16
    s = TF.stft(rec, segment_length=L_, hop=H_)
    assert s.segment_s == pytest.approx(L_ / fs, rel=1e-14) and s.resolution_hz == pytest.approx(fs / L_, rel=1e-14) and s.hop_s == pytest.approx(H_ / fs, rel=1e-14)
    assert TF.quasi_stationarity_ratio(10.0, 0.1) == pytest.approx(10.0 * 0.1 ** 2, rel=1e-15) == pytest.approx(0.1, rel=1e-12)
    assert T.Q_MAX == 0.5


# ================================================================================================== SCOPE 8
_BIPOLAR = A.ADCConfig(8, 0.5, "bipolar")                                    # FS = 1 V, Delta = 2^-8 exactly (all arithmetic below is exact in binary)


@eq("S8", "Sampling instants and Nyquist frequency")
def _():
    t0, fs, n = 0.37, 2000.0, 50
    assert np.max(np.abs(REC.uniform_grid(t0, fs, n) - (t0 + np.arange(n) / fs))) < 1e-14
    assert SP.bin_spacing_hz(fs, n) == fs / n
    for fs_, fb in ((1000.0, 253.0), (1000.0, 500.0), (1000.0, 501.0)):
        assert AR.nyquist_statement(fs_, fb)["fs_ge_2_fb_max"] == (fs_ >= 2 * fb)               # the engine's flag is the non-strict one of the notebook ...
    assert SP.observation_time_s(fs, n) == n / fs
    # ... and the LABORATORY text and predicate S8-C1 use the STRICT form f_s > 2 f_b,max (fix pass, ped-A1c-m5): at exactly f_s / 2 a REAL tone cos(2 pi (f_s/2) k / f_s + phi) = cos(pi k + phi)
    # = (-1)^k cos(phi) has a sampled amplitude |cos(phi)| that is ZERO for phi = pi/2, so equality is not a condition under which the tone is guaranteed to survive (independent numpy check)
    k = np.arange(16)
    assert np.max(np.abs(np.cos(np.pi * k + np.pi / 2))) < 1e-13 and np.max(np.abs(np.cos(np.pi * k))) == 1.0 and 0.0 < np.max(np.abs(np.cos(np.pi * k + 0.7))) < 1.0


@eq("S8", "Aliasing by the sampler")
def _():
    EQ[("S7", "Aliasing by the sampler")]()


@eq("S8", "Full scale, LSB and code range")
def _():
    cases = ((10, "5", "unipolar"), (10, "1.1", "unipolar"), (10, "5", "bipolar"), (12, "0.5", "bipolar"), (8, "1", "unipolar"), (16, "2.5", "bipolar"), (1, "1", "bipolar"))
    for n, vref, rng in cases:
        cfg = A.ADCConfig(n, float(vref), rng)
        fs_ = Fraction(vref) * (2 if rng == "bipolar" else 1)
        assert cfg.full_scale_v == pytest.approx(float(fs_), rel=2e-16)
        assert cfg.step_v == pytest.approx(float(fs_ / 2 ** n), rel=4e-16), (n, vref, rng)                    # decimal V_ref is rounded once to binary: relative 1.1e-16, plus one scaling by 2^-N (exact)
        assert (cfg.code_min, cfg.code_max) == ((-(2 ** (n - 1)), 2 ** (n - 1) - 1) if rng == "bipolar" else (0, 2 ** n - 1))
        assert cfg.code_max - cfg.code_min + 1 == 2 ** n
    assert A.ADCConfig(10, 5.0, "unipolar").step_v == pytest.approx(5.0 / 1024, rel=1e-15) == pytest.approx(4.8828125e-3, rel=1e-15)
    assert A.ADCConfig(10, 1.1, "unipolar").step_v == pytest.approx(1.1 / 1024, rel=1e-15)


@eq("S8", "Quantizer")
def _():
    cfg = _BIPOLAR
    d = Fraction(1, 256)
    rng = np.random.default_rng(11)
    ties = [(k + 0.5) * float(d) for k in range(-130, 130)]                                                         # exact half-LSB inputs (binary exact): ties round up
    v = np.concatenate([rng.uniform(-0.62, 0.62, 3000), np.array(ties), np.array([-0.5, 0.5 - 1 / 512, 0.5 - 1 / 256, 0.4999])])
    out = A.quantize(v, cfg)
    cmin, cmax = -128, 127
    for vi, ci, li, ei, si_ in zip(v, out.codes, out.level_v, out.error_v, out.saturated):
        exact = math.floor(Fraction(float(vi)) / d + Fraction(1, 2))
        c = min(max(exact, cmin), cmax)
        assert int(ci) == c, vi
        assert Fraction(float(li)) == c * d, vi                                                                     # level = code x LSB, exact
        inside = (cmin - Fraction(1, 2)) * d <= Fraction(float(vi)) < (cmax + Fraction(1, 2)) * d
        assert bool(si_) == (not inside), vi
        if inside:
            assert abs(Fraction(float(li)) - Fraction(float(vi))) <= d / 2, vi                                       # |e| <= Delta / 2 inside the range, exactly
            assert Fraction(float(ei)) == Fraction(float(li)) - Fraction(float(vi))
        else:
            assert abs(Fraction(float(li)) - Fraction(float(vi))) >= d / 2, vi                                      # outside the range the error is at least Delta/2 (equal exactly at the exclusive upper edge)
    # the 10-bit examples (V_ref not a power of two): codes against exact rational arithmetic on the float step
    for vref, rng_ in ((5.0, "unipolar"), (1.1, "unipolar")):
        c = A.ADCConfig(10, vref, rng_)
        x = np.random.default_rng(5).uniform(-0.1 * vref, 1.1 * vref, 2000)
        o = A.quantize(x, c)
        step = Fraction(c.step_v)
        for xi, ci in zip(x, o.codes):
            assert int(ci) == min(max(math.floor(Fraction(float(xi)) / step + Fraction(1, 2)), 0), 1023), (vref, xi)


@eq("S8", "Quantization noise power and floor")
def _():
    cfg = A.ADCConfig(10, 1.0, "bipolar")
    d = cfg.step_v
    assert si.quad(lambda e: e * e / d, -d / 2, d / 2)[0] == pytest.approx(A.uniform_noise_power_v2(cfg), rel=1e-10) == pytest.approx(d * d / 12, rel=1e-14)
    fs = 4000.0
    assert SP.quantization_noise_psd_model(d, fs, True) * fs / 2 == pytest.approx(d * d / 12, rel=1e-14)
    assert SP.quantization_noise_psd_model(d, fs, True) == pytest.approx(d * d / (6 * fs), rel=1e-14)
    n = 200_000
    k = np.arange(n)
    x = 0.8 * np.sin(2 * math.pi * 0.6180339887498949 * k + 0.3)                                                    # a busy, non-commensurate sine spanning ~800 LSB
    out = A.quantize(x, cfg)
    assert not out.saturated.any()
    ratio = float(np.mean(out.error_v ** 2) / (d * d / 12))
    # The uniform-error power Delta^2/12 is a MODEL. For a sine of amplitude A (phase uniform) the exact mean-square error is Delta^2/12 [1 + (12/pi^2) sum_k (-1)^k J0(2 pi k A / Delta) / k^2]
    # (Bessel-function series, independent oracle: scipy.special.j0). Its distance from 1 is a deterministic correction, here 2.2 % for A / Delta = 410, never a statistical error.
    kk = np.arange(1, 4001)
    series = 1.0 + 12 / math.pi ** 2 * float(np.sum((-1.0) ** kk * sp.j0(2 * math.pi * kk * 0.8 / d) / kk ** 2))
    bound = 12 / math.pi ** 2 * float(np.sum(np.abs(sp.j0(2 * math.pi * kk * 0.8 / d)) / kk ** 2))
    sigma_rel = 12 / math.sqrt(180 * n)                    # DERIVED: the squared uniform error has mean Delta^2/12 and variance Delta^4/180 -> relative std 0.894 / sqrt(n) of the mean of n samples
    assert abs(ratio - series) < 5 * sigma_rel             # the measured record follows the exact series within 5 sigma
    assert abs(series - 1.0) <= bound and abs(ratio - 1.0) <= bound + 5 * sigma_rel                   # and the model Delta^2/12 holds within the series bound (about 2.5 %)
    from fmcwsim import adc_noise as AN
    assert AN.sine_quantization_power_series_v2(0.8, cfg)[0] / (d * d / 12) == pytest.approx(series, rel=1e-6)    # the engine's own series (the E7 / 7.3 noise model) is the same quantity


@eq("S8", "SQNR of a sine")
def _():
    for n in (4, 8, 10, 12, 16):
        cfg = A.ADCConfig(n, 1.0, "bipolar")
        assert A.full_scale_sine_sqnr_db(n) == pytest.approx(10 * math.log10(1.5 * 4 ** n), abs=1e-12) == pytest.approx(6.0206 * n + 1.7609, abs=2e-4)
        a_fs = cfg.full_scale_v / 2
        assert A.sine_sqnr_db(a_fs, cfg) == pytest.approx(A.full_scale_sine_sqnr_db(n), abs=1e-10)
    cfg = A.ADCConfig(10, 1.0, "bipolar")
    a = 0.6
    assert A.sine_sqnr_db(a, cfg) == pytest.approx(10 * math.log10((a * a / 2) / (cfg.step_v ** 2 / 12)), abs=1e-12)
    nn = 200_000
    x = a * np.sin(2 * math.pi * 0.6180339887498949 * np.arange(nn) + 0.1)
    meas = A.measured_sqnr_db(A.quantize(x, cfg))
    d = cfg.step_v
    kk = np.arange(1, 4001)
    series = 1.0 + 12 / math.pi ** 2 * float(np.sum((-1.0) ** kk * sp.j0(2 * math.pi * kk * a / d) / kk ** 2))        # exact mean-square error / (Delta^2/12), see the quantization-noise check
    pred = 10 * math.log10((a * a / 2) / (d * d / 12 * series))
    # DERIVED: relative std of the error power 0.894 / sqrt(n) = 0.2 % -> 4.343 x 5 sigma = 0.043 dB; 0.05 dB allows the (tiny) deviation of the signal power estimate
    assert abs(meas - pred) < 0.05
    from fmcwsim import adc_noise as AN
    bound_rel = AN.sine_sqnr_model(a, cfg).deviation_bound_rel                                                      # the engine's validity bound of the closed form (relative, on the error power)
    assert abs(meas - A.sine_sqnr_db(a, cfg)) <= 10 * math.log10(1 + bound_rel) + 0.05                              # the closed form is inside its stated bound
    assert A.sine_sqnr_db(0.6, cfg) - A.sine_sqnr_db(0.3, cfg) == pytest.approx(6.0206, abs=1e-4)                  # 6.02 dB per doubling of the amplitude
    assert A.full_scale_sine_sqnr_db(10) == pytest.approx(61.967, abs=1e-3)


@eq("S8", "Effective number of bits")
def _():
    for n in (6, 10, 12):
        cfg = A.ADCConfig(n, 1.0, "bipolar")
        assert ANI.enob_from_sinad_db(A.full_scale_sine_sqnr_db(n)) == pytest.approx(n, abs=1e-12)
        assert ANI.enob_noise_equivalent(cfg.step_v ** 2 / 12, cfg) == pytest.approx(n, abs=1e-12)                  # log2(FS / sqrt(12 P)) = log2(FS / Delta) = N
    cfg = A.ADCConfig(10, 1.0, "bipolar")
    fs_, nn = 1000.0, 16384
    fq, _m = ANI.coherent_frequency(fs_, nn, 123.0)
    res = ANI.characterize_enob(cfg, fs_hz=fs_, n=nn, amplitude_v=0.99, frequency_hz=fq)
    # DERIVED: 4 sigma of the error-power estimate (0.894 / sqrt(n) = 0.7 %) is 0.02 bit, the amplitude 0.99 FS/2 lowers SINAD by 0.087 dB = 0.0145 bit -> 0.05 bit
    assert abs(res.enob - 10.0) < 0.05 and abs(res.enob_noise_equivalent - 10.0) < 0.05


@eq("S8", "Range use and headroom")
def _():
    cfg = A.ADCConfig(12, 0.5, "bipolar")
    d = Fraction(1, 4096)
    up, lo = float((2047 + Fraction(1, 2)) * d), float((-2048 - Fraction(1, 2)) * d)
    vmax, vmin = 0.3, -0.2
    m = AR.saturation_margin(cfg, vmax, vmin)
    ref = min(20 * math.log10(up / vmax), 20 * math.log10(lo / vmin))
    assert m.headroom_db == pytest.approx(ref, abs=1e-9) and m.no_overload_nominal
    assert (vmax - vmin) / cfg.full_scale_v == pytest.approx(0.5, abs=1e-15)
    assert m.upper_limit_v == pytest.approx(up, abs=1e-15) and m.lower_limit_v == pytest.approx(lo, abs=1e-15)
    sat = AR.saturation_margin(cfg, 0.6, -0.2)                                                                   # above the upper limit: no overload is lost, headroom negative
    assert not sat.no_overload_nominal and sat.headroom_db < 0


@eq("S8", "Clock jitter and aperture")
def _():
    f, s = 10e6, 1e-12
    assert ANI.jitter_snr_db_first_order(f, s) == pytest.approx(-20 * math.log10(2 * math.pi * f * s), abs=1e-12)
    for f_, s_ in ((1e3, 1e-6), (1e6, 2e-9), (1e6, 1e-8)):                                                      # x = 2 pi f sigma = 6e-3, 1.3e-2, 6e-2
        x = 2 * math.pi * f_ * s_
        exact_db = 10 * math.log10(0.5 / (1 - math.exp(-x * x / 2)))                                              # exact Gaussian jitter: P_e = A^2 (1 - exp(-x^2 / 2)), P_s = A^2 / 2
        diff = exact_db - ANI.jitter_snr_db_first_order(f_, s_)
        # DERIVED: 2 (1 - exp(-u)) / x^2 with u = x^2 / 2 equals 1 - x^2 / 4 + ..., so the first-order error power is slightly too large and the first-order SNR
        # is LOWER than the exact one by -10 log10(1 - x^2 / 4) = 4.343 x^2 / 4 (1 + O(x^2)) dB
        assert diff == pytest.approx(10 / math.log(10) * x * x / 4, rel=0.02, abs=1e-12)
    rng = np.random.default_rng(2)
    n, f0, sig = 400_000, 1000.0, 1e-6                                                                           # omega sigma = 6.3e-3
    t = np.arange(n) / 20000.0 + 0.001
    d = rng.normal(0.0, sig, n)
    e = np.cos(2 * math.pi * f0 * (t + d)) - np.cos(2 * math.pi * f0 * t)
    snr = 10 * math.log10((0.5) / np.mean(e ** 2))
    # DERIVED: the squared first-order error is chi-square distributed, relative std of its mean sqrt(2/n) = 0.22 %: 5 sigma = 0.048 dB; the second-order term (omega sigma)^2/4 adds 1e-5 dB
    assert abs(snr - ANI.jitter_snr_db_first_order(f0, sig)) < 0.06
    # aperture: boxcar mean of A cos(2 pi f t) over T_a equals sinc(f T_a) times the tone
    for f_, ta in ((1e3, 2e-4), (1e3, 5e-4), (1e3, 1e-3)):
        mean = si.quad(lambda u: math.cos(2 * math.pi * f_ * u), -ta / 2, ta / 2, epsabs=1e-14, epsrel=1e-14)[0] / ta
        assert ANI.aperture_gain(f_, ta) == pytest.approx(mean, abs=1e-12)
        assert ANI.aperture_gain(f_, ta) == pytest.approx(np.sinc(f_ * ta), abs=1e-14)                              # numpy sinc(x) = sin(pi x)/(pi x)
    assert ANI.aperture_gain(1e3, 1e-3) == pytest.approx(0.0, abs=1e-15) and ANI.aperture_gain(1e3, 5e-4) == pytest.approx(2 / math.pi, abs=1e-15)


@eq("S8", "Gain, offset and dither")
def _():
    cfg = _BIPOLAR
    t = np.arange(1000) / 1000.0
    x = 0.3 * np.sin(2 * math.pi * 13.7 * t)
    out = ANI.convert(x, t, cfg, ANI.Impairments(gain_offset=ANI.GainOffsetSpec(gain_error=0.02, offset_v=0.01)))
    ref = A.quantize(1.02 * x + 0.01, cfg)                                                                       # v' = (1 + eps) v + o, then the ideal quantizer
    assert np.array_equal(out.adc_output.codes, ref.codes) and np.max(np.abs(out.v_input_v - (1.02 * x + 0.01))) < 1e-15
    d2 = cfg.step_v ** 2
    assert ANI.dither_total_error_power_v2("tpdf", 1.0, True, cfg) == pytest.approx(d2 / 12, rel=1e-14)               # subtractive: Delta^2/12 whatever the dither
    assert ANI.dither_total_error_power_v2("tpdf", 1.0, False, cfg) == pytest.approx(d2 / 12 + d2 / 6, rel=1e-14) == pytest.approx(d2 / 4, rel=1e-14)
    assert ANI.dither_total_error_power_v2("rpdf", 0.5, True, cfg) == pytest.approx(d2 / 12, rel=1e-14)


# ---- derivations of scope 8
@der("S8", "Quantization noise power Delta squared over twelve")
def _():
    d = 0.25
    assert si.quad(lambda e: e * e / d, -d / 2, d / 2)[0] == pytest.approx(d * d / 12, rel=1e-12)
    assert (1 / d) * 2 * (d / 2) ** 3 / 3 == pytest.approx(d * d / 12, rel=1e-14)                              # step 3 algebra
    assert math.sqrt(1 / 12) == pytest.approx(0.2887, abs=5e-5)
    cfg = A.ADCConfig(10, 1.0, "bipolar")
    assert SP.quantization_noise_psd_model(cfg.step_v, 3000.0, True) == pytest.approx(cfg.step_v ** 2 / (6 * 3000.0), rel=1e-14)


@der("S8", "SQNR of a full-scale sine")
def _():
    for n in range(1, 17):
        d = Fraction(1, 2 ** (n - 1))                                                       # bipolar V_ref = 1: FS = 2, Delta = 2^(1-n)
        a = 2 ** (n - 1) * d                                                                # A = FS / 2 = 2^(N-1) Delta
        assert a * a / 2 == Fraction(2) ** (2 * n - 3) * d * d
        assert (a * a / 2) / (d * d / 12) == Fraction(3, 2) * 4 ** n                        # exact: 12 x 2^(2N-3) = 1.5 x 4^N
    assert 10 * math.log10(1.5) + 20 * 10 * math.log10(2) == pytest.approx(A.full_scale_sine_sqnr_db(10), abs=1e-12)
    assert 10 * math.log10(1.5) == pytest.approx(1.7609, abs=1e-4) and 20 * math.log10(2) == pytest.approx(6.0206, abs=1e-4)
    # the clipped top half LSB of the bipolar full-scale sine (step 4): the sine reaches +A = V_ref but the highest level is V_ref - Delta
    cfg = A.ADCConfig(10, 1.0, "bipolar")
    assert A.quantize([1.0], cfg).saturated[0] and cfg.code_max * cfg.step_v == pytest.approx(1.0 - cfg.step_v, rel=1e-15)


@der("S8", "LSB, codes and the synthetic 10-bit examples")
def _():
    assert Fraction(5, 1024) == Fraction("0.0048828125") and A.ADCConfig(10, 5.0, "unipolar").step_v == 5.0 / 1024
    assert A.ADCConfig(10, 1.1, "unipolar").step_v == pytest.approx(1.1 / 1024, rel=1e-15) == pytest.approx(1.0742e-3, abs=5e-8)
    assert 5.0 / 1.1 == pytest.approx(4.545, abs=5e-4)
    assert A.ADCConfig(10, 5.0, "bipolar").step_v == 10.0 / 1024 == pytest.approx(9.765625e-3, rel=1e-15)
    assert A.full_scale_sine_sqnr_db(10) == pytest.approx(61.97, abs=5e-3)
    assert 2 ** 10 == 1024
    assert 1.0 / (5.0 / 1024) == pytest.approx(204.8, rel=1e-12)                                    # a 1 V peak-to-peak beat spans about 200 levels of the 5 V converter
    for ex in T.S8_EXAMPLES.values():
        c = A.ADCConfig(**ex)
        assert c.n_bits == 10 and c.input_range == "unipolar" and c.v_ref_v in (5.0, 1.1)
    assert AR.min_bits_for_step(5.0 / 1024, 5.0, "unipolar") == 10 and AR.voltage_resolution_v(A.ADCConfig(10, 5.0, "unipolar")) == 5.0 / 1024


@der("S8", "Jitter-limited SNR")
def _():
    f, s, a = 3e6, 5e-12, 0.7
    w = 2 * math.pi * f
    ps, pe = a * a / 2, a * a * w * w * s * s / 2                                                   # step 2
    assert 10 * math.log10(ps / pe) == pytest.approx(ANI.jitter_snr_db_first_order(f, s), abs=1e-10)
    exact = ANI.jitter_error_power_gaussian_v2(a, f, s)
    assert exact == pytest.approx(a * a * (1 - math.exp(-w * w * s * s / 2)), rel=1e-14)
    assert exact == pytest.approx(pe, rel=(w * s) ** 2 / 4 * 1.01)                                  # DERIVED: (1 - exp(-u)) / u = 1 - u/2 + ..., u = (w s)^2 / 2: relative difference (w s)^2 / 4
    # Monte Carlo of the exact statement E[(x(t + d) - x(t))^2] = A^2 (1 - exp(-w^2 s^2 / 2)) for a large jitter (w s = 0.5), phase uniform
    rng = np.random.default_rng(9)
    n = 400_000
    ph = rng.uniform(0, 2 * math.pi, n)
    b = rng.normal(0, 0.5, n)                                                                       # the phase error b = w d, sigma_b = w s = 0.5
    mc = float(np.mean((np.cos(ph + b) - np.cos(ph)) ** 2))
    mean = 1 - math.exp(-0.5 * 0.25)
    # DERIVED variance of one sample: X = 4 sin^2(b/2) sin^2(a + b/2); E[X | b] = 1 - cos b, E[X^2 | b] = 6 sin^4(b/2), with E[sin^4(b/2)] = (1 - 2 e^{-s^2/2} + (1 + e^{-2 s^2})/2) / 4
    s2 = 0.25
    var = 6 * (1 - 2 * math.exp(-s2 / 2) + (1 + math.exp(-2 * s2)) / 2) / 4 - mean ** 2
    assert abs(mc - mean) < 5 * math.sqrt(var / n)                                                  # 5 sigma of the sample mean


@der("S8", "Aperture average of a tone")
def _():
    f = 1e3
    for ta in (1e-4, 3e-4, 5e-4, 1e-3):
        t = 0.00037
        mean = si.quad(lambda s_: math.cos(2 * math.pi * f * (t + s_)), -ta / 2, ta / 2, epsabs=1e-14, epsrel=1e-14)[0] / ta
        assert mean == pytest.approx(math.cos(2 * math.pi * f * t) * ANI.aperture_gain(f, ta), abs=1e-12)
    assert ANI.aperture_gain(1e3, 5e-4) == pytest.approx(2 / math.pi, abs=1e-15)                       # f T_a = 1/2
    assert ANI.aperture_gain(1e3, 1e-3) == pytest.approx(0.0, abs=1e-15)                               # f T_a = 1: the first null
    assert ANI.aperture_gain(0.0, 1e-3) == 1.0 and ANI.aperture_gain(1e3, 0.0) == 1.0


@der("S8", "ENOB from the SINAD of a sine")
def _():
    for n in (4, 8, 12):
        sinad = 6.0206 * n + 1.7609
        assert (sinad - 1.7609) / 6.0206 == pytest.approx(n, abs=1e-12)
        assert ANI.enob_from_sinad_db(A.full_scale_sine_sqnr_db(n)) == pytest.approx(n, abs=1e-12)
    cfg = A.ADCConfig(12, 1.0, "bipolar")
    p = 3.2e-9
    assert ANI.enob_noise_equivalent(p, cfg) == pytest.approx(math.log2(cfg.full_scale_v / math.sqrt(12 * p)), abs=1e-14)
    d_eff = math.sqrt(12 * p)
    assert math.log2(cfg.full_scale_v / d_eff) == pytest.approx(ANI.enob_noise_equivalent(p, cfg), abs=1e-14)
    assert ANI.enob_noise_equivalent(p, cfg) == pytest.approx(ANI.enob_from_sinad_db(10 * math.log10((cfg.full_scale_v / 2) ** 2 / 2 / p)), abs=1e-10)    # equal for a full-scale sine


@der("S8", "When the uniform-error model fails")
def _():
    cfg = A.ADCConfig(10, 1.0, "bipolar")
    d = cfg.step_v
    assert d * d / 12 == A.uniform_noise_power_v2(cfg)
    # (2) a constant input: the error is a constant bias, its power is not Delta^2/12 (0.45 LSB rounds to code 0: e = -0.45 Delta)
    e = A.quantize(np.full(100, 0.45 * d), cfg).error_v
    assert np.ptp(e) == 0.0 and np.mean(e ** 2) == pytest.approx((0.45 * d) ** 2, rel=1e-12) and np.mean(e ** 2) / (d * d / 12) > 2.0
    # (3) a sine at f_s / 4 visits only four phases: the error takes at most four values and its power depends on the starting phase (it is not a universal Delta^2/12)
    n = np.arange(4000)
    powers = []
    for ph in np.linspace(0.0, 1.5, 11):
        e4 = A.quantize(0.3 * np.sin(2 * math.pi * 0.25 * n + ph), cfg).error_v
        assert len(np.unique(np.round(e4, 9))) <= 4                                                           # (values equal to 1e-9 V; the argument of sin carries ~1e-13 rad of rounding)
        powers.append(float(np.mean(e4 ** 2)) / (d * d / 12))
    assert max(powers) > 1.5 and min(powers) < 0.5                                                          # measured spread 0.11 ... 1.99 times Delta^2/12 over these phases (EMPIRICAL, deterministic inputs)
    # (4) a signal smaller than half an LSB around zero is quantized to zero: error = -signal, power A^2/2 (not Delta^2/12)
    a = 0.1 * d
    xs = a * np.sin(2 * math.pi * 0.6180339887498949 * np.arange(20000))
    o = A.quantize(xs, cfg)
    assert np.all(o.codes == 0) and np.mean(o.error_v ** 2) == pytest.approx(a * a / 2, rel=2e-3) and np.mean(o.error_v ** 2) < 0.1 * d * d / 12
    # the model holds for a busy sine (step 4 conclusion)
    xb = 0.8 * np.sin(2 * math.pi * 0.6180339887498949 * np.arange(100000))
    assert np.mean(A.quantize(xb, cfg).error_v ** 2) / (d * d / 12) == pytest.approx(1.0, abs=0.03)       # the series correction is 2.2 % at A / Delta = 410 (see the quantization-noise check) + 5 sigma = 0.3 %


@der("S8", "A zero-mean beat into a unipolar converter")
def _():
    cfg = A.ADCConfig(10, 5.0, "unipolar")
    k = np.arange(20000)
    x = 1.0 * np.sin(2 * math.pi * 0.6180339887498949 * k)                                                       # zero-mean, A = 1 V
    codes = A.quantize(x, cfg).codes
    frac0 = float(np.mean(codes == 0))
    assert 0.47 < frac0 < 0.53                                                                             # about half of the samples (the negative half) sit at code 0
    assert np.all(A.quantize(x, cfg).level_v >= 0.0)
    biased = A.quantize(x + 2.5, cfg)                                                                      # bias V_ref / 2, A < V_ref / 2: no clipping
    assert not biased.saturated.any() and not np.any(biased.codes == 0) and biased.codes.max() < 1023
    assert np.mean(biased.error_v ** 2) == pytest.approx(cfg.step_v ** 2 / 12, rel=0.03)                    # the bias restores the quantization-noise model
    over = A.quantize(x + 4.5, cfg)                                                                        # bias + A = 5.5 > V_ref: clipped at the top
    assert over.saturated.any()
    assert AR.nominal_centre_v(cfg) == 2.5 and AR.no_overload_sine_amplitude_v(cfg) == pytest.approx(2.5 - cfg.step_v / 2, rel=1e-12)    # U - V_ref/2 with U = V_ref - Delta/2


# ================================================================================================== SCOPE 9
def _two_tone_peaks(sep_bins, n=64, pad=1, window=None, phase=0.0):
    k = np.arange(n)
    x = np.exp(2j * math.pi * 10.0 * k / n) + np.exp(1j * phase) * np.exp(2j * math.pi * (10.0 + sep_bins) * k / n)
    w = np.ones(n) if window is None else window
    mag = np.abs(np.fft.fft(x * w, n * pad))
    return int(np.sum((mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:]) & (mag[1:-1] > 0.5 * mag.max())))      # local maxima of the main lobes (the -13 dB sidelobes of the rectangular window are below 0.5)


@eq("S9", "Fast-time and slow-time matrix")
def _():
    fs, n = 1000.0, 600
    z = np.exp(1j * 0.01 * np.arange(n) ** 2)
    rec = REC.from_arrays(z, fs, 0.0)
    t_rep, k0, k1 = 0.1, 0.01, 0.09
    m = ST.build_slow_time_matrix(rec, t_rep_s=t_rep, t_keep_start_s=k0, t_keep_stop_s=k1)
    assert m.data.shape == (m.n_chirps, m.n_fast) == (6, 80)
    for mm in range(m.n_chirps):
        for nn in range(m.n_fast):
            idx = int(round((mm * t_rep + k0) * fs)) + nn                                                  # s[m, n] = z(t_m + n T_s)
            assert m.data[mm, nn] == z[idx]
    assert m.t_rep_s == t_rep and m.fs_hz == fs


@eq("S9", "Beat, range and range-Doppler coupling")
def _():
    s, r, v, lam = 2.525e10, 3.7, 0.4, 0.1396
    fb = DR.beat_frequency(r, v, s, lam, C0)
    assert fb == pytest.approx(float(-2 * Fraction(s) * Fraction(r) / Fraction(C0) - 2 * Fraction(v) / Fraction(lam)), rel=1e-12)
    assert DR.range_from_beat_signed(fb, s, C0) == pytest.approx(-C0 * fb / (2 * s), rel=1e-14)
    fd = DR.doppler_from_velocity(v, lam)
    assert DR.range_from_beat_signed(fb, s, C0) == pytest.approx(r - C0 * fd / (2 * s), rel=1e-12) == pytest.approx(DR.apparent_range_sawtooth(r, fd, s, C0), rel=1e-12)
    # a bin-centred beat tone is read at its range by the spectrum: fs = 2000, N = 40 -> bin 1 = 50 Hz
    fs_, n = 2000.0, 40
    r0 = 12
    f_b = -2 * s * (0.5 * C0 * (r0 * fs_ / n) / s) / C0            # beat of a range whose |f_b| is bin 12
    x = np.exp(2j * math.pi * f_b * np.arange(n) / fs_)
    spec = SP.amplitude_spectrum(x, fs_, None)
    kpk = int(np.argmax(spec.values))
    assert spec.freq_hz[kpk] == pytest.approx(f_b, abs=1e-9) and DR.range_from_beat_signed(spec.freq_hz[kpk], s, C0) == pytest.approx(C0 * r0 * fs_ / n / (2 * s), rel=1e-12)


@eq("S9", "Range cell, bin spacing and maximum range")
def _():
    s, fs, n, nfft = 2.525e10, 2000.0, 34, 1024
    t_keep = n / fs
    assert DR.range_resolution(s, t_keep, C0) == pytest.approx(float(Fraction(C0) / (2 * Fraction(s) * Fraction(t_keep))), rel=1e-12)
    assert DR.range_resolution(s, t_keep, C0) == pytest.approx(C0 / (2 * abs(s) * t_keep), rel=1e-14) == pytest.approx(DR.range_resolution_bandwidth(abs(s) * t_keep, C0), rel=1e-12)
    assert DR.range_resolution(s, nfft / fs, C0) == pytest.approx(C0 * fs / (2 * s * nfft), rel=1e-14)                                    # the bin spacing delta R
    assert DR.range_resolution(s, nfft / fs, C0) / DR.range_resolution(s, t_keep, C0) == pytest.approx(n / nfft, rel=1e-14)               # grid / cell = N / N_FFT
    r_max = DR.max_range(fs, s, iq=True, c=C0).range_m
    assert r_max == pytest.approx(C0 * fs / (4 * s), rel=1e-14)
    assert -2 * s * r_max / C0 == pytest.approx(-fs / 2, rel=1e-14)                                                                       # its beat sits on the band edge
    assert DR.max_range(fs, s, iq=False, c=C0).range_m == r_max
    # the lab default: 34 kept samples at 2 kHz, B_eff = |S| T_keep = 429.25 MHz, cell 0.349 m
    assert abs(s) * t_keep == pytest.approx(4.2925e8, rel=1e-12) and DR.range_resolution(s, t_keep, C0) == pytest.approx(0.34920, abs=1e-4)


@eq("S9", "Zero padding")
def _():
    n = 64
    k = np.arange(n)
    x = np.exp(2j * math.pi * 10.37 * k / n) * np.hanning(n + 1)[:n]
    coarse, fine = np.fft.fft(x, 4 * n), np.fft.fft(x, 32 * n)
    assert np.max(np.abs(coarse - fine[::8])) < 1e-9                                         # the padded transforms are the SAME transform sampled more densely
    for pad in (1, 4, 16):
        sp_ = SP.amplitude_spectrum(x, 1000.0, None, n_fft=pad * n)
        assert sp_.resolution_hz == pytest.approx(1000.0 / n, rel=1e-14)                      # the cell does not depend on n_fft
        assert sp_.grid_spacing_hz == pytest.approx(1000.0 / (pad * n), rel=1e-14)            # the grid does
    # a zero-padded record has the same data content: the main-lobe width of the window is a property of N and the window
    w = DW.make_window("hann", n)
    assert DW.mainlobe_width_3db_bins(w, pad_factor=8, refine=True) == pytest.approx(DW.mainlobe_width_3db_bins(w, pad_factor=64, refine=True), abs=1e-6)
    wr = np.ones(n)
    x3 = so.brentq(lambda y: abs(np.sin(math.pi * y) / (n * np.sin(math.pi * y / n))) - 1 / math.sqrt(2), 0.1, 1.0, xtol=1e-14)
    assert DW.mainlobe_width_3db_bins(wr, refine=True) == pytest.approx(2 * x3, abs=1e-8)       # exact Dirichlet kernel: independent oracle for the rectangular main lobe
    assert 2 * x3 == pytest.approx(0.886, abs=2e-3)


@eq("S9", "Window gain and loss")
def _():
    n = 256
    for name in ("rectangular", "hann", "hamming", "blackman"):
        w = ss.get_window("boxcar" if name == "rectangular" else name, n, fftbins=True)               # periodic windows, scipy oracle
        cg = float(np.sum(w) / n)
        enbw = float(n * np.sum(w ** 2) / np.sum(w) ** 2)
        assert DW.coherent_gain_closed_form(name) == pytest.approx(cg, rel=1e-12), name
        assert DW.enbw_bins_closed_form(name) == pytest.approx(enbw, rel=1e-12), name
        assert float(np.sum(DW.make_window(name, n)) / n) == pytest.approx(cg, rel=1e-12)
        assert DW.snr_loss_db(DW.make_window(name, n)) == pytest.approx(10 * math.log10(enbw), abs=1e-10)
    assert DW.enbw_bins_closed_form("hann") == 1.5 and DW.coherent_gain_closed_form("hann") == 0.5 and 10 * math.log10(1.5) == pytest.approx(1.7609, abs=1e-4)
    # the amplitude normalisation divides by sum(w): an on-bin tone reads its amplitude
    k = np.arange(n)
    tone = 2.5 * np.exp(2j * math.pi * 20 * k / n)
    s = SP.amplitude_spectrum(tone, 1000.0, DW.make_window("hann", n))
    assert float(np.max(s.values)) == pytest.approx(2.5, rel=1e-12)


@eq("S9", "Doppler, velocity cell and unambiguous speed")
def _():
    lam, trep, m = 0.1396, 0.02, 1250
    assert DR.doppler_from_velocity(0.5, lam) == pytest.approx(-2 * 0.5 / lam, rel=1e-15)
    assert DR.slow_time_phase_increment(0.5, trep, lam) == pytest.approx(-4 * math.pi * 0.5 * trep / lam, rel=1e-14) == pytest.approx(2 * math.pi * DR.doppler_from_velocity(0.5, lam) * trep, rel=1e-14)
    assert ST.doppler_resolution_hz(m, trep) == pytest.approx(1 / (m * trep), rel=1e-15)
    assert DR.velocity_resolution(lam, m, trep) == pytest.approx(lam / (2 * m * trep), rel=1e-15) == pytest.approx(lam / 2 * ST.doppler_resolution_hz(m, trep), rel=1e-14)
    assert DR.doppler_nyquist_velocity(lam, trep) == pytest.approx(lam / (4 * trep), rel=1e-15) == pytest.approx(1.745, abs=1e-3)
    assert DR.max_unambiguous_doppler_hz(trep) == pytest.approx(1 / (2 * trep), rel=1e-15) == pytest.approx(25.0, rel=1e-15)
    v_ua = DR.doppler_nyquist_velocity(lam, trep)
    assert abs(DR.slow_time_phase_increment(v_ua, trep, lam)) == pytest.approx(math.pi, rel=1e-14)         # |v| = lambda / (4 T) is exactly pi of phase per chirp
    mm = np.arange(64)
    z1 = np.exp(1j * DR.slow_time_phase_increment(0.3, trep, lam) * mm)
    z2 = np.exp(1j * DR.slow_time_phase_increment(0.3 + lam / (2 * trep), trep, lam) * mm)
    assert np.max(np.abs(z1 - z2)) < 1e-9                                                                  # speeds lambda / (2 T) apart give identical slow-time samples
    assert any(abs(a - (0.3 + lam / (2 * trep))) < 1e-12 for a in DR.velocity_aliases(0.3, trep, lam, k_max=1))


@eq("S9", "Triangle pairing")
def _():
    s, lam = 2e4, 0.14
    for r, v in ((7.3, 1.2), (3.1, -0.8), (20.0, 0.0)):
        f_up = DR.beat_frequency(r, v, s, lam, C0)
        f_dn = DR.beat_frequency(r, v, -s, lam, C0)
        assert f_up == pytest.approx(-2 * s * r / C0 + DR.doppler_from_velocity(v, lam), rel=1e-12) and f_dn == pytest.approx(2 * s * r / C0 + DR.doppler_from_velocity(v, lam), rel=1e-12)
        est = DR.triangle_signed(f_up, f_dn, s, lam, C0)
        assert est.range_m == pytest.approx(-C0 * (f_up - f_dn) / (4 * s), rel=1e-12) == pytest.approx(r, rel=1e-10)
        assert est.doppler_hz == pytest.approx((f_up + f_dn) / 2, rel=1e-12) and est.velocity_mps == pytest.approx(v, abs=1e-10)
    assert len(DR.triangle_pairings([100.0, 300.0], [-80.0, -250.0], s, lam)) == 4                         # two up lines x two down lines: four candidate pairings


@eq("S9", "CA-CFAR")
def _():
    for n in (4, 8, 16, 32):
        for pfa in (1e-2, 1e-4, 1e-6):
            alpha = n * (pfa ** (-1.0 / n) - 1.0)
            assert CF.ca_cfar_alpha(n, pfa) == pytest.approx(alpha, rel=1e-12)
            assert CF.ca_cfar_pfa(n, alpha) == pytest.approx(pfa, rel=1e-10) == pytest.approx((1 + alpha / n) ** (-n), rel=1e-10)
            # Pfa = E[exp(-alpha m)], m ~ Gamma(shape N, scale 1/N) (the mean of N unit exponentials): numerical integration, independent of the closed form
            g = si.quad(lambda m: math.exp(-alpha * m) * stats.gamma.pdf(m, a=n, scale=1.0 / n), 0, np.inf, epsabs=0, epsrel=1e-10, limit=500)[0]
            assert g == pytest.approx(pfa, rel=1e-6), (n, pfa)                                              # quad epsrel 1e-10 on a smooth integrand; 1e-6 absorbs the gamma pdf rounding
    assert CF.ca_cfar_alpha(10 ** 6, 1e-3) == pytest.approx(-math.log(1e-3), rel=1e-4)                       # N -> infinity: the known-noise factor -ln P_fa
    assert CF.threshold_excess_db(16, 1e-4) == pytest.approx(10 * math.log10(CF.ca_cfar_alpha(16, 1e-4) / (-math.log(1e-4))), abs=1e-12)
    rng = np.random.default_rng(4)
    p1 = rng.exponential(1.0, 200)
    assert CF.ca_cfar(p1, 8, 2, 1e-3).n_train_nominal == 16                                                  # one dimension: N = 2 n_train
    p2 = rng.exponential(1.0, (40, 50))
    for tr, gd in (((3, 4), (1, 2)), ((2, 2), (1, 1)), ((5, 3), (0, 2))):
        n_cells = (2 * (tr[0] + gd[0]) + 1) * (2 * (tr[1] + gd[1]) + 1) - (2 * gd[0] + 1) * (2 * gd[1] + 1)
        assert CF.ca_cfar(p2, tr, gd, 1e-3).n_train_nominal == n_cells                                       # the training-cell count of the equation note
    cfg = T.evaluate_conditions("S9", state({"dsp.route": "range_doppler"}), {"n_train": (3, 4), "n_guard": (1, 2), "pfa": 1e-3})
    assert [c for c in cfg if c.cid == "S9-C8"][0].status == "SATISFIED"


@eq("S9", "Displacement from the phase")
def _():
    lam, fs, n = 0.1396, 200.0, 5000
    t = np.arange(n) / fs
    r_true = 1.5 + 3e-3 * np.sin(2 * math.pi * 0.2 * t + 0.8)
    rec = REC.from_arrays(np.exp(-1j * 4 * math.pi * r_true / lam), fs)                                     # echo phase -4 pi R / lambda: the estimator receives ONLY the record
    res = DM.displacement_from_cw_iq(rec, wavelength_m=lam, dc="none")
    d = res.displacement_m - res.displacement_m.mean()
    assert np.max(np.abs(d - (r_true - r_true.mean()))) < 1e-12                                              # x = -lambda (phi - phi_ref) / (4 pi): receding = positive, exact for a noise-free record
    assert DM.effective_wavelength_fmcw(2.1475e9, 2.525e10, 1.5, c_mps=C0) == pytest.approx(C0 / (2.1475e9 - 2.525e10 * 2 * 1.5 / C0), rel=1e-14)
    assert DPH.max_unwrap_speed_mps(lam, 1.0 / fs) == pytest.approx(lam / (4 / fs), rel=1e-15)
    # |dR/dt| T_s < lambda / 4. A ramp of 0.45 lambda/4 per sample is recovered; 0.95 lambda/4 is inside the guard band and REFUSED (parameter step_margin);
    # 1.5 lambda/4 per sample wraps to a small apparent step: the engine returns a displacement that is wrong by whole cycles of lambda/2 and nothing in the data proves it
    def _ramp(frac):
        rr = 1.0 + frac * lam / 4 * np.arange(200)
        return rr, REC.from_arrays(np.exp(-1j * 4 * math.pi * rr / lam), 1.0)
    rr, r_ok = _ramp(0.45)
    got = DM.displacement_from_cw_iq(r_ok, wavelength_m=lam, dc="none")
    assert np.max(np.abs((got.displacement_m - got.displacement_m[0]) - (rr - rr[0]))) < 1e-12
    with pytest.raises(DM.MotionRefusal) as e:
        DM.displacement_from_cw_iq(_ramp(0.95)[1], wavelength_m=lam, dc="none")
    assert e.value.parameter == "step_margin"
    rr, r_bad = _ramp(1.5)
    bad = DM.displacement_from_cw_iq(r_bad, wavelength_m=lam, dc="none")
    err = (bad.displacement_m - bad.displacement_m[0]) - (rr - rr[0])
    assert np.max(np.abs(err)) > 100 * lam / 4 and np.allclose(err / (lam / 2), np.round(err / (lam / 2)), atol=1e-6)      # errors are whole multiples of lambda / 2


@eq("S9", "Oscillation lines")
def _():
    lam, fm, xr = 0.1396, 0.2, 3e-3
    beta = 4 * math.pi * xr / lam
    n, per = 4096, 16
    fs = n * fm / per                                                                                       # 16 whole periods in n samples: every line is bin-centred
    t = np.arange(n) / fs
    z = np.exp(-1j * 4 * math.pi * (1.5 + xr * np.sin(2 * math.pi * fm * t)) / lam) * np.exp(1j * 4 * math.pi * 1.5 / lam)
    c = np.fft.fft(z) / n
    for k in range(-3, 4):
        assert c[(-k * per) % n] == pytest.approx(sp.jv(k, beta), abs=1e-12), k                              # the component at -k f_m has complex amplitude J_k(beta)
    assert sum(abs(c[(-k * per) % n]) ** 2 for k in range(-5, 6)) == pytest.approx(1.0, abs=1e-10)           # sum J_k^2 = 1
    o = DM.observation_conditions(25.0, 0.0005, fm, wavelength_m=lam, amplitude_m=xr)
    assert o.beta_rad == pytest.approx(beta, rel=1e-14) == pytest.approx(0.27005, abs=1e-5)
    assert o.peak_speed_mps == pytest.approx(2 * math.pi * fm * xr, rel=1e-14)
    assert abs(DR.doppler_from_velocity(o.peak_speed_mps, lam)) == pytest.approx(2 * 2 * math.pi * fm * xr / lam, rel=1e-14)
    ph = np.unwrap(np.angle(z))                                                                              # instantaneous Doppler = d(phase)/dt / 2 pi, peak at 2 (2 pi f_m x_r) / lambda
    fd = np.gradient(ph, t) / (2 * math.pi)
    # central difference: relative error (omega dt)^2 / 6 with omega dt = 2 pi f_m / f_s = 0.0245 -> 1.0e-4 (DERIVED); the grid contains the instant of the maximum, so 3e-4 is a safe bound
    assert np.max(np.abs(fd)) == pytest.approx(2 * 2 * math.pi * fm * xr / lam, rel=3e-4)
    assert sp.jv(0, beta) == pytest.approx(1 - beta ** 2 / 4, abs=beta ** 4 / 64 * 1.01) and sp.jv(1, beta) == pytest.approx(beta / 2, rel=beta ** 2 / 8 * 1.01)   # small beta: J0 ~ 1 - b^2/4, J1 ~ b/2


@eq("S9", "Spectrogram cell and quasi-stationarity")
def _():
    EQ[("S7", "Spectrogram cell and quasi-stationarity")]()


@eq("S9", "SFCW range profile")
def _():
    f0, df, n, ts = 2.1e9, 5e6, 64, 1e-3
    plan = SF.SfcwPlan.from_waveform(WF.SteppedFrequencyWaveform(f0, df, n, ts), phase_convention="continuous", settle_s=1e-4, max_range_m=20.0)
    assert plan.resolution_cell_m == pytest.approx(C0 / (2 * n * df), rel=1e-14)
    assert plan.unambiguous_range_m == pytest.approx(C0 / (2 * df), rel=1e-14) == pytest.approx(29.979, abs=1e-3)
    assert plan.velocity_limit_mps == pytest.approx(C0 / (8 * plan.f_centre_hz * n * ts), rel=1e-12)          # |f_D| N T_step = 1/4 with f_D = 2 v f_c / c
    assert abs(SF.doppler_distortion_ratio(plan.velocity_limit_mps, plan)) == pytest.approx(0.25, rel=1e-12)
    assert DR.range_resolution_bandwidth(n * df, C0) == pytest.approx(plan.resolution_cell_m, rel=1e-14) and DR.range_resolution_bandwidth(df, C0) == pytest.approx(plan.unambiguous_range_m, rel=1e-14)
    # the positive-kernel IDFT across steps peaks at R = c m / (2 M df) for z_k = exp(-j 4 pi f_k R / c)
    for m_idx, mm in ((13, 256), (50, 256)):
        r = C0 * m_idx / (2 * mm * df)
        k = np.arange(n)
        zk = np.exp(-1j * 4 * math.pi * (f0 + k * df) * r / C0)
        prof = np.abs(np.fft.ifft(zk, mm) * mm)
        assert int(np.argmax(prof)) == m_idx and r == pytest.approx(C0 * m_idx / (2 * mm * df), rel=1e-15)


# ---- derivations of scope 7 (the equation checks above carry most of the numbers; here the individual steps)
@der("S7", "Steady-state tone through a real linear filter")
def _():
    lp = F.design("chebyshev1", 3, 100.0, ripple_db=1.0)
    f = np.logspace(0, 3, 30)
    assert np.max(np.abs(F.response(lp, -f).h - np.conj(F.response(lp, f).h))) < 1e-12                       # step 3: real h  =>  H(-jw) = conj H(jw)
    h = F.response(lp, [37.0]).h[0]
    g, spread = _simulate_tone(lp, 37.0, +1.0)
    assert abs(g - h) < 5e-5 and spread < 1e-4                                                              # steps 2 and 4 (first-order-hold tolerance as above, 3rd order: 5e-5)
    g2, _ = _simulate_tone(lp, 37.0, -1.0)
    assert abs(g2 - np.conj(h)) < 5e-5                                                                      # the rotation sense is kept, the phase shift is odd in f
    tau, w = 0.002, 2 * math.pi * np.array([5.0, 15.0, 45.0])
    assert -np.polyfit(w, -w * tau, 1)[0] == pytest.approx(tau, rel=1e-12)                                  # step 5: angle H = -omega tau  =>  tau_g = tau


@der("S7", "Low-pass to high-pass transformation")
def _():
    fc = 150.0
    f = np.logspace(-1, 1, 41) * fc
    lp, hp = F.design("butterworth", 4, fc), F.design("butterworth", 4, fc, kind="highpass")
    assert np.max(np.abs(F.response(hp, f).mag_db - F.response(lp, fc ** 2 / f).mag_db)) < 1e-8
    assert F.response(hp, [fc]).mag_db[0] == pytest.approx(F.response(lp, [fc]).mag_db[0], abs=1e-9)         # the corner maps to itself
    assert F.response(hp, [1e9 * fc]).h[0] == pytest.approx(lp.h0_lowpass, abs=1e-7)                        # H_HP(inf) = H_LP(0); at 1e9 f_c the remainder is O(n x^-1) = 3e-9 (DERIVED: the first pole term of the series in 1/x)
    assert F.response(hp, [1e-4 * fc]).mag_db[0] == pytest.approx(-10 * math.log10(1 + 1e4 ** 8), abs=1e-6)  # |H_HP(1e-4 fc)| = |H_LP(1e4 fc)| = -320 dB for n = 4: no DC gain
    for p in lp.poles_rad_s:
        assert min(abs((2 * math.pi * fc) ** 2 / p - q) for q in hp.poles_rad_s) < 1e-9 * abs(p)               # each pole p moves to omega_c^2 / p


@der("S7", "Group delay at DC of a Butterworth filter")
def _():
    for n in range(1, 11):
        s = sum(math.sin((2 * k - 1) * math.pi / (2 * n)) for k in range(1, n + 1))
        assert s == pytest.approx(1 / math.sin(math.pi / (2 * n)), rel=1e-12), n                              # step 4
        fc = 80.0
        gd = F.response(F.design("butterworth", n, fc), [1e-6 * fc]).group_delay_s[0]
        assert gd * 2 * math.pi * fc == pytest.approx(1 / math.sin(math.pi / (2 * n)), rel=1e-9), n          # tau_g(0) omega_c; the relative error of evaluating at 1e-6 fc is O(1e-12)
        poles = 2 * math.pi * fc * np.exp(1j * (math.pi / 2 + (2 * np.arange(1, n + 1) - 1) * math.pi / (2 * n)))
        eng = F.design("butterworth", n, fc).poles_rad_s
        assert all(min(abs(p - q) for q in eng) < 1e-9 * 2 * math.pi * fc for p in poles) and len(eng) == n                                    # step 1: the pole angles
        assert float(np.sum(-poles.real / np.abs(poles) ** 2)) * 2 * math.pi * fc == pytest.approx(1 / math.sin(math.pi / (2 * n)), rel=1e-12)   # steps 2-3
    assert 1 / math.sin(math.pi / 2) == 1.0 and 1 / math.sin(math.pi / 4) == pytest.approx(math.sqrt(2), rel=1e-15)


@der("S7", "First-order step response and settling time")
def _():
    fc = 40.0
    w = 2 * math.pi * fc
    h = lambda t: w * math.exp(-w * t)                                                                      # step 1
    for t in (0.5 / w, 1 / w, 3 / w):
        assert si.quad(h, 0, t, epsabs=1e-14, epsrel=1e-13)[0] == pytest.approx(1 - math.exp(-w * t), rel=1e-12)       # step 2
    assert 1 - math.exp(-1) == pytest.approx(0.632, abs=5e-4)                                               # step 2: 63.2 %
    assert math.log(1 / 0.01) == pytest.approx(4.605, abs=5e-4) and math.log(100) / (2 * math.pi) == pytest.approx(0.733, abs=5e-4)         # steps 3-4
    st = F.settling(F.design("rc", 1, fc))
    assert st.t_s_1pct_s == pytest.approx(math.log(100) / w, rel=1e-9) and st.t_s_1pct_s > 4 / w and st.t_s_1pct_s * w > 3.0 + 1.0               # more than 3 time constants (not three)


@der("S7", "White-noise bandwidth of the first-order and Butterworth low-pass")
def _():
    assert si.quad(lambda x: 1 / (1 + x * x), 0, np.inf)[0] == pytest.approx(math.pi / 2, rel=1e-9)         # step 2
    for n in range(1, 8):
        i = si.quad(lambda x: 1 / (1 + x ** (2 * n)), 0, np.inf, limit=300)[0]
        assert i == pytest.approx((math.pi / (2 * n)) / math.sin(math.pi / (2 * n)), rel=1e-8), n          # step 3 (quad default tolerance, 1e-8)
        assert i == pytest.approx(sp.beta(1 / (2 * n), 1 - 1 / (2 * n)) / (2 * n), rel=1e-12), n             # the beta-function identity of the text
    assert (math.pi / 2) / 1.0 - 1.0 == pytest.approx(0.5708, abs=1e-4)                                      # a first-order filter has a noise bandwidth 57 % wider than f_c
    assert (math.pi / 20) / math.sin(math.pi / 20) - 1.0 < 0.01                                              # order 10: within 1 % of f_c ("close to its corner")


@der("S7", "Aliasing: why a digital filter cannot undo it")
def _():
    rng = np.random.default_rng(6)
    fs = 1000.0
    k = np.arange(300)
    for f in rng.uniform(0, 3500, 20):
        th = float(rng.uniform(0, 6))
        x = np.cos(2 * math.pi * f * k / fs + th)
        for m in range(-3, 4):
            assert np.max(np.abs(np.cos(2 * math.pi * (f - m * fs) * k / fs + th) - x)) < 1e-8                # step 2
        res = AAF.alias_frequency(f, fs)
        fa = _alias(f, fs)
        assert float(res.alias_hz) == pytest.approx(fa, abs=1e-9)
        sgn = -1.0 if bool(res.inverted) else 1.0                                                              # step 3: evenness of the cosine; even Nyquist zones carry the phase -theta
        assert np.max(np.abs(np.cos(2 * math.pi * fa * k / fs + sgn * th) - x)) < 1e-8, f
    # the engine demonstration: an analog filter before the sampler discriminates the out-of-band tone, a digital filter after it cannot
    demo = AAF.aliasing_demo(CAS.IFChain(lpf=F.design("butterworth", 2, 400.0)), 1300.0, 1.0, 1000.0, 200)
    assert demo.alias_hz == pytest.approx(300.0, abs=1e-9)
    assert demo.analog_discrimination_db > 10.0 and abs(demo.digital_discrimination_db) < 1e-6 and demo.max_abs_diff_c_v < 1e-9


@der("S7", "Chebyshev I ripple parameter and the meaning of the corner")
def _():
    fc = 100.0
    f_in = np.linspace(0, fc, 20001)
    for n in range(1, 9):
        for r in (0.5, 1.0, 3.0):
            filt = F.design("chebyshev1", n, fc, ripple_db=r)
            eps = math.sqrt(10 ** (r / 10) - 1)
            assert 10 * math.log10(1 + eps * eps) == pytest.approx(r, abs=1e-12)                                 # step 2
            db = F.response(filt, f_in).mag_db
            assert db.max() == pytest.approx(0.0, abs=1e-6) and db.min() == pytest.approx(-r, abs=1e-6)         # EMPIRICAL grid: the extrema between grid points are within (df)^2 curvature ~ 1e-8 dB; 1e-6 dB allows it
            assert F.response(filt, [fc]).mag_db[0] == pytest.approx(-r, abs=1e-9)                              # step 3: the corner is the ripple edge
            assert F.response(filt, [0.0]).mag_db[0] == pytest.approx(0.0 if n % 2 else -r, abs=1e-9), (n, r)    # odd order: 0 dB at DC; even order: -r dB


# ---- derivations of scope 9
@der("S9", "Beat frequency, range and the range cell")
def _():
    s, fs, n = 2.525e10, 2000.0, 40
    t_keep = n / fs
    cell_hz = 1.0 / t_keep
    assert cell_hz == fs / n
    assert DR.range_from_beat_magnitude(cell_hz, s, C0) == pytest.approx(DR.range_resolution(s, t_keep, C0), rel=1e-14)       # step 4
    assert DR.range_resolution(s, t_keep, C0) == pytest.approx(C0 / (2 * abs(s) * t_keep), rel=1e-14) == pytest.approx(C0 / (2 * (abs(s) * t_keep)), rel=1e-14)    # step 5
    # the cell is the spacing at which the DFT exponentials are orthogonal: two bin-centred tones one cell apart do not leak into each other's bins
    k = np.arange(n)
    assert abs(np.vdot(np.exp(2j * math.pi * 10 * k / n), np.exp(2j * math.pi * 11 * k / n))) < 1e-9 and abs(np.vdot(np.exp(2j * math.pi * 10 * k / n), np.exp(2j * math.pi * 10.5 * k / n))) > 0.5 * n
    # doubling the number of samples at the SAME sample rate halves the cell: the swept bandwidth |S| T_keep doubles (the cell follows bandwidth, not the count of samples alone)
    assert DR.range_resolution(s, 2 * t_keep, C0) == pytest.approx(0.5 * DR.range_resolution(s, t_keep, C0), rel=1e-14)


@der("S9", "Why zero padding does not improve resolution")
def _():
    for pad in (1, 4, 16, 64):
        for ph in (0.0, math.pi):
            assert _two_tone_peaks(0.5, pad=pad, phase=ph) == 1, (pad, ph)                                     # tones half a cell apart stay ONE lobe at every padding and either relative phase
            assert _two_tone_peaks(2.0, pad=pad, phase=ph) == 2, (pad, ph)                                     # two cells apart: two lobes at every padding
    # exactly one cell apart the relative phase decides: in phase two maxima appear but BIASED outward (two maxima do not prove an accurate resolution), in opposite phase there is ONE maximum
    k = np.arange(64)
    x = np.exp(2j * math.pi * 10 * k / 64) + np.exp(2j * math.pi * 11 * k / 64)
    mag = np.abs(np.fft.fft(x, 64 * 16))
    pk = [i / 16 for i in range(1, len(mag) - 1) if mag[i] > mag[i - 1] and mag[i] > mag[i + 1] and mag[i] > 0.5 * mag.max()]
    assert len(pk) == 2 and pk[0] < 9.9 and pk[1] > 11.1                                                         # peaks at about 9.81 and 11.19 instead of 10 and 11
    assert _two_tone_peaks(1.0, pad=16, phase=math.pi) == 1
    n = 64
    x = np.exp(2j * math.pi * 10.4 * np.arange(n) / n)
    assert np.max(np.abs(np.fft.fft(x, 8 * n)[::2] - np.fft.fft(x, 4 * n))) < 1e-9                              # step 2: the same DTFT sampled at more points
    wr = np.ones(n)
    x3 = so.brentq(lambda y: abs(np.sin(math.pi * y) / (n * np.sin(math.pi * y / n))) - 1 / math.sqrt(2), 0.1, 1.0, xtol=1e-14)
    assert 2 * x3 == pytest.approx(0.886, abs=2e-3) and DW.mainlobe_width_3db_bins(wr, refine=True) == pytest.approx(2 * x3, abs=1e-8)               # 0.886 bins
    assert DW.mainlobe_width_3db_bins(DW.make_window("hann", 256), refine=True) == pytest.approx(1.44, abs=5e-3)                                         # 1.44 bins (Hann)
    # padding helps to read the peak (interpolation) and the scalloping loss: an off-bin tone reads lower on the coarse grid than on the padded one
    xo = np.exp(2j * math.pi * 10.5 * np.arange(n) / n)
    assert np.max(np.abs(np.fft.fft(xo))) < np.max(np.abs(np.fft.fft(xo, 8 * n))) * 0.7                         # 3.9 dB scalloping at half a bin for the rectangular window


@der("S9", "Slow-time phase, Doppler cell and unambiguous speed")
def _():
    lam, trep, m = 0.1396, 0.02, 128
    v = 0.4
    dphi = DR.slow_time_phase_increment(v, trep, lam)
    r = 1.5 + v * trep * np.arange(m)
    z = np.exp(-1j * 4 * math.pi * r / lam)
    assert np.max(np.abs(np.angle(z[1:] / z[:-1]) - dphi)) < 1e-9 and dphi == pytest.approx(2 * math.pi * DR.doppler_from_velocity(v, lam) * trep, rel=1e-14)            # step 2
    fd = DR.doppler_from_velocity(v, lam)
    kbin = round(fd * m * trep)
    assert abs(np.fft.fftshift(np.fft.fftfreq(m, trep))[int(np.argmax(np.abs(np.fft.fftshift(np.fft.fft(z)))))] - fd) <= 0.5 / (m * trep) + 1e-12        # the DFT peak is within half a cell of f_D
    assert ST.doppler_resolution_hz(m, trep) == 1 / (m * trep) and DR.velocity_resolution(lam, m, trep) == pytest.approx(lam / 2 / (m * trep), rel=1e-14)    # step 3
    assert abs(DR.slow_time_phase_increment(lam / (4 * trep), trep, lam)) == pytest.approx(math.pi, rel=1e-14)                                                 # step 4
    z2 = np.exp(-1j * 4 * math.pi * (1.5 + (v + lam / (2 * trep)) * trep * np.arange(m)) / lam)
    assert np.max(np.abs(z - z2)) < 1e-8


@der("S9", "Range-Doppler coupling of a sawtooth")
def _():
    s, lam = 2.525e10, 0.1396
    for r, v in ((2.0, 0.5), (5.0, -1.0), (1.0, 0.0)):
        fd = DR.doppler_from_velocity(v, lam)
        fb = DR.beat_frequency(r, v, s, lam, C0)
        r_app = DR.range_from_beat_signed(fb, s, C0)                                                           # step 2: the static-target conversion
        assert r_app == pytest.approx(r - C0 * fd / (2 * s), rel=1e-12) == pytest.approx(DR.apparent_range_sawtooth(r, fd, s, C0), rel=1e-12)                 # step 3
        assert r_app - r == pytest.approx(DR.range_doppler_coupling_bias(fd, s, C0), abs=1e-11)               # the engine's bias function is the same shift
        assert (r_app > r) if v > 0 else (r_app < r) if v < 0 else (r_app == pytest.approx(r))                  # step 3: a receding target (f_D < 0) appears farther
    assert DR.apparent_range_sawtooth(5.0, DR.doppler_from_velocity(1.0, lam), s, C0) > 5.0                    # receding: farther
    # independent of the window and the zero padding: the same beat gives the same range at any FFT length (bin-centred beat)
    assert DR.range_from_beat_signed(-2 * s * 3.0 / C0, s, C0) == pytest.approx(3.0, rel=1e-14)


@der("S9", "Triangle: separating range and Doppler")
def _():
    EQ[("S9", "Triangle pairing")]()
    s, lam = 2e4, 0.14
    est = DR.triangle_magnitude_hypotheses(abs(DR.beat_frequency(7.3, 1.2, s, lam, C0)), abs(DR.beat_frequency(7.3, 1.2, -s, lam, C0)), s, lam, C0)           # a real channel: magnitudes
    assert len(est) >= 2                                                                                         # several sign hypotheses (step 4)


@der("S9", "CA-CFAR threshold factor")
def _():
    n, pfa = 16, 1e-4
    alpha = CF.ca_cfar_alpha(n, pfa)
    rng = np.random.default_rng(8)
    m = rng.exponential(1.0, (400000, n)).mean(axis=1)                                                           # steps 1-2: the training mean of N unit exponentials is Gamma(N, 1/N)
    assert np.mean(m) == pytest.approx(1.0, abs=5 * 1 / math.sqrt(n * 400000)) and np.var(m) == pytest.approx(1 / n, rel=0.02)
    # steps 3-4: P_fa = E[exp(-alpha m)] with m the training mean. Monte Carlo at P_fa = 1e-2 (a rarer event needs more samples); DERIVED variance of one sample of exp(-a m):
    # E[exp(-2 a m)] - P^2 = (1 + 2 a / N)^-N - P^2, so the 5-sigma tolerance of the mean of the 4e5 values is 5 sqrt(var / n)
    a2 = CF.ca_cfar_alpha(n, 1e-2)
    est = float(np.mean(np.exp(-a2 * m)))
    var = (1 + 2 * a2 / n) ** (-n) - 1e-4
    assert abs(est - 1e-2) < 5 * math.sqrt(var / len(m))
    assert alpha == pytest.approx(n * (pfa ** (-1 / n) - 1), rel=1e-12) and CF.ca_cfar_pfa(n, alpha) == pytest.approx(pfa, rel=1e-10)
    assert CF.ca_cfar_alpha(n, pfa) > -math.log(pfa) and CF.threshold_excess_db(n, pfa) > 0                         # step 5: the estimate costs threshold
    assert CF.threshold_excess_db(64, pfa) < CF.threshold_excess_db(8, pfa)


@der("S9", "Displacement from the phase and the unwrap condition")
def _():
    EQ[("S9", "Displacement from the phase")]()
    lam = 0.1396
    r = np.array([1.0, 1.0 + lam / 2, 1.0 + lam])                                                                # step 3: lambda / 2 of range = 2 pi of phase
    z = np.exp(-1j * 4 * math.pi * r / lam)
    assert np.max(np.abs(z - z[0])) < 1e-9
    assert lam / 2 == pytest.approx(0.0698, abs=1e-4)                                                          # about 7 cm at 2.15 GHz (the text)
    assert DM.effective_wavelength_fmcw(2.1475e9, 2.525e10, 1.5, c_mps=C0) != pytest.approx(C0 / 2.1475e9, rel=1e-9)             # step 5: lambda_eff differs from lambda(f_c) by S tau / f_c
    assert (C0 / (2.1475e9 - 2.525e10 * 2 * 1.5 / C0)) / (C0 / 2.1475e9) == pytest.approx(1 / (1 - 2.525e10 * 2 * 1.5 / C0 / 2.1475e9), rel=1e-12)


@der("S9", "Sidebands of an oscillating target")
def _():
    EQ[("S9", "Oscillation lines")]()
    beta = 0.27
    assert sp.jv(0, beta) == pytest.approx(1 - beta ** 2 / 4, abs=2e-4) and sp.jv(1, beta) == pytest.approx(beta / 2, rel=1e-2)       # step 3
    lam, fm, xr = 0.1396, 0.2, 3e-3
    assert 2 * 2 * math.pi * fm * xr / lam == pytest.approx(0.0540, abs=5e-4)                                      # step 4 for the laboratory example (the text quotes about 0.05 Hz)
    # the Doppler oscillates AT f_m: the instantaneous Doppler frequency has its fundamental at f_m, not a value of f_m
    n = 2048
    t = np.arange(n) / 100.0
    fm2 = 1.0
    fd_t = -2 * (2 * math.pi * fm2 * 0.02 * np.cos(2 * math.pi * fm2 * t)) / lam
    spec = np.abs(np.fft.rfft(fd_t))
    assert np.fft.rfftfreq(n, 0.01)[int(np.argmax(spec))] == pytest.approx(fm2, abs=1.0 / (n * 0.01))


@der("S9", "Time-frequency trade-off of the spectrogram")
def _():
    fs, n = 1000.0, 1024
    rec = REC.from_arrays(np.exp(2j * math.pi * 120.0 * np.arange(n) / fs), fs)
    for seg in (32, 64, 128):
        s = TF.stft(rec, segment_length=seg, hop=seg // 4)
        assert s.segment_s == pytest.approx(seg / fs, rel=1e-14) and s.resolution_hz == pytest.approx(fs / seg, rel=1e-14)       # step 1
        assert s.segment_s * s.resolution_hz == pytest.approx(1.0, rel=1e-14)                                                  # the product of the time cell and the frequency cell is fixed
    assert TF.quasi_stationarity_ratio(3.0, 0.2) == pytest.approx(3.0 * 0.2 ** 2, rel=1e-15)                              # step 3: q = df/dt T^2
    mu, tseg = 3.0, 0.2
    assert mu * tseg == pytest.approx(0.6, rel=1e-14) and (1 / tseg) == pytest.approx(5.0, rel=1e-14)                      # the line moves by mu T = 0.6 Hz, the cell is 5 Hz: q = 0.6 * 0.2 = 0.12
    s_plain, s_pad = TF.stft(rec, segment_length=64, hop=16), TF.stft(rec, segment_length=64, hop=16, n_fft=512)
    assert s_plain.resolution_hz == s_pad.resolution_hz and s_plain.grid_spacing_hz > s_pad.grid_spacing_hz                  # step 5: zero padding changes the grid, not the cell


@der("S9", "SFCW range profile")
def _():
    EQ[("S9", "SFCW range profile")]()
    f0, df, n = 2.1e9, 5e6, 64
    k = np.arange(n)
    r = 7.3
    zk = np.exp(-1j * 4 * math.pi * (f0 + k * df) * r / C0)
    assert np.polyfit(k, np.unwrap(np.angle(zk * np.exp(1j * 4 * math.pi * f0 * r / C0))), 1)[0] == pytest.approx(-4 * math.pi * df * r / C0, rel=1e-6)    # step 2: the slope of the phase across steps
    assert C0 / (2 * df) == pytest.approx(29.9792458, rel=1e-12) and C0 / (2 * n * df) == pytest.approx(0.468426, abs=1e-6)                                  # step 4 periodicity and cell
    prof = np.abs(np.fft.ifft(zk, 4096) * 4096)
    assert prof.argmax() * C0 / (2 * 4096 * df) == pytest.approx(r, abs=C0 / (2 * 4096 * df))                              # step 3: the positive kernel peaks at the range (within one grid step)
    mirror = np.abs(np.fft.fft(zk, 4096))
    assert abs(mirror.argmax() * C0 / (2 * 4096 * df) - (C0 / (2 * df) - r)) <= C0 / (2 * 4096 * df)                       # the negative kernel gives the mirror c/(2 df) - R (text of the notes)


@der("S9", "Window coherent gain and noise bandwidth")
def _():
    EQ[("S9", "Window gain and loss")]()
    n = 128
    a = DW.cosine_series("hann")
    assert a == (0.5, 0.5) and DW.coherent_gain_closed_form("hann") == a[0]
    assert (a[0] ** 2 + 0.5 * sum(c * c for c in a[1:])) / a[0] ** 2 == DW.enbw_bins_closed_form("hann") == 1.5
    w = DW.make_window("hann", n)
    assert float(n * np.sum(w ** 2) / np.sum(w) ** 2) == pytest.approx(1.5, rel=1e-12)
    # step 3: the SNR change of the peak relative to the rectangular window is (sum w)^2 / (N sum w^2) = 1 / ENBW
    assert float(np.sum(w) ** 2 / (n * np.sum(w ** 2))) == pytest.approx(1 / 1.5, rel=1e-12)
    # step 2: white noise of variance s^2 gives bin variance s^2 sum(w^2): Parseval, exact identity of the DFT of a windowed sequence
    rng = np.random.default_rng(12)
    x = rng.standard_normal((20000, n))
    var = np.mean(np.abs(np.fft.fft(x * w, axis=1)[:, 5]) ** 2)
    assert var == pytest.approx(float(np.sum(w ** 2)), rel=5 * math.sqrt(1.0 / 20000))                               # EMPIRICAL-DERIVED: |X|^2 is exponential, relative std of its mean 1 / sqrt(n_MC) = 0.7 %: 5 sigma


# ================================================================================================== registry completeness and execution
def _labels(scope, attr):
    sc = T.scope_text(scope)
    return {(scope, getattr(x, "label", None) or getattr(x, "title")) for x in getattr(sc, attr)}


def test_every_equation_has_a_numeric_check():
    for sid in ("S7", "S8", "S9"):
        want = _labels(sid, "equations")
        have = {k for k in EQ if k[0] == sid}
        assert want == have, (sid, want ^ have)


def test_every_derivation_has_a_numeric_check():
    # the S7 equation checks cover the S7 derivations step by step; each derivation of the text has its own function here or in the registry below
    for sid in ("S8", "S9", "S7"):
        want = _labels(sid, "derivations")
        have = {k for k in DER if k[0] == sid}
        assert want == have, (sid, want ^ have)


@pytest.mark.parametrize("key", sorted(EQ), ids=lambda k: f"{k[0]}:{k[1][:40]}")
def test_equation_is_numerically_true(key):
    EQ[key]()


@pytest.mark.parametrize("key", sorted(DER), ids=lambda k: f"{k[0]}:{k[1][:40]}")
def test_derivation_is_numerically_true(key):
    DER[key]()
