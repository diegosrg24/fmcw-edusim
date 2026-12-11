"""Increment 6.4a: noise PSD modelling and propagation (fmcwsim/if_noise.py). SYNTHETIC.

Oracles are INDEPENDENT of the module (R6.0-07): scipy.signal.freqs_zpk on the product of the 6.1 (zeros, poles,
gain) built HERE; scipy.integrate.quad of |freqs_zpk|^2; scipy.linalg.solve_continuous_lyapunov on scipy's own
realization (signal.zpk2ss of the product built here); closed forms (RC, Butterworth, Chebyshev I ripple maximum,
-sin(phi_e) correlation); the accepted 5.5 block (mixer_noise_real / mixer_noise_iq) evaluated directly; for the WSS
bound, the analytic cyclostationary amplitude 2 g^2 |s0 integral_{fa}^{fb} H(f0 + v) H(f0 - v) dv| derived here from
R_v(t1, t2) of v = 2 g n(t) cos(w0 t + theta). Every tolerance is computed in this file (quad's own abserr plus a
stated relative target). Every parameter is an EXAMPLE; every number is SYNTHETIC.
"""
import dataclasses
import math

import numpy as np
import pytest
from scipy import integrate, linalg, optimize, signal

import test_stage5_leakage as TL
from fmcwsim import if_cascade as C
from fmcwsim import if_filter as F
from fmcwsim import if_noise as N
from fmcwsim import iq
from fmcwsim import mixer as mx
from fmcwsim import mixer_noise as mn
from fmcwsim import stage5 as s5
from fmcwsim import waveform as wf

TWO_PI = 2.0 * math.pi
REL = 2.0e-9                     # relative agreement target of a module integral with an oracle (module rtol 1e-9)
MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)     # g = 0.5, rho = 1 (EXAMPLE)
G_MIX = 0.5
R_RF = 200.0
CW_S = wf.example_cw_scaled()                                              # f0 = 1 kHz (scaled EXAMPLE)
SAW_S = wf.make_waveform(wf.example_scaled("sawtooth"))
IMB = iq.IQConfig(gain_error=0.04, phase_error_rad=0.07)
N0, FA, FB = 1.0e-18, 800.0, 1200.0                                        # W = 200 Hz < f0
SP = mn.RFNoiseSpectrum(density_w_hz=N0, f_low_hz=FA, f_high_hz=FB, impedance_ohm=R_RF)
S0 = N0 * R_RF
E2, FADD = 2.0e-17, 3000.0
NOISE = mn.MixerNoiseConfig(rf_noise=SP, additive_density_v2_hz=E2, additive_band_hz=FADD)
CONV_ONLY = mn.MixerNoiseConfig(rf_noise=SP)
FEED = mn.MixerNoiseConfig(rf_noise=SP, rf_feedthrough_present=True, additive_density_v2_hz=E2, additive_band_hz=FADD)
FEED_CONV = mn.MixerNoiseConfig(rf_noise=SP, rf_feedthrough_present=True)          # additive zero (defined everywhere)

LP4 = F.design("butterworth", 4, 1.0e3)
HP2 = F.design("butterworth", 2, 50.0, kind="highpass")
CH4 = F.design("chebyshev1", 4, 2.0e3, ripple_db=1.0)
BES = F.design("bessel", 3, 4.0e3)
BP = C.IFChain(hpf=HP2, gain_v=10.0, lpf=LP4, e_n_v_per_sqrt_hz=3.0e-9, name="bp")
BP3 = C.IFChain(hpf=HP2, gain_v=-4.0, lpf=CH4, post=(BES,), e_n_v_per_sqrt_hz=1.0e-8, name="bp3")


# ============================================================================ independent helpers
def _secs(chain, plane="mixer"):
    out = []
    if plane == "mixer" and chain.hpf is not None:
        out.append(chain.hpf)
    if chain.lpf is not None:
        out.append(chain.lpf)
    return out + list(chain.post)


def _zpk(chain, plane="mixer"):
    z, p, k = [], [], float(chain.gain_v)
    for f in _secs(chain, plane):
        z += list(f.zeros_rad_s)
        p += list(f.poles_rad_s)
        k *= float(f.gain)
    return np.array(z, complex), np.array(p, complex), k


def _H(chain, f, plane="mixer"):
    z, p, k = _zpk(chain, plane)
    f = np.atleast_1d(np.asarray(f, float))
    _, h = signal.freqs_zpk(z, p, k, worN=TWO_PI * np.abs(f))
    return np.where(f < 0.0, np.conj(h), h)


def _quad(fun, a, b, pts=()):
    """scipy quad with breakpoints; returns (value, abserr)."""
    if math.isinf(b):
        c = max([a] + [x for x in pts if x > a]) * 4.0 + 1.0
        v1, e1 = _quad(fun, a, c, pts)
        v2, e2 = integrate.quad(fun, c, math.inf, epsabs=0.0, epsrel=1e-12, limit=400)
        return v1 + v2, e1 + e2
    inner = sorted(x for x in pts if a < x < b)
    v, e = integrate.quad(fun, a, b, points=inner or None, epsabs=0.0, epsrel=1e-12, limit=400)
    return v, e


def _pole_freqs(chain, plane="mixer"):
    _z, p, _k = _zpk(chain, plane)
    return sorted(set(list(np.abs(p) / TWO_PI) + [x for x in p.imag / TWO_PI if x > 0]))


def _h2_int(chain, a, b, plane="mixer"):
    return _quad(lambda f: float(np.abs(_H(chain, f, plane)[0]) ** 2), a, b, _pole_freqs(chain, plane))


def _lyap_oracle(chain, plane="mixer"):
    """(1/2) C P C^T on scipy's own realization: signal.zpk2ss of the product built here, then a diagonal similarity
    (scipy.linalg.matrix_balance, H unchanged): the raw companion form is ill-conditioned for widely spread poles
    (1.7 % error observed for BP3 before balancing, build_stage6/6.4a/IMPLEMENTATION_NOTES.md)."""
    z, p, k = _zpk(chain, plane)
    A, B, Cm, D = signal.zpk2ss(z, p, k)
    assert np.allclose(D, 0.0)
    _Ab, T = linalg.matrix_balance(A, permute=False)
    Ti = np.linalg.inv(T)
    A, B, Cm = Ti @ A @ T, Ti @ B, Cm @ T
    P = linalg.solve_continuous_lyapunov(A, -B @ B.T)
    return float((Cm @ P @ Cm.T)[0, 0]) / 2.0


def _bn_butter(fc, n):
    return fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))


def _close(a, b, tol):
    assert abs(a - b) <= tol, (a, b, tol)


# ============================================================================ T01 closed forms (RC, Butterworth)
@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 10])
def test_t01_butterworth_and_rc_noise_bandwidth_closed_forms(n):
    fc = 1.7e3
    filt = F.design("rc", 1, fc) if n == 1 else F.design("butterworth", n, fc)
    want = 0.5 * math.pi * fc if n == 1 else _bn_butter(fc, n)
    for g in (1.0, -7.0):
        r = N.chain_noise_bandwidth(C.IFChain(gain_v=g, lpf=filt))
        _close(r.one_sided_hz, want, 1e-10 * want)
        assert r.two_sided_hz == 2.0 * r.one_sided_hz
        _close(r.closed_form_hz, want, 1e-12 * want)
        assert ("RC" in r.closed_form_name) if n == 1 else ("Butterworth" in r.closed_form_name)
        assert r.max_converged and r.f_at_max_hz == 0.0
        _close(r.h2_max, g * g, 1e-12 * g * g)
        assert r.h2_max_upper >= r.h2_max and r.h2_max_upper <= g * g * (1 + 2e-8)
        assert "one-sided" in r.sides and "two-sided" in r.sides


# ============================================================================ T02 white variance vs scipy Lyapunov
@pytest.mark.parametrize("chain,plane", [(BP, "mixer"), (BP3, "mixer"), (BP3, "amplifier_input"),
                                         (C.IFChain(lpf=CH4, post=(BES,)), "mixer")])
def test_t02_white_integral_matches_lyapunov_on_scipy_realization(chain, plane):
    want = _lyap_oracle(chain, plane)
    q, qe = _h2_int(chain, 0.0, math.inf, plane)                 # second independent oracle
    assert abs(q - want) <= qe + 1e-8 * want                      # the two oracles agree
    r = N.band_integral(chain, 0.0, math.inf, plane=plane)
    assert r.method == "lyapunov"
    _close(r.value_hz, want, 1e-8 * want)
    for m in ("residue", "quadrature"):
        rm = N.band_integral(chain, 0.0, math.inf, plane=plane, method=m)
        _close(rm.value_hz, want, 1e-8 * want)


def test_t02b_amplifier_variance_uses_lyapunov_and_closed_form():
    ch = C.IFChain(hpf=HP2, gain_v=3.0, lpf=F.design("rc", 1, 2.0e3), e_n_v_per_sqrt_hz=4e-9)
    v = N.output_variance(ch, N.amplifier_source(ch))
    want = (4e-9) ** 2 * 9.0 * (0.5 * math.pi * 2.0e3)            # e^2 G^2 |H(0)|^2 B_n (RC)
    _close(v.variance_v2[0], want, 1e-10 * want)
    _close(v.closed_form_v2[0], want, 1e-12 * want)
    assert v.methods == ("lyapunov",) and v.source_planes == ("amplifier_input",)


# ============================================================================ T03 band integrals vs scipy quad
BANDS = [(0.0, 50.0), (10.0, 3000.0), (900.0, 1100.0), (2.0e4, 1.0e5), (0.0, 1.0e4), (123.0, 124.0),
         (5000.0, math.inf)]


@pytest.mark.parametrize("chain", [BP, BP3])
@pytest.mark.parametrize("band", BANDS)
def test_t03_band_integrals_match_scipy_quad(chain, band):
    a, b = band
    want, qe = _h2_int(chain, a, b)
    tol = qe + REL * want
    for m in ("auto", "quadrature"):
        r = N.band_integral(chain, a, b, method=m)
        assert r.converged and r.error_kind == "ESTIMATED"
        _close(r.value_hz, want, tol)                             # auto / quadrature: accurate to the target
        assert r.error_hz <= 1e-8 * want + 1e-300                 # estimated error stated and small
    # forced exact formula: float evaluation may cancel in a deep stopband; its STATED estimate must cover the error
    r = N.band_integral(chain, a, b, method="residue")
    assert r.method == "residue"
    _close(r.value_hz, want, tol + r.error_hz)
    if r.error_hz <= 1e-9 * want:
        _close(r.value_hz, want, tol)


def test_t04_far_band_uses_quadrature_and_matches_oracle():
    ch = C.IFChain(lpf=LP4)
    a, b = 1.8e6, 2.2e6                                          # "sum region" of a scaled carrier (|H|^2 ~ 1e-24)
    want, qe = _h2_int(ch, a, b)
    r = N.band_integral(ch, a, b)
    assert r.method == "quadrature"
    _close(r.value_hz, want, qe + REL * want)
    # the exact formula evaluated in floating point is NOT accurate here (cancellation); auto must not use it
    rr = N.band_integral(ch, a, b, method="residue")
    assert abs(rr.value_hz - want) > 10 * REL * want or rr.error_hz > 1e-9 * want


def test_t04b_repeated_poles_fall_back_and_refuse_forced_residue():
    ch = C.IFChain(lpf=LP4, post=(LP4,))                          # repeated poles: no distinct-pole partial fractions
    want, qe = _h2_int(ch, 100.0, 2000.0)
    r = N.band_integral(ch, 100.0, 2000.0)
    assert r.method == "quadrature"
    _close(r.value_hz, want, qe + REL * want)
    _close(N.band_integral(ch, 0.0, math.inf).value_hz, _lyap_oracle(ch), 1e-8 * _lyap_oracle(ch))
    with pytest.raises(ValueError, match="repeated poles"):
        N.band_integral(ch, 100.0, 2000.0, method="residue")


def test_t04c_not_strictly_proper_is_infinite_never_truncated():
    ch = C.IFChain(hpf=HP2, gain_v=2.0)
    r = N.band_integral(ch, 10.0, math.inf)
    assert math.isinf(r.value_hz) and r.method == "divergent"
    want, qe = _h2_int(ch, 10.0, 500.0)
    _close(N.band_integral(ch, 10.0, 500.0).value_hz, want, qe + REL * want)
    bn = N.chain_noise_bandwidth(ch)
    assert math.isinf(bn.one_sided_hz) and math.isinf(bn.two_sided_hz) and "not strictly proper" in bn.reason
    _close(bn.h2_max, 4.0, 4.0 * 2e-6)                            # sup = G^2 |H_HP(inf)|^2 = 4 (Butterworth)
    assert bn.h2_max_upper >= 4.0 * (1 - 1e-12)


# ============================================================================ T05 limiting case H = 1 over a band
REAL_BANDS = [(0.0, 100.0), (150.0, 450.0), (0.0, 3000.0), (700.0, 2500.0), (1790.0, 2210.0)]


def test_t05_unity_chain_reproduces_stage5_band_variances_real():
    src = N.mixer_noise_source(MULT, CW_S, R_RF, NOISE)
    ref = mn.mixer_noise_real(MULT, CW_S, R_RF, NOISE, bands_hz=REAL_BANDS)
    for i, b in enumerate(REAL_BANDS):
        v = N.output_variance(C.IFChain(), src, band_hz=b)
        assert v.complete
        tol = ref.band_error_bound_v2[i] + 1e-13 * ref.band_variance_v2[i]
        _close(v.total_variance_v2, ref.band_variance_v2[i], tol)
        conv = sum(v.variance_v2[j] for j, n in enumerate(v.names) if "converted" in n)
        _close(conv, ref.band_converted_variance_v2[i], tol)


def test_t05b_unity_chains_reproduce_stage5_band_statistics_iq():
    src = N.mixer_noise_source(MULT, CW_S, R_RF, NOISE, iq=IMB)
    ref = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, NOISE, bands_hz=REAL_BANDS)
    for i, b in enumerate(REAL_BANDS):
        c = N.iq_output_covariance(C.IFChain(), C.IFChain(), src, band_hz=b)
        assert c.complete and c.identical_chains
        _close(c.total_variance_i_v2, ref.band_variance_i_v2[i], ref.band_error_bound_i_v2[i] + 1e-13 * ref.band_variance_i_v2[i])
        _close(c.total_variance_q_v2, ref.band_variance_q_v2[i], ref.band_error_bound_q_v2[i] + 1e-13 * ref.band_variance_q_v2[i])
        _close(c.total_covariance_v2, ref.band_covariance_iq_v2[i],
               ref.band_covariance_error_bound_v2[i] + 1e-13 * abs(ref.band_covariance_iq_v2[i]))
        assert c.matrix_v2[0, 1] == c.matrix_v2[1, 0] == c.total_covariance_v2


def test_t05c_one_sided_white_band_variance_is_e2_times_width():
    """Side convention (D-6): a one-sided density e^2 over [0, B] through H = 1 has variance e^2 B (not B/2, not 2B)."""
    src = N.declared_source([(0.0, 500.0, 3.0e-12)], outside="zero")
    v = N.output_variance(C.IFChain(), src, band_hz=(0.0, 1.0e6))
    _close(v.total_variance_v2, 3.0e-12 * 500.0, 1e-15 * 1.5e-9)


# ============================================================================ T06 amplifier e_n through G_v x LPF
def test_t06_amplifier_noise_alone_sigma2_is_en2_gv2_bn_h0():
    lpf = F.design("butterworth", 3, 3.0e3)
    hpf = F.design("butterworth", 2, 300.0, kind="highpass")
    en, gv = 5.0e-9, 20.0
    ch = C.IFChain(hpf=hpf, gain_v=gv, lpf=lpf, e_n_v_per_sqrt_hz=en)
    h0 = abs(_H(C.IFChain(lpf=lpf), [0.0])[0])
    want = en ** 2 * gv ** 2 * _bn_butter(3.0e3, 3) * h0 ** 2
    v = N.output_variance(ch, N.amplifier_source(ch))
    _close(v.variance_v2[0], want, 1e-10 * want)
    assert v.source_planes == ("amplifier_input",)
    # the HPF is NOT in the amplifier path (R6.0-15): through the full mixer-plane path the value differs by >1 %
    full = en ** 2 * _lyap_oracle(ch, "mixer")
    assert abs(full - want) > 0.01 * want
    # a path without a low-pass section after the amplifier is refused (white over [0, inf))
    with pytest.raises(ValueError, match="not strictly proper"):
        N.output_variance(C.IFChain(hpf=hpf, gain_v=gv, e_n_v_per_sqrt_hz=en),
                          N.amplifier_source(C.IFChain(hpf=hpf, gain_v=gv, e_n_v_per_sqrt_hz=en)))
    # with an observation band the white input is finite: e^2 integral_band |G H|^2
    w2, qe = _h2_int(C.IFChain(hpf=hpf, gain_v=gv), 0.0, 1.0e4, "amplifier_input")
    vb = N.output_variance(C.IFChain(hpf=hpf, gain_v=gv, e_n_v_per_sqrt_hz=en),
                           N.amplifier_source(C.IFChain(hpf=hpf, gain_v=gv, e_n_v_per_sqrt_hz=en)),
                           band_hz=(0.0, 1.0e4))
    _close(vb.total_variance_v2, en ** 2 * w2, en ** 2 * (qe + REL * w2))


# ============================================================================ T07 I/Q correlation preserved
@pytest.mark.parametrize("chain", [BP, BP3, C.IFChain(lpf=CH4)])
def test_t07_identical_chains_preserve_the_55_correlation(chain):
    src = N.mixer_noise_source(MULT, CW_S, R_RF, CONV_ONLY, iq=IMB)
    ref = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, CONV_ONLY, bands_hz=[(0.0, 2500.0)])
    rho55 = float(ref.band_correlation_iq[0])
    _close(rho55, -math.sin(0.07), 1e-12)                          # closed form of 5.5 (7.2)-(7.4)
    c = N.iq_output_covariance(chain, chain, src)
    assert c.identical_chains and c.complete
    _close(c.total_correlation, rho55, 1e-11)
    # filtered variances: I' = 2 integral |H|^2 S_II with the 5.5 two-sided levels (quad oracle, piecewise)
    vI, eI = 0.0, 0.0
    for a, b, lvl in [(0.0, 200.0, 2.0 * G_MIX ** 2 * S0), (1800.0, 2200.0, G_MIX ** 2 * S0)]:
        x, e = _h2_int(chain, a, b)
        vI += lvl * x
        eI += lvl * e
    _close(c.total_variance_i_v2, vI, eI + REL * vI)
    _close(c.total_variance_q_v2, 1.04 ** 2 * vI, 1.04 ** 2 * (eI + REL * vI))


def _gl_cov(ci, cq, a, b, n, panels=32):
    """Composite Gauss-Legendre of 2 Re(H_I H_Q* S_IQ) on [a, b] (Hz), S_IQ from 5.5 at the nodes (CONV_ONLY)."""
    x, w = np.polynomial.legendre.leggauss(n)
    e = np.linspace(a, b, panels + 1)
    c0, h = 0.5 * (e[:-1] + e[1:]), 0.5 * np.diff(e)
    f = (c0[:, None] + h[:, None] * x[None, :]).ravel()
    s = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, CONV_ONLY, frequencies_hz=f).s_iq_v2_hz
    z = (2.0 * _H(ci, f) * np.conj(_H(cq, f)) * s).real.reshape(panels, n)
    return float(np.sum(h * (z @ w)))


def test_t07b_mismatched_chains_covariance_matches_quad_with_55_cross_spectrum():
    ci = C.IFChain(lpf=LP4)
    cq = C.IFChain(lpf=F.design("butterworth", 4, 1.1e3))
    src = N.mixer_noise_source(MULT, CW_S, R_RF, CONV_ONLY, iq=IMB)
    c = N.iq_output_covariance(ci, cq, src)
    assert not c.identical_chains
    want, err = 0.0, 0.0
    for a, b in [(0.0, 200.0), (1800.0, 2200.0)]:                # the pieces where 5.5 S_IQ is nonzero
        v20, v12 = _gl_cov(ci, cq, a, b, 20), _gl_cov(ci, cq, a, b, 12)
        want += v20
        err += abs(v20 - v12)                                     # oracle error: 20- vs 12-node difference
    _close(c.total_covariance_v2, want, err + REL * abs(want) + 1e-30)
    assert c.matrix_v2.shape == (2, 2) and abs(c.total_correlation) < 1.0


def test_t07c_mismatched_chains_deep_stopband_sum_region_covariance():
    """Sum region (1.8-2.2 kHz) far above 100 / 120 Hz corners: 5.5 S_IQ is complex there, and the float partial-fraction
    cross integral cancels; the covariance must still match the oracle (quadrature path, conj(H_Q) phase)."""
    ci = C.IFChain(lpf=F.design("butterworth", 4, 100.0))
    cq = C.IFChain(lpf=F.design("butterworth", 4, 120.0))
    src = N.mixer_noise_source(MULT, CW_S, R_RF, CONV_ONLY, iq=IMB)
    s = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, CONV_ONLY, frequencies_hz=[2000.0]).s_iq_v2_hz[0]
    assert abs(s.imag) > abs(s.real) > 0.0                           # the phase of S_IQ matters in this region
    v20, v12 = _gl_cov(ci, cq, 1800.0, 2200.0, 20), _gl_cov(ci, cq, 1800.0, 2200.0, 12)
    for m in ("auto", "quadrature"):
        c = N.iq_output_covariance(ci, cq, src, band_hz=(1800.0, 2200.0), method=m)
        assert c.complete and not c.identical_chains
        _close(c.total_covariance_v2, v20, abs(v20 - v12) + REL * abs(v20))


# ============================================================================ T08 filtered cross-spectrum
def test_t08_filtered_iq_spectral_matrix_two_sided():
    ci = BP
    cq = C.IFChain(hpf=HP2, gain_v=9.0, lpf=F.design("butterworth", 4, 1.2e3))
    src = N.mixer_noise_source(MULT, CW_S, R_RF, NOISE, iq=IMB)
    f = np.array([-2100.0, -150.0, -10.0, 10.0, 150.0, 1900.0, 2100.0, 2500.0])
    r = N.iq_output_spectra(ci, cq, src, f)
    ref = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, NOISE, frequencies_hz=f)
    hi, hq = _H(ci, f), _H(cq, f)
    for got, want in ((r.s_ii_v2_hz, np.abs(hi) ** 2 * ref.s_ii_v2_hz), (r.s_qq_v2_hz, np.abs(hq) ** 2 * ref.s_qq_v2_hz),
                      (r.s_iq_v2_hz, hi * np.conj(hq) * ref.s_iq_v2_hz)):
        assert np.allclose(got, want, rtol=1e-11, atol=0.0)
    # Hermitian symmetry S_IQ,out(-f) = conj S_IQ,out(f)
    rp = N.iq_output_spectra(ci, cq, src, [150.0])
    rn = N.iq_output_spectra(ci, cq, src, [-150.0])
    assert np.allclose(rn.s_iq_v2_hz, np.conj(rp.s_iq_v2_hz), rtol=1e-14, atol=0.0)
    assert "two-sided" in r.sides


# ============================================================================ T09 truncated input (R6.0-12)
def test_t09_truncated_input_refused_or_labelled():
    ch = C.IFChain(lpf=LP4)
    nz = mn.MixerNoiseConfig(additive_density_v2_hz=E2, additive_band_hz=500.0)   # f_add below f_c = 1 kHz
    src = N.mixer_noise_source(MULT, CW_S, R_RF, nz)
    with pytest.raises(ValueError, match="UNDEFINED"):
        N.output_variance(ch, src)
    v = N.output_variance(ch, src, truncation="label")
    row = v.names.index("mixer:additive")
    assert v.status[row] == "truncated-input" and not v.complete and "truncated-input" in v.total_note
    tail, et = _h2_int(ch, 500.0, math.inf)
    tot, eT = _h2_int(ch, 0.0, math.inf)
    _close(v.truncation_fraction[row], tail / tot, 1e-8 * tail / tot)
    inside, ei = _h2_int(ch, 0.0, 500.0)
    _close(v.variance_v2[row], E2 * inside, E2 * (ei + REL * inside))
    # declared band far above the corner: undefined share below eps -> ignored and REPORTED, never silent
    nz2 = mn.MixerNoiseConfig(additive_density_v2_hz=E2, additive_band_hz=1.0e6)
    v2 = N.output_variance(ch, N.mixer_noise_source(MULT, CW_S, R_RF, nz2))
    row2 = v2.names.index("mixer:additive")
    assert v2.status[row2] == "complete (undefined share <= eps ignored)"
    assert 0.0 < v2.truncation_fraction[row2] <= 1e-6
    w, ew = _h2_int(ch, 0.0, 1.0e6)
    _close(v2.variance_v2[row2], E2 * w, E2 * (ew + REL * w))
    # declared source, undefined outside its bands
    d = N.declared_source([(0.0, 800.0, 1e-16)], outside="undefined")
    with pytest.raises(ValueError, match="refused"):
        N.output_variance(ch, d)
    assert N.output_variance(ch, d, eps=0.5).status[0] == "complete (undefined share <= eps ignored)"


# ============================================================================ T10 swept LO: NOT EVALUATED
def test_t10_swept_lo_converted_noise_stays_not_evaluated():
    src = N.mixer_noise_source(MULT, SAW_S, R_RF, NOISE)
    assert not src.evaluated["converted_difference"] and not src.evaluated["converted_sum"]
    assert "NOT EVALUATED" in src.reasons["converted_difference"]
    v = N.output_variance(BP, src, truncation="label")
    conv = [i for i, n in enumerate(v.names) if "converted" in n]
    assert all(math.isnan(v.variance_v2[i]) and v.status[i].startswith("NOT EVALUATED") for i in conv)
    assert math.isnan(v.total_variance_v2) and not v.complete and "NOT EVALUATED" in v.total_note
    add = v.variance_v2[v.names.index("mixer:additive")]
    _close(v.evaluated_variance_v2, add, 1e-15 * add)               # evaluated rows only (additive), labelled
    assert any("6.4c" in s for s in v.excluded_sources)
    with pytest.raises(ValueError, match="CW LO only"):
        N.wss_deviation_bound(BP, src)
    isrc = N.mixer_noise_source(MULT, SAW_S, R_RF, NOISE, iq=IMB)
    c = N.iq_output_covariance(BP, BP, isrc, truncation="label")
    assert math.isnan(c.total_variance_i_v2) and math.isnan(c.total_correlation)
    assert c.status[0].startswith("NOT EVALUATED") and not c.complete
    psd = N.output_psd(BP, src, [100.0])
    assert np.isnan(psd.output_psd_v2_hz[0]) and psd.evaluated_components == ("additive", "rf_feedthrough_unmodelled")


# ============================================================================ T11 WSS deviation bound (CW)
def test_t11_wss_deviation_bound_against_analytic_cyclic_amplitude():
    ch = C.IFChain(lpf=F.design("butterworth", 2, 1.2e3))
    f0 = CW_S.f0
    src = N.mixer_noise_source(MULT, CW_S, R_RF, CONV_ONLY)
    r = N.wss_deviation_bound(ch, src)
    assert r.condition_met and r.half_band_hz == 200.0

    def part(v, k):
        z = _H(ch, f0 + v)[0] * _H(ch, f0 - v)[0]
        return z.real if k == 0 else z.imag

    re_, e1 = integrate.quad(part, FA, FB, args=(0,), epsabs=0.0, epsrel=1e-12)
    im_, e2 = integrate.quad(part, FA, FB, args=(1,), epsabs=0.0, epsrel=1e-12)
    M = 2.0 * G_MIX ** 2 * S0 * math.hypot(re_, im_)               # max_t |var_inst(t) - var_avg| (analytic)
    sd2, ed = _h2_int(ch, 0.0, f0 - FA)
    ss2, es = _h2_int(ch, f0 + FA, f0 + FB)
    sd2 *= 2.0 * G_MIX ** 2 * S0
    ss2 *= G_MIX ** 2 * S0
    lhs = 2.0 * math.sqrt(sd2 * ss2) + ss2                          # R6.0-13 bound from test-side integrals
    assert M <= 2.0 * math.sqrt(sd2 * ss2) * (1 + 1e-9)              # the Cauchy-Schwarz step itself
    assert M <= r.deviation_bound_v2 and M <= r.deviation_bound_certified_v2
    assert r.deviation_bound_v2 >= lhs * (1 - 1e-8)
    assert r.deviation_bound_v2 <= lhs * 1.05                        # not vacuous (sigma_s upper within 5 %)
    assert r.sigma_s_out_upper_v ** 2 >= ss2 * (1 - 1e-12)
    _close(r.sigma_s_out_v ** 2, ss2, G_MIX ** 2 * S0 * es + REL * ss2)
    mean, em = _quad(lambda f: float(np.abs(_H(ch, f)[0]) ** 2), f0 - FB, f0 - FA, ())
    m2, em2 = _quad(lambda f: float(np.abs(_H(ch, f)[0]) ** 2), f0 + FA, f0 + FB, ())
    avg = G_MIX ** 2 * S0 * (mean + m2)                              # two-sided mean of the cyclostationary output
    _close(r.time_averaged_converted_variance_v2, avg, G_MIX ** 2 * S0 * (em + em2) + REL * avg)
    with pytest.raises(ValueError, match="WSS condition"):
        wide = mn.MixerNoiseConfig(rf_noise=mn.RFNoiseSpectrum(N0, 100.0, 2500.0, R_RF))
        N.wss_deviation_bound(ch, N.mixer_noise_source(MULT, CW_S, R_RF, wide))


# ============================================================================ T12 output PSD
def test_t12_output_psd_is_h2_times_55_components():
    src = N.mixer_noise_source(MULT, CW_S, R_RF, NOISE)
    f = np.array([0.0, 37.0, 150.0, 650.0, 1500.0, 1999.0, 2400.0, 2999.0, 3500.0])
    r = N.output_psd(BP3, src, f)
    ref = mn.mixer_noise_real(MULT, CW_S, R_RF, NOISE, frequencies_hz=f)
    h2 = np.abs(_H(BP3, f)) ** 2
    assert np.allclose(r.h2, h2, rtol=1e-11, atol=1e-300)
    for comp, fld in (("converted_difference", "converted_difference_psd_v2_hz"),
                      ("converted_sum", "converted_sum_psd_v2_hz"), ("additive", "additive_psd_v2_hz")):
        want = h2 * getattr(ref, fld)
        got = r.components[comp]
        assert np.array_equal(np.isnan(got), np.isnan(want))
        assert np.allclose(got[~np.isnan(got)], want[~np.isnan(want)], rtol=1e-11, atol=1e-300)
    assert np.isnan(r.output_psd_v2_hz[-1]) and r.source_plane == "mixer"     # beyond f_add: undefined
    a = N.output_psd(BP3, N.amplifier_source(BP3), [500.0])
    _close(a.output_psd_v2_hz[0], 1e-16 * abs(_H(BP3, [500.0], "amplifier_input")[0]) ** 2,
           1e-11 * 1e-16 * abs(_H(BP3, [500.0], "amplifier_input")[0]) ** 2)
    with pytest.raises(ValueError):
        N.output_psd(BP3, src, [-1.0])


# ============================================================================ T13 band-pass B_n with reliable maximum
@pytest.mark.parametrize("chain", [BP, BP3, C.IFChain(lpf=CH4)])
def test_t13_cascade_noise_bandwidth_with_certified_maximum(chain):
    z, p, k = _zpk(chain)
    lf = lambda u: -float(np.abs(signal.freqs_zpk(z, p, k, worN=[math.exp(u)])[1][0]) ** 2)
    u = np.linspace(math.log(TWO_PI * 1e-2), math.log(TWO_PI * 1e6), 200001)
    hh = np.abs(signal.freqs_zpk(z, p, k, worN=np.exp(u))[1]) ** 2
    i = int(np.argmax(hh))
    res = optimize.minimize_scalar(lf, bounds=(u[max(i - 1, 0)], u[min(i + 1, u.size - 1)]), method="bounded",
                                   options={"xatol": 1e-13})
    mtest = max(float(hh[i]), -res.fun)
    integral = _lyap_oracle(chain)
    r = N.chain_noise_bandwidth(chain)
    assert r.max_converged
    assert r.h2_max_upper >= mtest * (1 - 1e-13)                    # certified upper encloses the oracle maximum
    _close(r.h2_max, mtest, 1e-9 * mtest)
    _close(r.one_sided_hz, integral / mtest, 1e-8 * integral / mtest)
    assert r.two_sided_hz == 2.0 * r.one_sided_hz
    assert r.one_sided_bracket_hz[0] <= r.one_sided_hz <= r.one_sided_bracket_hz[1]
    assert r.one_sided_bracket_hz[1] / r.one_sided_bracket_hz[0] - 1.0 <= 2e-8


def test_t13b_chebyshev_maximum_off_dc_closed_form():
    r = N.chain_noise_bandwidth(C.IFChain(lpf=CH4))
    eps2 = 10.0 ** 0.1 - 1.0                                          # 1 dB ripple
    _close(r.h2_max, 1.0, 1e-12)                                      # ripple peaks |H|^2 = 1
    x = r.f_at_max_hz / 2.0e3
    assert min(abs(x - math.cos(math.pi / 8)), abs(x - math.cos(3 * math.pi / 8))) < 1e-4
    _close(r.h_dc ** 2, 1.0 / (1.0 + eps2), 1e-12)
    _close(r.alt_dc_ref_hz, r.integral_hz * (1.0 + eps2), 1e-9 * r.alt_dc_ref_hz)
    assert math.isnan(r.closed_form_hz)


# ============================================================================ T14 Stage5Result path
def test_t14_stage5_result_source_equals_block_source():
    cfg4 = TL._cfg(CW_S, [TL.TS(1.0)])
    for iqc in (None, IMB):
        c5 = s5.Stage5Config(cfg4, MULT, iq=iqc, noise=NOISE, noise_frequencies_hz=(10.0, 150.0, 2100.0),
                             noise_bands_hz=((0.0, 100.0), (1800.0, 2200.0)))
        r = s5.simulate(c5, np.linspace(0.0251, 0.0374, 4))
        a = N.stage5_noise_source(r)
        b = N.mixer_noise_source(MULT, CW_S, r.rf_impedance_ohm, NOISE, iq=iqc)
        assert type(a) is type(b) and np.array_equal(a.edges_hz, b.edges_hz)
        fields_ = ("levels_v2_hz",) if iqc is None else ("s_ii_v2_hz", "s_qq_v2_hz", "s_iq_v2_hz")
        for fld in fields_:
            for c in a.components:
                assert np.array_equal(getattr(a, fld)[c], getattr(b, fld)[c], equal_nan=True)
    with pytest.raises(ValueError, match="no noise block"):
        N.stage5_noise_source(s5.simulate(s5.Stage5Config(cfg4, MULT), np.array([0.0251])))
    # review R6.4a-07: with no noise frequencies / bands (both default to ()) the array comparison is vacuous; a noise
    # block built with a DIFFERENT mixer (LO amplitude 1 V instead of 0.5 V, EXAMPLE) must still be detected
    for iqc in (None, IMB):
        r = s5.simulate(s5.Stage5Config(cfg4, MULT, iq=iqc, noise=NOISE), np.array([0.0251]))
        assert N.stage5_noise_source(r).edges_hz.size > 2                  # consistent result: accepted
        mx2 = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=1.0)
        other = (mn.mixer_noise_real(mx2, CW_S, r.rf_impedance_ohm, NOISE) if iqc is None
                 else mn.mixer_noise_iq(mx2, iqc, CW_S, r.rf_impedance_ohm, NOISE))
        assert other.voltage_conversion != r.noise.voltage_conversion
        with pytest.raises(ValueError, match="reconstruction mismatch"):
            N.stage5_noise_source(dataclasses.replace(r, noise=other))


# ============================================================================ T15 sources, totals, refusals, labels
def test_t15_total_is_sum_of_independent_sources_with_planes():
    mixs = N.mixer_noise_source(MULT, CW_S, R_RF, CONV_ONLY)
    amp = N.amplifier_source(BP)
    v = N.output_variance(BP, (mixs, amp))
    assert v.complete and v.source_planes[-1] == "amplifier_input" and v.source_planes[0] == "mixer"
    _close(v.total_variance_v2, float(np.sum(v.variance_v2)), 1e-15 * v.total_variance_v2)
    want_amp = 9e-18 * _lyap_oracle(BP, "amplifier_input")
    _close(v.variance_v2[-1], want_amp, 1e-8 * want_amp)
    assert "independent" in v.independence and "PROJECT ASSUMPTION" in v.independence


def test_t15b_declared_piecewise_source_matches_quad():
    d = N.declared_source([(0.0, 300.0, 2e-16), (300.0, 900.0, 5e-17), (1000.0, 1500.0, 1e-17)], outside="zero")
    v = N.output_variance(BP3, d)
    want, err = 0.0, 0.0
    for a, b, lv in [(0.0, 300.0, 2e-16), (300.0, 900.0, 5e-17), (1000.0, 1500.0, 1e-17)]:
        x, e = _h2_int(BP3, a, b)
        want += lv * x
        err += lv * e
    _close(v.total_variance_v2, want, err + REL * want)
    with pytest.raises(ValueError, match="overlap"):
        N.declared_source([(0.0, 300.0, 1e-16), (200.0, 400.0, 1e-16)])


def test_t16_labels_kinds_excluded_sources_read_only_and_refusals():
    src = N.mixer_noise_source(MULT, CW_S, R_RF, NOISE)
    isrc = N.mixer_noise_source(MULT, CW_S, R_RF, NOISE, iq=IMB)
    results = [N.band_integral(BP, 0.0, 10.0), N.chain_noise_bandwidth(BP), src, isrc, N.output_psd(BP, src, [1.0]),
               N.output_variance(BP, src, truncation="label"), N.wss_deviation_bound(BP, src),
               N.iq_output_spectra(BP, BP, isrc, [1.0]), N.iq_output_covariance(BP, BP, isrc, truncation="label")]
    # review R6.4a-04: every non-metadata field (numeric value, array, indicator, parameter) has a kind and a unit;
    # the skipped names are free-text / name / structure fields (listed HERE, not read from the module)
    meta = {"units", "kinds", "conventions", "label", "scope", "validity_note", "excluded_sources", "sides", "name",
            "kind", "plane", "source_name", "source_plane", "output_plane", "provenance", "waveform_kind", "statement",
            "reasons", "components", "evaluated_components", "independence", "total_note", "method",
            "integral_method", "error_kind", "reason", "closed_form_name", "names", "methods", "source_planes",
            "included_sources", "not_included", "hypotheses"}
    vocab = {"coordinate", "time_averaged", "deterministic_transfer", "deterministic_value", "estimate", "parameter",
             "bound", "indicator"}
    for r in results:
        assert r.label == "SYNTHETIC" and r.excluded_sources == N.EXCLUDED_SOURCES
        assert r.units and r.kinds and r.conventions and r.scope and "1/f" in r.validity_note
        assert "respiration" in r.validity_note and "Gaussianity" in r.validity_note
        # review R6.4a-05: steady-state hypothesis and the warm-up of a 'rest' start (D-9) stated on every result
        assert "STEADY-STATE" in r.validity_note and "warm-up" in r.validity_note and "D-9" in r.validity_note
        assert "steady_state" in r.conventions
        assert "side" in r.sides
        for f in dataclasses.fields(r):
            x = getattr(r, f.name)
            if f.name not in meta:
                assert f.name in r.kinds and f.name in r.units, (type(r).__name__, f.name)
                assert r.kinds[f.name] in vocab, (f.name, r.kinds[f.name])
            if isinstance(x, np.ndarray):
                with pytest.raises(ValueError):
                    x[...] = 0
    # computed values are not 'parameter'; a bound formula fed with an ESTIMATED input is an 'estimate'
    assert N.KINDS["one_sided_hz"] == N.KINDS["two_sided_hz"] == "deterministic_value"
    assert N.KINDS["deviation_bound_v2"] == "estimate" and N.KINDS["deviation_bound_certified_v2"] == "bound"
    assert N.KINDS["one_sided_bracket_hz"] == "estimate" and N.KINDS["h2_max_upper"] == "bound"
    # the exclusions required by the brief, written HERE (not read back from the module constant)
    joined = " | ".join(N.EXCLUDED_SOURCES)
    for item in ("phase noise", "L5-09", "1/f", "D-4", "swept LO", "6.4c", "OQ-5.5-1", "nonlinearity"):
        assert item in joined, item
    assert set(N.KINDS.values()) <= {"coordinate", "time_averaged", "deterministic_transfer", "deterministic_value",
                                      "estimate", "parameter", "bound", "indicator"}
    with pytest.raises(ValueError):
        N.band_integral(BP, 10.0, 5.0)
    with pytest.raises(ValueError):
        N.band_integral(BP, 0.0, 1.0, method="simpson")
    with pytest.raises(ValueError):
        N.band_integral(BP, 0.0, 1.0, rtol=0.0)
    with pytest.raises(ValueError):
        N.output_variance(BP, isrc)
    with pytest.raises(ValueError):
        N.output_variance(BP, src, truncation="ignore")
    with pytest.raises(ValueError):
        N.output_variance(BP, (src, src))
    with pytest.raises(ValueError):
        N.band_integral("not a chain", 0.0, 1.0)
    with pytest.raises(ValueError):
        N.band_integral(BP, 0.0, 1.0, plane="antenna")


# ============================================================================ T17 certified zero-order factor bound
@pytest.mark.parametrize("chain", [C.IFChain(lpf=CH4), C.IFChain(lpf=F.design("chebyshev1", 6, 2.0e3, ripple_db=3.0)),
                                   BP3])
def test_t17_zero_order_bound_encloses_resonance_peaks(chain):
    """Notes E6 (CERTIFIED): on [wa, wb] the per-factor bound must exceed sup ln|H|^2, also when the interval contains a
    resonance nu = Im p (distance to the pole then zero). Oracle: dense freqs_zpk grid (a lower estimate of the sup)."""
    z, p, k = _zpk(chain)
    path = N._Path(chain, "mixer")
    for q in p[p.imag > 0.0]:
        sig, nu = abs(q.real), q.imag
        for r in (0.5, 1.0, 2.0):
            wa, wb = max(nu - r * sig, 1e-9), nu + r * sig
            grid = np.linspace(wa, wb, 20001)
            top = float(np.max(np.log(np.abs(signal.freqs_zpk(z, p, k, worN=grid)[1]) ** 2)))
            ub = float(N._u0_bound(path, np.array([wa]), np.array([wb]))[0][0])
            assert ub >= top - 1e-9, (nu / TWO_PI, r, ub, top)


# ============================================================================ T18 RF-noise feedthrough (review R6.4a-03 a)
FEED_BANDS = [(0.0, 100.0), (150.0, 450.0), (0.0, 500.0), (1250.0, 1750.0)]       # outside [FA, FB]: 5.5 defined


def test_t18_feedthrough_pieces_reproduce_55_outside_and_refuse_inside_real():
    src = N.mixer_noise_source(MULT, CW_S, R_RF, FEED)
    e = np.asarray(src.edges_hz)
    assert FA in e and FB in e                                       # the 5.5 record 5.3 refusal band is a piece edge
    mids = 0.5 * (e[:-2] + e[1:-1])
    feed = np.asarray(src.levels_v2_hz["rf_feedthrough_unmodelled"])
    assert np.array_equal(np.isnan(feed[:-1]), (mids >= FA) & (mids <= FB))   # UNDEFINED exactly on [FA, FB]
    assert np.all(feed[~np.isnan(feed)] == 0.0)
    ref = mn.mixer_noise_real(MULT, CW_S, R_RF, FEED, bands_hz=FEED_BANDS + [(700.0, 900.0)])
    for i, b in enumerate(FEED_BANDS):                               # H = 1 below / above the refused band = 5.5
        assert ref.band_defined[i]
        v = N.output_variance(C.IFChain(), src, band_hz=b)
        assert v.complete and all(s == "complete" for s in v.status)
        _close(v.total_variance_v2, ref.band_variance_v2[i], ref.band_error_bound_v2[i] + 1e-13 * ref.band_variance_v2[i])
    assert not ref.band_defined[-1]                                  # 5.5 refuses a band overlapping [FA, FB]
    with pytest.raises(ValueError, match="UNDEFINED"):
        N.output_variance(C.IFChain(), src, band_hz=(700.0, 900.0))
    v = N.output_variance(C.IFChain(), src, band_hz=(700.0, 900.0), truncation="label")
    row = v.names.index("mixer:rf_feedthrough_unmodelled")
    assert v.status[row] == "truncated-input" and not v.complete
    _close(v.truncation_fraction[row], 100.0 / 200.0, 1e-14)        # H = 1: |[800, 900]| / |[700, 900]|
    _close(v.total_variance_v2, E2 * 200.0, 1e-13 * E2 * 200.0)      # the defined rows: additive only on [700, 900]


def test_t18b_feedthrough_pieces_reproduce_55_outside_and_refuse_inside_iq():
    src = N.mixer_noise_source(MULT, CW_S, R_RF, FEED, iq=IMB)
    ref = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, FEED, bands_hz=FEED_BANDS)
    for i, b in enumerate(FEED_BANDS):
        c = N.iq_output_covariance(C.IFChain(), C.IFChain(), src, band_hz=b)
        assert c.complete
        _close(c.total_variance_i_v2, ref.band_variance_i_v2[i], ref.band_error_bound_i_v2[i] + 1e-13 * ref.band_variance_i_v2[i])
        _close(c.total_variance_q_v2, ref.band_variance_q_v2[i], ref.band_error_bound_q_v2[i] + 1e-13 * ref.band_variance_q_v2[i])
        _close(c.total_covariance_v2, ref.band_covariance_iq_v2[i],
               ref.band_covariance_error_bound_v2[i] + 1e-13 * abs(ref.band_covariance_iq_v2[i]))
    with pytest.raises(ValueError, match="UNDEFINED"):
        N.iq_output_covariance(C.IFChain(), C.IFChain(), src, band_hz=(700.0, 900.0))
    c = N.iq_output_covariance(C.IFChain(), C.IFChain(), src, band_hz=(700.0, 900.0), truncation="label")
    row = c.names.index("mixer:rf_feedthrough_unmodelled")
    assert c.status[row] == "truncated-input" and not c.complete
    _close(c.truncation_fraction[row], 0.5, 1e-14)


def test_t18c_infinite_reference_integral_never_makes_an_undefined_piece_negligible():
    """Fixer finding F-01: a path that is not strictly proper has an infinite integral of |H|^2 over [0, inf); the
    finite feedthrough piece [FA, FB] (|H| ~ G there) has share und / inf = 0 numerically but is NOT negligible: it
    must be refused (or labelled), never 'ignored'."""
    hp = C.IFChain(hpf=HP2, gain_v=2.0)
    src = N.mixer_noise_source(MULT, CW_S, R_RF, FEED_CONV)
    with pytest.raises(ValueError, match="infinite"):
        N.output_variance(hp, src)
    v = N.output_variance(hp, src, truncation="label")
    row = v.names.index("mixer:rf_feedthrough_unmodelled")
    assert v.status[row] == "truncated-input" and v.truncation_fraction[row] == 1.0
    w, qe = _h2_int(hp, FA, FB)
    assert w > 0.9 * 4.0 * (FB - FA)                                # the refused piece passes at about G^2
    with pytest.raises(ValueError, match="feedthrough"):
        N.wss_deviation_bound(hp, src)


# ============================================================================ T19 WSS bound vs feedthrough (review R6.4a-01)
def test_t19_wss_bound_refuses_or_reports_a_declared_feedthrough():
    src = N.mixer_noise_source(MULT, CW_S, R_RF, FEED_CONV)
    lp2 = C.IFChain(lpf=F.design("butterworth", 2, 1.2e3))
    w, qe = _h2_int(lp2, FA, FB)
    share = w / _lyap_oracle(lp2)
    assert share > 1e-6                                              # oracle: the feedthrough band is not negligible
    with pytest.raises(ValueError, match="R6.0-13"):
        N.wss_deviation_bound(lp2, src)
    with pytest.raises(ValueError, match="5.3"):
        N.wss_deviation_bound(lp2, src)
    ok = N.wss_deviation_bound(lp2, src, eps=0.5)                    # caller accepts a share up to 0.5: reported
    assert ok.feedthrough_declared and ok.eps == 0.5
    _close(ok.feedthrough_share, share, qe / _lyap_oracle(lp2) + 1e-8 * share)
    lp4 = C.IFChain(lpf=F.design("butterworth", 4, 100.0))
    w4, qe4 = _h2_int(lp4, FA, FB)
    share4 = w4 / _lyap_oracle(lp4)
    assert 0.0 < share4 <= 1e-6                                      # oracle: below the default eps
    r = N.wss_deviation_bound(lp4, src)
    assert r.feedthrough_declared
    _close(r.feedthrough_share, share4, qe4 / _lyap_oracle(lp4) + 1e-8 * share4)
    for txt in (r.statement, r.hypotheses):
        assert "feedthrough" in txt and "CONDITIONAL" in txt and "NOT included" in txt
    clean = N.wss_deviation_bound(lp4, N.mixer_noise_source(MULT, CW_S, R_RF, CONV_ONLY))
    assert not clean.feedthrough_declared and clean.feedthrough_share == 0.0
    assert "no RF-noise feedthrough" in clean.hypotheses and "no RF-noise feedthrough" in clean.statement
    # same converted noise, different piece partition (FA, FB extra edges): both integrals meet the rtol 1e-9 target
    _close(r.deviation_bound_v2, clean.deviation_bound_v2, 2.0 * REL * clean.deviation_bound_v2)


# ============================================================================ T20 I/Q refusal and status (review R6.4a-03 b)
def test_t20_iq_default_refusal_worse_branch_status_and_share():
    src = N.mixer_noise_source(MULT, CW_S, R_RF, NOISE, iq=IMB)       # additive UNDEFINED beyond FADD = 3 kHz
    wide, narrow = C.IFChain(lpf=LP4), C.IFChain(lpf=F.design("butterworth", 4, 100.0))
    sh_w = _h2_int(wide, FADD, math.inf)[0] / _lyap_oracle(wide)
    sh_n = _h2_int(narrow, FADD, math.inf)[0] / _lyap_oracle(narrow)
    assert sh_w > 1e-6 >= sh_n > 0.0                                 # oracle: only the wide branch exceeds eps
    for ci, cq, br in ((wide, narrow, "(I)"), (narrow, wide, "(Q)")):
        with pytest.raises(ValueError, match="UNDEFINED") as ex:
            N.iq_output_covariance(ci, cq, src)
        assert br in str(ex.value)
        c = N.iq_output_covariance(ci, cq, src, truncation="label")
        row = c.names.index("mixer:additive")
        assert c.status[row] == "truncated-input" and not c.complete       # the WORSE of the two branch statuses
        _close(c.truncation_fraction[row], sh_w, 1e-7 * sh_w)
        assert "truncated-input" in c.total_note
    c = N.iq_output_covariance(narrow, narrow, src)                   # both branches below eps: ignored, REPORTED
    row = c.names.index("mixer:additive")
    assert c.status[row] == "complete (undefined share <= eps ignored)"
    _close(c.truncation_fraction[row], sh_n, 1e-6 * sh_n)
    with pytest.raises(ValueError, match="UNDEFINED"):
        N.iq_output_covariance(BP, BP, src)


# ============================================================================ T21 I/Q totals: mixer only (review R6.4a-02)
def test_t21_iq_totals_state_that_amplifier_noise_is_not_included():
    src = N.mixer_noise_source(MULT, CW_S, R_RF, CONV_ONLY, iq=IMB)
    quiet = C.IFChain(hpf=HP2, gain_v=10.0, lpf=LP4, e_n_v_per_sqrt_hz=0.0)
    c, c0 = N.iq_output_covariance(BP, BP, src), N.iq_output_covariance(quiet, quiet, src)
    assert c.total_variance_i_v2 == c0.total_variance_i_v2           # e_n does not enter the 5.5 matrix ...
    assert c.included_sources == ("mixer:converted", "mixer:additive", "mixer:rf_feedthrough_unmodelled")
    for txt in (c.not_included, c.total_note):                        # ... and the result says so
        assert "NOT included" in txt and "amplifier" in txt and "e_n" in txt and "DIAGONAL" in txt
    assert "5.5 mixer noise components only" in c.total_note
    # the documented way to add it: per-branch amplifier variance, diagonal only (independent amplifiers)
    amp = N.output_variance(BP, N.amplifier_source(BP)).total_variance_v2
    want = 9e-18 * _lyap_oracle(BP, "amplifier_input")
    _close(amp, want, 1e-8 * want)
    assert amp > 0.1 * c.total_variance_i_v2                         # not negligible in this EXAMPLE


# ============================================================================ T22 I/Q convention, time domain (NOTE R6.4a-08)
@pytest.mark.parametrize("siq", [2.0e-12j, 2.0e-12 + 1.0e-12j])
def test_t22_iq_cross_covariance_convention_time_domain_oracle(siq):
    """Non-spectral oracle: cov(I', Q') = integral R_IQ(tau) g(tau) dtau, R_IQ(tau) = E[I(t + tau) Q(t)] =
    2 Re{s integral_0^B e^{j 2 pi f tau} df} (two-sided S_IQ = s on (0, B), S(-f) = conj S(f)), g(tau) =
    integral h_I(u) h_Q(u + tau) du = k e^{-b tau} (tau >= 0), k e^{a tau} (tau < 0), k = a b / (a + b), for the RC
    impulse responses h_I = a e^{-a t}, h_Q = b e^{-b t}. The opposite convention H_I* H_Q flips the sign of the
    j-part contribution."""
    fa_, fb_, B = 100.0, 150.0, 300.0
    a, b = TWO_PI * fa_, TWO_PI * fb_
    ri, rq = F.design("rc", 1, fa_), F.design("rc", 1, fb_)
    assert abs(complex(ri.poles_rad_s[0]) + a) < 1e-9 * a and abs(complex(rq.poles_rad_s[0]) + b) < 1e-9 * b
    mk = lambda x: N._ro_map({"x": np.array(x)})
    src = N.IQNoiseSource(name="t", kind="test", plane="mixer", edges_hz=np.array([0.0, B, math.inf]),
                          components=("x",), s_ii_v2_hz=mk([1e-12, 0.0]), s_qq_v2_hz=mk([1e-12, 0.0]),
                          s_iq_v2_hz=mk([siq, 0j]), evaluated=N._ro_map({"x": True}), reasons=N._ro_map({"x": ""}),
                          a=1 + 0j, b=0j)
    r = N.iq_output_covariance(C.IFChain(lpf=ri), C.IFChain(lpf=rq), src)

    def R(tau):
        if tau == 0.0:
            return 2.0 * siq.real * B
        w = TWO_PI * tau
        return 2.0 * (siq.real * math.sin(w * B) + siq.imag * (math.cos(w * B) - 1.0)) / w

    k = a * b / (a + b)
    T = 60.0 / min(a, b)                                              # e^-60 tail: below double precision
    v1, e1 = integrate.quad(lambda t: R(t) * k * math.exp(-b * t), 0.0, T, limit=2000, epsabs=0.0, epsrel=1e-11)
    v2, e2 = integrate.quad(lambda t: R(-t) * k * math.exp(-a * t), 0.0, T, limit=2000, epsabs=0.0, epsrel=1e-11)
    _close(r.total_covariance_v2, v1 + v2, e1 + e2 + 1e-10 * abs(v1 + v2))


# ============================================================================ T23 convergence indicator (NOTE R6.4a-06)
def test_t23_non_converged_quadrature_is_exposed_as_an_indicator():
    d = N.declared_source([(0.0, 1.0e4, 1e-16)], outside="zero")
    ok = N.output_variance(BP3, d, method="quadrature")
    assert ok.all_converged and bool(ok.converged[0]) and "NOT CONVERGED" not in ok.total_note
    bad = N.output_variance(BP3, d, method="quadrature", rtol=1e-16)  # unreachable target: interval cap is hit
    assert not bad.all_converged and not bool(bad.converged[0])
    assert "NOT CONVERGED" in bad.total_note and "not converged" in bad.methods[0]
    want, qe = _h2_int(BP3, 0.0, 1.0e4)
    _close(bad.variance_v2[0], 1e-16 * want, 1e-16 * (qe + REL * want))   # the value itself is still accurate
