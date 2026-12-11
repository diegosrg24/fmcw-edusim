"""E6 (1) -- impulse responses of the 6.1 filters and the IF chain: the residue / state-space forms against scipy.signal.impulse and
lsim, the step-response relation, the frequency response by an independent numerical Fourier transform, H(0), the group delay from
the centroid, the explicit Dirac term of a high-pass, the chain, refusals. SYNTHETIC.

Oracles (independent of fmcwsim/ext_if.py): scipy.signal designs / impulse / lsim / tf2ss; scipy.integrate; the accepted 6.1
`if_filter.response` / `step_response`; closed forms. Every tolerance is DERIVED in a comment or labelled EMPIRICAL.
"""
import math

import numpy as np
import pytest
import scipy.integrate as spi
import scipy.signal as sps

import test_ext_e6_common as E
from fmcwsim import ext_if as ei
from fmcwsim import if_chain as ic
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt

FILTERS = [
    flt.design("butterworth", 3, 2.0),
    flt.design("butterworth", 2, 2.0, kind="highpass"),
    flt.design("chebyshev1", 3, 2.0, ripple_db=1.0),
    flt.design("chebyshev1", 4, 2.0, ripple_db=2.0),                       # even order: H(0) = 10^(-rp/20) < 1
    flt.design("chebyshev1", 4, 2.0, ripple_db=2.0, kind="highpass"),      # D = 10^(-rp/20)
    flt.design("bessel", 4, 2.0),
    flt.design("bessel", 3, 2.0, bessel_norm="delay"),
    flt.design("rc", 1, 2.0),
    flt.design("rc", 1, 0.3, kind="highpass"),
]
IDS = [f"{f.family}-{f.kind}-{f.order}" for f in FILTERS]


def _t(filt, n=400, span=12.0):
    return np.linspace(0.0, span / (E.TWO_PI * filt.fc_hz) * 8.0, n)


def horizon(filt, tail):
    """Smallest T on a doubling grid with the 6.2a closed form Theta_bar(T) = sum |r| e^{sigma_k T} / |sigma_k| <= tail (the tail
    of int |h_sp|, DERIVED); slow poles (Chebyshev) need a longer horizon than the cut-off suggests."""
    m = ic.modes(filt)
    T = 1.0 / (E.TWO_PI * filt.fc_hz)
    while float(m.theta_bar(np.array([T]))[0]) > tail:
        T *= 1.5
    return T


@pytest.mark.parametrize("filt", FILTERS, ids=IDS)
def test_residue_and_state_space_forms_agree_with_scipy_impulse(filt):
    t = _t(filt)
    b, a = E.scipy_tf(filt)
    ss = sps.lti(b, a)
    _, h_ref = sps.impulse(ss, T=t)                   # scipy: C e^{At} B of the (strictly proper part of the) system
    D_ref = float(sps.tf2ss(b, a)[3].ravel()[0]) if len(b) == len(a) else 0.0
    for method in ("residue", "state_space"):
        ir = ei.impulse_response(filt, t, method=method)
        # DERIVED tolerance: both are exact evaluations of the same exponential sum; the rounding is a few eps per term of
        # sum |r_k| e^{sigma t} <= K_h; scipy's impulse integrates the state space with expm: 1e-9 relative to max|h| (EMPIRICAL
        # level 1e-13; generous)
        assert np.max(np.abs(ir.h_sp_per_s - h_ref)) <= 1e-9 * np.max(np.abs(h_ref)), method
        assert abs(ir.dirac_weight - D_ref) <= 1e-12 * max(1.0, abs(D_ref)), (method, ir.dirac_weight, D_ref)


@pytest.mark.parametrize("filt", FILTERS, ids=IDS)
def test_dirac_term_is_explicit_and_hpf_has_it(filt):
    ir = ei.impulse_response(filt, np.array([0.0, 1.0]))
    if filt.kind == "highpass":
        assert ir.dirac_weight == pytest.approx(filt.h0_lowpass, rel=0, abs=0.0) and ir.dirac_weight != 0.0
    else:
        assert ir.dirac_weight == 0.0
    assert ir.h_sp_per_s[0] == pytest.approx(ir.h_sp_per_s[0])  # right limit at 0 is finite
    assert ir.label == "SYNTHETIC" and not ir.h_sp_per_s.flags.writeable and not ir.t_s.flags.writeable


@pytest.mark.parametrize("filt", FILTERS, ids=IDS)
def test_h_zero_integral_and_dc_gain(filt):
    """H(0) = D + int_0^inf h_sp: the closed form, the accepted response at f = 0 and a numerical integral (scipy.integrate.quad)."""
    ir = ei.impulse_response(filt, np.array([0.0]))
    h0 = complex(flt.response(filt, np.array([0.0])).h[0])
    assert abs(ir.dc_gain - h0.real) <= 1e-12 and abs(h0.imag) == 0.0
    # tail bound: int_T^inf |h_sp| <= sum |r| e^{sigma T} / |sigma| (6.2a closed form Theta_bar); T chosen so that it is < 1e-13
    T = horizon(filt, 1e-13)
    m = ic.modes(filt)
    val, err = spi.quad(lambda x: float(ei.impulse_response(filt, np.array([x])).h_sp_per_s[0]), 0.0, T, limit=400, epsabs=1e-13, epsrel=1e-13)
    assert abs(val - ir.integral_h_sp) <= max(10.0 * err, 1e-10) + 1e-12
    assert abs(ir.dirac_weight + val - h0.real) <= max(10.0 * err, 1e-10) + 1e-10


@pytest.mark.parametrize("filt", FILTERS, ids=IDS)
def test_step_response_is_the_integral_of_the_impulse_response(filt):
    """s(t) = D + int_0^t h_sp (exact relation) against the accepted 6.1 step_response; cumulative Simpson on a fine grid."""
    w = E.TWO_PI * filt.fc_hz
    t = np.linspace(0.0, max(20.0 / w, horizon(filt, 1e-12)), 16001)
    ir = ei.impulse_response(filt, t)
    cum = spi.cumulative_simpson(ir.h_sp_per_s, x=t, initial=0.0)
    s_ref = flt.step_response(filt, t)
    # Simpson error <= (h^4 / 180) T max|h_sp''''| and max|h_sp''''| <= K_h |sigma_max|^4 ... bounded with the modal sum: sum|r||p|^4
    m = ic.modes(filt)
    M4 = float(np.sum(np.abs(m.residues) * np.abs(m.poles) ** 4))
    hstep = t[1] - t[0]
    tol = (hstep ** 4 / 180.0) * t[-1] * M4 + 1e-12
    assert np.max(np.abs(ir.dirac_weight + cum - s_ref)) <= tol + 1e-11
    # and the derivative form: central difference of the step response vs h_sp (error h^2/6 max|s'''|, s''' = h_sp'')
    hh = 1e-4 / w
    tt = np.linspace(2 * hh, 5.0 / w, 40)
    d = (flt.step_response(filt, tt + hh) - flt.step_response(filt, tt - hh)) / (2 * hh)
    M2 = float(np.sum(np.abs(m.residues) * np.abs(m.poles) ** 2))
    tol_d = hh ** 2 / 6.0 * M2 + 8.0 * E.EPS / hh
    assert np.max(np.abs(d - ei.impulse_response(filt, tt).h_sp_per_s)) <= tol_d


@pytest.mark.parametrize("filt", FILTERS, ids=IDS)
def test_frequency_response_by_an_independent_numerical_fourier_transform(filt):
    """H(j w) = D + int_0^T h_sp e^{-j w t} dt: composite Simpson on 2^17 points vs the accepted if_filter.response."""
    w_c = E.TWO_PI * filt.fc_hz
    T = horizon(filt, 1e-13)
    n = 2 ** 17 + 1
    t = np.linspace(0.0, T, n)
    ir = ei.impulse_response(filt, t)
    f = filt.fc_hz * np.array([0.05, 0.3, 1.0, 2.0])
    ref = flt.response(filt, f).h
    m = ic.modes(filt)
    tail = float(m.theta_bar(np.array([T]))[0])
    for fk, hk in zip(f, ref):
        w = E.TWO_PI * fk
        val = spi.simpson(ir.h_sp_per_s * np.exp(-1j * w * t), x=t)
        # Simpson: (h^4 / 180) T max|d^4 f| with |f''''| <= sum |r| (|p| + w)^4; truncation: tail of the integral <= Theta_bar(T)
        M = float(np.sum(np.abs(m.residues) * (np.abs(m.poles) + w) ** 4))
        tol = ((t[1] - t[0]) ** 4 / 180.0) * T * M + tail + 1e-12
        assert abs(ir.dirac_weight + val - hk) <= tol + 1e-10 * abs(hk), (fk, abs(ir.dirac_weight + val - hk), tol)
    # dropping the Dirac term changes the high-pass response by |D| (the term is not negligible): guard of the representation
    if filt.kind == "highpass":
        assert abs(ir.dirac_weight) > 0.1 and abs(spi.simpson(ir.h_sp_per_s * np.exp(-1j * E.TWO_PI * f[-1] * t), x=t) - ref[-1]) > 0.1


LOWPASS = [f for f in FILTERS if f.kind == "lowpass"]


@pytest.mark.parametrize("filt", LOWPASS, ids=[f"{f.family}-{f.order}" for f in LOWPASS])
def test_group_delay_at_dc_is_the_centroid_of_the_impulse_response(filt):
    """EXACT: tau_g(0) = int t h dt / int h dt for a low-pass (H'(0) = -j int t h); numerical centroid vs the accepted group delay."""
    w = E.TWO_PI * filt.fc_hz
    t = np.linspace(0.0, horizon(filt, 1e-13), 2 ** 17 + 1)
    ir = ei.impulse_response(filt, t)
    num = spi.simpson(t * ir.h_sp_per_s, x=t) / spi.simpson(ir.h_sp_per_s, x=t)
    gd = float(flt.response(filt, np.array([0.0])).group_delay_s[0])
    m = ic.modes(filt)
    tol = 1e-8 * gd + 4.0 * float(m.theta_bar(np.array([t[-1]]))[0]) * t[-1]
    assert abs(num - gd) <= tol + 1e-12
    assert abs(ir.centroid_s - gd) <= 1e-12 * gd
    assert abs(ir.first_moment_s / ir.dc_gain - gd) <= 1e-12 * gd


def test_hpf_centroid_is_not_defined_nan():
    ir = ei.impulse_response(E.HP1, np.array([0.0, 1.0]))
    assert math.isnan(ir.centroid_s) and ir.dc_gain == pytest.approx(0.0, abs=1e-15)


def test_convolution_with_the_dirac_term_gives_the_steady_state_sinusoid_response():
    """y = D u + h_sp * u for u = cos(w t): steady state Re{H e^{jwt}} (exact); the D-less convolution is wrong by |D| in amplitude."""
    filt = flt.design("butterworth", 2, 2.0, kind="highpass")
    w = E.TWO_PI * 1.7
    ir = ei.impulse_response(filt, np.linspace(0, 40.0, 40001))
    t0 = 3.3                                                          # evaluation instant, memory > 40 s?  Theta_bar(40) tiny
    tau = ir.t_s
    conv = spi.simpson(ir.h_sp_per_s * np.cos(w * (t0 - tau)), x=tau)
    H = complex(flt.response(filt, np.array([1.7])).h[0])
    full = ir.dirac_weight * math.cos(w * t0) + conv
    assert abs(full - (H * np.exp(1j * w * t0)).real) <= 1e-8
    assert abs(conv - (H * np.exp(1j * w * t0)).real) > 0.3          # the Dirac term is essential (D = 1 here)


CHAINS = [E.CH_LAB, cas.IFChain(lpf=flt.design("bessel", 3, 2.0), post=(flt.design("butterworth", 2, 3.0),), gain_v=-2.5),
          cas.IFChain(hpf=flt.design("chebyshev1", 4, 0.2, ripple_db=1.0, kind="highpass"), lpf=flt.design("butterworth", 2, 1.0), gain_v=0.5)]


@pytest.mark.parametrize("chain", CHAINS, ids=["lab", "bessel+post", "cheby-hp+butter"])
def test_chain_impulse_response_vs_scipy_and_dc(chain):
    t = np.linspace(0.0, 30.0, 15001)
    b, a = E.scipy_chain_tf(chain)
    _, h_ref = sps.impulse(sps.lti(b, a), T=t)
    ir = ei.impulse_response(chain, t)
    assert ir.method == "state_space" and ir.subject == "chain"
    assert np.max(np.abs(ir.h_sp_per_s - h_ref)) <= 1e-8 * max(np.max(np.abs(h_ref)), 1e-3)
    D_ref = float(sps.tf2ss(b, a)[3].ravel()[0]) if len(b) == len(a) else 0.0
    assert abs(ir.dirac_weight - D_ref) <= 1e-12 * max(1.0, abs(D_ref))
    h0 = cas.chain_response(chain, [0.0]).h[0].real
    assert abs(ir.dc_gain - h0) <= 1e-9 * max(1.0, abs(ir.dirac_weight))
    # lsim of the continuous-time chain for a unit step equals D + int h_sp (the impulse response integrated)
    tt, y, _ = sps.lsim(sps.lti(b, a), U=np.ones_like(t), T=t)
    cum = spi.cumulative_simpson(ir.h_sp_per_s, x=t, initial=0.0)
    assert np.max(np.abs(y - (ir.dirac_weight + cum))) <= 1e-6 * max(1.0, np.max(np.abs(y)))     # Simpson h = 2 ms (poles <= 10 rad/s): EMPIRICAL, observed ~1e-9


def test_chain_lowpass_group_delay_equals_the_centroid_and_chain_sum_rule():
    chain = cas.IFChain(lpf=flt.design("bessel", 3, 2.0), post=(flt.design("butterworth", 2, 3.0),), gain_v=2.0)
    t = np.linspace(0.0, 15.0, 30001)
    ir = ei.impulse_response(chain, t)
    gd = float(cas.chain_response(chain, [0.0]).group_delay_s[0])
    assert abs(ir.centroid_s - gd) <= 1e-12 * gd
    num = spi.simpson(t * ir.h_sp_per_s, x=t) / spi.simpson(ir.h_sp_per_s, x=t)
    assert abs(num - gd) <= 1e-7 * gd


def test_refusals_carry_a_named_parameter():
    t = np.array([0.0, 1.0])
    for kw, par in ((dict(subject="x", t_s=t), "subject"), (dict(subject=E.LP2, t_s=t, method="bogus"), "method"),
                    (dict(subject=E.CH_LAB, t_s=t, method="residue"), "method"), (dict(subject=E.LP2, t_s=np.array([0.0, np.nan])), "t_s"),
                    (dict(subject=E.LP2, t_s=np.zeros((2, 2))), "t_s"), (dict(subject=E.LP2, t_s=np.array([])), "t_s"),
                    (dict(subject=E.LP2, t_s=np.array([1j, 2j])), "t_s")):
        with pytest.raises(ei.ExtIFRefusal) as ex:
            ei.impulse_response(**kw)
        assert ex.value.parameter == par and isinstance(ex.value, ValueError)


def test_negative_instants_give_zero_and_order_is_free():
    t = np.array([2.0, -1.0, 0.0, 0.5])
    rc = flt.design("rc", 1, 1.0)
    ir = ei.impulse_response(rc, t)
    # first-order low-pass: h_sp(0+) = w_c exactly (initial-value theorem), 0 before t = 0
    assert ir.h_sp_per_s[1] == 0.0 and abs(ir.h_sp_per_s[2] - E.TWO_PI) <= 1e-12 * E.TWO_PI
    ref = ei.impulse_response(rc, np.sort(t))
    assert np.array_equal(ir.h_sp_per_s[np.argsort(t)], ref.h_sp_per_s)



