"""Stage 6 shared IF-chain contract (fmcwsim/if_cascade.py). SYNTHETIC. Oracle: scipy.signal.freqs_zpk on the 6.1
poles / zeros / gain (an independent evaluation, not the module's log-domain product)."""
import math

import numpy as np
import pytest
from scipy import signal

from fmcwsim import if_cascade as C
from fmcwsim import if_filter as F


def _zpk(filt, f):
    w = 2 * math.pi * np.asarray(f, float)
    _, h = signal.freqs_zpk(filt.zeros_rad_s, filt.poles_rad_s, filt.gain, worN=w)
    return h


def _chain():
    return C.IFChain(hpf=F.design("butterworth", 2, 10.0, kind="highpass"), gain_v=-20.0,
                     lpf=F.design("bessel", 4, 15e3), post=(F.design("chebyshev1", 5, 40e3, ripple_db=0.5),),
                     e_n_v_per_sqrt_hz=4e-9)


def test_chain_response_matches_scipy_product():
    ch = _chain()
    f = np.geomspace(0.1, 1e6, 301)
    want = -20.0 * _zpk(ch.hpf, f) * _zpk(ch.lpf, f) * _zpk(ch.post[0], f)
    r = C.chain_response(ch, f)
    assert np.allclose(r.h, want, rtol=1e-9, atol=0.0)
    assert np.allclose(r.mag_db, 20 * np.log10(np.abs(want)), atol=1e-8)


def test_amplifier_input_plane_excludes_hpf():
    ch = _chain()
    f = np.array([1.0, 1e3, 2e4])
    r = C.chain_response(ch, f, plane="amplifier_input")
    want = -20.0 * _zpk(ch.lpf, f) * _zpk(ch.post[0], f)
    assert np.allclose(r.h, want, rtol=1e-9)
    assert [n for n, _ in C.sections(ch, "amplifier_input")] == ["lpf", "post0"]
    assert [n for n, _ in C.sections(ch)] == ["hpf", "lpf", "post0"]


def test_group_delay_is_sum_and_phase_includes_inversion():
    ch = _chain()
    f = np.array([500.0, 5e3])
    r = C.chain_response(ch, f)
    gd = sum(F.response(x, f).group_delay_s for x in (ch.hpf, ch.lpf, ch.post[0]))
    assert np.allclose(r.group_delay_s, gd, rtol=1e-12)
    ph = math.pi + sum(F.response(x, f).phase_rad for x in (ch.hpf, ch.lpf, ch.post[0]))
    assert np.allclose(r.phase_rad, ph, rtol=1e-12)
    # continuous phase agrees with the complex value modulo 2 pi
    assert np.allclose(np.exp(1j * r.phase_rad), r.h / np.abs(r.h), atol=1e-9)


@pytest.mark.parametrize("kw", [dict(hpf=F.design("rc", 1, 10.0)), dict(lpf=F.design("rc", 1, 10.0, kind="highpass")),
                                dict(gain_v=0.0), dict(gain_v=math.inf), dict(e_n_v_per_sqrt_hz=-1.0),
                                dict(post=[F.design("rc", 1, 1e3)]), dict(lpf="butterworth")])
def test_invalid_chains_refused(kw):
    with pytest.raises(ValueError):
        C.IFChain(**kw)


@pytest.mark.parametrize("plane", ["mixer", "amplifier_input"])
def test_combined_state_space_matches_scipy_product(plane):
    ch = _chain()
    ss = C.combined_state_space(ch, plane)
    f = np.geomspace(1.0, 2e5, 97)
    want = -20.0 * _zpk(ch.lpf, f) * _zpk(ch.post[0], f)
    if plane == "mixer":
        want = want * _zpk(ch.hpf, f)
    n = ss.A.shape[0]
    got = np.array([ss.C @ np.linalg.solve(2j * math.pi * x * np.eye(n) - ss.A, ss.B) + ss.D for x in f])
    assert n == sum(F.state_space(x).A.shape[0] for _, x in C.sections(ch, plane))
    assert np.allclose(got, want, rtol=1e-7, atol=1e-12 * np.max(np.abs(want)))
    assert ss.D == 0.0 and ss.strictly_proper
    assert np.all(np.linalg.eigvals(ss.A).real < 0)


def test_combined_state_space_gain_position_and_hpf_only():
    hp = F.design("butterworth", 2, 10.0, kind="highpass")
    ch = C.IFChain(hpf=hp, gain_v=3.0)
    ss = C.combined_state_space(ch)
    assert ss.D == pytest.approx(3.0 * F.state_space(hp).D)
    f = np.array([1.0, 10.0, 100.0])
    got = np.array([ss.C @ np.linalg.solve(2j * math.pi * x * np.eye(2) - ss.A, ss.B) + ss.D for x in f])
    assert np.allclose(got, 3.0 * _zpk(hp, f), rtol=1e-9)
    # gain after the HPF: the HPF states are not scaled by G_v (B of the HPF block is the 6.1 B)
    a, b = ss.blocks["hpf"]
    assert np.allclose(ss.B[a:b], F.state_space(hp).B)
    u = C.combined_state_space(C.IFChain(gain_v=2.0))
    assert u.A.shape == (0, 0) and u.D == 2.0


def test_unity_chain_and_frequency_checks():
    ch = C.IFChain()
    r = C.chain_response(ch, [0.0, 1e9])
    assert np.all(r.h == 1.0) and np.all(r.mag_db == 0.0)
    with pytest.raises(ValueError):
        C.chain_response(ch, [-1.0])
    with pytest.raises(ValueError):
        C.chain_response(ch, [np.nan])
