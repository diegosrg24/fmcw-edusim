"""Stage 6 increment 6.5 (fmcwsim/if_aaf.py): anti-alias filtering and ideal-sampler effects. SYNTHETIC.

Independent oracles (computed HERE, never by the module): DFT peak of a sampled tone (brute force) and exact rational
folding (fractions.Fraction) for the alias frequency and zone; scipy.signal.freqs_zpk products on the 6.1 poles /
zeros / gains for chain gains; scipy.integrate.quad and closed forms derived in this file (RC: 1 - (2/pi)
arctan(fs/(2 f_c)); Butterworth total integral) for the fold fraction; Butterworth / Chebyshev-I closed forms and
scipy.signal.bessel + brentq for the AAF requirements; the Stage 1 waveform (waveform.inst_frequency) for the
transition beat; residues of the chain's zpk (partial fractions) for the exact switched-on tone response; and
scipy.signal.lfilter for the digital filter applied after sampling. Tolerances are derived in each test.
"""
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import signal
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from fmcwsim import if_aaf as M
from fmcwsim import if_cascade as C
from fmcwsim import if_filter as F
from fmcwsim import waveform as W

EPS = float(np.finfo(float).eps)
C0 = 299_792_458.0
SCOPE_SAMPLING = "ideal sampler demonstration; quantization and ADC effects are Stage 7"


# ----------------------------------------------------------------------------------------------- test-side oracles
def _filters(chain, plane="mixer"):
    out = []
    if plane == "mixer" and chain.hpf is not None:
        out.append(chain.hpf)
    if chain.lpf is not None:
        out.append(chain.lpf)
    out += list(chain.post)
    return out


def _h_zpk(chain, f, plane="mixer"):
    """G_v prod H_k(j 2 pi f) by scipy.signal.freqs_zpk on the 6.1 zeros / poles / gains."""
    w = 2 * math.pi * np.atleast_1d(np.asarray(f, float))
    h = np.full(w.shape, complex(chain.gain_v))
    for x in _filters(chain, plane):
        _, hh = signal.freqs_zpk(x.zeros_rad_s, x.poles_rad_s, x.gain, worN=w)
        h = h * hh
    return h


def _fold_exact(f, fs):
    """Exact rational folding: (alias, zone) with zone k = floor(2 f / fs) + 1 (half-open zones)."""
    q = Fraction(f) / Fraction(fs)
    zone = math.floor(2 * q) + 1
    r = (q - math.floor(q)) * Fraction(fs)
    a = r if r < Fraction(fs) / 2 else Fraction(fs) - r
    return float(a), zone


def _zpk_chain(chain, plane="mixer"):
    z = np.concatenate([x.zeros_rad_s for x in _filters(chain, plane)]).astype(complex)
    p = np.concatenate([x.poles_rad_s for x in _filters(chain, plane)]).astype(complex)
    k = float(chain.gain_v) * float(np.prod([x.gain for x in _filters(chain, plane)]))
    return z, p, k


def _residues(z, p, k):
    """H(s) = sum r_k / (s - p_k) for a strictly proper zpk with distinct poles (closed-form residues)."""
    r = []
    for i, pi in enumerate(p):
        r.append(k * np.prod(pi - z) / np.prod(pi - np.delete(p, i)))
    return np.array(r)


def _chain_main():
    return C.IFChain(hpf=F.design("rc", 1, 100.0, kind="highpass"), gain_v=-50.0,
                     lpf=F.design("butterworth", 4, 15e3), post=(F.design("chebyshev1", 3, 25e3, ripple_db=1.0),))


# ----------------------------------------------------------------------------------------------- (1) alias frequency
@pytest.mark.parametrize("f, fs", [(12345.678, 1e5), (61234.5, 1e5), (137777.7, 1e5), (2.1475e9 + 31234.56, 1e5),
                                   (3.3e6 + 777.0, 48e3), (91000.25, 1e5)])
def test_alias_frequency_vs_dft_peak_and_exact_folding(f, fs):
    n, pad = 4096, 32
    k = np.arange(n)
    x = np.cos(2 * math.pi * f * k / fs + 0.4)
    spec = np.abs(np.fft.rfft(x * np.hanning(n), n * pad))
    peak = np.argmax(spec) * fs / (n * pad)
    r = M.alias_frequency(f, fs)
    assert abs(float(r.alias_hz) - peak) <= fs / (n * pad)          # one zero-padded bin (brute force)
    a_ex, zone = _fold_exact(f, fs)
    assert abs(float(r.alias_hz) - a_ex) <= 2 * math.ulp(fs)          # exact rational folding, one rounding of fs - r
    assert int(r.zone) == zone and bool(r.inverted) == (zone % 2 == 0)
    # phase rule (even zones conjugate the phase): samples equal A cos(2 pi f_a k / fs + s phi)
    s = -1.0 if zone % 2 == 0 else 1.0
    tol = 8 * EPS * (2 * math.pi * f * n / fs + 2 * math.pi * n + 1.0)
    assert np.max(np.abs(x - np.cos(2 * math.pi * a_ex * k / fs + s * 0.4))) <= tol
    assert np.max(np.abs(x - np.cos(2 * math.pi * a_ex * k / fs - s * 0.4))) > 0.1


def test_alias_frequency_boundaries_and_arrays():
    fs = 1e5
    f = np.array([[0.0, 0.5 * fs], [fs, 1.5 * fs]])
    r = M.alias_frequency(f, fs)
    assert r.alias_hz.shape == (2, 2)
    assert np.array_equal(r.alias_hz, [[0.0, 0.5 * fs], [0.0, 0.5 * fs]])
    assert np.array_equal(r.zone, [[1, 2], [3, 4]])
    assert np.array_equal(r.inverted, [[False, True], [False, True]])
    for x in (r.alias_hz, r.zone, r.inverted, r.frequencies_hz):
        with pytest.raises(ValueError):
            x[0, 0] = 1
    assert r.label == "SYNTHETIC" and r.kinds["alias_hz"] == "deterministic_value"


@pytest.mark.parametrize("f, fs", [(1.0, 0.0), (1.0, -1.0), (1.0, math.nan), (1.0, math.inf), (1.0, True),
                                   (-1.0, 1e3), (math.nan, 1e3), (math.inf, 1e3), (1 + 1j, 1e3), (2.0 ** 51, 1.0)])
def test_alias_frequency_refusals(f, fs):
    with pytest.raises(ValueError):
        M.alias_frequency(f, fs)


# ----------------------------------------------------------------------------------------------- (2) f_b,max
def test_fb_max_lab_like_scene_hand_values():
    # EXAMPLE lab-like chirp: B = 505 MHz, T_c = 20 ms -> S = 2.525e10 Hz/s; R_max = 10 m; tau_rx = 3 ns, tau_lo = 1 ns
    S = 505e6 / 20e-3
    tau_max = 2 * 10.0 / C0
    v, f_top = 1.0, 2.1475e9 + 505e6
    # exact Doppler of an approaching target from the time-scale factor kappa = (c + v)/(c - v): f_D = (kappa - 1) f
    kappa = (C0 + v) / (C0 - v)
    fd = (kappa - 1.0) * f_top
    rel_k = 8 * EPS / (kappa - 1.0)                 # cancellation in kappa - 1 (test-side rounding of the oracle)
    assert M.doppler_max_hz(v, f_top) == pytest.approx(fd, rel=rel_k)
    assert rel_k < 1e-6
    assert M.doppler_max_hz(v, f_top, model="first_order") == pytest.approx(2 * v * f_top / C0, rel=1e-15)
    b = M.fb_max(S, tau_max, tau_rx_s=3e-9, tau_lo_s=1e-9, f_doppler_max_hz=fd, guard_hz=500.0)
    rng = 2.525e10 * (6.671281903963041e-08 + 2e-9)                 # hand: 2 x 10 m / c + (3 - 1) ns
    assert b.range_term_hz == pytest.approx(rng, rel=1e-12)
    assert b.range_term_hz == pytest.approx(1734.99868, rel=1e-8)
    assert M.doppler_max_hz(v, f_top) == pytest.approx(17.69557531, rel=1e-9)   # hand: 5.305e9 / 299792457
    assert b.fb_max_hz == pytest.approx(rng + fd + 500.0, rel=1e-12)
    assert b.nyquist_rate_min_hz == pytest.approx(2 * (rng + fd + 500.0), rel=1e-12)
    assert b.case == "fmcw" and b.status == "DERIVED" and b.kinds["fb_max_hz"] == "bound"
    assert b.d_abs_max_s == pytest.approx(tau_max + 2e-9, rel=1e-12)


def test_fb_max_uses_max_abs_differential_delay_and_cw():
    # tau in [10, 60] ns, tau_rx = 0, tau_lo = 40 ns -> D in [-30, +20] ns -> max|D| = 30 ns (from tau_min)
    b = M.fb_max(1e12, 60e-9, tau_min_s=10e-9, tau_lo_s=40e-9)
    assert b.d_min_s == pytest.approx(-30e-9, rel=1e-9) and b.d_max_s == pytest.approx(20e-9, rel=1e-9)
    assert b.fb_max_hz == pytest.approx(3.0e4, rel=1e-9)
    assert b.nyquist_rate_min_hz == pytest.approx(6.0e4, rel=1e-9)
    # negative (down-ramp) slope: magnitude used
    assert M.fb_max(-1e12, 60e-9, tau_min_s=10e-9, tau_lo_s=40e-9).fb_max_hz == pytest.approx(3.0e4, rel=1e-9)
    # brute force over targets tau_i in [tau_min, tau_max], both ramp signs and both Doppler signs: the largest real-
    # channel beat |-S D_i + f_D| equals f_b,max - guard (attained at an end point with aligned signs)
    tau = np.linspace(10e-9, 60e-9, 501)
    for tmin, trx, tlo in ((10e-9, 0.0, 40e-9), (10e-9, 7e-9, 1e-9), (10e-9, 0.0, 0.0)):
        bb = M.fb_max(1e12, 60e-9, tau_min_s=tmin, tau_rx_s=trx, tau_lo_s=tlo, f_doppler_max_hz=700.0,
                      guard_hz=50.0)
        D = tau + trx - tlo
        fbs = [np.abs(-sS * D + fD) for sS in (1e12, -1e12) for fD in (700.0, -700.0)]
        assert max(float(np.max(x)) for x in fbs) == pytest.approx(bb.fb_max_hz - 50.0, rel=1e-12)
    # CW: S = 0, delays irrelevant: |f_D|max + guard
    c = M.fb_max(0.0, 1e-6, tau_rx_s=5e-9, f_doppler_max_hz=15.0, guard_hz=5.0)
    assert c.case == "cw" and c.fb_max_hz == 20.0 and c.nyquist_rate_min_hz == 40.0 and c.range_term_hz == 0.0


@pytest.mark.parametrize("kw", [dict(tau_min_s=2e-6), dict(guard_hz=-1.0), dict(f_doppler_max_hz=-1.0),
                                dict(tau_rx_s=math.nan), dict(tau_lo_s=-1e-9)])
def test_fb_max_refusals(kw):
    with pytest.raises(ValueError):
        M.fb_max(1e12, 1e-6, **kw)
    with pytest.raises(ValueError):
        M.fb_max(math.nan, 1e-6)
    with pytest.raises(ValueError):
        M.doppler_max_hz(C0, 1e9)
    with pytest.raises(ValueError):
        M.doppler_max_hz(1.0, 1e9, model="relativistic")


# ----------------------------------------------------------------------------------------------- components
def test_transition_beat_vs_stage1_instantaneous_frequencies():
    # scaled EXAMPLE chirp; LO delayed by tau_lo, echo by tau_rx + tau: D = tau + tau_rx - tau_lo = 1.1 ms
    tau, trx, tlo = 1.0e-3, 0.2e-3, 0.1e-3
    D = tau + trx - tlo
    x = np.linspace(0.0, D, 41)[1:-1]                                  # inside the transition interval (0, D)
    # sawtooth, T_idle = 0: LO on the new ramp, echo on the old one
    cfg = W.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, T_idle=0.0, waveform="sawtooth")
    t = tlo + cfg.T_rep + x                                             # LO instant t - tau_lo = T_rep + x
    df = np.abs(W.inst_frequency(t - tlo, cfg) - W.inst_frequency(t - tlo - D, cfg))
    c = M.transition_beat("reset", 4e3, 10e-3, tau, 1.0, tau_rx_s=trx, tau_lo_s=tlo)
    assert c.is_tone and np.allclose(df, c.f_lo_hz, rtol=1e-9)
    assert c.f_lo_hz == pytest.approx(4e3 - 4e3 / 10e-3 * D, rel=1e-12)
    # sawtooth, T_idle >= |D|: end of ramp (LO in idle at f0, echo on the ramp) sweeps [B - S|D|, B]
    cfg = W.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, T_idle=2e-3, waveform="sawtooth")
    t = tlo + cfg.Tc + x
    df = np.abs(W.inst_frequency(t - tlo, cfg) - W.inst_frequency(t - tlo - D, cfg))
    c = M.transition_beat("reset", 4e3, 10e-3, tau, 1.0, tau_rx_s=trx, tau_lo_s=tlo, t_idle_s=2e-3)
    assert not c.is_tone and np.all(df >= c.f_lo_hz * (1 - 1e-12)) and np.all(df <= c.f_hi_hz * (1 + 1e-12))
    # R6.5-07: the 39 interior points stop D/40 short of each end of the linear sweep: the gaps are S D / 40 = 11 Hz,
    # i.e. 11 / 3560 = 3.1e-3 of f_lo and 11 / 4000 = 2.8e-3 of f_hi, inside rel = 0.01
    assert df.min() == pytest.approx(c.f_lo_hz, rel=0.01) and df.max() == pytest.approx(c.f_hi_hz, rel=0.01)
    # triangle apex: sweep within [0, S|D|] (in band; no beat ~ B)
    cfg = W.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, waveform="triangle")
    t = tlo + cfg.Tc + x
    df = np.abs(W.inst_frequency(t - tlo, cfg) - W.inst_frequency(t - tlo - D, cfg))
    c = M.transition_beat("apex", 4e3, 10e-3, tau, 1.0, tau_rx_s=trx, tau_lo_s=tlo, waveform="triangle")
    assert c.f_lo_hz == 0.0 and np.all(df <= c.f_hi_hz * (1 + 1e-12))
    # R6.5-07: |diff| = S |D - 2x| peaks at the end points; the nearest interior point x = D/40 gives S D (1 - 1/20),
    # a relative gap of 0.05, inside rel = 0.06
    assert df.max() == pytest.approx(c.f_hi_hz, rel=0.06)
    with pytest.raises(ValueError):                                    # 0 < T_idle < |D|: not derived
        M.transition_beat("x", 4e3, 10e-3, tau, 1.0, tau_rx_s=trx, tau_lo_s=tlo, t_idle_s=0.5e-3)
    with pytest.raises(ValueError):                                    # |D| >= T_c
        M.transition_beat("x", 4e3, 10e-3, 20e-3, 1.0)


def test_component_constructors_and_refusals():
    S = 2.525e10
    e = M.beyond_range_echo("far", S, 2 * 500.0 / C0, 1e-4, tau_max_s=2 * 10.0 / C0, tau_rx_s=3e-9, tau_lo_s=1e-9,
                            f_doppler_hz=10.0)
    assert e.f_lo_hz == pytest.approx(abs(-S * (2 * 500.0 / C0 + 2e-9) + 10.0), rel=1e-12)
    with pytest.raises(ValueError):
        M.beyond_range_echo("near", S, 2 * 5.0 / C0, 1e-4, tau_max_s=2 * 10.0 / C0)
    ft = M.feedthrough_component("lo", 2.1475e9, 505e6, 1e-2)
    assert (ft.f_lo_hz, ft.f_hi_hz) == (2.1475e9, 2.1475e9 + 505e6)
    sm = M.sum_component("sum", 2.1475e9, 505e6, 1e-3, f_doppler_max_hz=20.0)
    assert (sm.f_lo_hz, sm.f_hi_hz) == (2 * 2.1475e9 - 20.0, 2 * (2.1475e9 + 505e6) + 20.0)
    for bad in (dict(source="adc_spur"), dict(f_lo_hz=-1.0), dict(f_hi_hz=0.5), dict(amplitude_v=math.nan),
                dict(name="")):
        kw = dict(name="x", source="user_tone", f_lo_hz=1.0, f_hi_hz=2.0, amplitude_v=1.0)
        kw.update(bad)
        with pytest.raises(ValueError):
            M.OutOfBandComponent(**kw)
    with pytest.raises(ValueError):
        M.tone_component("x", 1e3, 1.0, source="beyond_range_echo")


# ----------------------------------------------------------------------------------------------- (3) alias table
def _components():
    S = 505e6 / 20e-3
    return [M.beyond_range_echo("echo 500 m", S, 2 * 500.0 / C0, 1e-4, tau_max_s=2 * 10.0 / C0),
            M.transition_beat("reset 5 m", 505e6, 20e-3, 2 * 5.0 / C0, 1e-3),
            M.feedthrough_component("LO feedthrough", 2.1475e9, 505e6, 1e-2),
            M.sum_component("sum region", 2.1475e9, 505e6, 1e-3),
            M.tone_component("leak 80k", 80e3, 1e-2, source="leakage_tone"),
            M.tone_component("spur 130k", 130e3, 1e-2),
            M.OutOfBandComponent("band 45-58k", "user_tone", 45e3, 58e3, 1e-3),
            M.OutOfBandComponent("band 95-108k", "user_tone", 95e3, 108e3, 1e-3),
            M.tone_component("in band 5k", 5e3, 1e-3)]


def test_alias_table_tones_vs_freqs_zpk_and_exact_folding():
    ch, fs, boi = _chain_main(), 1e5, 20e3
    tab = M.alias_table(ch, fs, _components(), boi)
    assert tab.nyquist_hz == 5e4 and tab.band_of_interest_hz == (0.0, 20e3) and tab.label == "SYNTHETIC"
    tones = [r for r in tab.rows if r.is_tone]
    assert len(tones) == 5
    for r in tones:
        h = _h_zpk(ch, [r.f_lo_hz])[0]
        assert r.gain_db == pytest.approx(20 * math.log10(abs(h)), abs=1e-7)
        assert r.attenuation_db == pytest.approx(20 * math.log10(50.0) - 20 * math.log10(abs(h)), abs=1e-7)
        # |H(f)| A is the steady-state amplitude of every tone row; it is the ALIASED amplitude only for a continuous
        # component (R6.5-01: the 33 ns reset burst never reaches steady state, its aliased amplitude is NaN)
        assert r.steady_state_amplitude_v == pytest.approx(r.amplitude_v * abs(h), rel=1e-8)
        if r.source == "transition_beat":
            assert not r.steady_state_applicable and math.isnan(r.aliased_amplitude_v)
            assert r.kinds["gain_db"].startswith("estimate (steady-state factor")
        else:
            assert r.steady_state_applicable
            assert r.aliased_amplitude_v == pytest.approx(r.amplitude_v * abs(h), rel=1e-8)
            assert r.kinds["gain_db"] == "deterministic_transfer"
        a_ex, zone = _fold_exact(r.f_lo_hz, fs)
        assert abs(r.alias_frequency_hz - a_ex) <= 2 * math.ulp(fs) and r.zone_lo == r.zone_hi == zone
        assert r.inverted == (zone % 2 == 0)
        assert r.lands_in_band == (0.0 <= a_ex <= boi)
        assert r.direct_in_band == (r.f_lo_hz <= boi)
    by = {r.name: r for r in tab.rows}
    assert by["echo 500 m"].lands_in_band and by["echo 500 m"].zone_lo == 2
    assert by["reset 5 m"].lands_in_band and by["reset 5 m"].zone_lo == 10100
    assert by["leak 80k"].lands_in_band and by["leak 80k"].alias_frequency_hz == 20e3   # closed band edge
    assert not by["spur 130k"].lands_in_band
    assert by["in band 5k"].direct_in_band and by["in band 5k"].zone_lo == 1
    assert {r.name for r in tab.landing()} >= {"echo 500 m", "reset 5 m", "leak 80k", "band 95-108k"}
    assert "in band 5k" not in {r.name for r in tab.landing()}           # direct in-band content is not an alias


def test_alias_table_bands_vs_dense_fold_and_zpk_grid():
    ch, fs, boi = _chain_main(), 1e5, 20e3
    tab = M.alias_table(ch, fs, _components(), boi)
    for r in (x for x in tab.rows if not x.is_tone):
        assert r.kinds["gain_db"] == "estimate" and math.isnan(r.alias_frequency_hz)
        if r.f_hi_hz - r.f_lo_hz >= fs:
            assert r.alias_intervals_hz == ((0.0, 0.5 * fs),) and r.lands_in_band
        else:
            f = np.linspace(r.f_lo_hz, r.f_hi_hz, 20001)
            rr = np.mod(f, fs)
            a = np.minimum(rr, fs - rr)
            inside = np.zeros(a.shape, bool)
            for lo, hi in r.alias_intervals_hz:
                inside |= (a >= lo - 1e-6) & (a <= hi + 1e-6)
            assert inside.all()
            step = (r.f_hi_hz - r.f_lo_hz) / 20000
            for lo, hi in r.alias_intervals_hz:                         # interval ends are reached by folded points
                assert np.min(np.abs(a - lo)) <= step and np.min(np.abs(a - hi)) <= step
            assert r.lands_in_band == bool(np.any(a <= boi))
        # supremum of the gain over the band (test-side: fine linear + geometric grid, then bounded refinement)
        fg = np.unique(np.concatenate([np.linspace(r.f_lo_hz, r.f_hi_hz, 20001),
                                       np.geomspace(max(r.f_lo_hz, r.f_hi_hz * 1e-12), r.f_hi_hz, 20001)]))
        g_db = 20 * np.log10(np.abs(_h_zpk(ch, fg)))
        i = int(np.argmax(g_db))
        res = minimize_scalar(lambda v: -20 * math.log10(abs(_h_zpk(ch, [v])[0])),
                              bounds=(fg[max(i - 1, 0)], fg[min(i + 1, fg.size - 1)]), method="bounded",
                              options=dict(xatol=1e-9 * fg[i]))
        sup = max(float(g_db[i]), -float(res.fun))
        # R6.5-07: the strict assertion is the upper one (a grid maximum never exceeds the sup; 1e-9 dB covers the
        # rounding of two log-domain evaluations, ~1e-13 dB). The 0.01 dB lower check is NOT an oracle tolerance: it
        # is the accuracy the record claims (ESTIMATED) for the module's 1026-point grid on these bands, checked here
        assert r.gain_db <= sup + 1e-9                                  # a grid maximum never exceeds the sup
        assert r.gain_db >= sup - 0.01                                  # and is within 0.01 dB of it here
        assert r.gain_db >= 20 * math.log10(abs(_h_zpk(ch, [r.f_lo_hz])[0])) - 1e-7
    by = {r.name: r for r in tab.rows}
    assert len(by["band 45-58k"].alias_intervals_hz) == 1
    assert by["band 45-58k"].alias_intervals_hz[0] == pytest.approx((42e3, 5e4), abs=1e-9)
    assert not by["band 45-58k"].lands_in_band
    assert len(by["band 95-108k"].alias_intervals_hz) == 1
    assert by["band 95-108k"].alias_intervals_hz[0] == pytest.approx((0.0, 8e3), abs=1e-9)
    # far bands of a low-pass-terminated chain: monotone gain, the maximum is at the lower edge
    for name in ("LO feedthrough", "sum region"):
        assert by[name].gain_db == pytest.approx(20 * math.log10(abs(_h_zpk(ch, [by[name].f_lo_hz])[0])), abs=1e-6)


def test_alias_table_plane_and_refusals():
    ch = _chain_main()
    comps = [M.tone_component("t", 50.0, 1.0), M.tone_component("u", 60e3, 1.0)]
    tm = M.alias_table(ch, 1e5, comps, (100.0, 20e3))
    ta = M.alias_table(ch, 1e5, comps, (100.0, 20e3), plane="amplifier_input")
    for r_m, r_a, f in zip(tm.rows, ta.rows, (50.0, 60e3)):
        assert r_m.gain_db == pytest.approx(20 * math.log10(abs(_h_zpk(ch, [f])[0])), abs=1e-7)
        assert r_a.gain_db == pytest.approx(20 * math.log10(abs(_h_zpk(ch, [f], "amplifier_input")[0])), abs=1e-7)
    assert ta.rows[0].gain_db - tm.rows[0].gain_db > 3.0                # the HPF corner is excluded at that plane
    # a bare 6.1 filter is wrapped as IFChain(lpf=f)
    lp = F.design("butterworth", 4, 15e3)
    tb = M.alias_table(lp, 1e5, comps, 20e3)
    assert tb.rows[1].gain_db == pytest.approx(20 * math.log10(abs(_h_zpk(C.IFChain(lpf=lp), [60e3])[0])), abs=1e-7)
    # the band of interest may reach f_s/2 exactly but not beyond
    assert M.alias_table(ch, 1e5, comps, 5e4).band_of_interest_hz == (0.0, 5e4)
    for bad in [dict(band_of_interest_hz=60e3), dict(band_of_interest_hz=5e4 * (1 + 1e-12)),
                dict(band_of_interest_hz=(10e3, 5e3)),
                dict(band_of_interest_hz=math.nan), dict(fs_hz=0.0), dict(fs_hz=math.nan), dict(components=[]),
                dict(components=["tone"]), dict(plane="adc"), dict(band_of_interest_hz=(0.0, 1.0, 2.0))]:
        kw = dict(chain=ch, fs_hz=1e5, components=comps, band_of_interest_hz=20e3)
        kw.update(bad)
        with pytest.raises(ValueError):
            M.alias_table(**kw)


# ----------------------------------------------------------------------------------------------- (4) noise fold
@pytest.mark.parametrize("fs", [500.0, 2e3, 2e4, 2e6, 2e9])
def test_noise_fold_rc_closed_form(fs):
    # |H|^2 = 1 / (1 + (f/fc)^2): integral_0^F = fc arctan(F/fc), total = pi fc / 2, so the fraction above F = fs/2
    # is 1 - (2/pi) arctan(fs / (2 fc)) (derived here) = (2/pi) arctan(2 fc / fs) (arctan x + arctan 1/x = pi/2,
    # x > 0; the second form avoids cancellation for small fractions)
    fc = 1e3
    nf = M.noise_fold_fraction(C.IFChain(lpf=F.design("rc", 1, fc)), fs)
    # R6.5-07 tolerances: total (1x1 Lyapunov: a few roundings) rel 1e-12; band (1x1 matrix logarithm = arctan) rel
    # 1e-10; fraction rel 1e-8 >= 10 x (difference-form amplification total / tail <= 1/FOLD_SWITCH = 1e6) x (1x1
    # rounding ~1e-15), also >> the tail-quadrature acceptance 1e-12; the two closed forms differ by the cancellation in
    # 1 - (2/pi) arctan(.) <= EPS / 6.4e-7 ~ 4e-10 at fs = 2e9 (rel 1e-6 margin)
    want = (2.0 / math.pi) * math.atan(2 * fc / fs)
    assert want == pytest.approx(1.0 - (2.0 / math.pi) * math.atan(fs / (2 * fc)), rel=1e-6)
    assert nf.fold_fraction == pytest.approx(want, rel=1e-8)
    assert nf.total_integral_hz == pytest.approx(math.pi * fc / 2, rel=1e-12)
    assert nf.band_integral_hz == pytest.approx(fc * math.atan(fs / (2 * fc)), rel=1e-10)
    # small fractions are reported from the direct tail quadrature (relative accuracy)
    assert nf.fold_fraction_method.startswith("tail" if want < 1e-6 else "difference")
    assert nf.label == "SYNTHETIC" and "one-sided" in nf.conventions["sides"]


@pytest.mark.parametrize("n", [2, 5])
def test_noise_fold_butterworth_total_closed_form(n):
    # integral_0^inf df / (1 + (f/fc)^(2n)) = fc (pi / (2n)) / sin(pi / (2n))  (derived here, Beta integral)
    fc = 15e3
    nf = M.noise_fold_fraction(C.IFChain(gain_v=3.0, lpf=F.design("butterworth", n, fc)), 1e5)
    assert nf.total_integral_hz == pytest.approx(9.0 * fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n)),
                                                 rel=1e-10)


def _quad_split(chain, F_hz, plane="mixer"):
    g = lambda f: abs(_h_zpk(chain, [f], plane)[0]) ** 2
    pts = [x for x in (10.0, 100.0, 1e3, 1e4, 15e3, 25e3) if x < F_hz]
    band, _ = quad(g, 0.0, F_hz, points=pts or None, limit=400, epsabs=0.0, epsrel=1e-12)
    tail, _ = quad(lambda u: g(F_hz / u) * F_hz / u ** 2, 0.0, 1.0, limit=400, epsabs=0.0, epsrel=1e-12)
    return band, tail


@pytest.mark.parametrize("fs, plane", [(4e4, "mixer"), (1e5, "mixer"), (1e5, "amplifier_input"), (2e6, "mixer")])
def test_noise_fold_vs_scipy_quad(fs, plane):
    ch = _chain_main()
    band, tail = _quad_split(ch, 0.5 * fs, plane)
    nf = M.noise_fold_fraction(ch, fs, plane=plane, input_psd_v2_per_hz=4e-18)
    # Tolerances (R6.5-07): the oracle is quad with epsrel = 1e-12 (its own error ESTIMATE), the module's Lyapunov /
    # Gramian values round at O(n_states EPS) ~ 1e-14 relative. rel = 1e-9 on total / band leaves 3 decades over the
    # oracle accuracy. The fraction tail / total: the difference form (reported for fractions >= FOLD_SWITCH = 1e-6)
    # amplifies the total / band rounding by total / tail <= 1e6 (1e-14 x 1e6 = 1e-8), and the tail quadrature
    # (reported below) has panel acceptance 1e-12, so rel = 1e-6 (fraction, folded variance) and 1e-7 (tail
    # quadrature, never amplified) each keep >= 1 decade over the worst case. Fixed constants, derived here.
    assert nf.total_integral_hz == pytest.approx(band + tail, rel=1e-9)
    assert nf.band_integral_hz == pytest.approx(band, rel=1e-9)
    assert nf.fold_fraction == pytest.approx(tail / (band + tail), rel=1e-6)
    assert nf.fold_fraction_quadrature == pytest.approx(tail / (band + tail), rel=1e-7)
    assert nf.folded_variance_v2 == pytest.approx(4e-18 * tail, rel=1e-6)
    assert nf.in_band_variance_v2 == pytest.approx(4e-18 * band, rel=1e-9)
    assert nf.plane == plane and nf.nyquist_hz == 0.5 * fs


@pytest.mark.parametrize("chain", [C.IFChain(hpf=F.design("butterworth", 2, 10.0, kind="highpass")), C.IFChain()])
def test_noise_fold_refuses_infinite_power(chain):
    with pytest.raises(ValueError):
        M.noise_fold_fraction(chain, 1e5)


def test_noise_fold_other_refusals():
    ch = _chain_main()
    for kw in (dict(fs_hz=0.0), dict(fs_hz=-1.0), dict(fs_hz=math.nan), dict(fs_hz=1e5, plane="adc"),
               dict(fs_hz=1e5, input_psd_v2_per_hz=-1.0)):
        with pytest.raises(ValueError):
            M.noise_fold_fraction(ch, **kw)


# ----------------------------------------------------------------------------------------------- (5) AAF requirements
def test_design_requirements_butterworth_closed_forms_and_pairs():
    fb, att, droop = 15e3, 60.0, 1.0
    fss = [50e3, 100e3, 200e3]
    req = M.design_aaf_requirements("butterworth", [2, 4, 8], fb, att, droop, fs_hz=fss)
    for q in req.requirements:
        n = q.order
        # |H|^2 = 1 / (1 + x^(2n)): a(x) = 10 log10(1 + x^(2n)) = L  ->  x = (10^(L/10) - 1)^(1/(2n))
        # R6.5-07: the module refines crossings by brentq (xtol 1e-15, rtol 4 EPS) on the 6.1 log-domain response,
        # whose rounding moves a crossing by ~(EPS / |d a / d ln x|) ~ 1e-15 relative here; rel = 1e-10 is a margin
        xd = (10 ** (droop / 10) - 1) ** (1 / (2 * n))
        xs = (10 ** (att / 10) - 1) ** (1 / (2 * n))
        assert q.x_droop == pytest.approx(xd, rel=1e-10) and q.x_stop == pytest.approx(xs, rel=1e-10)
        assert q.fc_min_hz == pytest.approx(fb / xd, rel=1e-10)
        assert q.fs_min_hz == pytest.approx(fb * (1 + xs / xd), rel=1e-10)
    for r in req.rows:
        n = r.order
        xd = (10 ** (droop / 10) - 1) ** (1 / (2 * n))
        xs = (10 ** (att / 10) - 1) ** (1 / (2 * n))
        assert r.fc_max_hz == pytest.approx((r.fs_hz - fb) / xs, rel=1e-10)
        assert r.feasible == (fb / xd <= (r.fs_hz - fb) / xs)
        # end-to-end with an independent scipy Butterworth at a cutoff inside / at the edge of the interval
        fc = math.sqrt(r.fc_min_hz * r.fc_max_hz) if r.feasible else r.fc_min_hz
        z, p, k = signal.butter(n, 2 * math.pi * fc, analog=True, output="zpk")
        _, h = signal.freqs_zpk(z, p, k, worN=2 * math.pi * np.array([fb, r.fs_hz - fb]))
        a_fb, a_alias = -20 * np.log10(np.abs(h))
        assert a_fb <= droop + 1e-9
        assert (a_alias >= att - 1e-9) == r.feasible
        a_margin = -20 * math.log10(abs(signal.freqs_zpk(*signal.butter(n, 2 * math.pi * r.fc_min_hz, analog=True,
                                                                          output="zpk"),
                                                         worN=[2 * math.pi * (r.fs_hz - fb)])[1][0]))
        assert r.alias_margin_db == pytest.approx(a_margin - att, abs=1e-8)
    assert req.label == "SYNTHETIC" and "laboratory" in req.conventions["scope"]


def test_design_requirements_fs_min_boundary():
    fb, att, droop = 15e3, 60.0, 1.0
    q = M.design_aaf_requirements("butterworth", 4, fb, att, droop).requirements[0]
    up = M.design_aaf_requirements("butterworth", 4, fb, att, droop, fs_hz=[q.fs_min_hz * (1 + 1e-9)]).rows[0]
    dn = M.design_aaf_requirements("butterworth", 4, fb, att, droop, fs_hz=[q.fs_min_hz * (1 - 1e-9)]).rows[0]
    assert up.feasible and not dn.feasible
    nyq = M.design_aaf_requirements("butterworth", 8, fb, att, droop, fs_hz=[2 * fb]).rows[0]
    assert not nyq.feasible and "2 f_b,max" in nyq.reason


def test_design_requirements_chebyshev_closed_forms():
    rip, att = 1.0, 60.0
    eps = math.sqrt(10 ** (rip / 10) - 1)
    # |H|^2 = 1 / (1 + eps^2 T_n(x)^2), max|H| = 1. Above the band edge T_n = cosh(n arccosh x):
    # a(x) = L >= rip  ->  x = cosh(arccosh(sqrt(10^(L/10) - 1) / eps) / n).
    # Odd n, L < rip: first crossing in the ripple band, x = sin(arcsin(c) / n), c = sqrt(10^(L/10) - 1) / eps
    # (|T_n(sin(d/n))| = |cos(n arccos(sin(d/n)))| = |sin(d)| for odd n).
    for n, droop in ((3, 0.5), (5, 0.25), (4, 2.0), (6, 3.0)):
        q = M.design_aaf_requirements("chebyshev1", n, 15e3, att, droop, ripple_db=rip).requirements[0]
        xs = math.cosh(math.acosh(math.sqrt(10 ** (att / 10) - 1) / eps) / n)
        c = math.sqrt(10 ** (droop / 10) - 1) / eps
        xd = math.sin(math.asin(c) / n) if droop < rip else math.cosh(math.acosh(c) / n)
        assert q.x_stop == pytest.approx(xs, rel=1e-9)
        assert q.x_droop == pytest.approx(xd, rel=1e-9)
    # even order, droop < ripple: |H(0)| = -ripple dB already: infeasible
    r = M.design_aaf_requirements("chebyshev1", 4, 15e3, att, 0.5, fs_hz=[1e6], ripple_db=rip)
    assert r.requirements[0].x_droop == 0.0 and math.isinf(r.requirements[0].fc_min_hz)
    assert not r.requirements[0].feasible_any_fs and not r.rows[0].feasible


def test_design_requirements_bessel_vs_scipy():
    n, att, droop = 4, 50.0, 1.0
    z, p, k = signal.bessel(n, 1.0, analog=True, norm="mag", output="zpk")
    a = lambda x: -20 * math.log10(abs(signal.freqs_zpk(z, p, k, worN=[x])[1][0]))
    xd = brentq(lambda x: a(x) - droop, 1e-3, 10.0, xtol=1e-14)
    xs = brentq(lambda x: a(x) - att, 1.0, 1e3, xtol=1e-14)
    q = M.design_aaf_requirements("bessel", n, 10e3, att, droop).requirements[0]
    assert q.x_droop == pytest.approx(xd, rel=1e-9) and q.x_stop == pytest.approx(xs, rel=1e-9)


@pytest.mark.parametrize("kw", [dict(max_droop_db=70.0), dict(alias_attenuation_db=0.0), dict(f_b_max_hz=-1.0),
                                dict(fs_hz=[1e5, 0.0]), dict(family="elliptic"), dict(order=[]),
                                dict(max_droop_db=math.nan)])
def test_design_requirements_refusals(kw):
    a = dict(family="butterworth", order=4, f_b_max_hz=15e3, alias_attenuation_db=60.0, max_droop_db=1.0)
    a.update(kw)
    with pytest.raises(ValueError):
        M.design_aaf_requirements(**a)


# ----------------------------------------------------------------------------------------------- (6) sampling
def test_ideal_sample_and_refusals():
    s = M.ideal_sample(lambda t: 2.0 * np.sin(2 * math.pi * 50.0 * t), 1e3, 64, t0_s=0.25)
    k = np.arange(64)
    assert np.allclose(s.t_s, 0.25 + k / 1e3, rtol=0, atol=4 * EPS)
    assert np.array_equal(s.x, 2.0 * np.sin(2 * math.pi * 50.0 * s.t_s))
    assert s.scope == SCOPE_SAMPLING and s.label == "SYNTHETIC"
    with pytest.raises(ValueError):
        s.x[0] = 0.0
    for args in [(lambda t: t, 0.0, 4), (lambda t: t, 1e3, 0), (lambda t: t, 1e3, 2.5), ("x", 1e3, 4),
                 (lambda t: t + 0j, 1e3, 4), (lambda t: t * np.nan, 1e3, 4), (lambda t: t[:2], 1e3, 4)]:
        with pytest.raises(ValueError):
            M.ideal_sample(*args)
    tone = M.tone_signal(70.0, 1.5, 0.3)
    assert np.allclose(tone(np.array([0.0, 0.01])), 1.5 * np.cos(2 * math.pi * 70.0 * np.array([0.0, 0.01]) + 0.3))


def _exact_switched_tone(chain, f, A, ph, t, plane="mixer"):
    """y(t) for u = A cos(w t + ph), t >= 0, chain at rest: Re{c [H(jw) e^{jwt} + sum r_k e^{p_k t} / (p_k - jw)]}
    (inverse Laplace of H(s) / (s - jw) by residues; distinct poles, strictly proper)."""
    z, p, k = _zpk_chain(chain, plane)
    r = _residues(z, p, k)
    w = 2 * math.pi * f
    H = _h_zpk(chain, [f], plane)[0]
    c = A * np.exp(1j * ph)
    tr = np.array([np.sum(r * np.exp(p * tk) / (p - 1j * w)) for tk in t])
    return np.real(c * H * np.exp(1j * w * t)), np.real(c * tr), float(np.sum(np.abs(r) / np.abs(p - 1j * w)))


@pytest.mark.parametrize("f, ph", [(70e3, 0.3), (130e3, -1.1), (270e3, 2.0)])
def test_aliasing_demo_parts_a_b_c(f, ph):
    fs, n, A = 1e5, 512, 1.0
    ch = C.IFChain(lpf=F.design("butterworth", 4, 15e3))
    d = M.aliasing_demo(ch, f, A, fs, n, phase_rad=ph)
    a_ex, zone = _fold_exact(f, fs)
    s = -1.0 if zone % 2 == 0 else 1.0
    k = np.arange(n)
    t0 = float(d.t_s[0])
    assert np.allclose(d.t_s, t0 + k / fs, rtol=0, atol=8 * EPS * (t0 + n / fs))
    assert d.zone == zone and d.inverted == (zone % 2 == 0) and abs(d.alias_hz - a_ex) <= 2 * math.ulp(fs)
    # (a) the unfiltered out-of-band tone's samples equal a tone at its alias with the phase rule
    th0 = 2 * math.pi * f * t0 + ph
    tol_a = 16 * EPS * A * (2 * math.pi * f * float(d.t_s[-1]) + abs(ph) + 2 * math.pi * n + 4)
    assert np.max(np.abs(d.samples_unfiltered_v - A * np.cos(2 * math.pi * f * d.t_s + ph))) <= tol_a
    assert np.max(np.abs(d.samples_alias_tone_v - A * np.cos(2 * math.pi * a_ex * k / fs + s * th0))) <= tol_a
    assert d.max_abs_diff_a_v <= tol_a
    pad = 16
    spec = np.abs(np.fft.rfft(d.samples_unfiltered_v * np.hanning(n), n * pad))
    assert abs(np.argmax(spec) * fs / (n * pad) - a_ex) <= fs / (n * pad)
    # (b) analog chain before the sampler: exact response by residues (independent), steady state = |H(f)| A
    yss, ytr, scale = _exact_switched_tone(ch, f, A, ph, d.t_s)
    H = _h_zpk(ch, [f])[0]
    # R6.5-07: tol_b = 1e-10 relative to the response scale A (|H| + sum |r_k| / |p_k - j w|): the residue oracle
    # rounds at O(n_poles EPS) of that scale and the module's matrix exponential (scipy expm, Pade 13, well-separated
    # 6.1 poles) at O(1e-13) relative; 1e-10 leaves >= 3 decades over both. Fixed constant, justified here.
    tol_b = 1e-10 * A * (abs(H) + scale)
    assert np.max(np.abs(d.analog_output_samples_v - (yss + ytr))) <= tol_b
    assert d.predicted_alias_amplitude_v == pytest.approx(A * abs(H), rel=1e-9)
    pred = A * abs(H) * np.cos(2 * math.pi * a_ex * k / fs + s * (th0 + np.angle(H)))
    assert np.max(np.abs(d.analog_output_samples_v - pred)) <= np.max(np.abs(ytr)) + tol_a * abs(H) + tol_b
    assert np.max(np.abs(d.predicted_alias_samples_v - pred)) <= tol_a * abs(H) + tol_b
    assert d.max_abs_dev_b_v <= np.max(np.abs(ytr)) + tol_a * abs(H) + 2 * tol_b
    assert np.max(np.abs(d.transient_samples_v - ytr)) <= tol_b
    assert d.fitted_alias_amplitude_v == pytest.approx(A * abs(H), rel=1e-7)
    # (c) digital filter AFTER sampling (scipy.signal.lfilter, test-side): equal inputs -> equal outputs
    b, a = np.array([0.2]), np.array([1.0, -0.8])
    y1 = signal.lfilter(b, a, d.samples_unfiltered_v)
    y2 = signal.lfilter(b, a, d.samples_alias_tone_v)
    l1 = 0.2 / (1 - 0.8)                                                 # ||h_d||_1 of the first-order IIR
    assert np.max(np.abs(y1 - y2)) <= l1 * np.max(np.abs(d.samples_unfiltered_v - d.samples_alias_tone_v)) + 8 * EPS
    assert np.max(np.abs(d.digital_output_alias_v - y1)) <= 1e-12
    assert np.max(np.abs(d.digital_output_true_v - y2)) <= 1e-12
    assert d.max_abs_diff_c_v <= l1 * tol_a + 8 * EPS
    assert abs(d.digital_discrimination_db) <= 1e-9
    assert d.analog_discrimination_db == pytest.approx(20 * math.log10(abs(_h_zpk(ch, [a_ex])[0]) / abs(H)),
                                                       rel=1e-9)
    assert d.analog_discrimination_db > 20.0
    assert "NOT equivalent" in d.not_equivalent_note and "NOT equivalent" in d.conventions["part_c"]
    assert d.scope == SCOPE_SAMPLING and d.validity_note.startswith(SCOPE_SAMPLING) and d.label == "SYNTHETIC"


def test_aliasing_demo_transient_from_rest_and_bandpass_chain():
    # t_start = 0: the switched-on transient is large; the module's exact response must still match the residues
    fs, n, A, f, ph = 1e5, 128, 2.0, 70e3, 0.9
    ch = C.IFChain(hpf=F.design("butterworth", 2, 2e3, kind="highpass"), gain_v=-4.0,
                   lpf=F.design("bessel", 3, 15e3))
    d = M.aliasing_demo(ch, f, A, fs, n, phase_rad=ph, t_start_s=0.0, plane="mixer")
    yss, ytr, scale = _exact_switched_tone(ch, f, A, ph, d.t_s)
    tol_b = 1e-10 * A * (abs(_h_zpk(ch, [f])[0]) + scale)
    assert np.max(np.abs(ytr)) > 1e-3 * A                                # the transient matters here
    assert np.max(np.abs(d.transient_samples_v - ytr)) <= tol_b
    assert np.max(np.abs(d.analog_output_samples_v - (yss + ytr))) <= tol_b
    assert d.max_abs_transient_b_v == pytest.approx(np.max(np.abs(ytr)), rel=1e-6)
    # the plane 'amplifier_input' excludes the HPF
    d2 = M.aliasing_demo(ch, f, A, fs, n, phase_rad=ph, t_start_s=0.0, plane="amplifier_input")
    yss2, ytr2, scale2 = _exact_switched_tone(ch, f, A, ph, d2.t_s, plane="amplifier_input")
    assert np.max(np.abs(d2.analog_output_samples_v - (yss2 + ytr2))) <= 1e-10 * A * (
        abs(_h_zpk(ch, [f], "amplifier_input")[0]) + scale2)


def test_digital_filter_matches_lfilter_and_demo_refusals():
    x = np.cos(0.37 * np.arange(300)) + 0.1 * np.sin(1.9 * np.arange(300))
    for b, a in (([0.25] * 4, [1.0]), ([0.2], [1.0, -0.8]), ([0.1, 0.2, 0.1], [2.0, -1.0, 0.3])):
        assert np.max(np.abs(M.digital_filter(b, a, x) - signal.lfilter(b, a, x))) <= 1e-13
    with pytest.raises(ValueError):
        M.digital_filter([1.0], [1.0, -1.2], x)                          # unstable
    with pytest.raises(ValueError):
        M.digital_filter([1.0], [0.0, 1.0], x)
    ch = C.IFChain(lpf=F.design("butterworth", 4, 15e3))
    for args, kw in [((ch, 40e3, 1.0, 1e5, 64), {}), ((ch, 1e5, 1.0, 1e5, 64), {}), ((ch, 150e3, 1.0, 1e5, 64), {}),
                     ((ch, 70e3, 0.0, 1e5, 64), {}), ((ch, 70e3, 1.0, 1e5, 0), {}), ((ch, 70e3, 1.0, -1e5, 64), {}),
                     ((ch, 70e3, 1.0, 1e5, 64), dict(digital_a=[1.0, -1.5])), ((ch, math.nan, 1.0, 1e5, 64), {}),
                     (("chain", 70e3, 1.0, 1e5, 64), {}), ((ch, 70e3, 1.0, 1e5, 64), dict(plane="adc"))]:
        with pytest.raises(ValueError):
            M.aliasing_demo(*args, **kw)


# ----------------------------------------------------------------------------------------------- review resolution
def _burst_exact_peak(chain, f, d, A, phases, n_in=2001, t_after=3e-3, n_after=30001, plane="mixer"):
    """max_t |y(t)| of the chain (at rest) driven by A cos(w t + phi) on [0, d] only, by residues of the chain zpk
    (derived here): 0 <= t <= d: y = Re{c sum r_k (e^{jwt} - e^{p_k t}) / (jw - p_k)}; t >= d: y = Re{c sum r_k
    e^{p_k (t - d)} (e^{jwd} - e^{p_k d}) / (jw - p_k)}, c = A e^{j phi}. A grid maximum is <= the true sup."""
    z, p, k = _zpk_chain(chain, plane)
    r = _residues(z, p, k)
    w = 2 * math.pi * f
    t1 = np.linspace(0.0, d, n_in)
    t2 = d + np.linspace(0.0, t_after, n_after)
    best = 0.0
    for ph in phases:
        c = A * np.exp(1j * ph)
        y1 = np.real(c * ((np.exp(1j * w * t1)[:, None] - np.exp(np.outer(t1, p))) @ (r / (1j * w - p))))
        coef = r * (np.exp(1j * w * d) - np.exp(p * d)) / (1j * w - p)
        y2 = np.real(c * (np.exp(np.outer(t2 - d, p)) @ coef))
        best = max(best, float(np.max(np.abs(y1))), float(np.max(np.abs(y2))))
    return best


def _burst_bound_test_side(chain, A, d, f, tone, plane="mixer"):
    """Bound of the record (derived independently here from Young's inequality and one integration by parts):
    sup|y| <= A |G_v| min_j [min(d hsup_j, (2 hsup_j + dh1_j)/w) prod_{k != j} (|D_k| + h1_k)] (j strictly proper),
    also <= A |G_v| prod_k (|D_k| + h1_k); section norms: 6.2a certified enclosures if_chain.modes."""
    from fmcwsim import if_chain as ICH
    ms = [ICH.modes(x) for x in _filters(chain, plane)]
    N = [abs(m.D) + m.h1_upper for m in ms]
    best = A * abs(chain.gain_v) * float(np.prod(N))
    for j, m in enumerate(ms):
        if m.D != 0.0:
            continue
        sec = d * m.hsup_upper
        if tone:
            sec = min(sec, (2 * m.hsup_upper + m.dh1_upper) / (2 * math.pi * f))
        best = min(best, A * abs(chain.gain_v) * sec * float(np.prod(N[:j] + N[j + 1:])))
    return best


def test_alias_table_reset_burst_flagged_and_bounded_vs_exact_residues():
    # R6.5-01: chain of record section 7 (EXAMPLE): HPF RC 1 Hz, G_v = 100, Butterworth-4 15 kHz, Butterworth-4 20 kHz
    ch = C.IFChain(hpf=F.design("rc", 1, 1.0, kind="highpass"), gain_v=100.0, lpf=F.design("butterworth", 4, 15e3),
                   post=(F.design("butterworth", 4, 20e3),))
    B, Tc, fs = 505e6, 20e-3, 1e5
    d = 2 * 5.0 / C0
    tb = M.transition_beat("reset 5 m", B, Tc, d, 1.0)
    assert tb.duration_s == d and tb.repetition_s == Tc and tb.is_burst
    tab = M.alias_table(ch, fs, [tb, M.tone_component("long 60k", 60e3, 1.0)], 20e3)
    row, cont = tab.rows
    # settling scale: 1 / min|Re p| over the LOW-PASS sections (test-side from the 6.1 poles)
    sig = min(float(np.min(-x.poles_rad_s.real)) for x in (ch.lpf,) + ch.post)
    assert row.settling_scale_s == pytest.approx(1.0 / sig, rel=1e-12)
    assert not row.steady_state_applicable and math.isnan(row.aliased_amplitude_v)
    assert row.steady_state_amplitude_v == pytest.approx(abs(_h_zpk(ch, [row.f_lo_hz])[0]), rel=1e-8)
    assert cont.steady_state_applicable and math.isnan(cont.burst_output_bound_v) and cont.burst_alias_intervals_hz is None
    # the burst main lobe (2/d = 60 MHz wide) covers many f_s: its image is the whole Nyquist band
    assert row.burst_alias_intervals_hz == ((0.0, 0.5 * fs),) and row.aliased_into_band
    # exact switched-burst response (residues, 12 phases) vs the steady-state factor and vs the reported bound
    peak = _burst_exact_peak(ch, row.f_lo_hz, d, 1.0, np.linspace(0, 2 * math.pi, 13)[:-1], t_after=2e-3,
                             n_after=20001)
    assert peak >= 1e30 * row.steady_state_amplitude_v                 # |H| A misses the burst by > 600 dB here
    assert peak <= row.burst_output_bound_v                             # grid max <= true sup <= bound
    assert row.burst_output_bound_v == pytest.approx(_burst_bound_test_side(ch, 1.0, d, row.f_lo_hz, True),
                                                     rel=1e-12)
    assert row.kinds["burst_output_bound_v"] == "bound" and "BURST" in row.validity_note


@pytest.mark.parametrize("f, d", [(2.0e6, 1.1e-6), (3.0e5, 7.3e-6)])
def test_alias_table_scaled_burst_bound_vs_exact_residues(f, d):
    # scaled bursts where the transient is resolvable; single 6.1 section and an HPF + gain + 2-section chain
    for ch in (C.IFChain(lpf=F.design("butterworth", 4, 15e3)),
               C.IFChain(hpf=F.design("rc", 1, 100.0, kind="highpass"), gain_v=-50.0,
                         lpf=F.design("butterworth", 4, 15e3), post=(F.design("chebyshev1", 3, 25e3, ripple_db=1.0),))):
        comp = M.OutOfBandComponent("burst", "user_tone", f, f, 0.7, duration_s=d, repetition_s=1e-3)
        r = M.alias_table(ch, 1e5, [comp], 20e3).rows[0]
        assert not r.steady_state_applicable
        peak = _burst_exact_peak(ch, f, d, 0.7, np.linspace(0, 2 * math.pi, 9)[:-1], n_in=4001, t_after=1e-3,
                                 n_after=20001)
        assert peak <= r.burst_output_bound_v
        assert r.burst_output_bound_v == pytest.approx(_burst_bound_test_side(ch, 0.7, d, f, True), rel=1e-12)
        assert peak > 1e3 * r.steady_state_amplitude_v                   # steady state is not the burst output
        # the burst main lobe [f - 1/d, f + 1/d] (narrower than f_s here) folded: dense folding test-side
        lo, hi = f - 1 / d, f + 1 / d
        g = np.linspace(lo, hi, 200001)
        a = np.minimum(np.mod(g, 1e5), 1e5 - np.mod(g, 1e5))
        if hi - lo < 1e5:
            inside = np.zeros(a.shape, bool)
            for x, y in r.burst_alias_intervals_hz:
                inside |= (a >= x - 1e-6) & (a <= y + 1e-6)
            assert inside.all()
        assert r.aliased_into_band == bool(np.any(a <= 20e3))


def test_alias_table_steady_state_threshold_and_swept_burst():
    ch = C.IFChain(lpf=F.design("butterworth", 4, 15e3))
    t_set = 1.0 / float(np.min(-ch.lpf.poles_rad_s.real))
    mk = lambda d: M.OutOfBandComponent("b", "user_tone", 60e3, 60e3, 1.0, duration_s=d)
    up, dn = M.alias_table(ch, 1e5, [mk(30 * t_set * (1 + 1e-9)), mk(30 * t_set * (1 - 1e-9))], 20e3).rows
    assert up.steady_state_applicable and up.aliased_amplitude_v == pytest.approx(
        abs(_h_zpk(ch, [60e3])[0]), rel=1e-8)
    assert not dn.steady_state_applicable and math.isnan(dn.aliased_amplitude_v)
    # sawtooth with T_idle >= |D|: a swept burst [B - S|D|, B]; only the d-term of the bound applies (no fixed w)
    tb = M.transition_beat("end", 4e6, 1e-3, 2e-6, 0.5, t_idle_s=1e-4)
    assert tb.duration_s == 2e-6 and tb.repetition_s == pytest.approx(1.1e-3, rel=1e-15)
    r = M.alias_table(ch, 1e5, [tb], 20e3).rows[0]
    assert not r.steady_state_applicable
    assert r.burst_output_bound_v == pytest.approx(_burst_bound_test_side(ch, 0.5, 2e-6, 0.0, False), rel=1e-12)
    # swept regions u / s: the chirp-reset transient is flagged as omitted (quasi-static rows)
    rows = M.alias_table(ch, 1e5, [M.feedthrough_component("u", 2.4e9, 2e8, 1e-2), M.sum_component("s", 2.4e9, 2e8,
                                                                                                    1e-3),
                                   M.feedthrough_component("cw", 2.4e9, 0.0, 1e-2)], 20e3).rows
    assert rows[0].reset_transient_omitted and rows[1].reset_transient_omitted and not rows[2].reset_transient_omitted
    assert "R6.0-01" in M.ALIAS_TABLE_CONVENTIONS["band"] and "OMITTED" in M.ALIAS_TABLE_CONVENTIONS["band"]
    with pytest.raises(ValueError):
        M.OutOfBandComponent("b", "user_tone", 1.0, 1.0, 1.0, duration_s=-1.0)
    with pytest.raises(ValueError):
        M.OutOfBandComponent("b", "user_tone", 1.0, 1.0, 1.0, repetition_s=0.0)


def test_alias_table_aliased_into_band_excludes_direct_content():
    # R6.5-02: zone-1 content is direct, never an alias; a straddling band aliases only through its part >= f_s/2
    ch, fs = _chain_main(), 1e5
    comps = [M.tone_component("t5k", 5e3, 1.0), M.OutOfBandComponent("b15-85k", "user_tone", 15e3, 85e3, 1.0),
             M.OutOfBandComponent("b15-60k", "user_tone", 15e3, 60e3, 1.0),
             M.OutOfBandComponent("b55-75k", "user_tone", 55e3, 75e3, 1.0), M.tone_component("t90k", 90e3, 1.0)]
    tab = M.alias_table(ch, fs, comps, (1e3, 20e3))
    by = {r.name: r for r in tab.rows}
    for r in tab.rows:                                                  # dense folding of the part f >= f_s/2
        g = np.linspace(max(r.f_lo_hz, 0.5 * fs), r.f_hi_hz, 20001) if r.f_hi_hz >= 0.5 * fs else np.array([])
        a = np.minimum(np.mod(g, fs), fs - np.mod(g, fs))
        assert r.aliased_into_band == bool(np.any((a >= 1e3) & (a <= 20e3)))
    assert by["t5k"].lands_in_band and by["t5k"].direct_in_band and not by["t5k"].aliased_into_band
    assert by["b15-85k"].direct_in_band and by["b15-85k"].aliased_into_band
    assert by["b15-60k"].lands_in_band and not by["b15-60k"].aliased_into_band
    assert not by["b55-75k"].lands_in_band and not by["b55-75k"].aliased_into_band
    assert by["t90k"].aliased_into_band
    assert {r.name for r in tab.landing()} == {"b15-85k", "t90k"} == {r.name for r in tab.aliased_into_band()}


def test_alias_table_burst_main_lobe_lands_and_long_burst_bound():
    # R6.5-01 / R6.5-02 consistency. A short burst at 60 kHz (d = 20 us, 1/d = 50 kHz): its narrowband alias is 40 kHz
    # (outside [0, 20] kHz) but its main lobe [10, 110] kHz is f_s wide, so its folded image is the whole Nyquist band:
    # it lands AND aliases into the band. aliased_into_band must imply lands_in_band on every row.
    ch, fs = C.IFChain(lpf=F.design("butterworth", 4, 15e3)), 1e5
    sigma = float(np.min(-ch.lpf.poles_rad_s.real))                     # test-side, from the 6.1 poles
    d_long = 60.0 / sigma                                               # 2 x the steady-state threshold 30 / sigma
    comps = [M.OutOfBandComponent("short60k", "user_tone", 60e3, 60e3, 1.0, duration_s=20e-6),
             M.OutOfBandComponent("long60k", "user_tone", 60e3, 60e3, 1.0, duration_s=d_long),
             M.transition_beat("end", 4e6, 1e-3, 2e-6, 0.5, t_idle_s=1e-4)] + _components()
    for boi in (20e3, (1e3, 20e3), 5e4):
        tab = M.alias_table(ch, fs, comps, boi)
        for r in tab.rows:
            assert r.lands_in_band or not r.aliased_into_band
    tab = M.alias_table(ch, fs, comps, 20e3)
    by = {r.name: r for r in tab.rows}
    s = by["short60k"]
    a_ex, _ = _fold_exact(60e3, fs)
    assert a_ex == 40e3 and not s.steady_state_applicable and not s.direct_in_band
    assert s.burst_alias_intervals_hz == ((0.0, 0.5 * fs),) and s.aliased_into_band and s.lands_in_band
    # long burst: steady state applies inside it (|H| A reported); the bound of the WHOLE output of one burst (switch-on
    # and switch-off transients included, which |H| A omits) is reported and encloses the exact residue response
    L = by["long60k"]
    H = abs(_h_zpk(ch, [60e3])[0])
    assert L.steady_state_applicable and L.aliased_amplitude_v == pytest.approx(H, rel=1e-8)
    assert "switch-on" in L.validity_note and L.kinds["burst_output_bound_v"].startswith("bound")
    assert L.burst_output_bound_v == pytest.approx(_burst_bound_test_side(ch, 1.0, d_long, 60e3, True), rel=1e-12)
    n_in = 40001
    peak = _burst_exact_peak(ch, 60e3, d_long, 1.0, np.linspace(0, 2 * math.pi, 9)[:-1], n_in=n_in, t_after=5e-4,
                             n_after=5001)
    assert peak <= L.burst_output_bound_v
    # on the settled half of the burst (sigma t >= 30, transient <= sum|r| / |p - jw| e^-30) the grid maximum of the
    # steady-state cosine is >= |H| cos(w dt / 2); the burst does reach its steady-state amplitude
    w, dt = 2 * math.pi * 60e3, d_long / (n_in - 1)
    z, p, k = _zpk_chain(ch)
    remnant = float(np.sum(np.abs(_residues(z, p, k)) / np.abs(p - 1j * w))) * math.exp(-30.0)
    assert peak >= H * math.cos(w * dt / 2) - remnant
    # its main lobe [60 kHz -/+ 1/d] is narrow: folded test-side by hand to [40 kHz -/+ 1/d], outside [0, 20] kHz
    assert len(L.burst_alias_intervals_hz) == 1
    assert L.burst_alias_intervals_hz[0] == pytest.approx((40e3 - 1 / d_long, 40e3 + 1 / d_long), rel=1e-12)
    assert not L.aliased_into_band and not L.lands_in_band


def test_noise_fold_kinds_follow_the_reported_method():
    # R6.5-03: the tail quadrature (estimate) is reported for small fractions; the kind must say so
    rc = C.IFChain(lpf=F.design("rc", 1, 1e3))
    lo = M.noise_fold_fraction(rc, 2e3, input_psd_v2_per_hz=1e-18)
    hi = M.noise_fold_fraction(rc, 2e9, input_psd_v2_per_hz=1e-18)
    assert lo.fold_fraction_method.startswith("difference") and hi.fold_fraction_method.startswith("tail")
    assert lo.kinds["fold_fraction"] == "deterministic_value" and lo.kinds["folded_variance_v2"] == "expected_value"
    assert hi.kinds["fold_fraction"].startswith("estimate") and hi.kinds["folded_variance_v2"].startswith("estimate")
    for nf in (lo, hi):
        assert nf.tail_quadrature_rel_error_estimate == pytest.approx(
            nf.tail_quadrature_error_estimate_hz / nf.tail_integral_quadrature_hz, rel=1e-15)
        assert nf.nyquist_band_variance_v2 == nf.in_band_variance_v2
    # the estimated relative error is consistent with the closed-form error of the reported fraction (RC)
    want = (2.0 / math.pi) * math.atan(2 * 1e3 / 2e9)
    assert abs(hi.fold_fraction - want) / want <= max(10 * hi.tail_quadrature_rel_error_estimate, 64 * EPS)


@pytest.mark.parametrize("fs", [4e4, 1e5, 1e6])
def test_noise_fold_repeated_poles_vs_scipy_quad(fs):
    # R6.5-06: two identical Butterworth-4 sections (every pole doubled); same oracle and tolerances as
    # test_noise_fold_vs_scipy_quad (quad epsrel = 1e-12; 1e-9 / 1e-6 leave >= 3 decades for the Gramian rounding)
    ch = C.IFChain(lpf=F.design("butterworth", 4, 15e3), post=(F.design("butterworth", 4, 15e3),))
    band, tail = _quad_split(ch, 0.5 * fs)
    nf = M.noise_fold_fraction(ch, fs)
    assert nf.total_integral_hz == pytest.approx(band + tail, rel=1e-9)
    assert nf.band_integral_hz == pytest.approx(band, rel=1e-9)
    assert nf.fold_fraction == pytest.approx(tail / (band + tail), rel=1e-6)


@pytest.mark.parametrize("f_hp", [1.0, 0.05])
def test_aliasing_demo_default_start_with_hpf_vs_residues(f_hp):
    # R6.5-06: the default t_start = 30 / min|Re p| is set by the slow HPF pole (4.8 s / 95 s here)
    fs, n, A, f, ph = 1e5, 128, 1.0, 70e3, 0.4
    ch = C.IFChain(hpf=F.design("rc", 1, f_hp, kind="highpass"), lpf=F.design("butterworth", 4, 15e3))
    d = M.aliasing_demo(ch, f, A, fs, n, phase_rad=ph)
    assert float(d.t_s[0]) == pytest.approx(30.0 / (2 * math.pi * f_hp), rel=1e-9)
    yss, ytr, scale = _exact_switched_tone(ch, f, A, ph, d.t_s)
    H = abs(_h_zpk(ch, [f])[0])
    # argument rounding: both the module and the oracle evaluate w t with |w t| <= 2 pi f t_max (one rounding each,
    # amplified by the argument) on terms of size A (|H| + scale); 8 EPS per unit of argument covers both
    tol = 8 * EPS * (2 * math.pi * f * float(d.t_s[-1]) + 2 * math.pi * n + 4) * A * (H + scale) + 1e-10 * A * (H + scale)
    assert np.max(np.abs(d.analog_output_samples_v - (yss + ytr))) <= tol
    assert d.fitted_alias_amplitude_v == pytest.approx(A * H, rel=1e-6)


def test_untested_refusal_paths(monkeypatch):
    # R6.5-06: f / f_s >= 2**50 in alias_table and aliasing_demo; the band + tail consistency refusal
    ch = C.IFChain(lpf=F.design("butterworth", 4, 15e3))
    with pytest.raises(ValueError):
        M.alias_table(ch, 1.0, [M.tone_component("x", 2.0 ** 51, 1.0)], 0.5)
    with pytest.raises(ValueError):
        M.aliasing_demo(ch, 2.0 ** 51, 1.0, 1.0, 16)
    monkeypatch.setattr(M, "FOLD_CONSISTENCY_REL", -1.0)                 # any consistency value now exceeds it
    with pytest.raises(ValueError, match="inconsistent"):
        M.noise_fold_fraction(ch, 1e5)


def test_result_metadata_and_read_only():
    ch = _chain_main()
    objs = [M.alias_frequency(1e3, 1e4), M.fb_max(1e12, 1e-7), M.alias_table(ch, 1e5, _components(), 20e3),
            M.noise_fold_fraction(ch, 1e5), M.design_aaf_requirements("rc", 1, 1e3, 20.0, 1.0, fs_hz=[1e5]),
            M.aliasing_demo(C.IFChain(lpf=F.design("rc", 1, 1e3)), 7e3, 1.0, 1e4, 32)]
    # R6.5-04: the rows of the alias table and of the design result carry the contract metadata themselves
    objs += list(objs[2].rows) + list(objs[4].requirements) + list(objs[4].rows)
    for o in objs:
        assert o.label == "SYNTHETIC" and SCOPE_SAMPLING in o.scope
        for attr in ("units", "kinds", "conventions", "scope", "validity_note"):
            assert getattr(o, attr)
        for v in o.kinds.values():
            assert v.split(" ")[0] in ("deterministic_value", "deterministic_transfer", "expected_value", "bound",
                                       "indicator", "estimate", "parameter", "coordinate", "time_averaged",
                                       "representation")            # CONTRACTS section 3 vocabulary
    d = objs[5]
    for arr in (d.t_s, d.samples_unfiltered_v, d.analog_output_samples_v, d.digital_output_alias_v):
        with pytest.raises(ValueError):
            arr[0] = 0.0
    assert "NOT equivalent" in M.NOT_EQUIVALENT_NOTE and M.SCOPE_SAMPLING == SCOPE_SAMPLING
