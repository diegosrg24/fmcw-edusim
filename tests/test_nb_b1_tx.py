"""Stage 2, increment 2.1 — ideal TX amplifier (Generator -> TX). SYNTHETIC.

Predictions (written before the first run): docs/reviews/2.1_tx_amplifier_validation.md, P1-P9.
Oracles are independent of fmcwsim.transmitter: closed forms, an independently written phase per interval, and
scipy quadrature. Stage 1 objects are used only as the generator under test (Stage 1 is COMPLETE).
"""
import math
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
TWO_PI = 2.0 * math.pi


def _gens():
    """(name, waveform, phase models) for the four Stage 1 waveforms at the educational scale."""
    return [("sawtooth", wf.make_waveform(wf.example_scaled("sawtooth")), ("vco", "reset")),
            ("triangle", wf.make_waveform(wf.example_scaled("triangle")), ("vco", "reset")),
            ("cw", wf.example_cw_scaled(), ("vco",)),
            ("sfcw", wf.example_sfcw_scaled(), ("continuous", "coherent", "reset"))]


def _grid(w):
    fs = 40e3                                       # > 2 f_max for every scaled example (f_max <= 5 kHz)
    return np.arange(-int(0.05 * fs), int(0.05 * fs)) / fs, fs


CFG = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)   # EXAMPLE values


def test_p1_frequency_is_unchanged_bit_identical():
    for name, g, _ in _gens():
        t, _ = _grid(g)
        T = tx.Transmitter(g, CFG, A_in=0.3)
        assert np.array_equal(T.inst_frequency(t), g.inst_frequency(t)), name


def test_p2_phase_offset_is_theta_to_rounding():
    """phi_TX - phi_gen = theta. One float addition and one subtraction: |error| <= eps (|phi| + |theta|) (each
    operation contributes at most 0.5 ulp of its result, and both results are <= |phi| + |theta| in magnitude)."""
    for name, g, models in _gens():
        t, _ = _grid(g)
        T = tx.Transmitter(g, CFG)
        for m in models:
            for phi0 in (0.0, -1.3):
                pg = g.phase(t, model=m, phi0=phi0)
                d = T.phase(t, model=m, phi0=phi0) - pg - CFG.phase_rad
                assert np.all(np.abs(d) <= EPS * (np.abs(pg) + abs(CFG.phase_rad))), (name, m, np.max(np.abs(d)))


def test_p3_signal_equals_independent_formula():
    """s_TX = g A (cos phi cos theta - sin phi sin theta), phi from the generator. Error budget (absolute, in units
    of g A): argument rounding of phi + theta <= 0.5 eps (|phi| + |theta|), plus a few ulp from cos/sin evaluation and
    the products/sum (<= 8 eps in total, generous). Tolerance g A [eps (|phi| + |theta|) + 8 eps]."""
    for name, g, models in _gens():
        t, fs = _grid(g)
        T = tx.Transmitter(g, CFG, A_in=0.3)
        gA = 10 ** (CFG.gain_db / 20) * 0.3
        th = CFG.phase_rad
        for m in models:
            ph = g.phase(t, model=m)
            ref = gA * (np.cos(ph) * math.cos(th) - np.sin(ph) * math.sin(th))
            s = T.signal(t, fs=fs, model=m)
            tol = gA * (EPS * (np.abs(ph) + abs(th)) + 8 * EPS)
            assert np.all(np.abs(s - ref) <= tol), (name, m)


def test_p4_unity_tx_is_bit_identical_to_the_generator():
    """Limiting case G_PA = 0 dB, theta = 0: g = 10**0 = 1.0 exactly and phi + 0.0 = phi, so the TX output must be the
    generator output bit for bit (also the instantaneous frequency)."""
    for name, g, models in _gens():
        t, fs = _grid(g)
        T = tx.Transmitter(g, tx.TxConfig(), A_in=0.25)
        assert T.A_out == 0.25 and T.cfg.amplitude_gain == 1.0
        for m in models:
            assert np.array_equal(T.signal(t, fs=fs, model=m), g.signal(t, A=0.25, fs=fs, model=m)), (name, m)


def test_p5_power_bookkeeping_and_anchor():
    """P_t = A_out^2/(2 R): 1 V into 50 ohm is 10 mW = 10 dBm (analytic anchor). P_t = G_PA P_in and
    P_t[dBm] = P_in[dBm] + G_PA[dB]: g^2 vs 10^(G/10) differ by a few rounding steps (rel <= 8 eps); the dB relation
    holds to 1e-12 dB (log10 conditioning of the 8 eps relative error: 10/ln10 * 8 eps ~ 8e-15 dB)."""
    T = tx.Transmitter(wf.example_cw_scaled(), tx.TxConfig(), A_in=1.0)
    assert math.isclose(T.P_t, 10e-3, rel_tol=2 * EPS) and abs(tx.watts_to_dbm(T.P_t) - 10.0) <= 1e-12
    assert T.p_inst_max == 2 * T.P_t
    for gdb in (-30.0, -3.0, 0.0, 3.0, 13.0, 30.0):
        for A in (1e-3, 0.1, 2.0):
            c = tx.TxConfig(gain_db=gdb, R_load=75.0)
            T = tx.Transmitter(wf.example_cw_scaled(), c, A_in=A)
            assert math.isclose(c.amplitude_gain ** 2, c.power_gain, rel_tol=8 * EPS)
            assert math.isclose(T.P_t, c.power_gain * T.P_in, rel_tol=8 * EPS)
            assert abs(tx.watts_to_dbm(T.P_t) - tx.watts_to_dbm(T.P_in) - gdb) <= 1e-12


def test_p6_cascade_equals_one_stage():
    a, b = tx.TxConfig(gain_db=20.0, phase_rad=0.4), tx.TxConfig(gain_db=-6.5, phase_rad=-1.1)
    c = tx.cascade(a, b)
    assert c.gain_db == 13.5 and math.isclose(c.phase_rad, -0.7, rel_tol=0, abs_tol=2 * EPS)
    g = wf.make_waveform(wf.example_scaled("triangle"))
    t, fs = _grid(g)
    ph = g.phase(t)
    ref = a.amplitude_gain * b.amplitude_gain * 0.5 * np.cos(ph + 0.4 - 1.1)
    s = tx.Transmitter(g, c, A_in=0.5).signal(t, fs=fs)
    gA = c.amplitude_gain * 0.5
    assert np.all(np.abs(s - ref) <= gA * (2 * EPS * (np.abs(ph) + 1.5) + 8 * EPS))
    with pytest.raises(ValueError):
        tx.cascade(a, tx.TxConfig(R_load=75.0))
    with pytest.raises(ValueError):
        tx.cascade()
    # re-verification W4: phases summing beyond 2 pi are not wrapped
    big = tx.cascade(tx.TxConfig(phase_rad=5.0), tx.TxConfig(phase_rad=4.0), tx.TxConfig(phase_rad=-20.5))
    assert big.phase_rad == -11.5


# ---- P7: time-averaged power vs the convention, with the derived bound ------------------------------------
def _phase_ind(name, t):
    """Independently written phase [rad] of repetition 0 (t in [0, T_rep)) for phi0 = 0, continuous conventions.
    Parameters copied from the example definitions (not from the implementation's phase code)."""
    if name == "sawtooth":
        f0, B, Tc = 1e3, 4e3, 10e-3; S = B / Tc
        return TWO_PI * (f0 * t + 0.5 * S * t * t) if t < Tc else \
            TWO_PI * (f0 * Tc + 0.5 * S * Tc * Tc) + TWO_PI * f0 * (t - Tc)
    if name == "triangle":
        f0, B, Tc = 1e3, 4e3, 10e-3; S = B / Tc
        if t < Tc:
            return TWO_PI * (f0 * t + 0.5 * S * t * t)
        u = t - Tc
        return TWO_PI * (f0 * Tc + 0.5 * S * Tc * Tc) + TWO_PI * ((f0 + B) * u - 0.5 * S * u * u)
    if name == "cw":
        return TWO_PI * 1e3 * t
    if name == "sfcw":      # continuous convention: phase accumulates step by step
        f0, df, Ts = 1e3, 500.0, 2.5e-3
        k = min(int(t // Ts), 7)
        acc = sum(TWO_PI * (f0 + j * df) * Ts for j in range(k))
        return acc + TWO_PI * (f0 + k * df) * (t - k * Ts)
    raise ValueError(name)


def _intervals(name):
    """(edges of the monotone-frequency intervals over one repetition, f_lo of each interval) [s], [Hz]."""
    if name == "sawtooth":
        return [0.0, 10e-3, 12.25e-3], [1e3, 1e3]
    if name == "triangle":
        return [0.0, 10e-3, 20e-3], [1e3, 1e3]          # up ramp f_lo = f0; down ramp f_lo = f0 (end)
    if name == "cw":
        return [0.0, 12.25e-3], [1e3]
    if name == "sfcw":
        return [k * 2.5e-3 for k in range(9)], [1e3 + 500.0 * k for k in range(8)]
    raise ValueError(name)


def _quad(f, edges):
    tot = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        v, err = quad(f, a, b, limit=2000, epsabs=1e-14, epsrel=1e-12)
        assert err < 1e-12
        tot += v
    return tot


def test_p7_time_average_power_matches_derived_deviation_and_bound():
    """Time average of p(t) over one repetition W: P_t (1 + eps_W), eps_W = (1/W) int cos(2 phi + 2 theta) dt, and
    |eps_W| <= (1/W) sum_k 1/(2 pi f_lo,k) over the monotone-frequency intervals (derivation in the validation
    record). The left side uses the implementation (instantaneous_power); eps_W uses the independent phase.
    Tolerance 1e-9 relative: quad is asked for 1e-12 per interval (error estimates asserted < 1e-12) on integrands
    bounded by 1; the phase rounding (~eps * 300 rad ~ 7e-14 rad) is far below it."""
    th = 0.7
    out = {}
    for name, g, _ in _gens():
        T = tx.Transmitter(g, tx.TxConfig(gain_db=13.0, phase_rad=th), A_in=0.3)
        edges, flo = _intervals(name)
        W = edges[-1] - edges[0]
        m = "vco" if name != "sfcw" else "continuous"
        avg = _quad(lambda t: float(T.instantaneous_power(t, model=m)), edges) / W
        eps_ind = _quad(lambda t: math.cos(2 * _phase_ind(name, t) + 2 * th), edges) / W
        assert abs(avg / T.P_t - (1.0 + eps_ind)) <= 1e-9, (name, avg / T.P_t - 1, eps_ind)
        bound = sum(1.0 / (TWO_PI * f) for f in flo) / W
        assert abs(eps_ind) <= bound, (name, eps_ind, bound)
        out[name] = (eps_ind, bound)
    # CW closed form: eps_W = [sin(2 phi(W) + 2 th) - sin(2 th)] / (4 pi f0 W)
    W = 12.25e-3
    cf = (math.sin(2 * TWO_PI * 1e3 * W + 2 * th) - math.sin(2 * th)) / (2 * TWO_PI * 1e3 * W)
    assert abs(out["cw"][0] - cf) <= 1e-11
    # the deviation is not negligible at the educational scale (prediction: |eps| of order 1e-3 to 1e-2)
    assert max(abs(e) for e, _ in out.values()) > 1e-4


def test_p8_limiting_cases_of_the_average():
    """CW: eps_W = 0 when 2 f0 W is an integer (whole half-periods of cos^2); |eps_W| <= 1/(2 pi f0 W) -> 0 as
    f0 W grows; at the lab-like EXAMPLE CW (2.1475 GHz) over 20 ms the bound is 3.7e-9 (negligible)."""
    th = 0.7
    for f0, W in ((1e3, 12.5e-3), (1e3, 12.0e-3), (37.0, 0.5)):
        cf = (math.sin(2 * TWO_PI * f0 * W + 2 * th) - math.sin(2 * th)) / (2 * TWO_PI * f0 * W)
        assert abs(cf) <= 1e-12
    bounds = [1 / (TWO_PI * f0 * 12.25e-3) for f0 in (1e3, 1e4, 1e5)]
    assert bounds[0] / bounds[1] == pytest.approx(10.0) and bounds[1] / bounds[2] == pytest.approx(10.0)
    assert 1 / (TWO_PI * wf.example_cw_lab_like().f0 * 20e-3) < 4e-9


def test_p9_peak_instantaneous_power_is_twice_p_t():
    """p(t) <= A_out^2 / R = 2 P_t, reached where cos = +-1. On the CW grid t = k / (2 f0) the carrier is at a peak
    (cos(pi k) = +-1 up to the phase rounding ~ eps * 2 pi f0 |t| <= 1e-13 rad, so 1 - cos^2 <= 1e-26)."""
    for name, g, models in _gens():
        T = tx.Transmitter(g, CFG, A_in=0.3)
        t, fs = _grid(g)
        p = T.instantaneous_power(t, fs=fs)
        assert np.all(p <= T.p_inst_max * (1 + 4 * EPS)) and T.p_inst_max == pytest.approx(2 * T.P_t, rel=4 * EPS)
    c0 = tx.Transmitter(wf.example_cw_scaled(), tx.TxConfig(gain_db=13.0), A_in=0.3)
    tk = np.arange(0, 200) / 2e3
    p = c0.instantaneous_power(tk, strict=False)    # 2 kHz grid = 2 f0: deliberately at the peaks, not a sampling
    assert np.allclose(p, c0.p_inst_max, rtol=1e-12, atol=0)


def test_p10_generator_domain_and_guard_are_inherited():
    for name, g, models in _gens():
        T = tx.Transmitter(g, CFG)
        assert T.t_lim == g.t_lim
        t = np.array([0.0, 1e-3, np.nan, 2e-3])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            s = T.signal(t, strict=False)
        assert np.isnan(s[2]) and np.all(np.isfinite(s[[0, 1, 3]]))
        # same refusals as the generator: a too-coarse grid and a too-low fs
        coarse = np.arange(0, 50) / (1.5 * g.f_max)
        with pytest.raises(ValueError):
            g.signal(coarse)
        with pytest.raises(ValueError):
            T.signal(coarse)
        with pytest.raises(ValueError):
            T.signal(np.arange(10) / 1e5, fs=1.9 * g.f_max)
        if math.isfinite(g.t_lim):
            with pytest.raises(ValueError):
                T.signal(np.array([0.0, g.t_lim]), strict=False)
            with pytest.raises(ValueError):
                T.phase(np.array([g.t_lim]))
        # re-verification W4: the guard also acts through instantaneous_power (fs forwarded, strict honoured)
        with pytest.raises(ValueError):
            T.instantaneous_power(coarse)
        with pytest.raises(ValueError):
            T.instantaneous_power(np.arange(10) / 1e5, fs=1.9 * g.f_max)


def test_p11_parameter_validation():
    g = wf.example_cw_scaled()
    for bad in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            tx.TxConfig(gain_db=bad)
        with pytest.raises(ValueError):
            tx.TxConfig(phase_rad=bad)
        with pytest.raises(ValueError):
            tx.Transmitter(g, A_in=bad)
    for bad in (True, 1 + 0j, "3", None, np.array([1.0]), [1.0]):
        with pytest.raises(TypeError):
            tx.TxConfig(gain_db=bad)
        with pytest.raises(TypeError):
            tx.Transmitter(g, A_in=bad)
    for bad in (0.0, -50.0):
        with pytest.raises(ValueError):
            tx.TxConfig(R_load=bad)
    with pytest.raises(ValueError):
        tx.Transmitter(g, A_in=-1.0)
    with pytest.raises(TypeError):
        tx.Transmitter(wf.example_scaled("sawtooth"))      # a ChirpConfig is not a Waveform
    c = tx.TxConfig(gain_db=np.float32(3.0), phase_rad=np.int64(1), R_load=50)
    assert type(c.gain_db) is float and c.phase_rad == 1.0 and c.R_load == 50.0


def test_p12_linearity_in_the_input_amplitude():
    g = wf.make_waveform(wf.example_scaled("sawtooth"))
    t, fs = _grid(g)
    s1 = tx.Transmitter(g, CFG, A_in=1.0).signal(t, fs=fs)
    for a in (0.0, 0.01, 3.0):
        sa = tx.Transmitter(g, CFG, A_in=a).signal(t, fs=fs)
        assert np.all(np.abs(sa - a * s1) <= 2 * EPS * np.abs(a * s1) + 1e-300)


def test_p7b_repetition_averaging_follows_the_geometric_series():
    """Added after the first run (the notebook reading had the sawtooth case backwards). Repetition n adds
    2 n Phi_rep to 2 phi, so the per-repetition contributions to eps form a geometric series of ratio exp(i 2 Phi_rep).
    Sawtooth example: Phi_rep = 32.25 cycles, ratio -1: eps(2 reps) = 0, eps(3 reps) = eps(1 rep) / 3.
    Triangle example: Phi_rep = 60 cycles, ratio +1: eps(n reps) = eps(1 rep) (no decay). Tolerance 1e-9 as in P7."""
    def avg_eps(T, edges):
        W = edges[-1] - edges[0]
        return _quad(lambda t: float(T.instantaneous_power(t)), edges) / W / T.P_t - 1
    saw = tx.Transmitter(wf.make_waveform(wf.example_scaled("sawtooth")), CFG, A_in=0.3)
    e = lambda n: sorted({0.0} | {k * 12.25e-3 + o for k in range(n) for o in (0.0, 10e-3)} | {n * 12.25e-3})
    e1, e2, e3 = avg_eps(saw, e(1)), avg_eps(saw, e(2)), avg_eps(saw, e(3))
    assert abs(e1) > 1e-3 and abs(e2) <= 1e-9 and abs(e3 - e1 / 3) <= 1e-9
    tri = tx.Transmitter(wf.make_waveform(wf.example_scaled("triangle")), CFG, A_in=0.3)
    t = lambda n: [k * 10e-3 for k in range(2 * n + 1)]
    f1, f3 = avg_eps(tri, t(1)), avg_eps(tri, t(3))
    assert abs(f3 - f1) <= 1e-9 and abs(f1) > 1e-6


# ---- added in the resolution of review 2.1 (docs/reviews/2.1_skeptic_review.md) --------------------------------
def _eps_impl(T, edges, **kw):
    W = edges[-1] - edges[0]
    return _quad(lambda t: float(T.instantaneous_power(t, **kw)), edges) / W / T.P_t - 1


def _breaks(w, a, b):
    """Interval edges of [a, b]: every repetition boundary, ramp end and SFCW step edge inside (S5)."""
    if isinstance(w, wf.SteppedFrequencyWaveform):
        pts = np.arange(math.floor(a / w.T_step), math.ceil(b / w.T_step) + 1) * w.T_step
    else:
        c = w.cfg
        k = np.arange(math.floor(a / c.T_rep) - 1, math.ceil(b / c.T_rep) + 1)
        pts = np.concatenate([k * c.T_rep, k * c.T_rep + c.Tc])
    pts = pts[(pts > a) & (pts < b)]
    return [a] + sorted(float(x) for x in pts) + [b]


def _bound(w, edges):
    """(1/W) sum_k 1/(2 pi f_lo,k), f_lo,k = smaller of the frequencies just inside the ends of interval k (f is
    monotone on each interval; Stage 1 inst_frequency is the verified generator law)."""
    tot = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        # Re-verification W3: one ulp inside the end is snapped by Stage 1 onto the boundary (next segment's f).
        # Take f at 1e-9 of the interval inside each end (>> the snapping tolerance ~4e-17 s; f is monotone, so
        # this differs from the infimum by <= 1e-9 B, far below the margin of the cases).
        d = 1e-9 * (b - a)
        fa = float(w.inst_frequency(a + d))
        fb = float(w.inst_frequency(b - d))
        tot += 1 / (TWO_PI * min(fa, fb))
    return tot / (edges[-1] - edges[0])


def test_s5_bound_holds_for_unaligned_windows_and_jumping_phase_models():
    """The derived bound for windows not starting at a repetition, and for the 'reset' and SFCW 'coherent' models
    (phase jumps between intervals; the bound uses each interval separately). Review 2.1 S5."""
    saw = wf.make_waveform(wf.example_scaled("sawtooth"))
    tri = wf.make_waveform(wf.example_scaled("triangle"))
    sf = wf.example_sfcw_scaled()
    cases = [(saw, "vco", 5e-3, 17.25e-3), (saw, "reset", 5e-3, 17.25e-3), (saw, "reset", -7.3e-3, 31.1e-3),
             (tri, "vco", 2e-3, 19e-3), (tri, "reset", 13e-3, 47e-3),
             (sf, "coherent", 3e-3, 23.7e-3), (sf, "reset", -4.1e-3, 9.9e-3), (sf, "continuous", 1.3e-3, 33.3e-3)]
    for w, m, a, b in cases:
        edges = _breaks(w, a, b)
        for th in (0.0, 0.7, 2.2):
            T = tx.Transmitter(w, tx.TxConfig(gain_db=-4.0, phase_rad=th, R_load=75.0), A_in=0.2)
            e = _eps_impl(T, edges, model=m)
            assert abs(e) <= _bound(w, edges), (m, a, b, th, e, _bound(w, edges))


def _eps_amplitude(cfg_tri, edges):
    """max over theta of |eps|: eps(theta) = C cos 2 theta - D sin 2 theta, so the maximum is hypot(eps(0), eps(pi/4))."""
    w = wf.make_waveform(cfg_tri)
    e0 = _eps_impl(tx.Transmitter(w, tx.TxConfig(phase_rad=0.0)), edges)
    e1 = _eps_impl(tx.Transmitter(w, tx.TxConfig(phase_rad=math.pi / 4)), edges)
    return math.hypot(e0, e1)


def test_s1_triangle_small_deviation_needs_quarter_cycle_up_ramp_phase():
    """Review 2.1 S1 (MAJOR, reviewer's derivation). Time reversal of the down ramp cancels the leading term only if
    the up-ramp phase Phi_up = f0 Tc + B Tc / 2 is a multiple of 1/4 cycle. Then max over theta |eps| ~
    S (f0^-3 - f1^-3) / (8 pi^2 W) (second integration by parts; leading order). The example has Phi_up = 30 cycles:
    2.51e-4 predicted. A generic triangle (f0 = 1012.5 Hz, Phi_up = 30.125 cycles) is ~30x larger, of the order of
    the first-order bound. Tolerance 3 % on the second-order formula: the next term of the series is
    15 S^2 / (16 pi^2 f0^4) = 1.52 % of it (re-verification W5); measured deviation -1.45 %.
    Re-verification W1: this form holds for Phi_up a multiple of 1/2 cycle (the example). In general it is
    S |cos(4 pi Phi_up) f0^-3 - f1^-3| / (8 pi^2 W): at odd multiples of 1/4 cycle the f1 term adds. Checked below
    for f0 = 1 kHz, B = 500 Hz, Tc = 10.2 ms (Phi_up = 12.75 cycles), where the two forms differ by 1.84x."""
    edges = [0.0, 10e-3, 20e-3]
    ex = _eps_amplitude(wf.example_scaled("triangle"), edges)
    S, f0, f1, W = 4e5, 1e3, 5e3, 20e-3
    pred = S * (f0 ** -3 - f1 ** -3) / (8 * math.pi ** 2 * W)
    assert abs(ex / pred - 1) <= 0.03, (ex, pred)
    odd = wf.ChirpConfig(f0=1e3, B=500.0, Tc=10.2e-3, T_idle=0.0, waveform="triangle", K_v=1e3)   # Phi_up = 12.75
    eo = _eps_amplitude(odd, [0.0, 10.2e-3, 20.4e-3])
    So, Wo = 500.0 / 10.2e-3, 20.4e-3
    plus = So * (1e3 ** -3 + 1.5e3 ** -3) / (8 * math.pi ** 2 * Wo)
    minus = So * (1e3 ** -3 - 1.5e3 ** -3) / (8 * math.pi ** 2 * Wo)
    assert abs(eo / plus - 1) <= 0.01 and eo / minus > 1.5, (eo, plus, minus)
    gen = wf.ChirpConfig(f0=1012.5, B=4e3, Tc=10e-3, T_idle=0.0, waveform="triangle", K_v=1e3)
    eg = _eps_amplitude(gen, edges)
    bound = 2 / (TWO_PI * 1012.5) / W
    assert 1e-3 < eg <= bound and eg > 20 * ex, (eg, bound, ex)


def test_s2_reset_model_repetitions_do_not_average_out():
    """Review 2.1 S2: under 'reset' every repetition restarts the phase, so each contributes the same eps (ratio 1):
    eps(n reps) = eps(1 rep) for the sawtooth example, unlike 'vco' (ratio exp(i 2 Phi_rep) = -1, test P7b)."""
    saw = tx.Transmitter(wf.make_waveform(wf.example_scaled("sawtooth")), CFG, A_in=0.3)
    e = lambda n: sorted({0.0} | {k * 12.25e-3 + o for k in range(n) for o in (0.0, 10e-3)} | {n * 12.25e-3})
    r1, r2, r3 = (_eps_impl(saw, e(n), model="reset") for n in (1, 2, 3))
    assert abs(r1) > 1e-3 and abs(r2 - r1) <= 1e-9 and abs(r3 - r1) <= 1e-9


def test_s4_absolute_powers_depend_on_r_load_and_parameter_refusals():
    """Review 2.1 S4: absolute powers at R_load != 50 ohm, theta outside [0, 2 pi), phi0 through signal(), and
    refusals for R_load and phase_rad."""
    c = tx.TxConfig(gain_db=0.0, R_load=75.0)
    T = tx.Transmitter(wf.example_cw_scaled(), c, A_in=1.0)
    assert math.isclose(T.P_t, 1 / 150, rel_tol=2 * EPS) and abs(tx.watts_to_dbm(T.P_t) - 10 * math.log10(1000 / 150)) <= 1e-12
    assert math.isclose(T.p_inst_max, 1 / 75, rel_tol=2 * EPS)
    tk = np.arange(0, 50) / 2e3                         # CW peaks
    assert np.allclose(T.instantaneous_power(tk, strict=False), 1 / 75, rtol=1e-12, atol=0)
    eps50 = _eps_impl(tx.Transmitter(wf.example_cw_scaled(), tx.TxConfig(R_load=50.0), A_in=1.0), [0.0, 12.25e-3])
    assert abs(_eps_impl(T, [0.0, 12.25e-3]) - eps50) <= 1e-12        # eps_W is a property of the phase, not of R
    g = wf.make_waveform(wf.example_scaled("sawtooth"))
    t, fs = _grid(g)
    for th in (-0.7, 7.5, -9.0):
        T = tx.Transmitter(g, tx.TxConfig(phase_rad=th), A_in=0.3)
        pg = g.phase(t)
        assert np.all(np.abs(T.phase(t) - pg - th) <= EPS * (np.abs(pg) + abs(th))), th
    T = tx.Transmitter(g, CFG, A_in=0.3)
    ph = g.phase(t, phi0=-1.3)
    gA = CFG.amplitude_gain * 0.3
    ref = gA * np.cos(ph + CFG.phase_rad)
    assert np.all(np.abs(T.signal(t, fs=fs, phi0=-1.3) - ref) <= gA * (EPS * (np.abs(ph) + 1) + 8 * EPS))
    assert np.max(np.abs(T.signal(t, fs=fs, phi0=-1.3) - T.signal(t, fs=fs))) > 0.1 * gA
    for bad in (float("inf"), float("nan")):
        with pytest.raises(ValueError):
            tx.TxConfig(R_load=bad)
    for bad in (True, 1 + 0j, "50"):
        with pytest.raises(TypeError):
            tx.TxConfig(R_load=bad)
        with pytest.raises(TypeError):
            tx.TxConfig(phase_rad=bad)
