"""Stage 2, increment 2.2 — complex envelope of the transmitted signal. SYNTHETIC.

Predictions E1-E10 (written and committed before the first run): docs/reviews/2.2_complex_envelope_validation.md.
Oracles independent of fmcwsim.transmitter: the derived identity checked against the Stage 1 / 2.1 real signal,
central differences of the phase, exact rational arithmetic (fractions) for the phase precision, and DFT line
spectra. Stage 1 objects are the generator under test (Stage 1 is COMPLETE and is not modified).
"""
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
TWO_PI = 2.0 * math.pi
PI_Q = Fraction("3.14159265358979323846264338327950288419716939937510")   # pi to 50 digits (rational oracle)
CFG = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)                 # EXAMPLE values


def _gens():
    return [("sawtooth", wf.make_waveform(wf.example_scaled("sawtooth")), ("vco", "reset")),
            ("triangle", wf.make_waveform(wf.example_scaled("triangle")), ("vco", "reset")),
            ("cw", wf.example_cw_scaled(), ("vco",)),
            ("sfcw", wf.example_sfcw_scaled(), ("continuous", "coherent", "reset"))]


def _fcs(g):
    return [tx.reference_frequency(g, "start"), tx.reference_frequency(g, "centre"), 0.0, 1234.5]


FS = 40e3                                           # > 2 f_max (10 kHz) and > 2 max|f - f_c| for every case below
T_GRID = np.arange(-int(0.05 * FS), int(0.05 * FS)) / FS


def test_e1_e2_real_signal_equals_re_of_envelope_times_carrier():
    """E1: Re{s_hat exp(j 2 pi f_c t)} = s_TX. Budget (absolute, units of A): psi = phi - c carries one subtraction,
    c = 2 pi f_c t two products, the reconstruction cos(psi) cos(c) - sin(psi) sin(c) evaluates the trig functions at
    arguments whose rounding is <= eps/2 (|psi| + |c|) <= eps (|phi| + 2 pi f_c |t|); a few ulp for the products.
    Tolerance A [4 eps (|phi| + 2 pi f_c |t|) + 8 eps]. E2: |s_hat| = A_out to 2 eps relative."""
    for name, g, models in _gens():
        T = tx.Transmitter(g, CFG, A_in=0.3)
        for m in models:
            s = T.signal(T_GRID, fs=FS, model=m, phi0=-1.3)
            ph = T.phase(T_GRID, model=m, phi0=-1.3)
            for fc in _fcs(g):
                env = T.complex_envelope(T_GRID, fc, strict=False, model=m, phi0=-1.3)
                assert np.iscomplexobj(env)
                rec = tx.real_from_envelope(env, T_GRID, fc)
                tol = T.A_out * (4 * EPS * (np.abs(ph) + TWO_PI * fc * np.abs(T_GRID)) + 8 * EPS)
                assert np.all(np.abs(rec - s) <= tol), (name, m, fc, np.max(np.abs(rec - s) / tol))
                assert np.all(np.abs(np.abs(env) - T.A_out) <= 2 * EPS * T.A_out), (name, m, fc)
                # re-verification U2: the same identity at |t| ~ 1e3 s, both signs (only the continuous-model
                # oracle of E8 reached beyond 0.5 s; four mutants acting there survived). Same budget.
                tb = np.concatenate([-1234.5 + np.arange(300) / FS, 987.6 + np.arange(300) / FS])
                sb = T.signal(tb, strict=False, model=m, phi0=-1.3)
                pb = T.phase(tb, model=m, phi0=-1.3)
                eb = T.complex_envelope(tb, fc, strict=False, model=m, phi0=-1.3)
                tolb = T.A_out * (4 * EPS * (np.abs(pb) + TWO_PI * fc * np.abs(tb)) + 8 * EPS)
                assert np.all(np.abs(tx.real_from_envelope(eb, tb, fc) - sb) <= tolb), (name, m, fc)
                assert np.all(np.abs(np.abs(eb) - T.A_out) <= 2 * EPS * T.A_out), (name, m, fc)


def test_e3_envelope_frequency_is_f_minus_fc_by_central_difference():
    """E3: [psi(t+h) - psi(t-h)] / (4 pi h) = f(t) - f_c. The central difference is exact for linear and quadratic
    phase, so only rounding remains: two phase values, each with the absolute error of E8,
    eps (|phi| + P + 2 pi (f_max + f_c) |t|) (factor 4 in total, generous), divided by 4 pi h. Instants whose stencil
    crosses a segment or repetition boundary (frequency jump, phase reset, triangle vertex) are excluded by the
    Stage 1 labels.
    CORRECTED AFTER THE FIRST RUN (recorded in the validation record): the first tolerance used eps (|phi| + 2 pi f_c
    |t|) and failed (first failing case 10.7x; over all cases up to 65.6x, SFCW 'reset'; review 2.2 T4). Two
    documented Stage 1 mechanisms were missing from it: (i) continuous models near t = 0-: |phi| -> 0 while the
    phase is the cancelling sum -P + local (repetition n = -1), absolute error ~ eps P; (ii) 'reset' models: the
    local time tau = t - n T_rep is rounded, error ~ 2 pi f_max eps |t|. Both are in the Stage 1 budget
    eps (|phi| + P + 2 pi f_max |t|) (review 1.6a W3, NB-A section 10). The test's budget was wrong, not the model;
    with the documented budget the worst ratio is 0.26 (reviewer's table)."""
    h = 1.0 / FS
    t = T_GRID[5:-5] + 0.37 * h                      # off the sample grid of the boundaries
    for name, g, models in _gens():
        T = tx.Transmitter(g, CFG, A_in=0.3)
        labs = [g.segment(x) for x in (t - h, t, t + h)]
        same = np.ones(t.shape, bool)
        for i in (0, 2):
            same &= (labs[0][0] == labs[1][0]) & (labs[2][0] == labs[1][0]) & (labs[0][i] == labs[1][i]) & (labs[2][i] == labs[1][i])
        assert same.sum() > 0.8 * t.size, name
        for m in models:
            for fc in _fcs(g):
                d = (T.envelope_phase(t + h, fc, model=m) - T.envelope_phase(t - h, fc, model=m)) / (2 * TWO_PI * h)
                fe = T.envelope_frequency(t, fc)
                assert np.array_equal(fe, g.inst_frequency(t) - fc)
                P = TWO_PI * g.f_max * (g.T_rep if math.isfinite(g.T_rep) else 0.0)     # >= phase per repetition
                ph = np.abs(T.phase(t, model=m)) + P + TWO_PI * (g.f_max + fc) * np.abs(t) + 1.0
                tol = 4 * EPS * ph / (2 * TWO_PI * h)
                assert np.all(np.abs(d - fe)[same] <= tol[same]), (name, m, fc, np.max((np.abs(d - fe) / tol)[same]))


def test_e4_cw_about_its_own_frequency_is_a_constant_up_to_cancellation():
    """E4: CW, f_c = f0: f_env = 0 exactly; s_hat = A_out exp(j (phi0 + theta)) up to the cancellation error
    |psi - (phi0 + theta)| <= 4 eps (2 * 2 pi f0 |t| + |phi0 + theta|) (phase and carrier each rounded)."""
    g = wf.example_cw_scaled()
    T = tx.Transmitter(g, CFG, A_in=0.3)
    assert np.all(T.envelope_frequency(T_GRID, g.f0) == 0.0) and T.envelope_fmax(g.f0) == 0.0
    psi = T.envelope_phase(T_GRID, g.f0, phi0=0.4)
    tol = 4 * EPS * (2 * TWO_PI * g.f0 * np.abs(T_GRID) + 1.1)
    assert np.all(np.abs(psi - 1.1) <= tol)
    env = T.complex_envelope(np.arange(0, 2000) * 0.37, g.f0)      # any grid is accepted: the envelope is constant
    assert env.shape == (2000,)


def test_e5_reference_frequency_is_defined_modulo_fs_on_a_uniform_grid():
    """E5: s_hat_{f_c + m fs}(k / fs) = s_hat_{f_c}(k / fs): exp(-j 2 pi m k) = 1. Rounding: the two carriers
    2 pi f_c t and 2 pi (f_c + m fs) t are each rounded (<= eps of their size), then reduced by cos/sin.
    Tolerance A [4 eps (2 |phi| + 2 pi (2 f_c + m fs) |t|) + 8 eps]. Sanity: a non-multiple shift differs at O(A)."""
    fs = 7.9e3
    k = np.arange(-4000, 4000)
    t = k / fs
    for name, g, models in _gens():
        T = tx.Transmitter(g, CFG, A_in=0.3)
        fc = tx.reference_frequency(g, "centre")
        for m in models:
            e0 = T.complex_envelope(t, fc, strict=False, model=m)
            ph = np.abs(T.phase(t, model=m))
            for mm in (1, 3):
                e1 = T.complex_envelope(t, fc + mm * fs, strict=False, model=m)
                tol = T.A_out * (4 * EPS * (2 * ph + TWO_PI * (2 * fc + mm * fs) * np.abs(t)) + 8 * EPS)
                assert np.all(np.abs(e1 - e0) <= tol), (name, m, mm)
            e2 = T.complex_envelope(t, fc + 0.37 * fs, strict=False, model=m)
            assert np.max(np.abs(e2 - e0)) > T.A_out


def test_e6_change_of_reference_is_a_known_rotation():
    """E6: s_hat_{c2} = s_hat_{c1} exp(-j 2 pi (c2 - c1) t), to A [4 eps (2 |phi| + 2 pi (c1 + c2 + |c2 - c1|) |t|) + 8 eps]."""
    for name, g, models in _gens():
        T = tx.Transmitter(g, CFG, A_in=0.3)
        c1, c2 = tx.reference_frequency(g, "start"), tx.reference_frequency(g, "centre") + 311.0
        e1 = T.complex_envelope(T_GRID, c1, strict=False)
        e2 = T.complex_envelope(T_GRID, c2, strict=False)
        rot = np.exp(-1j * TWO_PI * ((c2 - c1) * T_GRID))
        ph = np.abs(T.phase(T_GRID))
        tol = T.A_out * (4 * EPS * (2 * ph + TWO_PI * (c1 + c2 + abs(c2 - c1)) * np.abs(T_GRID)) + 8 * EPS)
        assert np.all(np.abs(e2 - e1 * rot) <= tol), name


def test_e7_envelope_guard_threshold_and_ghz_example():
    """E7: guard fs > 2 max|f - f_c| (centre: fs > span; start: fs > 2 span). The lab-like EXAMPLE chirp (505 MHz at
    2.1475 GHz) is refused as real RF samples at 600 MS/s but its envelope about the centre is accepted there and
    refused at 500 MS/s; about the start frequency it needs > 1010 MS/s. A statement about the guard threshold on
    the instantaneous frequency only (the swept envelope is not band-limited: E9)."""
    for name, g, _ in _gens():
        T = tx.Transmitter(g, CFG)
        span = g.f_max - g.f_min
        assert T.envelope_fmax(tx.reference_frequency(g, "centre")) == span / 2
        assert T.envelope_fmax(tx.reference_frequency(g, "start")) == span
        # a reference above the band: the LOW edge sets max|f - f_c| (mutant N3 survived without this case)
        assert T.envelope_fmax(g.f_max) == span and T.envelope_fmax(g.f_max + 500.0) == span + 500.0
        if span > 0:
            fc = tx.reference_frequency(g, "centre")
            k = np.arange(400)
            T.complex_envelope(k / (1.01 * span), fc, fs=1.01 * span)
            with pytest.raises(ValueError):
                T.complex_envelope(k / (0.99 * span), fc)
            with pytest.raises(ValueError):
                T.complex_envelope(k / (1.01 * span), fc, fs=0.99 * span)
            with pytest.raises(ValueError):
                T.complex_envelope(k / (1.9 * span), tx.reference_frequency(g, "start"))
            with pytest.raises(ValueError):
                T.complex_envelope(k / (1.9 * span), g.f_max)
            T.complex_envelope(k / (2.1 * span), g.f_max)
            # review 2.2 T5: the threshold is exact, and a passed fs does not excuse a too-coarse grid
            with pytest.raises(ValueError):
                T.complex_envelope(k / (1.01 * span), fc, fs=span)
            T.complex_envelope(k / (1.01 * span), fc, fs=span * (1 + 1e-6))
            with pytest.raises(ValueError):
                T.complex_envelope(k / (0.5 * span), fc, fs=2 * span)
    lab = wf.make_waveform(wf.example_lab_like())
    T = tx.Transmitter(lab, CFG, A_in=0.3)
    fc = tx.reference_frequency(lab, "centre")
    assert fc == 2.1475e9 + 252.5e6
    t = np.arange(2000) / 600e6
    with pytest.raises(ValueError):
        T.signal(t)
    env = T.complex_envelope(t, fc, fs=600e6)
    assert np.all(np.abs(np.abs(env) - T.A_out) <= 2 * EPS * T.A_out)
    assert np.all(np.abs(T.envelope_frequency(t, fc)) <= 252.5e6)
    with pytest.raises(ValueError):
        T.complex_envelope(np.arange(2000) / 500e6, fc)
    with pytest.raises(ValueError):
        T.complex_envelope(t, tx.reference_frequency(lab, "start"))
    T.complex_envelope(np.arange(2000) / 1.02e9, tx.reference_frequency(lab, "start"))


# ---- E8: phase precision against exact rational arithmetic ---------------------------------------------------
def _cycles_exact(g, t):
    """Exact phase in cycles (Fraction) at the float instant t, phi0 = 0, continuous convention ('vco' /
    'continuous'), written from the model definitions: n = floor(t / T_rep), tau = t - n T_rep,
    cycles = n C_rep + local(tau). Independent of fmcwsim's phase code (only the parameters are read)."""
    tq = Fraction(float(t))
    if isinstance(g, wf.CWWaveform):
        return Fraction(g.f0) * tq
    if isinstance(g, wf.SteppedFrequencyWaveform):
        f0, df, N, Ts = Fraction(g.f_min), Fraction((g.f_max - g.f_min) / (g.N - 1)), g.N, Fraction(g.T_step)
        T = N * Ts
        n = tq // T
        tau = tq - n * T
        k = int(tau // Ts)
        done = sum((f0 + j * df) * Ts for j in range(k))
        c_rep = sum((f0 + j * df) * Ts for j in range(N))
        return n * c_rep + done + (f0 + k * df) * (tau - k * Ts)
    c = g.cfg
    f0, B, Tc, T = Fraction(c.f0), Fraction(c.B), Fraction(c.Tc), Fraction(c.T_rep)
    S = B / Tc
    n = tq // T
    tau = tq - n * T
    if c.waveform == "triangle":
        c_rep = 2 * f0 * Tc + B * Tc
        if tau < Tc:
            local = f0 * tau + S * tau * tau / 2
        else:
            u = tau - Tc
            local = f0 * Tc + B * Tc / 2 + (f0 + B) * u - S * u * u / 2
    else:
        c_rep = f0 * T + B * Tc / 2
        local = f0 * tau + S * tau * tau / 2 if tau < Tc else f0 * tau + B * Tc / 2
    return n * c_rep + local


def _oracle_instants(g, rng, scale, n=30):
    """Instants of magnitude <= scale, kept >= 5 % of a segment away from every boundary (the Stage 1 snapping
    tolerance is a separate, documented effect). Covers ramp AND idle of the sawtooth, both triangle ramps, every
    SFCW dwell (review 2.2 T3)."""
    if isinstance(g, wf.CWWaveform):
        return rng.uniform(-scale, scale, n)
    T = g.T_rep
    rep_ = np.floor(rng.uniform(-scale, scale, n) / T)
    if isinstance(g, wf.SteppedFrequencyWaveform):
        tau = (rng.integers(0, g.N, n) + rng.uniform(0.05, 0.95, n)) * g.T_step
    else:
        c = g.cfg
        second = (T - c.Tc) if c.waveform == "sawtooth" else c.Tc      # idle, or the down ramp
        pick = (rng.uniform(0, 1, n) < 0.5) | (second <= 0)
        u = rng.uniform(0.05, 0.95, n)
        tau = np.where(pick, u * c.Tc, c.Tc + u * second)
    return rep_ * T + tau


def test_e8_envelope_phase_error_against_exact_rational_oracle():
    """E8: |psi_num - psi_exact| <= 4 eps (|phi| + |phi0 + theta| + P + 2 pi (f_max + f_c) |t|),
    psi_exact = phi0 + theta + 2 pi (cycles - f_c t) from exact fractions (pi to 50 digits; phi0, theta taken as
    their float values). Scaled and lab-like EXAMPLES; CW, sawtooth (ramp and idle), triangle, SFCW ('continuous');
    |t| up to 1e3 s; references below, inside and above the band and 0 (review 2.2 T3: the first version used
    f_c = f0 for CW, where psi is identically 0 and the assertion was vacuous). The 'reset'/'coherent' models are
    not covered by this oracle (limitation, recorded); the reviewer's own oracle covered them.
    Cancellation: for the lab-like CW about its own frequency with theta = 0.7 the absolute error is of the order
    of eps |phi|, NOT eps |psi|. With theta = phi0 = 0 the two float expressions coincide and psi is exactly 0
    today (reported in the notebook; here only the bound is asserted, since a rounding-only refactor could change
    that coincidence, T11).
    CORRECTED AFTER THE FIRST RUN: the first version asserted a NONZERO error in that theta = 0 case and failed."""
    rng = np.random.default_rng(20261111)
    gens = [wf.example_cw_scaled(), wf.example_cw_lab_like(),
            wf.make_waveform(wf.example_scaled("sawtooth")), wf.make_waveform(wf.example_lab_like()),
            wf.make_waveform(wf.example_scaled("triangle")), wf.example_sfcw_scaled()]
    th, p0 = 0.7, -1.3
    nonzero = 0
    for g in gens:
        T = tx.Transmitter(g, tx.TxConfig(phase_rad=th), A_in=1.0)
        P = TWO_PI * g.f_max * g.T_rep if math.isfinite(g.T_rep) else 0.0
        m = "continuous" if isinstance(g, wf.SteppedFrequencyWaveform) else "vco"
        fcs = [0.999 * g.f_min, tx.reference_frequency(g, "centre"), 1.37 * g.f_max, 0.0]
        for fc in fcs:
            for scale in (1e-2, 1.0, 1e3):
                ts = _oracle_instants(g, rng, scale)
                psi = T.envelope_phase(ts, fc, model=m, phi0=p0)
                for tv, pv in zip(ts, psi):
                    cyc = _cycles_exact(g, tv)
                    exact = Fraction(p0) + Fraction(th) + 2 * PI_Q * (cyc - Fraction(fc) * Fraction(float(tv)))
                    err = abs(float(Fraction(float(pv)) - exact))
                    phi = abs(float(2 * PI_Q * cyc))
                    bound = 4 * EPS * (phi + abs(p0 + th) + P + TWO_PI * (g.f_max + fc) * abs(tv))
                    assert err <= bound, (type(g).__name__, g.f_min, fc, scale, tv, err, bound)
                    nonzero += err > 0
    assert nonzero > 1000                                           # the oracle is not vacuous
    g = wf.example_cw_lab_like()
    ts = rng.uniform(0.5, 1.0, 400)
    x = TWO_PI * g.f0 * ts
    bnd = 4 * EPS * (2 * x + 0.7)            # the general E8 bound (phase and carrier each rounded): no reliance
    #                                          on the two float expressions being identical (re-verification U1)
    assert np.all(np.abs(tx.Transmitter(g, tx.TxConfig(), A_in=1.0).envelope_phase(ts, g.f0)) <= bnd)
    err = np.abs(tx.Transmitter(g, tx.TxConfig(phase_rad=0.7), A_in=1.0).envelope_phase(ts, g.f0) - 0.7)
    assert np.all(err <= bnd)
    assert np.max(err) > 0.05 * EPS * x.min()                           # of the order of eps |phi| ~ 1e-6 rad
    assert np.max(err) > 1e6 * EPS * 0.7                                # not eps |psi|


# ---- E9: spectrum of the envelope vs the instantaneous-frequency span ------------------------------------------
def _env_lines(g, m, fc, fs=1.024e6, T=20e-3):
    n = int(round(T * fs))
    t = np.arange(n) / fs
    env = tx.Transmitter(g, tx.TxConfig(), A_in=1.0).complex_envelope(t, fc, fs=fs, model=m)
    X = np.fft.fft(env) / n
    return np.fft.fftfreq(n, 1 / fs), np.abs(X) ** 2


def _rf_outside_share(g, m, fs=1.024e6, T=20e-3, phi0=0.0):
    n = int(round(T * fs))
    t = np.arange(n) / fs
    X = np.fft.rfft(g.signal(t, fs=fs, model=m, phi0=phi0)) / n
    f = np.fft.rfftfreq(n, 1 / fs)
    p = np.abs(X) ** 2
    p[1:] *= 2
    return float(p[(f > g.f_max) | (f < g.f_min)].sum() / p.sum())


def _set(f0):
    return [("sawtooth", wf.SawtoothFMCW(f0, 3.5e3, 20e-3, T_idle=0.0), "vco"),
            ("triangle", wf.TriangleFMCW(f0, 3.5e3, 10e-3), "vco"),
            ("sfcw", wf.SteppedFrequencyWaveform(f0, 500.0, 8, 2.5e-3), "continuous")]


def test_e9_envelope_is_not_band_limited_to_its_instantaneous_span():
    """E9 (matched set of 1.6b, f_c = centre, one exact period, line spectrum by DFT at 1.024 MHz; the
    discretization error of such shares is < 1e-5 relative, increment 1.7).
      * The share of envelope power outside the instantaneous span |f| <= span/2 is nonzero for the swept
        waveforms. Regression pins (rel 1e-3, 4 printed digits as in 1.6b): 1.906e-2, 1.104e-2, 8.197e-2.
      * The share aliased by complex sampling at fs = rho * span (power at |f| > fs/2; a line exactly at fs/2 is
        excluded as in 1.6b R3) decreases with rho and stays nonzero.
      * CW about f0: a single line; outside share at the numerical floor.
    FAILED PREDICTION, RECORDED (validation record section 4): "the envelope share equals the RF one-sided share
    outside [f_min, f_max] to ~2 digits (5 %)". At f_min = 1 kHz and phi0 = 0 the ratio is 1.17 (sawtooth), 0.99
    (triangle), 1.06 (SFCW). Cause, DERIVED after the run and tested here line by line: the real signal's
    positive-frequency lines are X_rf(f) = [E(f - f_c) + conj(E(-f - f_c))] / 2, E = envelope lines.
    Review 2.2 T2 (MAJOR): the RF share DEPENDS ON THE CARRIER PHASE phi0 + theta, because the two terms rotate in
    opposite directions and their cross term rotates by 2 (phi0 + theta) (period pi in phi0). The power of the image
    term is small (3e-4 of the total for the sawtooth); the 17 % is the INTERFERENCE between direct and image
    lines. Sawtooth: ratio 1.172 at phi0 = 0, 1.045 at pi/4, 0.881 at pi/2. The envelope share does not depend on
    phi0. So the prediction failed at phi0 = 0 and would have passed at pi/4: an RF "out-of-band share" is not a
    property of the waveform alone when f_min is comparable to the span (the accepted 1.6b values hold for
    phi0 = 0). The comparison converges as the signal becomes narrowband: |ratio - 1| < 5e-3 at f_min = 20 kHz and
    < 5e-4 at 100 kHz (phi0 = 0).
    Review 2.2 T7: the shares depend on the time-bandwidth product B T (here 70): for 10x the span at the same T
    the outside share falls (measured 7.5e-3) and the share aliased at fs = 1.19 span falls ~10x."""
    span = 3.5e3
    pins = {"sawtooth": 1.906e-2, "triangle": 1.104e-2, "sfcw": 8.197e-2}
    T = 20e-3
    ratios = {}
    for f0 in (1e3, 20e3, 100e3):
        for name, g, m in _set(f0):
            fc = tx.reference_frequency(g, "centre")
            f, p = _env_lines(g, m, fc)
            tot = p.sum()
            assert abs(tot - 1.0) <= 1e-12                             # |s_hat| = 1: Parseval
            outside = float(p[np.abs(f) > span / 2].sum() / tot)
            # the envelope share does not depend on f0 (f0 T_rep integer: same excess phase): rounding only
            assert abs(outside / pins[name] - 1) <= 1e-3, (name, f0, outside)
            ratios[(name, f0)] = outside / _rf_outside_share(g, m)
            if f0 == 1e3:
                al = [float(p[np.abs(f) > rho * span / 2].sum() / tot) for rho in (1.0, 1.1, 1.5, 2.0, 4.0)]
                assert all(a > 0 for a in al) and all(a2 < a1 for a1, a2 in zip(al, al[1:])), (name, al)
                # exact line identity between the real signal and the envelope (derived)
                n = f.size
                t = np.arange(n) / 1.024e6
                E = np.fft.fft(tx.Transmitter(g, tx.TxConfig(), A_in=1.0).complex_envelope(t, fc, fs=1.024e6, model=m)) / n
                X = np.fft.rfft(g.signal(t, fs=1.024e6, model=m)) / n
                k = np.arange(1, 3000)
                idx = lambda ff: np.round(ff * T).astype(int) % n
                pred = 0.5 * (E[idx(k / T - fc)] + np.conj(E[idx(-k / T - fc)]))
                assert np.max(np.abs(X[1:3000] - pred)) <= 1e-13, name
    assert abs(ratios[("sawtooth", 1e3)] - 1) > 0.1                    # the recorded failed prediction (phi0 = 0)
    # T2: phase dependence of the RF share; the envelope share is phase independent
    saw = _set(1e3)[0][1]
    f, p = _env_lines(saw, "vco", 2750.0)
    env_share = float(p[np.abs(f) > span / 2].sum())
    r = {a: env_share / _rf_outside_share(saw, "vco", phi0=a) for a in (0.0, math.pi / 4, math.pi / 2, math.pi)}
    assert abs(r[0.0] - 1.172) <= 0.005 and abs(r[math.pi / 2] - 0.881) <= 0.005, r
    assert abs(r[math.pi / 4] - 1) <= 0.05 and abs(r[math.pi] - r[0.0]) <= 1e-9, r
    # re-verification U6: the TX insertion phase theta enters exactly as phi0 (the carrier phase is phi0 + theta)
    nn = int(round(20e-3 * 1.024e6))
    tt = np.arange(nn) / 1.024e6
    Xt = np.fft.rfft(tx.Transmitter(saw, tx.TxConfig(phase_rad=math.pi / 2), A_in=1.0).signal(tt, fs=1.024e6)) / nn
    fr = np.fft.rfftfreq(nn, 1 / 1.024e6)
    pt = np.abs(Xt) ** 2
    pt[1:] *= 2
    share_theta = float(pt[(fr > saw.f_max) | (fr < saw.f_min)].sum() / pt.sum())
    assert abs(env_share / share_theta - r[math.pi / 2]) <= 1e-9
    n = f.size
    t = np.arange(n) / 1.024e6
    e2 = np.fft.fft(tx.Transmitter(saw, tx.TxConfig(), A_in=1.0).complex_envelope(t, 2750.0, fs=1.024e6, phi0=1.1)) / n
    assert abs(float((np.abs(e2) ** 2)[np.abs(f) > span / 2].sum()) / env_share - 1) <= 1e-9
    # T7: time-bandwidth dependence (same T, 10x the frequencies: B T = 700; fine grid 10x)
    big = wf.SawtoothFMCW(1e4, 3.5e4, 20e-3, T_idle=0.0)
    fb, pb = _env_lines(big, "vco", 27500.0, fs=1.024e7)
    out70, out700 = env_share, float(pb[np.abs(fb) > 3.5e4 / 2].sum())
    al70, al700 = float(p[np.abs(f) > 1.19 * span / 2].sum()), float(pb[np.abs(fb) > 1.19 * 3.5e4 / 2].sum())
    assert out700 < out70 / 2 and 9.0 < al70 / al700 < 10.5, (out70, out700, al70, al700)
    for name in pins:
        assert abs(ratios[(name, 20e3)] - 1) < 5e-3 and abs(ratios[(name, 100e3)] - 1) < 5e-4, (name, ratios)
    cw = wf.CWWaveform(1e3)
    f, p = _env_lines(cw, "vco", 1e3)
    assert float(p[f != 0].sum() / p.sum()) <= 1e-20


def test_e10_reference_validation_and_inherited_domain():
    g = wf.make_waveform(wf.example_scaled("sawtooth"))
    T = tx.Transmitter(g, CFG)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            T.complex_envelope(T_GRID, bad)
        with pytest.raises(ValueError):
            T.envelope_phase(T_GRID, bad)
        with pytest.raises(ValueError):
            T.envelope_frequency(T_GRID, bad)
    for bad in (True, 1 + 0j, "3", None, np.array([1.0])):
        with pytest.raises(TypeError):
            T.complex_envelope(T_GRID, bad)
        with pytest.raises(TypeError):
            tx.real_from_envelope(np.ones(3, complex), np.arange(3.0), bad)
    with pytest.raises(ValueError):
        tx.reference_frequency(g, "middle")
    assert tx.reference_frequency(g, "start") == 1e3 and tx.reference_frequency(g, "centre") == 3e3
    t = np.array([0.0, 1e-4, np.nan, 2e-4, np.inf])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for fc in (0.0, 3e3):
            env = T.complex_envelope(t, fc, strict=False)
            psi = T.envelope_phase(t, fc)
    assert np.isnan(env[2]) and np.isnan(env[4]) and np.all(np.isfinite(env[[0, 1, 3]]))
    assert np.isnan(psi[2]) and np.isnan(psi[4])
    with pytest.raises(ValueError):
        T.complex_envelope(np.array([0.0, g.t_lim]), 3e3, strict=False)
    with pytest.raises(TypeError):
        T.complex_envelope(np.array([0.0, 1j]), 3e3, strict=False)
    with pytest.raises(TypeError):
        T.complex_envelope(np.array([True, False]), 0.0, strict=False)
    # review 2.2 T6: real_from_envelope follows the Stage 1 time rule and masks non-finite instants
    for bad in (np.array([0.0, 1j]), np.array([True, False]), np.array(["0.1"])):
        with pytest.raises(TypeError):
            tx.real_from_envelope(np.ones(bad.size, complex), bad, 3e3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = tx.real_from_envelope(np.ones(3, complex), np.array([0.0, np.inf, np.nan]), 3e3)
    assert r[0] == 1.0 and np.isnan(r[1]) and np.isnan(r[2])
    cwT = tx.Transmitter(wf.example_cw_scaled(), CFG)
    with pytest.raises(TypeError):
        cwT.complex_envelope(np.array([0.0, 1j]), 1e3)           # constant envelope: the type rule still applies
    with pytest.raises(ValueError):
        cwT.complex_envelope(np.arange(4.0), 1e3, fs=-1.0)
