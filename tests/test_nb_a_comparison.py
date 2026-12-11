"""Increment 1.6b — comparison of the four transmitted waveform laws of NB-A (SYNTHETIC).

Matched set (EDUCATIONALLY SCALED, not a radar configuration): every swept waveform has f_min = 1 kHz,
span f_max - f_min = 3.5 kHz and repetition T_rep = 20 ms:
  * sawtooth: f0 = 1 kHz, B = 3.5 kHz, T_c = 20 ms, no idle;
  * triangle: f0 = 1 kHz, B = 3.5 kHz, T_c = 10 ms per ramp (up + down = 20 ms);
  * SFCW: f0 = 1 kHz, df = 500 Hz, N = 8, T_step = 2.5 ms (span (N-1) df = 3.5 kHz);
  * CW: f0 = 1 kHz (reference at f_min).
Questions: which quantities (extremes, mean frequency, phase per repetition, frequency discontinuities, sweep slope,
phase continuity, guard threshold 2 f_max, out-of-band power) are equal across the set and which differ, and by
how much? Skeptic review 1.6b (docs/reviews/1.6b_skeptic_review.md) S1-S5 resolved in docs/reviews/1.6b_resolution.md.
Predictions are DERIVED by hand from each waveform's definition (docs/reviews/1.6b_comparison_validation.md) and
checked against exact rational references (fractions.Fraction) or independent numerical methods (trapezoid
integration, finite differences); none calls the implementation's closed form as its reference.
"""
from fractions import Fraction as F

import numpy as np
import pytest

from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
F0, SPAN, TREP = F(1000), F(3500), F(1, 50)
DF, N, TSTEP = F(500), 8, F(1, 400)


def matched():
    """The four laws through the unified Waveform API of 1.6a (same methods and attributes for all)."""
    saw = wf.SawtoothFMCW(1e3, 3.5e3, 20e-3, T_idle=0.0)
    tri = wf.TriangleFMCW(1e3, 3.5e3, 10e-3)
    sf = wf.SteppedFrequencyWaveform(1e3, 500.0, 8, 2.5e-3)
    cw = wf.CWWaveform(1e3)
    return saw, tri, sf, cw


def _exact_cycles(kind, t):
    """Exact continuous-phase cycles at rational t from the DEFINITIONS (integral of f), any real t."""
    t = F(t)
    if kind == "cw":
        return F0 * t
    n = (t / TREP).__floor__()
    tau = t - n * TREP
    if kind == "saw":
        S = SPAN / TREP
        per, loc = F0 * TREP + SPAN * TREP / 2, F0 * tau + S * tau * tau / 2
    elif kind == "tri":
        Tc = TREP / 2
        S = SPAN / Tc
        per = 2 * F0 * Tc + SPAN * Tc
        if tau < Tc:
            loc = F0 * tau + S * tau * tau / 2
        else:
            u = tau - Tc
            loc = F0 * Tc + S * Tc * Tc / 2 + (F0 + SPAN) * u - S * u * u / 2
    else:                                                  # SFCW, explicit dwell summation
        per = sum(F0 + k * DF for k in range(N)) * TSTEP
        k = (tau / TSTEP).__floor__()
        loc = sum(F0 + i * DF for i in range(k)) * TSTEP + (F0 + k * DF) * (tau - k * TSTEP)
    return n * per + loc


def _phase(obj, t):
    """Default (continuous-phase) convention of every law: 'vco' for chirps and CW, 'continuous' for SFCW."""
    return obj.phase(t)


def _freq(obj, t):
    return obj.inst_frequency(t)


def test_matched_set_extremes_span_and_repetition():
    """Prediction: f_min = 1 kHz for all; f_max = 4.5 kHz and span 3.5 kHz for the three swept laws, 1 kHz / 0 for
    CW; T_rep = 20 ms for the swept laws. Sampled extremes on a 1 MHz grid: SFCW and the triangle attain 4.5 kHz
    exactly (at the last dwell and at the apex sample); the sawtooth only approaches it (right-open ramp), within
    one sample of slope S = B/T_c. EXACT except the sawtooth supremum (bounded by S/fs)."""
    saw, tri, sf, cw = matched()
    for o in (saw, tri, sf):
        assert o.f_max == 4500.0 and abs(o.T_rep - 0.02) <= 1e-15
    assert all(isinstance(o, wf.Waveform) for o in (saw, tri, sf, cw))
    assert (saw.f_min, tri.f_min, sf.f_min, cw.f_min) == (1000.0,) * 4 and cw.f_max == 1000.0
    assert saw.bandwidth == tri.bandwidth == sf.bandwidth == 3500.0 and cw.bandwidth == 0.0
    fs = 1e6
    t = wf.time_axis(2 * 0.02, fs)
    for o in (tri, sf):
        f = _freq(o, t)
        assert f.min() == 1000.0 and f.max() == 4500.0
    f = _freq(saw, t)
    assert f.min() == 1000.0 and 4500.0 - saw.slope / fs <= f.max() < 4500.0
    assert np.all(_freq(cw, t) == 1000.0)


def test_mean_frequency_and_cycles_per_repetition_are_equal_for_the_swept_laws():
    """Prediction (DERIVED): one repetition of each swept law accumulates 55 cycles (mean frequency 2.75 kHz =
    f0 + span/2), because each spends equal time symmetric about the mid-span (sawtooth f0 T + B T/2; triangle
    2 f0 T_c + B T_c; SFCW sum_k f_k T_step = N f0 T_step + df T_step N(N-1)/2), while CW at f0 accumulates 20.
    Checked three ways: exact rationals from the definitions; the implementation phase difference over one T_rep
    at 9 start times (rounding <= 8 eps |phi|); and trapezoid integration of the SAMPLED frequency (independent
    algorithm). Its error is predicted EXACTLY (signed, skeptic S5a): linear segments and kinks on grid points are
    integrated exactly, and at a jump on a grid point b the sample takes the post-jump value, so the interval
    [b - dt, b] is in error by (dt/2) * jump. Over [0, T_rep] with the end point included: sawtooth only the wrap at
    T_rep (-3500 Hz) -> -1.75e-3 cycles; SFCW 7 x (+500) at interior boundaries + wrap (-3500) -> 0; triangle, CW 0.
    Slack 1e-9 cycles for float64 summation of 20 000 terms (~2e4 eps 55 = 2.4e-10)."""
    saw, tri, sf, cw = matched()
    exact = {k: _exact_cycles(k, TREP) - _exact_cycles(k, 0) for k in ("saw", "tri", "sfcw", "cw")}
    assert exact == {"saw": 55, "tri": 55, "sfcw": 55, "cw": 20}
    t0 = np.array([-0.031, -0.02, -1e-3, 0.0, 1.234e-3, 7.5e-3, 0.02, 0.0599, 1.0])
    for o, cyc in ((saw, 55), (tri, 55), (sf, 55), (cw, 20)):
        p1, p0 = _phase(o, t0 + 0.02), _phase(o, t0)
        assert np.max(np.abs((p1 - p0) / (2 * np.pi) - cyc)) <= 8 * EPS * np.max(np.abs(p1)) / (2 * np.pi)
    fs = 1e6
    t = wf.time_axis(0.02, fs)
    t = np.append(t, 0.02)
    signed_jumps = {id(saw): -3500.0, id(tri): 0.0, id(sf): 7 * 500.0 - 3500.0, id(cw): 0.0}
    for o, cyc in ((saw, 55), (tri, 55), (sf, 55), (cw, 20)):
        f = _freq(o, t)
        trap = float(np.sum((f[1:] + f[:-1]) * np.diff(t)) / 2)
        pred = 0.5 / fs * signed_jumps[id(o)]
        assert abs(trap - cyc - pred) <= 1e-9, (o, trap)


def test_frequency_discontinuities_and_slopes_per_repetition():
    """Prediction: frequency jumps per repetition: sawtooth 1 (-B at the reset), triangle 0 (two slope kinks),
    SFCW N = 8 (seven +df and one -(N-1) df), CW 0. Slope |df/dt| between jumps: sawtooth B/T_c = 175 kHz/s,
    triangle 2B/T_rep = 350 kHz/s (up then down), SFCW 0 within dwells, CW 0. Checked by finite differences on a
    half-sample-offset 1 MHz grid over (T_rep/2, 2.5 T_rep) (no boundary on a sample). Interior boundaries in that
    window: sawtooth resets at 0.02, 0.04 s (2 jumps); triangle kinks at 0.02, 0.03, 0.04 s (3, |diff| <= S_tri dt,
    excluded from the slope check); SFCW 15 dwell boundaries = 2 resets (-3500 Hz) + 13 steps (+500 Hz).
    Jump threshold 35 Hz = 100 x (largest slope) x dt. EXACT for SFCW (decimal frequencies); sawtooth jump
    = -B + S dt. Slope tolerance 1e-9 relative, a priori (skeptic S5b): rounding of t (eps * 0.05 s) times S, and of
    f (eps * f_max) twice, divided by S dt, gives <~ 3e-11 relative; factor ~30 margin."""
    saw, tri, sf, cw = matched()
    fs = 1e6
    t = 0.01 + (np.arange(int(round(0.04 * fs))) + 0.5) / fs
    expect_slope = {id(saw): 175e3, id(tri): 350e3, id(sf): 0.0, id(cw): 0.0}
    for o, nj in ((saw, 2), (tri, 0), (sf, 15), (cw, 0)):
        d = np.diff(_freq(o, t))
        jump = np.abs(d) > 35.0
        assert int(jump.sum()) == nj, o
        kink = np.zeros_like(jump)
        if o is tri:      # apexes / valleys every T_c: the difference straddles a slope sign change (not a jump)
            kink = np.floor(t[1:] / 0.01 + 1e-9) != np.floor(t[:-1] / 0.01 + 1e-9)
            assert int(kink.sum()) == 3 and np.all(np.abs(d[kink]) <= 350e3 / fs * (1 + 1e-9))
        slopes = np.abs(d[~jump & ~kink]) * fs
        s = expect_slope[id(o)]
        assert np.all(np.abs(slopes - s) <= 1e-9 * max(s, 1.0)), o
        if o is sf:
            assert sorted(d[jump].tolist()) == [-3500.0] * 2 + [500.0] * 13
        if o is saw:
            assert np.all(np.abs(d[jump] + 3500.0 - saw.slope / fs) <= 1e-9 * 3500.0)


def test_ramp_leads_staircase_of_equal_span_by_k_N_minus_k_over_2N():
    """Prediction (DERIVED): at dwell starts t = (nN + k) T_step, the continuous phases of the equal-span sawtooth
    and SFCW differ by df T_step k (N - k) / (2N) cycles (sawtooth ahead; 0 at k = 0 and k = N, largest 1.25 cycles
    at k = 4), in every repetition n, because both advance 55 cycles per T_rep. EXACT in rationals; implementation
    checked to 8 eps |phi|. Also checks all four implemented phases against the exact definitions at 33 dwell
    starts in [-8, 24] T_step (independent reference)."""
    for j in range(-8, 25):
        k = j % N
        lead = _exact_cycles("saw", j * TSTEP) - _exact_cycles("sfcw", j * TSTEP)
        assert lead == DF * TSTEP * k * (N - k) / (2 * N)
    assert max(DF * TSTEP * k * (N - k) / (2 * N) for k in range(N + 1)) == F(5, 4)
    # inside dwell k, d(lead)/dt = f_saw - f_k runs from -k df / N (staircase ABOVE the ramp) to +df (N-1-k) / N;
    # it changes sign (lead falls, then rises) only for k = 1 ... N-2; dwell 0 starts at 0 and only rises,
    # dwell N-1 ends at 0 and only falls (skeptic S2); EXACT
    S = SPAN / TREP
    for k in range(N):
        assert (F0 + S * k * TSTEP) - (F0 + k * DF) == -k * DF / N
        assert (F0 + S * (k + 1) * TSTEP) - (F0 + k * DF) == DF * (N - 1 - k) / N
    sign_change = [k for k in range(N) if -k * DF / N < 0 < DF * (N - 1 - k) / N]
    assert sign_change == list(range(1, N - 1))
    saw, tri, sf, cw = matched()
    tj = np.arange(-8, 25) * 2.5e-3
    for o, kind in ((saw, "saw"), (tri, "tri"), (sf, "sfcw"), (cw, "cw")):
        ex = np.array([float(_exact_cycles(kind, F(x))) for x in tj])
        ph = _phase(o, tj) / (2 * np.pi)
        assert np.max(np.abs(ph - ex)) <= 8 * EPS * (np.max(np.abs(ph)) + 1.0), kind


def test_continuous_phase_has_no_jump_where_the_frequency_jumps():
    """Prediction: for the continuous-phase laws ('vco' chirps, 'continuous' SFCW, CW) the phase is continuous
    everywhere, including at every frequency jump b: |phi(b + e) - phi(b - e)| <= 2 pi f_max (2e) plus rounding
    (8 eps |phi|). e = 1 ns. ANALYTIC."""
    saw, tri, sf, cw = matched()
    e = 1e-9
    bnds = {id(saw): [0.02 * n for n in range(-1, 4)], id(tri): [0.01 * n for n in range(-2, 7)],
            id(sf): [2.5e-3 * j for j in range(-8, 25)], id(cw): [0.0, 0.01, 1.0]}
    for o in (saw, tri, sf, cw):
        b = np.array(bnds[id(o)])
        d = np.abs(_phase(o, b + e) - _phase(o, b - e))
        bound = 2 * np.pi * o.f_max * 2 * e * (1 + 1e-6) + 8 * EPS * np.max(np.abs(_phase(o, b + e)))
        assert np.all(d <= bound), o


def test_guard_threshold_is_set_by_f_max_alone():
    """Prediction: the GUARD THRESHOLD (a rule on the instantaneous-frequency extremes, not a sufficient sampling
    condition; skeptic S1) is fs > 2 f_max: 9 kHz for the three swept laws (equal f_max), 2 kHz for CW; the sweep
    shape does not enter the rule. The aliased power it leaves IS shape dependent
    (test_swept_carriers_are_not_band_limited_to_their_frequency_range). Checked through each public signal path with the
    shared guard: a dense grid at fs = 2 f_max (1 + 1e-6) is accepted (with and without fs); at fs = 2 f_max the
    passed fs is refused, and a grid with gap 1/(2 f_max (1 - 1e-6)) is refused without fs. EXACT behaviour."""
    saw, tri, sf, cw = matched()
    meth = lambda t, fs, s: s.signal(t, fs=fs)                      # unified Waveform.signal
    func = lambda t, fs, s: wf.tx_signal(t, s.cfg, fs=fs)           # chirp function path (same guard)
    paths = [(meth, saw), (func, saw), (meth, tri), (func, tri), (meth, sf), (meth, cw)]
    for sig, o in paths:
        two = 2 * o.f_max
        assert two == (2000.0 if o is cw else 9000.0)
        good = np.arange(500) / (two * (1 + 1e-6))
        assert sig(good, None, o).shape == good.shape and sig(good, two * (1 + 1e-6), o).shape == good.shape
        with pytest.raises(ValueError):
            sig(good, two, o)
        with pytest.raises(ValueError):
            sig(np.arange(500) / (two * (1 - 1e-6)), None, o)


def test_excess_phase_relative_to_the_common_mean_frequency():
    """Prediction (DERIVED): relative to a CW at the common mean frequency f_m = 2.75 kHz, the excess phase
    x(t) = cycles(t) - f_m t of each swept law is T_rep-periodic (55 = f_m T_rep cycles per repetition), zero at
    every repetition start, and has its minimum where f(t) crosses f_m:
      sawtooth  x = S t^2/2 - (B/2) t,  min -B T_rep/8  = -8.75 cycles  at t = T_rep/2;
      triangle  x = S' t^2/2 - (B/2) t (up ramp, S' = 2B/T_rep), min -B T_rep/16 = -4.375 cycles at t = T_rep/4;
                since f(T_rep - s) = f(s), x(T_rep - t) = -x(t): x(T_rep/2) = 0 and a MAXIMUM +4.375 cycles at
                3 T_rep/4 (a first draft of this test predicted a second minimum there; the exact reference
                refuted it);
      SFCW      linear inside dwells, min at the start of dwell k = 4 (f_3 < f_m < f_4):
                -(B T_rep/8 + df T_step N/8) = -10.0 cycles at t = T_rep/2.
    CW at f0 drifts by (f0 - f_m) T_rep = -35 cycles per repetition. EXACT in rationals; the implementation's
    minimum over a 1 MHz grid (which contains every predicted location) matches to 8 eps |phi| / 2 pi."""
    fm = F(2750)
    pred = {"saw": (F(-35, 4), [TREP / 2]), "tri": (F(-35, 8), [TREP / 4]), "sfcw": (F(-10), [TREP / 2])}
    for kind, (mn, locs) in pred.items():
        for x in locs:
            assert _exact_cycles(kind, x) - fm * x == mn
            assert _exact_cycles(kind, x + TREP) - fm * (x + TREP) == mn            # periodic
        assert _exact_cycles(kind, TREP) - fm * TREP == 0
        # minimum over an exact rational grid of 400 points per repetition (step 50 us) is the predicted value
        xs = [_exact_cycles(kind, F(i, 20000)) - fm * F(i, 20000) for i in range(400)]
        assert min(xs) == mn
        assert max(xs) == (F(35, 8) if kind == "tri" else 0)                       # x <= 0 except the triangle
    assert _exact_cycles("tri", 3 * TREP / 4) - fm * 3 * TREP / 4 == F(35, 8)
    assert _exact_cycles("tri", TREP / 2) - fm * TREP / 2 == 0
    assert _exact_cycles("cw", TREP) - fm * TREP == -35
    saw, tri, sf, cw = matched()
    t = wf.time_axis(2 * 0.02, 1e6)
    for o, kind in ((saw, "saw"), (tri, "tri"), (sf, "sfcw")):
        ph = _phase(o, t)
        x = ph / (2 * np.pi) - 2750.0 * t
        tol = 8 * EPS * np.max(np.abs(ph)) / (2 * np.pi) + 2750.0 * 0.04 * EPS
        assert abs(x.min() - float(pred[kind][0])) <= tol, kind
        assert abs(x.max() - (4.375 if kind == "tri" else 0.0)) <= tol and abs(x[0]) <= tol, kind


def _sfcw_x_exact(N_, k):
    """Exact excess cycles x(t_k) = c(t_k) - f_m t_k at dwell start k of a general SFCW (f0, df, T_step = 1/400 s),
    f_m = f0 + (N-1) df / 2, by explicit dwell summation (definition)."""
    fm = F0 + (N_ - 1) * DF / 2
    return sum(F0 + i * DF for i in range(k)) * TSTEP - fm * k * TSTEP


def test_sfcw_excess_phase_closed_form_for_even_and_odd_N():
    """Skeptic S3a: the SFCW excess phase at dwell starts is x(t_k) = df T_step k (k - N) / 2 for every N (DERIVED:
    sum_{i<k} i df T_step - (N-1) df k T_step / 2). x is linear inside dwells, so its minimum over the sweep is at a
    dwell start: -df T_step N^2 / 8 for even N (k = N/2) and -df T_step (N^2 - 1) / 8 for odd N (k = (N-1)/2 and
    (N+1)/2; dwell (N-1)/2 is at f_m, so x is constant along it). The section 9e value -B T_rep/8 - df T_step N/8
    equals the even-N formula only. EXACT, N = 1 ... 12."""
    for N_ in range(1, 13):
        xs = [_sfcw_x_exact(N_, k) for k in range(N_ + 1)]
        assert xs == [DF * TSTEP * k * (k - N_) / 2 for k in range(N_ + 1)]
        expect = -DF * TSTEP * (N_ * N_ if N_ % 2 == 0 else N_ * N_ - 1) / 8
        assert min(xs) == expect, N_
        special = -(N_ - 1) * DF * N_ * TSTEP / 8 - DF * TSTEP * N_ / 8
        assert (special == expect) == (N_ % 2 == 0), N_


def _line_spectrum_power(w, fs):
    """One exactly periodic period (55 or 20 whole cycles per 20 ms) sampled at fs: the DFT gives the Fourier-series
    lines at multiples of 50 Hz (aliasing of the far tail at fs >= 1 MHz is below the asserted precision,
    cross-checked at two rates). Returns (frequencies [Hz], one-sided line powers)."""
    t = np.arange(int(round(0.02 * fs))) / fs
    X = np.fft.rfft(np.cos(w.phase(t))) / t.size
    P = np.abs(X) ** 2
    P[1:] *= 2
    return np.fft.rfftfreq(t.size, 1 / fs), P


def test_swept_carriers_are_not_band_limited_to_their_frequency_range():
    """Skeptic S1 (SYNTHETIC, numerical spectral measurement): the swept carriers have power OUTSIDE [f_min, f_max]
    (generic to FM; jumps and kinks set the far-tail decay, re-verification R2), so fs > 2 f_max is not a sufficient
    sampling condition for
    them, and the aliased power at a guard-accepted rate depends on the sweep shape. CW is a single line.
    Qualitative assertions (the scientific content): share above f_max > 1e-3 for each swept law and < 1e-25 for CW;
    at fs = 1.1 * 2 f_max the share strictly above fs/2 (which aliases; the line AT fs/2 = 4950 Hz is excluded,
    re-verification R3: including it, triangle/saw = 0.084, still < 0.1) is > 1e-5 for each swept law, and the triangle's is
    < 0.1 x the sawtooth's and the SFCW's. Regression pins (recorded values of this measurement, not predictions):
    above f_max 9.094e-3 / 5.521e-3 / 4.044e-2; above 4.95 kHz 1.224e-3 / 8.008e-5 / 1.858e-3 (rel. 1e-3).
    Reproducibility: fs = 1.024 MHz and 4.096 MHz agree to 1e-4 relative (10 x tighter than the pins). A first,
    a priori 1e-6 failed for SFCW (6.9e-6 for the aliased share): its signal has derivative jumps, so line powers
    decay only ~ f^-4 and the far tail aliases slightly at 1.024 MHz; recorded in docs/reviews/1.6b_resolution.md."""
    saw, tri, sf, cw = matched()
    pins = {id(saw): (9.094e-3, 1.224e-3), id(tri): (5.521e-3, 8.008e-5), id(sf): (4.044e-2, 1.858e-3)}
    share = {}
    for o in (saw, tri, sf, cw):
        r = []
        for fs in (1.024e6, 4.096e6):
            f, P = _line_spectrum_power(o, fs)
            r.append((P[f > o.f_max].sum() / P.sum(), P[f > 1.1 * o.f_max].sum() / P.sum()))
        (a1, b1), (a2, b2) = r
        if o is cw:
            assert a1 < 1e-25 and a2 < 1e-25
            continue
        assert abs(a1 - a2) <= 1e-4 * a1 and abs(b1 - b2) <= 1e-4 * b1, o
        assert a1 > 1e-3 and b1 > 1e-5, o
        assert abs(a1 / pins[id(o)][0] - 1) <= 1e-3 and abs(b1 / pins[id(o)][1] - 1) <= 1e-3, (o, a1, b1)
        share[id(o)] = b1
    assert share[id(tri)] < 0.1 * share[id(saw)] and share[id(tri)] < 0.1 * share[id(sf)]
