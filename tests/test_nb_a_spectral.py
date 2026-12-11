"""Increment 1.7 — sampling/aliasing statements and convergence of the 1.6b spectral measurement (SYNTHETIC).

1. Chirp alias identity (closes the "chirp case still visual only" of scenario WF-08). In the continuous-phase
   conventions f0 enters the phase only as 2 pi f0 t (sawtooth/triangle 'vco': f0 (n T_rep + tau) = f0 t; SFCW
   'continuous': f0 (n N T + k T + u) = f0 t; 'coherent': f0 t). So lowering f0 by m fs changes the phase by exactly
   -2 pi m fs t, which is a multiple of 2 pi at every sample t_k = k / fs: the samples of the two carriers are
   IDENTICAL (exact arithmetic), whatever the sweep. This is the time-domain statement of folding by m fs, and it
   holds for any instantaneous frequency, not only for tones. 'reset' conventions use the local time instead of t:
   the identity then needs m fs T_rep (chirp) or m fs T_step (SFCW) to be an integer; a counterexample is tested.
2. Convergence of the 1.6b out-of-band shares (one exactly periodic 20 ms repetition, DFT at fs). The DFT bin k
   holds X_k = sum_m c_{k + m M} (M = fs T_rep): the Fourier lines plus aliased images. The in-band power error is
   dominated by the cross term 2 Re(c_k conj(images)). If the first discontinuous derivative of s is of order p - 1
   (|c(f)| ~ f^-p) and the discontinuities sit at a fractional grid offset alpha (in samples), the m = +1 and m = -1
   images carry phase factors exp(-+j 2 pi alpha) and add as f^-p [e^{-j2pi alpha}/(M+k)^p + (-1)^p e^{j2pi alpha}/(M-k)^p].
   For alpha in {0, 1/2} (equal factors) the leading term cancels for odd p (error ~ fs^-(p+1)) and not for even p
   (~ fs^-p); for other alpha there is no cancellation (~ fs^-p). [The alpha condition was made explicit after the
   independent verification, V7: "on the grid" alone was incomplete.] Read the rule as "AT LEAST this order":
   the verification found a triangle with its apex at 27.25 cycles (sin phi = 1, so p = 3) and alpha = 0.25 whose
   ratio is still 16, not the predicted 8; an extra cancellation (HYPOTHESIS: symmetry about the vertices, not
   derived) is not covered.
   * SFCW: frequency jumps with sin(phi) != 0 there, so s' jumps: p = 2, predicted ratio of successive differences
     under fs doubling 2^2 = 4.
   * Sawtooth (no idle): one jump per repetition, but the reset lands on a whole cycle (55 cycles), so sin(phi) = 0
     and s' is continuous; s'' jumps: p = 3 (odd), ratio 2^4 = 16.
   * Triangle: f is continuous; the vertices land on phi = 2 pi * 0 and 2 pi * 27.5, so sin(phi) = 0 and s'' is
     continuous too; s''' jumps: p = 4, ratio 2^4 = 16.
   HONEST RECORD: the a-priori prediction written before the first run (session 2026-11-10) was 4 / 8 / 4 for sawtooth / triangle / SFCW
   (s' jump for the sawtooth, s'' jump for the triangle, no image cancellation). The measurement gave 16 / 16 / 4 (same order);
   the derivation above was completed AFTER the measurement and explains all three. It is therefore a derived
   explanation checked on this matched set, not an independent a-priori prediction for saw and triangle. The
   independent verification (V7) tested it out of sample: 5 of 6 new predictions held (e.g. sawtooth alpha = 0.25 ->
   8, sawtooth at 55.25 cycles/rep -> 4, SFCW with df = 400 Hz -> 16); the triangle case above failed.
   The test also bounds the absolute error of the 1.024 MHz values used by the 1.6b pins (Richardson limit) and
   checks that one and two periods give the same shares.
"""
import numpy as np
import pytest

from fmcwsim import waveform as wf

EPS = np.finfo(float).eps


# ---------------------------------------------------------------- 1. alias identity
def _alias_pairs(m, fs):
    d = m * fs
    return [("sawtooth vco", lambda f0: wf.ChirpConfig(f0=f0, B=4e3, Tc=10e-3, T_idle=2.25e-3, K_v=1e3), "vco"),
            ("triangle vco", lambda f0: wf.ChirpConfig(f0=f0, B=4e3, Tc=10e-3, waveform="triangle", K_v=1e3), "vco"),
            ("sfcw continuous", lambda f0: wf.SteppedFrequencyWaveform(f0, 500.0, 8, 2.5e-3), "continuous"),
            ("sfcw coherent", lambda f0: wf.SteppedFrequencyWaveform(f0, 500.0, 8, 2.5e-3), "coherent")], d


def _sig(obj, t, model, A):
    if isinstance(obj, wf.ChirpConfig):
        return wf.tx_signal(t, obj, A=A, model=model, strict=False), wf.phase_analytic(t, obj, model=model), \
            wf.phase_per_repetition(obj), obj.f_max
    s = obj.signal(t, A=A, model=model, strict=False)
    C_rep = obj.N * obj.f0 * obj.T_step + obj.df * obj.T_step * obj.N * (obj.N - 1) / 2
    return s, obj.phase(t, model=model), 2 * np.pi * C_rep, obj.f_max


@pytest.mark.parametrize("m", [1, 2])
def test_undersampled_swept_carrier_equals_the_carrier_lowered_by_m_fs_at_every_sample(m):
    """Exact identity (see module docstring). fs = 7.9 kHz, low carrier f0 = 1 kHz, high carrier f0 + m fs; about 3 s
    of samples, both signs of t. fs is chosen INCOMMENSURATE with T_idle, T_step and T_rep (fs T = 17.775, 19.75,
    96.775), so a phase term that is not 2 pi f0 t does not vanish modulo 2 pi at the samples. [With fs = 8 kHz, chosen
    first, fs T_idle = 18 and fs T_step = 20 are integers, and the mutants "sawtooth P drops f0 T_idle" and "SFCW
    coherent uses dwell time" survived this test; recorded in docs/reviews/1.7_implementation.md.] Bound: |s - s'| <= A |dphi|, dphi = rounding of the two closed forms (documented
    scale eps (|phi| + P + 2 pi f_max |t|), here with factor 4) plus 2 pi m fs |delta t| from the rounding of
    t_k = k / fs (|delta t| <= eps |t| / 2): tol = A eps [4 (Phi + Phi' + P + P' + 2 pi (f_max + f_max') T) +
    pi m fs T]. The difference must also be nonzero for a carrier lowered by a NON-multiple of fs (sanity)."""
    fs, A = 7.9e3, 1.3
    t = np.arange(-12000, 12000) / fs
    T = np.max(np.abs(t))
    pairs, d = _alias_pairs(m, fs)
    for name, make, model in pairs:
        lo, hi = make(1e3), make(1e3 + d)
        s1, p1, P1, f1 = _sig(lo, t, model, A)
        s2, p2, P2, f2 = _sig(hi, t, model, A)
        tol = A * EPS * (4 * (np.max(np.abs(p1)) + np.max(np.abs(p2)) + P1 + P2 + 2 * np.pi * (f1 + f2) * T)
                         + np.pi * m * fs * T)
        err = np.max(np.abs(s1 - s2))
        assert err <= tol, (name, err, tol)
        s3 = _sig(make(1e3 + d + 37.0), t, model, A)[0]
        assert np.max(np.abs(s1 - s3)) > 0.5 * A, name


def test_reset_conventions_alias_identically_only_if_m_fs_times_the_reset_period_is_an_integer():
    """'reset' restarts the phase at every repetition (chirp) or dwell (SFCW), so the 2 pi m fs t argument becomes
    2 pi m fs tau_k = 2 pi m (k - n fs T_reset): a multiple of 2 pi only if m fs T_reset is an integer. Sawtooth
    T_rep = 12.25 ms: fs = 8 kHz gives 98 (identity holds to rounding), fs = 7.9 kHz gives 96.775 (fails, O(A)).
    SFCW T_step = 2.5 ms: 8 kHz gives 20 (holds), 7.9 kHz gives 19.75 (fails)."""
    A = 1.0
    for fs, holds in ((8e3, True), (7.9e3, False)):
        t = np.arange(-4000, 4000) / fs
        c1 = wf.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, T_idle=2.25e-3, K_v=1e3)
        c2 = wf.ChirpConfig(f0=1e3 + fs, B=4e3, Tc=10e-3, T_idle=2.25e-3, K_v=1e3)
        e_c = np.max(np.abs(wf.tx_signal(t, c1, model="reset", strict=False)
                            - wf.tx_signal(t, c2, model="reset", strict=False)))
        w1, w2 = wf.SteppedFrequencyWaveform(1e3, 500.0, 8, 2.5e-3), wf.SteppedFrequencyWaveform(1e3 + fs, 500.0, 8, 2.5e-3)
        e_s = np.max(np.abs(w1.signal(t, model="reset", strict=False) - w2.signal(t, model="reset", strict=False)))
        if holds:
            assert e_c <= 1e-9 * A and e_s <= 1e-9 * A, (fs, e_c, e_s)   # local phases < 2 pi * 1e2 rad: eps-scale
        else:
            assert e_c > 0.5 * A and e_s > 0.5 * A, (fs, e_c, e_s)


# ---------------------------------------------------------------- 2. spectral convergence
def _matched():
    return {"saw": wf.SawtoothFMCW(1e3, 3.5e3, 20e-3, T_idle=0.0), "tri": wf.TriangleFMCW(1e3, 3.5e3, 10e-3),
            "sfcw": wf.SteppedFrequencyWaveform(1e3, 500.0, 8, 2.5e-3)}


def _shares(w, fs, periods=1):
    """Same estimator as test_nb_a_comparison._line_spectrum_power: shares above f_max, above 1.1 f_max (= fs/2 at
    fs = 1.1 * 2 f_max, line at 4950 Hz excluded) and below f_min."""
    t = np.arange(int(round(0.02 * periods * fs))) / fs
    X = np.fft.rfft(np.cos(w.phase(t))) / t.size
    P = np.abs(X) ** 2
    P[1:] *= 2
    f = np.fft.rfftfreq(t.size, 1 / fs)
    return np.array([P[f > w.f_max].sum(), P[f > 1.1 * w.f_max].sum(), P[f < w.f_min].sum()]) / P.sum()


RATES = (0.256e6, 0.512e6, 1.024e6, 2.048e6)
RATIO = {"saw": 16.0, "tri": 16.0, "sfcw": 4.0}


def test_spectral_shares_converge_at_the_derived_order_and_the_1p6b_values_are_converged():
    """Successive differences d_j = |S(2 fs_j) - S(fs_j)| at fs = 0.256 ... 2.048 MHz shrink by the derived ratio
    (module docstring) within 4 %: the next-order term is O(f_max / fs) <= 2 % here, and the finest difference
    (> 1e-13 relative, i.e. ~100x the ~1e-15 rounding level of the shares) is above rounding. [A first floor of 1e-12,
    set before running, failed for the triangle's share below f_min (4.3e-13 at 2.048 MHz, ratio still 16.0);
    recorded in docs/reviews/1.7_implementation.md.] Richardson limit S_inf = S(2.048) - d_last / (ratio - 1): the
    1.024 MHz values used by the 1.6b pins differ from it by < 1e-5 relative (measured 7.3e-6 for the SFCW aliased
    share), which is the justification of the 1.6b cross-rate tolerance 1e-4 (> 10x margin) and shows that the pins'
    1e-3 contains no discretization error of consequence. One and two periods give the same shares (< 1e-12
    relative): the record holds whole repetitions, so no window or leakage term enters."""
    for name, w in _matched().items():
        S = np.array([_shares(w, fs) for fs in RATES])
        d = np.abs(np.diff(S, axis=0))
        ratios = d[:-1] / d[1:]
        assert np.all(np.abs(ratios / RATIO[name] - 1) <= 0.04), (name, ratios)
        assert np.all(d[-1] > 1e-13 * S[-1]), (name, d[-1] / S[-1])
        sd = np.diff(S, axis=0)[-1]                           # SIGNED last difference (review V8: shares may increase)
        S_inf = S[-1] + sd / (RATIO[name] - 1)
        rel = np.abs(S[2] / S_inf - 1)
        assert np.all(rel < 1e-5), (name, rel)
        assert np.all(np.abs(_shares(w, 1.024e6, 2) / S[2] - 1) < 1e-12), name
