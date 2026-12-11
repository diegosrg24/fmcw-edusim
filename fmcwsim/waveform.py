"""NB-A — Waveform generator and VCO model (educational FMCW simulator).

Block:  control voltage v(t) --> VCO --> instantaneous frequency f(t) --> phase phi(t) --> TX signal s(t)

Governing relations (exact for the stated model):
    f(t)   = f0 + K_v * (v(t) - V0)                 linear VCO tuning law          [Hz]
    phi(t) = phi(0) + 2*pi * integral_0^t f(u) du    phase is the integral of freq.  [rad]
    f(t)   = (1 / 2*pi) * d phi / dt                 equivalent differential form
    s(t)   = A * cos(phi(t))                         real transmitted signal         [V]

Sawtooth (one repetition of length T_rep = T_c + T_idle, local time tau in [0, T_rep)):
    v(tau) = V0 + (B / K_v) * tau / T_c   for tau <  T_c   (up-ramp)
    v(tau) = V0                           for tau >= T_c   (idle / flyback, ideal instantaneous reset)
    slope S = B / T_c                     [Hz/s]

Triangle (period 2*T_c, no idle):
    up   (tau < T_c):  f = f0 + S*tau
    down (tau >= T_c): f = f0 + B - S*(tau - T_c)

MODEL ASSUMPTIONS (educational simplifications, stated explicitly):
  * Linear VCO: K_v constant over the sweep (real VCOs are nonlinear; see docs/ROADMAP.md).
  * Ideal, instantaneous voltage reset at the end of a sawtooth ramp (no settling transient).
  * No phase noise, no amplitude modulation, constant amplitude A.
  * "vco" phase model: a physical oscillator integrates frequency, so its phase is CONTINUOUS
    even where f(t) jumps. "reset" model: phase restarts at 0 every repetition (the common
    textbook chirp idealization); it is discontinuous and is provided only for comparison.

Units: SI throughout (s, Hz, V, rad, Hz/V).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class ChirpConfig:
    f0: float            # start (lowest) frequency of the sweep [Hz]
    B: float             # swept bandwidth [Hz]
    Tc: float            # ramp (chirp) duration [s]; for the triangle, duration of EACH ramp
    T_idle: float = 0.0  # sawtooth only: time held at f0 after each ramp [s]
    waveform: str = "sawtooth"   # "sawtooth" | "triangle"
    K_v: float = 1.0e8   # VCO tuning sensitivity [Hz/V]
    V0: float = 0.0      # control voltage that produces f0 [V]

    def __post_init__(self):
        if self.waveform not in ("sawtooth", "triangle"):
            raise ValueError("waveform must be 'sawtooth' or 'triangle'")
        if self.f0 <= 0 or self.B <= 0 or self.Tc <= 0 or self.K_v <= 0:
            raise ValueError("f0, B, Tc and K_v must be positive")   # f0 > 0: review 1.2 F12
        if self.T_idle < 0:
            raise ValueError("T_idle must be >= 0")
        if not all(np.isfinite([self.f0, self.B, self.Tc, self.T_idle, self.K_v, self.V0])):
            raise ValueError("ChirpConfig parameters must be finite")   # increment 1.7, review V10
        if self.waveform == "triangle" and self.T_idle != 0:
            raise ValueError("T_idle is only defined for the sawtooth in this model")

    # ---- derived quantities -------------------------------------------------
    @property
    def slope(self) -> float:
        """Chirp slope S = B / Tc [Hz/s] (magnitude; the triangle down-ramp uses -S)."""
        return self.B / self.Tc

    @property
    def T_rep(self) -> float:
        """Repetition period of the modulation [s]."""
        return 2.0 * self.Tc if self.waveform == "triangle" else self.Tc + self.T_idle

    @property
    def V_pp(self) -> float:
        """Peak-to-peak control-voltage swing needed for bandwidth B: B / K_v [V]."""
        return self.B / self.K_v

    @property
    def f_max(self) -> float:
        return self.f0 + self.B

    def summary(self) -> dict:
        d = asdict(self)
        d.update(slope_Hz_per_s=self.slope, T_rep_s=self.T_rep, V_pp_V=self.V_pp,
                 f_max_Hz=self.f_max, time_bandwidth_product=self.B * self.Tc)
        return d


# ---- discrete-time boundary convention (increment 1.3) ------------------------------
#
# CONTINUOUS-TIME DEFINITION. Every segment is half-open and left-closed:
#   repetition n        : t in [n T_rep, (n+1) T_rep)
#   sawtooth            : ramp tau in [0, T_c),  idle tau in [T_c, T_rep)
#   triangle            : up   tau in [0, T_c),  down tau in [T_c, 2 T_c)
# so f(t) is RIGHT-CONTINUOUS: at an exact boundary instant the new segment applies
# (sawtooth: f = f0 at tau = T_c and at tau = 0; triangle: f = f0 + B at the apex either way).
# For the "vco" phase model the boundary value is irrelevant (phase is continuous); for the
# "reset" model the sample at tau = 0 takes phi0 (the new repetition has started).
#
# FLOATING-POINT REALIZATION. A sample time t_k = k/fs and a boundary n T_rep (+ T_c) that are equal in
# exact (decimal) arithmetic usually differ by a few ulp in float64, so floor(t / T_rep) put such samples
# on either side unpredictably (measured: 16936 of 85715 boundary-neighbourhood samples misclassified
# for fs T_rep = 12250 before 1.3). Instants closer than
#     tol(t) = BOUNDARY_TOL_EPS * eps64 * max(|t|, T_rep)
# to a boundary are therefore treated as ON the boundary and tau is set to the exact boundary value.
# Consequences: (1) T_rep is never modified; with non-integer fs T_rep the sample grid slides relative
# to the chirp and repetitions contain floor or ceil(fs T_rep) samples (repetition_sample_counts);
# (2) a sample genuinely closer than tol to a boundary is treated as coincident with it (time shift
# <= tol). For decimal parameters (small-denominator M = fs T_rep) this needs |t| fs ~ 1e13; for GENERIC
# M the distance frac(nM)/fs is equidistributed and such near-coincidences appear from about
# |t| fs ~ sqrt(M / (16 eps)) (~2e9 for M = 12250; review 1.3 R3: first at n = 121 282 and 165 623);
# (3) segments shorter than about 2 tol(t) are not resolved. Before 1.7 they merged silently into the next
# segment (review 1.3 R7). Since increment 1.7 (W7) such instants are REFUSED: every finite |t| must be below
# t_lim = L_min / (32 eps) = 2**47 L_min (L_min = shortest segment), and a configuration with
# L_min <= 32 eps T_rep has t_lim = 0 (no resolvable instant). See time_limit() and
# docs/reviews/1.7_input_domain_spec.md;
# (4) for samples farther than tol from every boundary the result is bit-identical to the previous
# floor-based computation (test_nb_a_boundaries.py).
# (5) Stage-5 note (review 1.3 R8): delayed instants t - tau_d are not on the k/fs grid; snapping can shift
# them by up to tol, which at an RF carrier is not negligible for large |t| (0.059 rad at 2.65 GHz,
# |t| = 1000 s). Compute delayed phases in repetition-local time.
BOUNDARY_TOL_EPS = 16


def boundary_tolerance(t, T_rep: float) -> np.ndarray:
    """Coincidence tolerance [s] for boundary classification (see convention above)."""
    return BOUNDARY_TOL_EPS * np.finfo(float).eps * np.maximum(np.abs(np.asarray(t, float)), T_rep)


_EPS = np.finfo(float).eps
_INDEX_LIMIT_FACTOR = 2.0 ** 47     # 1 / (32 eps) = 1 / (2 BOUNDARY_TOL_EPS eps), exact power of two


def _py_int_to_float(x):
    """Python int (not bool) -> float; ValueError if it is not representable in float64 (review 1.7 V4)."""
    if isinstance(x, int) and not isinstance(x, bool):
        try:
            return float(x)
        except OverflowError:
            raise ValueError(f"integer with {x.bit_length()} bits is too large for float64") from None
    return x


def _real_time(t) -> np.ndarray:
    """Input-domain rule T1 (increment 1.7): instants are real numbers (Python int/float, NumPy integer or
    floating dtype), returned as float64. Complex, boolean, string and object inputs raise TypeError (before 1.7 a
    complex array silently lost its imaginary part, and bool/str were converted).
    A Python int SCALAR of any magnitude is converted with float() (1.7 review V4: NumPy would otherwise make an
    object array of an int beyond the int64/uint64 range); one too large for float64 raises ValueError. Lists of such
    ints stay object arrays and are refused. Masked arrays: the mask is ignored (NumPy asarray behaviour, review V13)."""
    t = _py_int_to_float(t)
    a = np.asarray(t)
    if a.dtype.kind not in "iuf":
        raise TypeError(f"time instants must be real numbers (int or float dtype), got dtype {a.dtype}")
    return a.astype(float, copy=False)


def _phi0(phi0) -> float:
    """Input-domain rules P1-P3 (increment 1.7, final verification 1.6a W10): phi0 [rad] is a finite real scalar
    (Python int/float, NumPy integer/floating scalar or 0-d array), returned as a Python float. bool, complex, str,
    None, objects and arrays with ndim >= 1 raise TypeError; NaN and +-inf raise ValueError. No magnitude limit
    (P4): |phi0| >~ 1e15 rad leaves no phase resolution; recommended |phi0| <= 2 pi. Python ints of any magnitude are
    converted with float() (review 1.7 V4). phi0 = -0.0 gives phi(0) = +0.0 (equal under ==, sign bit lost; V12)."""
    phi0 = _py_int_to_float(phi0)
    a = np.asarray(phi0)
    if a.ndim != 0 or a.dtype.kind not in "iuf":
        raise TypeError(f"phi0 must be a real scalar [rad], got {type(phi0).__name__} "
                        f"(dtype {a.dtype}, ndim {a.ndim})")
    v = float(a)
    if not np.isfinite(v):
        raise ValueError(f"phi0 must be finite, got {v}")
    return v


def _check_time_limit(t: np.ndarray, fin: np.ndarray, t_lim: float, what: str) -> None:
    """Rule T3: refuse the whole call if any FINITE instant has |t| >= t_lim (non-finite instants are missing
    instants and are not range-checked)."""
    tf = np.abs(t[fin])
    if tf.size and float(np.max(tf)) >= t_lim:
        raise ValueError(f"|t| = {float(np.max(tf)):.4g} s is outside the supported domain "
                         f"|t| < t_lim = {t_lim:.4g} s of {what}: beyond t_lim the boundary tolerance "
                         "16 eps max(|t|, T) reaches half the shortest segment, so the repetition/segment labels "
                         "are not determined by t (increment 1.7, docs/reviews/1.7_input_domain_spec.md).")


def shortest_segment(cfg: ChirpConfig) -> float:
    """L_min [s]: min(T_c, T_idle) for a sawtooth with idle; T_c for a sawtooth without idle and for the triangle."""
    if cfg.waveform == "sawtooth" and cfg.T_idle > 0.0:
        return min(cfg.Tc, cfg.T_idle)
    return cfg.Tc


def time_limit(cfg: ChirpConfig) -> float:
    """Supported |t| bound t_lim [s] of the chirp (increment 1.7, rule T3).

    Derivation: the labels are unambiguous (no instant within the coincidence tolerance 16 eps max(|t|, T_rep) of
    two boundaries) only if the tolerance is below half the shortest segment L_min. That gives
    |t| < L_min / (32 eps) = 2**47 L_min AND L_min > 32 eps T_rep. If the second condition fails, no instant is
    resolvable and t_lim = 0. Inside the domain |t / T_rep| < 2**47, so the int64 repetition index is exact and cannot
    overflow (W7). The bound is set by the SHORTEST segment, so it is conservative for the longer one (review V2).
    The domain is a limit of definedness, not of accuracy. Inside it (review 1.7 V1):
      * an instant farther than tol from every boundary has a frequency error ~ S eps |t|;
      * an instant within tol of a boundary is moved onto it (a time shift <= 16 eps |t|, up to L_min / 2 at t_lim).
        About 32 eps |t| / T_rep of the instants per boundary are affected. The error is about 16 S eps |t| (<~ 17 S eps |t|
        with the local-time rounding; re-verification N4) where f is continuous and up to the full jump (B for the sawtooth ramp end) where f jumps."""
    L = shortest_segment(cfg)
    return L * _INDEX_LIMIT_FACTOR if L > 32 * _EPS * cfg.T_rep else 0.0


def segment_of(t, cfg: ChirpConfig):
    """Deterministic classification of instants t [s].

    Returns (n, tau, seg): repetition index n (int64), local time tau in [0, T_rep) [s], and segment
    seg (int8): 0 = sawtooth ramp / triangle up-ramp, 1 = sawtooth idle / triangle down-ramp.
    Input domain (increment 1.7, resolves final verification 1.6a W7): t real (TypeError otherwise); non-finite
    instants are missing instants: n = 0, seg = 0, tau = NaN (as SteppedFrequencyWaveform.segment), with no
    RuntimeWarning; any finite |t| >= time_limit(cfg) refuses the whole call with ValueError.
    """
    t = _real_time(t)
    fin = np.isfinite(t)
    ts = np.where(fin, t, 0.0)
    _check_time_limit(t, fin, time_limit(cfg), "this chirp")
    Tr, Tc = cfg.T_rep, cfg.Tc
    tol = boundary_tolerance(ts, Tr)
    q = ts / Tr
    n_near = np.round(q)
    on_rep = np.abs(ts - n_near * Tr) <= tol
    n = np.where(on_rep, n_near, np.floor(q))
    tau = np.where(on_rep, 0.0, ts - n * Tr)
    # Off-boundary samples: floor is correct by construction; these guards only catch residual round-off.
    # Review 1.3b V6: with tol = 16 eps they are unreachable in the tested domain (removing either leaves
    # the suite passing); kept as DEFENSIVE code in case tol is ever reduced.
    lo = tau < 0.0
    n, tau = np.where(lo, n - 1, n), np.where(lo, tau + Tr, tau)
    hi = tau >= Tr
    n, tau = np.where(hi, n + 1, n), np.where(hi, tau - Tr, tau)
    if Tc < Tr:   # an interior boundary exists (triangle, or sawtooth with T_idle > 0)
        tau = np.where(np.abs(tau - Tc) <= tol, Tc, tau)
    seg = np.where(fin, tau >= Tc, False).astype(np.int8)
    return np.where(fin, n, 0.0).astype(np.int64), np.where(fin, tau, np.nan), seg


def _local_time(t, cfg: ChirpConfig):
    """(n, tau) — kept for backward compatibility; uses the deterministic convention of segment_of."""
    n, tau, _ = segment_of(t, cfg)
    return n, tau


def repetition_sample_counts(fs: float, cfg: ChirpConfig, n_reps: int) -> np.ndarray:
    """Number of samples t_k = k/fs that fall in each of the first n_reps repetitions.
    Analytical prediction: ceil((n+1) M) - ceil(n M), M = fs T_rep in its INTENDED DECIMAL value (all equal to
    M when M is an integer). Evaluated on the exact binary value of the float parameters the formula can
    differ (e.g. M = 12250 + 4.7e-13 would give N_0 = 12251): boundary snapping implements the decimal
    intent (review 1.3b V8)."""
    k = np.arange(int(np.ceil(n_reps * cfg.T_rep * fs)) + 2)
    n, _, _ = segment_of(k / fs, cfg)
    return np.bincount(n[n < n_reps], minlength=n_reps)


def control_voltage(t, cfg: ChirpConfig) -> np.ndarray:
    """VCO control voltage v(t) [V]."""
    _, tau, seg = segment_of(t, cfg)
    ramp = cfg.V_pp * tau / cfg.Tc
    if cfg.waveform == "sawtooth":
        v = np.where(seg == 0, ramp, 0.0)
    else:
        v = np.where(seg == 0, ramp, cfg.V_pp - cfg.V_pp * (tau - cfg.Tc) / cfg.Tc)
    return cfg.V0 + v


def vco_frequency(v, cfg: ChirpConfig) -> np.ndarray:
    """Linear VCO tuning law f = f0 + K_v (v - V0) [Hz]."""
    return cfg.f0 + cfg.K_v * (np.asarray(v, dtype=float) - cfg.V0)


def inst_frequency(t, cfg: ChirpConfig) -> np.ndarray:
    """Analytical instantaneous frequency f(t) [Hz] (control voltage passed through the VCO)."""
    return vco_frequency(control_voltage(t, cfg), cfg)


def phase_per_repetition(cfg: ChirpConfig) -> float:
    """Phase accumulated by the continuous-phase VCO over one full repetition [rad]."""
    S, Tc, f0 = cfg.slope, cfg.Tc, cfg.f0
    if cfg.waveform == "sawtooth":
        return TWO_PI * (f0 * Tc + 0.5 * S * Tc**2 + f0 * cfg.T_idle)
    return TWO_PI * (2.0 * f0 * Tc + cfg.B * Tc)


def phase_analytic(t, cfg: ChirpConfig, model: str = "vco", phi0: float = 0.0) -> np.ndarray:
    """Closed-form phase phi(t) [rad] (integral of inst_frequency).

    model = "vco"   : continuous phase (physical oscillator).
    model = "reset" : phase restarts at phi0 at every repetition (idealized textbook chirp).
    Domain (increment 1.7): t as in segment_of (NaN where t is non-finite); phi0 a finite real scalar (_phi0).
    """
    if model not in ("vco", "reset"):
        raise ValueError("model must be 'vco' or 'reset'")
    phi0 = _phi0(phi0)
    n, tau, seg = segment_of(t, cfg)
    S, Tc, f0, B = cfg.slope, cfg.Tc, cfg.f0, cfg.B
    up = TWO_PI * (f0 * tau + 0.5 * S * tau**2)
    end_up = TWO_PI * (f0 * Tc + 0.5 * S * Tc**2)
    u = tau - Tc
    if cfg.waveform == "sawtooth":
        second = end_up + TWO_PI * f0 * u
    else:
        second = end_up + TWO_PI * ((f0 + B) * u - 0.5 * S * u**2)
    local = np.where(seg == 0, up, second)
    if model == "reset":
        return phi0 + local
    return phi0 + n * phase_per_repetition(cfg) + local


def phase_numeric(t, f) -> np.ndarray:
    """Phase by cumulative trapezoidal integration of samples f(t) [rad]. Independent of the
    closed form; error is O(dt^2) except across frequency jumps, where it is O(dt * jump)."""
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    dphi = np.pi * (f[1:] + f[:-1]) * np.diff(t)
    return np.concatenate(([0.0], np.cumsum(dphi)))


def frequency_from_phase(t, phi) -> np.ndarray:
    """f = (1/2pi) dphi/dt by centred finite differences [Hz]."""
    return np.gradient(np.asarray(phi, float), np.asarray(t, float)) / TWO_PI


def tx_signal(t, cfg: ChirpConfig, A: float = 1.0, model: str = "vco", fs: float | None = None,
              strict: bool = True, phi0: float = 0.0) -> np.ndarray:
    """Real transmitted signal s(t) = A cos(phi(t)) [V], phi from `phase_analytic` with phase offset phi0 [rad]
    (phi(0) = phi0 for both phase models).

    Guard (increment 1.6a, reviews 1.4 S9/P10): the shared `sampling_guard` with f_max = f0 + B, the same rule as
    CW and SFCW. A passed fs must be finite and > 0 (always) and > 2 f_max (strict); with strict=True, WHETHER OR
    NOT fs is passed, any set of >= 2 finite instants whose largest gap is >= 1/(2 f_max) is refused. strict=False
    returns the (aliased) samples so the aliasing itself can be demonstrated.
    Behaviour change in 1.6a (review 1.6a V2): newly REFUSED are (i) gappy instants with fs=None (never checked
    before), (ii) a correct fs passed together with gappy instants, (iii) an invalid fs (NaN, inf, 0, < 0), also
    with strict=False; the refusal message text changed. phi0 was not accepted before. For phi0 = 0 and inputs
    accepted before AND still accepted, the output is bit-identical (6403/6403 random cases vs commit 9c92a09,
    review 1.6a; 207 116/207 116 in the final verification, W9); inputs refused now have no output.
    Input domain (increment 1.7; resolves final verification 1.6a W7 and W10, docs/reviews/1.7_input_domain_spec.md):
      * t real (TypeError for complex/bool/str); non-finite instants give NaN; any finite |t| >= time_limit(cfg)
        refuses the call (ValueError). Before 1.7, NaN/inf were cast to an undefined int64 index and
        |t| >~ 2**63 T_rep overflowed it silently.
      * phi0 a finite real scalar [rad]: TypeError for bool/complex/str/None/arrays, ValueError for NaN/+-inf
        (before 1.7 these broadcast or produced NaN/complex output). No magnitude limit: a huge |phi0| loses
        phase resolution (rounding ~ eps |phi0|).
    """
    sampling_guard(t, fs, cfg.f_max, strict)
    return A * np.cos(phase_analytic(t, cfg, model=model, phi0=phi0))


def inst_frequency_hilbert(x, fs: float) -> np.ndarray:
    """Independent estimate of instantaneous frequency from a REAL signal via the analytic
    signal (Hilbert transform). Alias-free signal required; unreliable near the record edges and
    abrupt frequency jumps.
    ANALYTIC: under joint scaling (f0, B, fs) x a, (T_c, T_idle, guard) / a the sampled sequence is
    unchanged, so bias/f0 is invariant, i.e. bias/f0 is a function of dimensionless groups only. Invariance
    ALONE excludes neither "f0 alone" nor "f0/B alone" (review 1.3b V2); those are excluded by EMPIRICAL
    counterexamples: same f0 = 4 kHz gives 50.8 Hz (scaled set, a = 4) vs 0.110 Hz; same f0/B = 2 gives
    6.52 Hz (1 / 0.5 kHz) vs 0.034 Hz (8 / 4 kHz).
    What is estimated: f_H = (1/2 pi) d/dt arg z, z = analytic signal of the REAL samples x. This is NOT the
    model's instantaneous frequency f(t) = (1/2 pi) dphi/dt (`inst_frequency`, exact by definition); the two
    differ whenever z != exp(j phi), i.e. whenever x has negative-frequency content. The "bias" below is an
    ESTIMATOR property, not a model error.
    Measured (SYNTHETIC; per-sample |f_H - f| over a 3 T_rep record, first/last 0.5 ms and +-0.5 ms around
    frequency jumps excluded, median over the remaining samples; sawtooth, B = 4 kHz, T_c = 10 ms, fs = 200 kHz):
    f0 = 20 kHz, T_idle = 2.25 ms (Phi_rep = 265.0 cycles): 0.006677 Hz; T_idle = 2.255 ms (265.1): 3.149 Hz;
    f0 = 1 kHz, T_idle = 2 ms (32.0 cycles): 1.422 Hz.
    Two contributions (review 1.3c, `docs/reviews/1.3c_independent_verification.md` section 4; corrected in 1.3d):
    (1) ANALYTIC-SIGNAL (Bedrosian) leakage of the ideal repeating waveform: exp(j phi) has lines at
        (m + nu)/T_rep, nu = frac(Phi_rep / 2 pi), including negative-frequency lines that the analytic signal
        removes and mirrors. Shown with an infinite-record line-spectrum oracle that matches the FFT estimator
        on exactly periodic records. In the tested family it is small only for nu = 0 AND nu = 1/2
        (20 kHz: 0.0073 / 0.0058 Hz) and ~1.0-1.2 Hz for 11 other nu values (EMPIRICAL).
    (2) FINITE-RECORD effect of the FFT-based Hilbert transform: the record is periodically extended; when the
        record does not hold an integer number of cycles (3 nu not an integer for 3 repetitions) the wrap adds
        error (nu = 0.1: 3.149 Hz vs ~1.2 Hz with a periodic record; nu = 1/2: 1.50 Hz vs 0.0058 Hz).
        A record-wrap contribution is therefore NOT refuted (an earlier statement saying so was wrong).
    So "integer Phi_rep -> small bias" is incomplete: nu = 1/2 is equally small intrinsically. Motivation only
    (not a proof of cancellation): nu = 0 makes x T_rep-periodic, nu = 1/2 makes it T_rep-antiperiodic
    (x(t + T_rep) = -x(t)); only then is the line comb symmetric about 0 Hz. The exact cancellation mechanism
    is NOT derived (HYPOTHESIS). Leakage size (DERIVED, sawtooth with idle, one frequency jump per repetition,
    lines near 0 Hz, leading order): |P| ~ B / (2 pi f0 (f0 + B) T_rep), checked to ~1 % at 20 kHz, scatter
    ~+-25 % at 1 kHz; it explains why f0 = 1 kHz is biased even for integer Phi_rep (leakage ~100x larger).
    Validity: sawtooth family above only; triangle nu dependence NOT tested; windowing not isolable.
    Earlier trend statements ("falls with f0", "grows with B", "falls with T_c") hold only at the tested
    points (review 1.3b V1)."""
    from scipy.signal import hilbert
    z = hilbert(np.asarray(x, float))
    phi = np.unwrap(np.angle(z))
    return np.gradient(phi) * fs / TWO_PI


def time_axis(T: float, fs: float) -> np.ndarray:
    """Sample instants t_k = k/fs, k = 0..round(T fs)-1 [s]. Computed as k/fs (never by accumulation),
    so every instant carries at most 0.5 ulp of rounding."""
    n = int(round(T * fs))
    return np.arange(n) / fs


# ---- waveform interface (increment 1.3) ------------------------------------------------
# Every waveform model exposes the same observable quantities so later blocks (TX, target, ...) and
# comparisons do not depend on how a waveform is built. CW (CWWaveform, increment 1.4) and SFCW (planned 1.5)
# are SEPARATE subclasses with their own physical definitions (constant f; piecewise-constant frequency
# steps). They are NOT special cases of ChirpConfig.
from abc import ABC, abstractmethod


class Waveform(ABC):
    """Abstract FM waveform: inst_frequency(t) [Hz], phase(t) [rad], segment(t), T_rep [s],
    bandwidth [Hz], f_min/f_max [Hz]."""

    @property
    @abstractmethod
    def T_rep(self) -> float: ...

    @property
    @abstractmethod
    def bandwidth(self) -> float: ...

    @property
    @abstractmethod
    def f_min(self) -> float: ...

    @property
    def f_max(self) -> float:
        return self.f_min + self.bandwidth

    @abstractmethod
    def inst_frequency(self, t) -> np.ndarray: ...

    @abstractmethod
    def phase(self, t, model: str = "vco", phi0: float = 0.0) -> np.ndarray: ...

    @abstractmethod
    def segment(self, t): ...

    @property
    def t_lim(self) -> float:
        """Supported |t| bound [s] (increment 1.7, rule T3); inf for a waveform without a repetition index (CW)."""
        return float("inf")

    def signal(self, t, A: float = 1.0, model: str = "vco", fs: float | None = None, strict: bool = True,
               phi0: float = 0.0):
        """Real signal A cos(phase(t, model, phi0)), guarded by `sampling_guard` with this waveform's f_max.
        Since 1.6a this is the same rule for every subclass, so an explicit base-class call Waveform.signal(w, t)
        no longer bypasses the guard (reviews 1.4 S9/P10, acceptance review 1.5 A6).
        phi0: a finite real scalar [rad], validated by phase() since 1.7 (W10)."""
        sampling_guard(t, fs, self.f_max, strict)
        return A * np.cos(self.phase(t, model=model, phi0=phi0))


class LinearFMWaveform(Waveform):
    """VCO-driven linear FM (sawtooth or triangle) defined by a ChirpConfig. Thin, behaviour-preserving
    wrapper around the module functions (which remain the reference implementation)."""

    def __init__(self, cfg: ChirpConfig):
        self.cfg = cfg

    T_rep = property(lambda self: self.cfg.T_rep)
    bandwidth = property(lambda self: self.cfg.B)
    f_min = property(lambda self: self.cfg.f0)
    slope = property(lambda self: self.cfg.slope)
    t_lim = property(lambda self: time_limit(self.cfg))

    def control_voltage(self, t):
        return control_voltage(t, self.cfg)

    def inst_frequency(self, t):
        return inst_frequency(t, self.cfg)

    def phase(self, t, model: str = "vco", phi0: float = 0.0):
        return phase_analytic(t, self.cfg, model=model, phi0=phi0)

    def segment(self, t):
        return segment_of(t, self.cfg)


class SawtoothFMCW(LinearFMWaveform):
    def __init__(self, f0, B, Tc, T_idle=0.0, K_v=1.0e8, V0=0.0):
        super().__init__(ChirpConfig(f0=f0, B=B, Tc=Tc, T_idle=T_idle, waveform="sawtooth", K_v=K_v, V0=V0))


class TriangleFMCW(LinearFMWaveform):
    def __init__(self, f0, B, Tc, K_v=1.0e8, V0=0.0):
        super().__init__(ChirpConfig(f0=f0, B=B, Tc=Tc, T_idle=0.0, waveform="triangle", K_v=K_v, V0=V0))


class CWWaveform(Waveform):
    """Continuous-wave (CW) reference waveform (increment 1.4): ONE constant frequency for all time.

    This is its own model, NOT a ChirpConfig with B = 0 (ChirpConfig rejects B <= 0, and a chirp carries
    repetition/segment conventions that a CW signal does not have).

    Definitions (DERIVED; not quoted from a textbook):
        f(t)   = f0                        [Hz]   for every real t
        phi(t) = phi0 + 2 pi f0 t          [rad]  unwrapped, continuous, linear in t; phi(0) = phi0
        s(t)   = A cos(phi(t))             [V]    same real-signal (cosine) convention as the chirp
    They follow from the phase-frequency definition used throughout NB-A, f = (1/2 pi) dphi/dt, which Richards
    states for the LFM pulse in eq. (4.85) (section 4.6.1, PDF p. 265, visually verified). Richards section
    4.12 "Continuous Wave Radar" (PDF p. 319, text read in increment 1.4) is DESCRIPTIVE: it lists
    constant-frequency CW among the CW waveforms but gives no CW signal equation.

    Conventions:
      * t [s] is measured from the waveform time origin t = 0. Every real t is valid, including t < 0 (an
        ideal CW signal has no start or end). Non-finite t gives NaN for both f and phi.
      * phi0 [rad] is the phase at t = 0. The phase is returned UNWRAPPED (it grows without bound).
      * A [V] is the amplitude. A > 0 is intended; it is not enforced, for consistency with the chirp
        signal, and a negative A is equivalent to phi0 + pi.
      * There are no repetitions and no segments. T_rep = inf, bandwidth = 0, f_min = f_max = f0, and
        segment(t) returns (n = 0, tau = t, seg = 0) for every t. Only the continuous ("vco") phase model
        exists; "reset" is rejected because there is no repetition to reset at.

    Numerics (domain since 1.7: no time limit, but |f0 t| >~ 2.9e307 overflows the phase to +-inf, the signal is NaN
    and NumPy issues a RuntimeWarning; review 1.7 V11): phi is computed as phi0 + 2 pi (f0 t). Its float64 error is a few eps |phi|, so it grows with
    |t|. Example: at 2.1475 GHz and t = 1 s, |phi| ~ 1.3e10 rad and the error is ~1e-5 rad.
    Physical idealizations: no phase noise, no frequency drift, no amplitude modulation, infinite duration.
    """

    def __init__(self, f0: float):
        f0 = float(f0)
        if not np.isfinite(f0) or f0 <= 0.0:
            raise ValueError("CW frequency f0 must be finite and > 0")
        self._f0 = f0

    f0 = property(lambda self: self._f0)
    T_rep = property(lambda self: float("inf"))
    bandwidth = property(lambda self: 0.0)
    f_min = property(lambda self: self._f0)

    def inst_frequency(self, t) -> np.ndarray:
        t = _real_time(t)
        return np.where(np.isfinite(t), self._f0, np.nan)

    def phase(self, t, model: str = "vco", phi0: float = 0.0) -> np.ndarray:
        if model != "vco":
            raise ValueError("CW has no repetitions: only the continuous ('vco') phase model is defined")
        phi0 = _phi0(phi0)
        t = _real_time(t)
        return np.where(np.isfinite(t), phi0 + TWO_PI * (self._f0 * t), np.nan)

    def segment(self, t):
        """(n, tau, seg) = (0, t, 0) for every instant: a CW signal is one unbounded segment. For non-finite t the
        integer labels are still 0 (they cannot be NaN) and tau = t is NaN/inf; f and phi are NaN (1.4 S10/P9).
        CW has no repetition index, hence no time limit (t_lim = inf, increment 1.7)."""
        t = _real_time(t)
        return np.zeros(t.shape, np.int64), t.copy(), np.zeros(t.shape, np.int8)

    def signal(self, t, A: float = 1.0, model: str = "vco", fs: float | None = None, strict: bool = True,
               phi0: float = 0.0):
        """Real CW signal A cos(phi0 + 2 pi f0 t), guarded by `sampling_guard` with f_max = f0.

        History: review 1.4 S6/S10 added an fs-inference rule for uniform 1-D grids; the post-resolution
        verification (P1) found 12 bypasses of it (wrong passed fs, decreasing/unsorted/N-D/jittered/duplicated/
        NaN-containing/offset/concatenated/sparse arrays). Since 1.5 the CW and SFCW signals share the
        largest-gap rule of `sampling_guard`, applied whether or not fs is passed.
        """
        sampling_guard(t, fs, self.f_max, strict)
        return A * np.cos(self.phase(t, model=model, phi0=phi0))


def sampling_guard(t, fs, f_max: float, strict: bool = True) -> None:
    """Refuse to represent a carrier of highest frequency f_max as SAMPLED too slowly (increment 1.5).

    Rule (DERIVED; low-pass Nyquist threshold on the INSTANTANEOUS-frequency maximum f_max of a real signal,
    band-pass sampling not modelled). It is sufficient only for a band-limited signal (CW) on a uniform grid;
    for non-uniform instants that is UNVERIFIED (re-verification 1.6b R5). Swept carriers
    (sawtooth, triangle, SFCW) are not band-limited to [f_min, f_max]: an accepted rate reduces aliasing but does
    not exclude it, by a shape-dependent amount (NB-A section 9e, skeptic review 1.6b S1):
      * fs passed: it must be finite and > 0 (always checked), and fs > 2 f_max (checked when strict).
      * strict, WHETHER OR NOT fs is passed (a passed fs is never trusted to describe t; post-resolution
        verification 1.4 P1): the finite instants of t (any shape, any order) are flattened, sorted and
        de-duplicated; if there are >= 2 of them and the LARGEST gap between neighbours is >= 1/(2 f_max), the
        instants do not resolve the carrier somewhere, and the call is refused. For a uniform grid this is
        fs <= 2 f_max up to float64 rounding of the instants: grids within a relative band of order
        eps |t0| fs of 2 f_max can be decided either way, where t0 is the grid's time offset (about 1e-9 for
        t0 fs <~ 1e7; refused at 1e-8 relative for t0 = 1e5 s and at 1e-7 for t0 = 1e6 s; review 1.5 Q7,
        acceptance review A4); for jittered, decreasing, unsorted, duplicated, NaN-containing, offset,
        concatenated, sparse or multi-dimensional arrays it is the conservative extension (one large gap is
        enough to refuse). This is CONSERVATIVE: correctly sampled chunks separated by a pause are also refused
        (use strict=False deliberately, or evaluate the chunks separately).
      * A single instant is evaluated analytically (it cannot represent a sampled sequence).
    Residual, documented: separate calls with one instant each are not linked and cannot be refused by any
    stateless rule; phase() and inst_frequency() are analytic and never guarded; strict=False disables the rule;
    instants that collapse to ONE float64 value (e.g. a microsecond grid offset by |t| >~ 1e15 s) are treated as
    a single instant and return identical values silently (acceptance review A6).
    Users (since 1.6a, reviews 1.4 S9/P10): tx_signal, Waveform.signal (hence LinearFMWaveform/Sawtooth/Triangle),
    CWWaveform.signal and SteppedFrequencyWaveform.signal. The chirp's f_max = f0 + B.
    """
    t = _real_time(t)          # increment 1.7, rule T1 (checked also with strict=False)
    if fs is not None:
        if not (np.isfinite(fs) and fs > 0.0):
            raise ValueError(f"fs = {fs} is not a finite positive sampling rate")
        if strict and fs <= 2.0 * f_max:
            raise ValueError(f"fs = {fs:.4g} Hz <= 2 f_max = {2*f_max:.4g} Hz: samples would alias.")
    if not strict:
        return
    tt = np.unique(t[np.isfinite(t)])
    if tt.size >= 2:
        gap = float(np.max(np.diff(tt)))
        if gap >= 0.5 / f_max:
            raise ValueError(f"largest gap between instants = {gap:.4g} s >= 1/(2 f_max) = {0.5/f_max:.4g} s: "
                             "the instants do not resolve the carrier everywhere and could represent it as aliased "
                             "samples (use a denser grid, or strict=False to demonstrate aliasing deliberately).")


class SteppedFrequencyWaveform(Waveform):
    """Continuous stepped-frequency waveform (SFCW), increment 1.5: N constant-frequency dwells, no gaps.

    It is its own model, NOT a chirp approximation and NOT a CW signal. Its N = 1 case reduces to CW for the
    'continuous' and 'coherent' conventions; 'reset' equals CW (as a signal) only if f0 T_step is an integer
    (tested; acceptance review A8c).

    Definitions (DERIVED; see docs/reviews/1.5_sfcw_validation.md for the derivation):
      step frequencies   f_k = f0 + k df,  k = 0 .. N-1                                [Hz]
      dwell              T_step > 0 per step; sweep (repetition) period T_rep = N T_step  [s]
      global step index  j = floor(t / T_step) (boundary convention below), n = j div N (repetition),
                         k = j mod N (step), local dwell time u = t - j T_step in [0, T_step)
      f(t) = f_k: piecewise constant, RIGHT-CONTINUOUS (left-closed dwells [j T, (j+1) T))
      End of sequence: the sweep REPEATS for every real t (also t < 0); after step N-1 the frequency returns
      to f0 (a jump of -(N-1) df). A single sweep followed by silence is NOT modelled.
    Phase conventions (instrument-dependent; NONE is assumed to be "the" SFCW):
      'continuous' (alias 'vco'): phase-continuous synthesis, phi = phi0 + 2 pi integral f:
            phi = phi0 + 2 pi [ n C_rep + C_k + f_k u ],  C_k = k f0 T + df T k(k-1)/2,
            C_rep = N f0 T + df T N(N-1)/2 (cycles).
      'coherent': each step tone is phase-locked to a common time origin, phi = phi0 + 2 pi f_k t
            (as if every tone had run since t = 0); phase jumps 2 pi (f_k - f_prev) t_b at a boundary t_b.
      'reset'   : each dwell restarts at phi0, phi = phi0 + 2 pi f_k u; jump phi0 - (phi0 + 2 pi f_prev T).
    ANALYTIC relations (tested): continuous - coherent = -2 pi df T [k(k+1)/2 - n (N(N-1)/2 - k N)], which does
    not depend on f0; for N >= 2 the two give the same signal for all t iff df T is an integer (N = 1: always
    equal). coherent - reset =
    2 pi f_k j T. For N >= 2 all three conventions give the same signal iff f0 T and df T are both integers
    (necessity: df T from continuous-coherent, then (f0 + df) T from j = k = 1; review 1.5 Q12).
    Source (Richards 2nd ed., section 4.8, PDF pp. 294-300, read 2026-11-09): the stepped frequency waveform
    there is a PULSE BURST of M constant-frequency pulses of length tau < PRI T, RF stepped by dF (eq. 4.125,
    visually verified: x(t) = sum_m x_p(t - mT) exp(j 2 pi m dF (t - mT)), starting RF factored out; its step
    term is referenced to each pulse start). Total bandwidth M dF (text p. 295; eq. 4.131 dR = c/(2 M dF),
    visually verified, used in later stages only). This model differs: no off-time (tau = T), real cosine at RF,
    explicit phase conventions. The equations above are DERIVED here, not quoted.

    Floating-point classification (revisits increment 1.3; see the boundary-convention block above):
      * One level only: j from t / T_step, then n and k by integer arithmetic, so a repetition boundary is
        always a step boundary (no nested n/k disagreement as could occur with two floors).
      * Coincidence tolerance tol = BOUNDARY_TOL_EPS eps max(|t|, T_step): the scale of the segment is T_step
        (using T_rep, as the chirp does, would be N times coarser near t = 0). Same rounding budget as 1.3:
        t = i/fs and j T_step each carry <= ~eps|t| error, so 16 eps gives ~x10 margin.
      * Consequences carried over from 1.3: T_step is never modified (non-integer fs T_step gives a sliding
        grid); generic M = fs T_step shows near-coincidences from |t| fs ~ sqrt(M / (16 eps)); delayed instants
        at RF need dwell-local time (1.3 R8).
      * Difference from the chirp: f depends only on the integer index, so local-time rounding causes NO
        frequency error (the chirp has ~S eps |t|); it affects only the phase (~2 pi f eps |t|).
      * But a sample within tol of a boundary that SNAPS onto it (generic-M near-coincidence, first seen at
        |t| fs ~ 4e8 in review 1.5) changes its INDEX: f changes by df (or -(N-1) df at a wrap), and for the
        'coherent' and 'reset' conventions the phase changes by the full boundary jump, not by ~2 pi f eps |t|.
        It is a time shift <= tol of a discontinuous function (review 1.5 Q10).
      * Extremes (review 1.5 Q11, resolved in 1.7 W7): dwells shorter than ~2 tol and |t| / T_step > 2**63 (int64
        overflow) are now outside the supported domain |t| < t_lim = 2**47 T_step and refused (ValueError).
    Periodicity (review 1.5 Q13): the sweep law is T_rep-periodic, but the SIGNAL is T_rep-periodic only if the
    phase advance per sweep is whole cycles: 'continuous' iff C_rep is an integer; 'coherent' iff N T_step f_k is
    an integer for every k; 'reset' always. (Scaled example: C_rep = 55, N T f0 = 20, both by choice of numbers.)
    Richards' eq. (4.125) with the carrier restored, phi = 2 pi R, R = f0 t + k dF (t - k T), is a hybrid
    referencing (coherent carrier, pulse-referenced step term) defined for ONE burst (n = 0) and not implemented
    (review 1.5 Q3; corrected after acceptance review A2). In cycles: coherent - R = dF T k^2, R - reset = f0 k T,
    continuous - R = dF T k (k - 1) / 2. As signals (mod 2 pi, N >= 2): R = coherent iff dF T is an integer;
    R = reset iff f0 T is an integer; R = continuous always for N = 2 and iff dF T is an integer for N >= 3.
    As unwrapped phases R equals 'continuous' identically only for N <= 2 and never equals the others (N >= 2).
    """

    MODELS = ("continuous", "coherent", "reset")

    def __init__(self, f0: float, df: float, N: int, T_step: float):
        f0, df, T_step = float(f0), float(df), float(T_step)
        if not all(np.isfinite([f0, df, T_step])) or f0 <= 0.0 or df <= 0.0 or T_step <= 0.0:
            raise ValueError("f0, df and T_step must be finite and > 0")
        if isinstance(N, bool) or int(N) != N or int(N) < 1:
            raise ValueError("N must be an integer >= 1")
        self._f0, self._df, self._N, self._T = f0, df, int(N), T_step

    f0 = property(lambda self: self._f0)
    df = property(lambda self: self._df)
    N = property(lambda self: self._N)
    T_step = property(lambda self: self._T)
    T_rep = property(lambda self: self._N * self._T)
    f_min = property(lambda self: self._f0)
    bandwidth = property(lambda self: (self._N - 1) * self._df,
                         doc="Span of f(t), f_max - f_min = (N - 1) df [Hz] (Waveform-interface meaning). NOT "
                             "Richards' total bandwidth: his resolution c/(2 beta) uses synthetic_bandwidth.")
    synthetic_bandwidth = property(lambda self: self._N * self._df,
                                   doc="Richards' beta = M dF = N df [Hz] (eq. 4.131, later stages). For N = 1 it "
                                       "equals df although df then has no effect on the signal (A11).")

    def step_frequencies(self) -> np.ndarray:
        return self._f0 + self._df * np.arange(self._N)

    t_lim = property(lambda self: self._T * _INDEX_LIMIT_FACTOR,
                     doc="Supported |t| bound T_step / (32 eps) = 2**47 T_step [s] (increment 1.7, rule T3; the "
                         "tolerance scale is T_step itself, so the degenerate case of the chirp cannot occur).")

    def segment(self, t):
        """(n, u, k): repetition n (int64), dwell-local time u in [0, T_step) [s], step k (int64).
        Non-finite t: n = k = 0 and u = NaN (integer labels cannot be NaN; f and phi are NaN).
        Since 1.7: t must be real (TypeError) and every finite |t| < t_lim (ValueError for the whole call)."""
        t = _real_time(t)
        fin = np.isfinite(t)
        ts = np.where(fin, t, 0.0)
        _check_time_limit(t, fin, self.t_lim, "this SFCW waveform")
        T = self._T
        tol = boundary_tolerance(ts, T)
        q = ts / T
        j_near = np.round(q)
        on = np.abs(ts - j_near * T) <= tol
        j = np.where(on, j_near, np.floor(q))
        u = np.where(on, 0.0, ts - j * T)
        lo = u < 0.0                                   # defensive (residual round-off), as in segment_of
        j, u = np.where(lo, j - 1, j), np.where(lo, u + T, u)
        hi = u >= T
        j, u = np.where(hi, j + 1, j), np.where(hi, u - T, u)
        j = j.astype(np.int64)
        n, k = np.floor_divide(j, self._N), np.mod(j, self._N)
        return n, np.where(fin, u, np.nan), k

    def inst_frequency(self, t) -> np.ndarray:
        t = _real_time(t)
        _, _, k = self.segment(t)
        return np.where(np.isfinite(t), self._f0 + k * self._df, np.nan)

    def phase(self, t, model: str = "continuous", phi0: float = 0.0) -> np.ndarray:
        if model == "vco":
            model = "continuous"
        if model not in self.MODELS:
            raise ValueError(f"model must be one of {self.MODELS} (or 'vco' = 'continuous')")
        phi0 = _phi0(phi0)
        t = _real_time(t)
        n, u, k = self.segment(t)
        T, f0, df, N = self._T, self._f0, self._df, self._N
        fk = f0 + k * df
        if model == "continuous":
            C_rep = N * f0 * T + df * T * N * (N - 1) / 2.0
            C_k = k * f0 * T + df * T * k * (k - 1) / 2.0
            cyc = n * C_rep + C_k + fk * u
        elif model == "coherent":
            cyc = fk * t
        else:
            cyc = fk * u
        return np.where(np.isfinite(t), phi0 + TWO_PI * cyc, np.nan)

    def signal(self, t, A: float = 1.0, model: str = "continuous", fs: float | None = None, strict: bool = True,
               phi0: float = 0.0):
        """Real signal A cos(phi), guarded by sampling_guard with f_max = f0 + (N-1) df."""
        sampling_guard(t, fs, self.f_max, strict)
        return A * np.cos(self.phase(t, model=model, phi0=phi0))


def make_waveform(cfg: ChirpConfig) -> Waveform:
    return SawtoothFMCW(cfg.f0, cfg.B, cfg.Tc, cfg.T_idle, cfg.K_v, cfg.V0) if cfg.waveform == "sawtooth" \
        else TriangleFMCW(cfg.f0, cfg.B, cfg.Tc, cfg.K_v, cfg.V0)


# ---- reference parameter sets ------------------------------------------------------
def example_lab_like() -> ChirpConfig:
    """EXAMPLE values reused from the earlier research simulator (f0 = 2.1475 GHz, B = 505 MHz,
    20 ms sawtooth) with an assumed K_v = 101 MHz/V (0-5 V sweep). NOT verified hardware
    specifications: they only give realistic orders of magnitude."""
    return ChirpConfig(f0=2.1475e9, B=505e6, Tc=20e-3, T_idle=0.0, waveform="sawtooth", K_v=101e6, V0=0.0)


def example_cw_lab_like() -> CWWaveform:
    """EXAMPLE CW at the lower sweep edge of example_lab_like (2.1475 GHz). It is NOT a verified hardware
    specification. Its phase and frequency are computed analytically. signal() refuses a passed fs <= 4.295 GHz
    and any set of >= 2 instants with a gap >= 1/(2 f0) somewhere (sampling_guard); a single instant and phase()
    are not guarded (1.4 P1). Since 1.6a the chirp API uses the same guard (1.4 P10)."""
    return CWWaveform(2.1475e9)


def example_cw_scaled() -> CWWaveform:
    """EDUCATIONALLY SCALED CW (1 kHz, the f0 of example_scaled), so the carrier can be sampled and plotted."""
    return CWWaveform(1.0e3)


def example_sfcw_scaled(T_step: float = 2.5e-3) -> SteppedFrequencyWaveform:
    """EDUCATIONALLY SCALED SFCW: f0 = 1 kHz, df = 500 Hz, N = 8 (f_max = 4.5 kHz), T_step = 2.5 ms (T_rep = 20 ms).
    With the default T_step, df T = 1.25 and f0 T = 2.5 (non-integer), so the three phase conventions visibly
    differ; T_step = 2 ms gives df T = 1 and f0 T = 2 (integers), where all three give the same signal."""
    return SteppedFrequencyWaveform(1.0e3, 500.0, 8, T_step)


def example_sfcw_band_matched() -> SteppedFrequencyWaveform:
    """EXAMPLE SFCW occupying the band of example_lab_like: f0 = 2.1475 GHz, df = 5.05 MHz, N = 100 (synthetic
    bandwidth N df = 505 MHz, span (N-1) df = 499.95 MHz), T_step = 0.2 ms (T_rep = 20 ms). Whether the laboratory
    radar can step its frequency at all is UNKNOWN; these are not hardware specifications. Analytic only: the
    carrier is never sampled (sampling_guard refuses)."""
    return SteppedFrequencyWaveform(2.1475e9, 5.05e6, 100, 0.2e-3)


def example_scaled(waveform: str = "sawtooth") -> ChirpConfig:
    """EDUCATIONALLY SCALED parameters (audio-range carrier) so that the real carrier waveform can
    be sampled and plotted. Same structure as a radar chirp, NOT a physical radar configuration."""
    # T_idle = 2.25 ms makes the phase per repetition 32.25 cycles (not an integer), so the
    # "reset" and "vco" phase models visibly differ (90 deg jump at each reset).
    return ChirpConfig(f0=1.0e3, B=4.0e3, Tc=10e-3, T_idle=2.25e-3 if waveform == "sawtooth" else 0.0,
                       waveform=waveform, K_v=1.0e3, V0=0.0)
