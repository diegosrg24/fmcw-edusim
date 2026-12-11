"""PB2 test support: an INDEPENDENT oracle of the mixer difference / sum components of a motion scene on a swept or stepped LO.

Independence. Nothing here imports `ext_mixer`, `motion_target`, `motion_scene` (code) or any mixer module. Only the
CONFIGURATION objects of the scene are READ (waveform parameters f0, B, Tc, T_idle, df, N, T_step, phase model, phi0, the
trajectory numbers, the reflection factor, the TX insertion phase); every relation is re-derived here:

  * retarded time: the echo received at t was reflected at s (c (t - s) = R(s)), transmitted at t_tx = 2 s - t; the root is found
    with a plain Newton iteration in mpmath at 60 digits on the EXACT binary values of the float inputs (static: closed form;
    constant velocity: exact rational closed form; oscillation: Newton; the E3a library `test_ext_e3a_oracle_lib.osc_state`
    is used only to test this oracle against a second, different solver);
  * TX phase of every waveform from its DEFINITION (integral of the frequency law): CW phi0 + 2 pi f0 t; sawtooth / triangle with the
    continuous ('vco') or restarted ('reset') phase; SFCW continuous / coherent / reset (docstring of waveform.py, re-derived in
    the tests below by a numerical integral of f(t));
  * echo phase at the mixer RF input of target i:  E_i(t) = phi_TX(t_tx,i(u)) + arg Gamma_i - Theta,   u = t - tau_rx
    (RF = Re{v~ e^{j phi}}, v~ = V e^{-j (L + Theta)}, L = phi(u) - phi(t_tx) - arg Gamma: Theta is a phase LAG, record 4.1 / 5.1);
  * LO phase of a branch: phi_TX(t - tau_lo) + theta_k;
  * the product k_m v_RF v_LO = g V [cos(E - LO) + cos(E + LO)]  (cos a cos b identity): the difference component is
    g V cos(E - LO), the sum component rho g V cos(E + LO), and the complex representation of the difference is
    z = g V e^{+j (E - LO)} (frequency f_echo - f_LO = f_b: the line of z sits at +f_b).

The phases are formed in mpmath from the exact instants (no repetition-local trick is needed at 60 digits) and reduced modulo 2 pi
BEFORE they are converted to float: the oracle error is ~1e-16 rad absolute. The amplitudes V_i are DATA (accepted Stage 4
per-target output voltages, input of the mixer): the oracle is an oracle of the TIME / PHASE structure (retarded time, LO delay,
branch phases, imbalance, leakage, offsets), not of the radar-equation amplitude (that is E3b's test (d)).
"""
import cmath
import math

import mpmath as mp
import numpy as np

from fmcwsim import waveform as wf

DPS = 60
TWO_PI = 2.0 * math.pi


def mpf(x):
    return mp.mpf(x)                               # exact for floats (53 bits)


def reduce(x):
    """float of x reduced to (-pi, pi] (x an mpf; the reduction is done at the current mp precision)."""
    two_pi = 2 * mp.pi
    r = x - two_pi * mp.floor(x / two_pi + mp.mpf(1) / 2)
    return float(r)


# ------------------------------------------------------------------------------------------------ waveform phase
class WaveDesc:
    """phi_TX(t) = phi_generator(t; model, phi0) + theta_tx from the DEFINITION of each waveform (mpmath, exact binary inputs)."""

    def __init__(self, w, model=None, phi0=0.0, theta_tx=0.0):
        self.phi0, self.theta_tx = mpf(phi0), mpf(theta_tx)
        if isinstance(w, wf.CWWaveform):
            self.kind, self.f0 = "cw", mpf(w.f0)
            self.model = "vco"
            self.f_min = self.f_max = float(w.f0)
        elif isinstance(w, wf.SteppedFrequencyWaveform):
            self.kind = "sfcw"
            self.f0, self.df, self.N, self.T = mpf(w.f0), mpf(w.df), int(w.N), mpf(w.T_step)
            self.model = "continuous" if model in (None, "vco") else model
            self.f_min, self.f_max = float(w.f0), float(w.f0 + (w.N - 1) * w.df)
        elif isinstance(w, wf.LinearFMWaveform):
            cfg = w.cfg
            self.kind = cfg.waveform
            self.f0, self.B, self.Tc, self.Tidle = mpf(cfg.f0), mpf(cfg.B), mpf(cfg.Tc), mpf(cfg.T_idle)
            self.model = "vco" if model is None else model
            self.f_min, self.f_max = float(cfg.f0), float(cfg.f0 + cfg.B)
        else:
            raise TypeError("unsupported waveform")
        self.T_rep = float(w.T_rep)
        self.slope_max = float(w.cfg.B / w.cfg.Tc) if self.kind in ("sawtooth", "triangle") else 0.0       # |df/dt| inside a segment [Hz/s]
        assert self.model in ("vco", "reset", "continuous", "coherent")

    # frequency law (used only by the tests of the oracle: phase = integral of f)
    def frequency(self, t):
        t = mpf(t)
        if self.kind == "cw":
            return self.f0
        if self.kind == "sfcw":
            j = int(mp.floor(t / self.T))
            return self.f0 + (j % self.N) * self.df
        Tr = 2 * self.Tc if self.kind == "triangle" else self.Tc + self.Tidle
        n = mp.floor(t / Tr)
        tau = t - n * Tr
        S = self.B / self.Tc
        if tau < self.Tc:
            return self.f0 + S * tau
        if self.kind == "sawtooth":
            return self.f0
        return self.f0 + self.B - S * (tau - self.Tc)

    def phase(self, t):
        """phi_TX(t) [rad, unwrapped] at the mpf instant t."""
        t = mpf(t)
        two_pi = 2 * mp.pi
        if self.kind == "cw":
            g = self.phi0 + two_pi * self.f0 * t
        elif self.kind == "sfcw":
            T, f0, df, N = self.T, self.f0, self.df, self.N
            j = int(mp.floor(t / T))
            n, k = j // N, j % N
            u = t - j * T
            fk = f0 + k * df
            if self.model == "continuous":
                C_rep = N * f0 * T + df * T * N * (N - 1) / 2
                C_k = k * f0 * T + df * T * k * (k - 1) / 2
                cyc = n * C_rep + C_k + fk * u
            elif self.model == "coherent":
                cyc = fk * t
            else:
                cyc = fk * u
            g = self.phi0 + two_pi * cyc
        else:
            f0, B, Tc = self.f0, self.B, self.Tc
            tri = self.kind == "triangle"
            Tr = 2 * Tc if tri else Tc + self.Tidle
            n = mp.floor(t / Tr)
            tau = t - n * Tr
            S = B / Tc
            end_up = two_pi * (f0 * Tc + S * Tc ** 2 / 2)
            if tau < Tc:
                local = two_pi * (f0 * tau + S * tau ** 2 / 2)
            else:
                u = tau - Tc
                local = end_up + (two_pi * ((f0 + B) * u - S * u ** 2 / 2) if tri else two_pi * f0 * u)
            if self.model == "reset":
                g = self.phi0 + local
            else:
                per_rep = two_pi * (2 * f0 * Tc + B * Tc) if tri else two_pi * (f0 * Tc + S * Tc ** 2 / 2 + f0 * self.Tidle)
                g = self.phi0 + n * per_rep + local
        return g + self.theta_tx

    def boundary_distance(self, t):
        """Distance [s] of the instant t (mpf) to the nearest segment boundary of the waveform (inf for CW)."""
        t = mpf(t)
        if self.kind == "cw":
            return mp.inf
        if self.kind == "sfcw":
            L = self.T
            x = t / L
            return abs(x - mp.nint(x)) * L
        Tr = 2 * self.Tc if self.kind == "triangle" else self.Tc + self.Tidle
        tau = t - mp.floor(t / Tr) * Tr
        cands = [tau, Tr - tau]
        if self.kind == "triangle" or self.Tidle > 0:
            cands.append(abs(tau - self.Tc))
        return min(cands)


# ------------------------------------------------------------------------------------------------ targets
class TargetDesc:
    """Trajectory numbers + arg Gamma read from a motion_target.MotionTargetSpec (configuration only)."""

    def __init__(self, spec):
        tr = spec.trajectory
        name = type(tr).__name__
        self.argG = cmath.phase(complex(spec.reflection)) if complex(spec.reflection) != 0 else 0.0
        if name == "StaticTrajectory":
            self.kind, self.R = "static", mpf(tr.range_m)
        elif name == "ConstantVelocityTrajectory":
            self.kind, self.R, self.v, self.t_ref = "cv", mpf(tr.range_ref_m), mpf(tr.velocity_mps), mpf(tr.t_ref_s)
        elif name == "SinusoidalTrajectory":
            self.kind = "osc"
            self.Rm, self.xr, self.fm = mpf(tr.range_mean_m), mpf(tr.amplitude_m), mpf(tr.frequency_hz)
            self.phi, self.t_ref = mpf(tr.phase_rad), mpf(tr.t_ref_s)
        else:
            raise TypeError(name)

    def range_at(self, s):
        if self.kind == "static":
            return self.R
        if self.kind == "cv":
            return self.R + self.v * (s - self.t_ref)
        return self.Rm + self.xr * mp.sin(2 * mp.pi * self.fm * (s - self.t_ref) + self.phi)

    def velocity_at(self, s):
        if self.kind == "static":
            return mp.mpf(0)
        if self.kind == "cv":
            return self.v
        w = 2 * mp.pi * self.fm
        return w * self.xr * mp.cos(w * (s - self.t_ref) + self.phi)

    def retarded(self, t, c, quasi_static=False):
        """Reception instant t (mpf) -> (s = reflection instant, t_tx = 2 s - t, tau = 2 (t - s), R_r = R(s) = c (t - s)).
        quasi_static=True is the CONTROL model (range at the RECEPTION instant: tau = 2 R(t) / c), used only to show that the comparison discriminates."""
        c = mpf(c)
        if quasi_static and self.kind == "osc":
            s = t - self.range_at(t) / c
        elif self.kind == "static":
            s = t - self.R / c
        elif self.kind == "cv":
            s = (c * t - self.R + self.v * self.t_ref) / (c + self.v)
        else:
            w = 2 * mp.pi * self.fm
            d = (self.Rm + self.xr * mp.sin(w * (t - self.t_ref) + self.phi)) / c           # quasi-static start
            for _ in range(200):
                arg = w * (t - self.t_ref - d) + self.phi
                F = c * d - self.Rm - self.xr * mp.sin(arg)
                step = F / (c + self.xr * w * mp.cos(arg))                   # dF/dd = c + x_r w cos(arg) > 0 for |v| < c
                d -= step
                if abs(step) < mp.mpf(10) ** (-(DPS - 8)):
                    break
            else:                                                          # pragma: no cover
                raise AssertionError("oracle Newton did not converge")
            s = t - d
        d = t - s
        return dict(s=s, t_tx=2 * s - t, tau=2 * d, R_r=c * d)


# ------------------------------------------------------------------------------------------------ the oracle
class SceneOracle:
    """Phases of one scene / waveform / delay set at the float mixer instants t_k (all arrays float, phases reduced to (-pi, pi])."""

    def __init__(self, sc, quasi_static=False):
        """sc: a motion_scene.MotionSceneConfig (read only). quasi_static: CONTROL model (see TargetDesc.retarded)."""
        self.quasi_static = quasi_static
        self.c = float(sc.c)
        kw = sc.generator_kwargs()
        theta_tx = sc.build_chain().transmitter.cfg.phase_rad
        self.wave = WaveDesc(sc.waveform, kw.get("model"), kw.get("phi0", 0.0), theta_tx)
        self.targets = [TargetDesc(s) for s in sc.targets]

    def phi_reduced(self, t, delay=0.0):
        """phi_TX(t_k - delay) reduced to (-pi, pi] (exact float t_k and float delay)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        with mp.workdps(DPS):
            d = mpf(delay)
            return np.array([reduce(self.wave.phase(mpf(float(x)) - d)) for x in t])

    def phases(self, t, tau_rx=0.0, tau_lo=0.0, *, extra_delays=()):
        """dict of float arrays:
             E   (N, n) echo phase phi_TX(t_tx,i(u)) + arg Gamma_i, u = t - tau_rx (reduced; Theta is NOT included)
             LO  (n,)   phi_TX(t - tau_lo) (reduced)
             P   (N, n) (E - LO) reduced      S (N, n) (E + LO) reduced
             tau, R_r (N, n) two-way delay and range of reflection at u
             phi_extra[d] (n,)   phi_TX(t - d) for each d in extra_delays
             boundary (n,) smallest distance [s] of the instants phi is evaluated at to a waveform segment boundary."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        N, n = len(self.targets), t.size
        E, P, S = (np.zeros((N, n)) for _ in range(3))
        tau, R_r = np.zeros((N, n)), np.zeros((N, n))
        f_echo, f_tx, kappa = (np.zeros((N, n)) for _ in range(3))
        f_lo = np.zeros(n)
        beat, dop, dLdu = np.zeros((N, n)), np.zeros((N, n)), np.zeros((N, n))
        LO = np.zeros(n)
        extra = {float(d): np.zeros(n) for d in extra_delays}
        bnd = np.full(n, np.inf)
        with mp.workdps(DPS):
            c = mpf(self.c)
            for k, tk in enumerate(t):
                tm = mpf(float(tk))
                lo = self.wave.phase(tm - mpf(tau_lo))
                LO[k] = reduce(lo)
                f_lo[k] = float(self.wave.frequency(tm - mpf(tau_lo)))
                bnd[k] = min(bnd[k], float(self.wave.boundary_distance(tm - mpf(tau_lo))))
                for d in extra:
                    extra[d][k] = reduce(self.wave.phase(tm - mpf(d)))
                    bnd[k] = min(bnd[k], float(self.wave.boundary_distance(tm - mpf(d))))
                u = tm - mpf(tau_rx)
                for i, td in enumerate(self.targets):
                    r = td.retarded(u, c, self.quasi_static)
                    ph = self.wave.phase(r["t_tx"]) + mpf(td.argG)
                    E[i, k], P[i, k], S[i, k] = reduce(ph), reduce(ph - lo), reduce(ph + lo)
                    tau[i, k], R_r[i, k] = float(r["tau"]), float(r["R_r"])
                    kap = (c - td.velocity_at(r["s"])) / (c + td.velocity_at(r["s"]))   # kappa = d t_tx / du, exact
                    f_tx[i, k] = float(self.wave.frequency(r["t_tx"]))
                    kappa[i, k], f_echo[i, k] = float(kap), float(kap * self.wave.frequency(r["t_tx"]))
                    beat[i, k] = float(kap * self.wave.frequency(r["t_tx"]) - self.wave.frequency(tm - mpf(tau_lo)))
                    dop[i, k] = float((kap - 1) * self.wave.frequency(r["t_tx"]))
                    dLdu[i, k] = float(2 * mp.pi * (self.wave.frequency(u) - kap * self.wave.frequency(r["t_tx"])))   # d(phase lag)/du = 2 pi (f_TX(u) - f_echo)
                    bnd[k] = min(bnd[k], float(self.wave.boundary_distance(r["t_tx"])), float(self.wave.boundary_distance(u)))
        return dict(E=E, LO=LO, P=P, S=S, tau=tau, R_r=R_r, phi_extra=extra, boundary=bnd, f_echo=f_echo, f_lo=f_lo, kappa=kappa,
                    f_tx=f_tx, beat=beat, doppler=dop, dLdu=dLdu)


def wrap(x):
    """(-pi, pi] wrap of a float array (independent of the code under test)."""
    return -np.remainder(-np.asarray(x, dtype=float) + math.pi, TWO_PI) + math.pi


# ================================================================================ tests of the oracle itself
def _lab_osc(Rm=1.5, xr=3e-3, fm=0.2, ph=0.7, tref=0.0):
    class _T:
        pass
    return Rm, xr, fm, ph, tref


def test_oscillation_root_agrees_with_the_e3a_mpmath_illinois_library_to_1e_45():
    from test_ext_e3a_oracle_lib import osc_state
    from fmcwsim import motion_target as mt
    spec = mt.MotionTargetSpec(mt.SinusoidalTrajectory(1.5, 3e-3, 0.2, 0.7, 0.3), 1.0, 1.0)
    td = TargetDesc(spec)
    with mp.workdps(DPS):
        for t in (0.0, 0.123, 7.77, 1e3 + 0.25):
            ref = osc_state(1.5, 3e-3, 0.2, 0.7, 0.3, t, 299_792_458.0)
            r = td.retarded(mpf(t), 299_792_458.0)
            d = (mpf(t) - r["s"])
            assert abs(mp.mpf(ref["delta"].numerator) / mp.mpf(ref["delta"].denominator) - d) < mp.mpf(10) ** -45


def test_scaled_extreme_oscillation_root_residual():
    from fmcwsim import motion_target as mt
    td = TargetDesc(mt.MotionTargetSpec(mt.SinusoidalTrajectory(400.0, 286.0, 0.5, 0.4), 1.0, 1.0))
    with mp.workdps(DPS):
        for t in (0.0, 0.123, 7.77, 1e5 + 0.25):
            r = td.retarded(mpf(t), 1000.0)
            s = r["s"]
            assert abs(1000 * (mpf(t) - s) - td.range_at(s)) < mp.mpf(10) ** -45
            assert abs(td.velocity_at(s)) < 1000.0
            assert abs(r["t_tx"] - (s - td.range_at(s) / 1000)) < mp.mpf(10) ** -45


def test_constant_velocity_and_static_closed_forms():
    from fmcwsim import motion_target as mt
    td = TargetDesc(mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(8.0, 0.5, 0.2), 1.0, 1.0))
    with mp.workdps(DPS):
        r = td.retarded(mpf(3.3), 1000.0)
        assert abs(1000 * (mpf(3.3) - r["s"]) - td.range_at(r["s"])) < mp.mpf(10) ** -50
    ts = TargetDesc(mt.MotionTargetSpec(mt.StaticTrajectory(30.0), 1.0, 1.0))
    with mp.workdps(DPS):
        r = ts.retarded(mpf(3.3), 1000.0)
        assert abs(r["tau"] - mpf(60.0) / 1000) < mp.mpf(10) ** -50 and abs(r["R_r"] - 30) < mp.mpf(10) ** -50


def test_oracle_phase_equals_numerical_integral_of_the_frequency_law():
    """Definition check: inside every segment phi(b-) - phi(a+) = 2 pi integral f dt (f linear or constant inside a segment, so
    the 2-point Gauss-Legendre rule is exact), for every waveform and phase model; for the continuous phases
    (vco / continuous) the phase is also continuous across every boundary, for the restart models it jumps as documented."""
    cases = [wf.SawtoothFMCW(2.1475e9, 505e6, 2.0 ** -6, 2.0 ** -8), wf.TriangleFMCW(1000.0, 4000.0, 0.01),
             wf.make_waveform(wf.example_scaled("sawtooth")), wf.example_sfcw_scaled()]
    with mp.workdps(DPS):
        delta = mp.mpf(10) ** -30
        for w in cases:
            for model in (("vco", "reset") if isinstance(w, wf.LinearFMWaveform) else ("continuous", "coherent", "reset")):
                wd = WaveDesc(w, model, 0.4, 0.0)
                Tr = (2 * wd.Tc if wd.kind == "triangle" else wd.Tc + wd.Tidle) if wd.kind != "sfcw" else None   # exact (the float T_rep is rounded)
                if wd.kind == "sfcw":
                    edges = [j * wd.T for j in range(2 * wd.N + 1)]
                else:
                    Tc = wd.Tc
                    edges = sorted({mp.mpf(0), Tc, Tr, Tr + Tc, 2 * Tr})
                for a, b in zip(edges[:-1], edges[1:]):
                    mid, half = (a + b) / 2, (b - a) / 2
                    x = half * mp.sqrt(mp.mpf(1) / 3)
                    integral = (wd.frequency(mid - x) + wd.frequency(mid + x)) * half
                    got = wd.phase(b - delta) - wd.phase(a + delta)
                    assert abs(got - 2 * mp.pi * integral) < mp.mpf(10) ** -20 * (1 + abs(got)), (wd.kind, model)
                if (wd.kind == "sfcw" and model == "continuous") or (wd.kind != "sfcw" and model == "vco"):
                    for e in edges[1:-1]:
                        assert abs(wd.phase(e - delta) - wd.phase(e + delta)) < mp.mpf(10) ** -20 * (1 + abs(wd.phase(e)))
                elif wd.kind != "sfcw":                         # 'reset' restarts at phi0 at every repetition boundary
                    assert abs(wd.phase(Tr + delta) - mpf(0.4)) < mp.mpf(10) ** -18             # 2 pi f delta ~ 1e-20

def test_oracle_phase_equals_the_accepted_generator_up_to_float_rounding():
    """Cross-check with the ACCEPTED generators (reference of limiting cases): the closed forms agree to the float rounding of the
    accepted local-time arithmetic (<= 16 eps 2 pi f_max (T_rep + |t|... ) over the tested instants)."""
    eps = float(np.finfo(float).eps)
    t = np.array([0.0031, 0.0123, 0.0777, 0.4567, 1.2345])
    cases = [(wf.SawtoothFMCW(2.1475e9, 505e6, 2.0 ** -6, 2.0 ** -8), "vco"), (wf.SawtoothFMCW(2.1475e9, 505e6, 2.0 ** -6, 2.0 ** -8), "reset"),
             (wf.TriangleFMCW(2.1475e9, 505e6, 20e-3), "vco"), (wf.TriangleFMCW(2.1475e9, 505e6, 20e-3), "reset"),
             (wf.example_sfcw_band_matched(), "continuous"), (wf.example_sfcw_band_matched(), "coherent"),
             (wf.example_sfcw_band_matched(), "reset"), (wf.CWWaveform(2.4e9), "vco")]
    for w, model in cases:
        wd = WaveDesc(w, model, 0.9, 0.7)
        acc = np.asarray(w.phase(t, model=model, phi0=0.9)) + 0.7
        with mp.workdps(DPS):
            ref = np.array([float(wd.phase(mpf(float(x)))) for x in t])
        # |phi| up to ~1e10 rad: float64 spacing ~ 2e-6; accepted code error budget 16 eps (|phi| + 2 pi f_max (|t| + T_rep))
        bound = 16 * eps * (np.abs(ref) + TWO_PI * wd.f_max * (np.abs(t) + w.T_rep)) + 1e-9
        assert np.all(np.abs(ref - acc) <= bound), (type(w).__name__, model, np.max(np.abs(ref - acc)), np.max(bound))


def test_reduce_and_wrap():
    with mp.workdps(DPS):
        assert abs(reduce(mp.mpf(7.0)) - (7.0 - 2 * math.pi)) < 1e-15
        assert abs(reduce(mp.pi) - math.pi) < 1e-15 or abs(reduce(mp.pi) + math.pi) < 1e-15
    assert abs(wrap(np.array([3.5]))[0] - (3.5 - 2 * math.pi)) < 1e-15








