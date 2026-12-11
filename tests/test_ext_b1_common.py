"""PB1 -- shared fixtures and the INDEPENDENT ORACLE of the oscillating-swept IF-chain pathway (fmcwsim/ext_if_swept.py). SYNTHETIC.

Everything here is an EXAMPLE (scenes, chains); laboratory values are UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case.
The oracle never calls ext_if, ext_if_swept, ext_mixer or motion_target:
  * the retarded-time root is solved here (vectorised Newton in the unknown delta = t - t_r, safeguarded by the bracket [0, R(t)/(c - v_m)],
    with the achieved residual returned) and CROSS-CHECKED against mpmath (50 digits) in test_ext_b1_oracle.py;
  * the Stage 1 phase of every waveform / phase model is re-derived from the DEFINITIONS in the Stage 1 documentation (phi = 2 pi integral f
    for 'vco' / 'continuous'; phi restarting each repetition for 'reset'; phi = 2 pi f_k t for SFCW 'coherent'), in repetition-local cycles and,
    for a pair of instants in the SAME segment, by the exact difference of the two quadratic phases (never two absolute RF phases);
  * the LTI response is the exact first-order-hold step of the analytic state-space (scipy.linalg.expm of the Van Loan block matrix) of the
    SCIPY analog designs (test_ext_e6_common.scipy_chain_tf), with the input jumps of the segment boundaries handled EXACTLY (one-sided
    values on the two sides of a jump; the state is continuous across an input jump).
"""
import cmath
import math

import numpy as np
import scipy.linalg as sla
import scipy.signal as sps

import test_ext_e5_common as C5
import test_ext_e6_common as E

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
C_S = E.C_S
HD = 1.0e-6          # step of the central difference of the beat angular frequency (s)


# ------------------------------------------------------------------------------------------------------ trajectory / retarded time
class Osc:
    """R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m) (the project oscillation convention) and its retarded-time solution."""

    def __init__(self, R_mean, x_r, f_m, phi_m=0.0, t_ref=0.0, c=C_S):
        self.Rm, self.xr, self.fm, self.ph, self.tref, self.c = R_mean, x_r, f_m, phi_m, t_ref, c
        self.w = TWO_PI * f_m
        self.vm, self.am = self.w * x_r, self.w * self.w * x_r
        self.beta_m = self.vm / c

    def R(self, t):
        return self.Rm + self.xr * np.sin(self.w * (t - self.tref) + self.ph)

    def v(self, t):
        return self.xr * self.w * np.cos(self.w * (t - self.tref) + self.ph)

    def a(self, t):
        return -self.xr * self.w * self.w * np.sin(self.w * (t - self.tref) + self.ph)

    def noise_floor(self, t, d):
        """Rounding floor of the root [s] (DERIVED): R(t - d) is evaluated at the rounded sine argument, |arg| eps rad off, so R carries
        <= eps (R_mean + x_r (1 + |arg|)) and the root (condition 1 / (c - v_m)) <= 2 eps (R_mean + x_r (1 + |arg|)) / c; the floor is 4x that
        plus 2 eps d (the rounding of the update itself)."""
        arg = np.abs(self.w * (np.asarray(t) - self.tref) + self.ph)
        return 4.0 * EPS * (self.Rm + self.xr * (1.0 + arg)) / self.c + 2.0 * EPS * np.asarray(d)

    def delta(self, t):
        """delta = t - t_r (one-way delay of the return leg): the root of c delta = R(t - delta); vectorised bracketed Newton."""
        t = np.asarray(t, dtype=float)
        c = self.c
        lo = np.zeros(t.shape)
        hi = self.R(t) / (c - self.vm)
        d = self.R(t) / (c + self.v(t))
        d = np.clip(d, lo, hi)
        for _ in range(200):
            F = c * d - self.R(t - d)
            Fp = c + self.v(t - d)
            lo = np.where(F < 0.0, d, lo)
            hi = np.where(F > 0.0, d, hi)
            step = F / Fp
            dn = d - step
            dn = np.where((dn >= lo) & (dn <= hi), dn, 0.5 * (lo + hi))
            if np.all(np.abs(step) <= self.noise_floor(t, d)):
                d = dn
                break
            d = dn
        else:                                                    # pragma: no cover
            raise AssertionError("oracle retarded-time root did not converge")
        return d

    def tau(self, t):
        return 2.0 * self.delta(t)

    def reflection(self, t):
        """(R(t_r), v(t_r), a(t_r)) at the reflection instant t_r = t - delta."""
        d = self.delta(t)
        return self.R(t - d), self.v(t - d), self.a(t - d)

    def kappa(self, t):
        d = self.delta(t)
        b = self.v(t - d) / self.c
        return (1.0 - b) / (1.0 + b)


# ------------------------------------------------------------------------------------------------------ Stage 1 definitions (re-derived)
class Wave:
    """Waveform definitions of the Stage 1 documentation, in repetition-local cycles. kind 'sawtooth' | 'triangle' | 'sfcw'; model 'vco' |
    'reset' (chirps) or 'continuous' | 'coherent' | 'reset' (SFCW)."""

    def __init__(self, kind, model, *, f0, B=None, Tc=None, Tidle=0.0, df=None, N=None, Ts=None):
        self.kind, self.model, self.f0 = kind, model, f0
        if kind in ("sawtooth", "triangle"):
            self.B, self.Tc, self.Tidle = B, Tc, (Tidle if kind == "sawtooth" else 0.0)
            self.S = B / Tc
            self.T = Tc + self.Tidle if kind == "sawtooth" else 2.0 * Tc
            self.fmax = f0 + B
            self.offsets = (0.0, Tc) if (kind == "triangle" or self.Tidle > 0.0) else (0.0,)
            self.period = self.T
        else:
            self.df, self.N, self.Ts = df, N, Ts
            self.S = 0.0
            self.T = N * Ts
            self.fmax = f0 + (N - 1) * df
            self.offsets = (0.0,)
            self.period = Ts
        self.slope = self.S

    # ---- segment of an absolute instant: (n, x, seg) ; sfcw: (n, u, k) with seg = k and a global dwell index j
    def local(self, t):
        t = np.asarray(t, dtype=float)
        if self.kind == "sfcw":
            j = np.floor(t / self.Ts)
            u = t - j * self.Ts
            return j, u, (j % self.N)
        n = np.floor(t / self.T)
        x = t - n * self.T
        if self.kind == "sawtooth":
            seg = np.where(x < self.Tc, 0, 1)
        else:
            seg = np.where(x < self.Tc, 0, 1)
        return n, x, seg

    def freq(self, t):
        n, x, seg = self.local(t)
        if self.kind == "sfcw":
            return self.f0 + seg * self.df
        if self.kind == "sawtooth":
            return np.where(seg == 0, self.f0 + self.S * x, self.f0)
        return np.where(seg == 0, self.f0 + self.S * x, self.f0 + self.B - self.S * (x - self.Tc))

    def P(self, x):
        """Repetition-local phase in cycles of a chirp at local time x in [0, T)."""
        S, f0, Tc = self.S, self.f0, self.Tc
        up = f0 * np.minimum(x, Tc) + 0.5 * S * np.minimum(x, Tc) ** 2
        if self.kind == "sawtooth":
            return up + np.where(x > Tc, f0 * (x - Tc), 0.0)
        y = np.maximum(x - Tc, 0.0)
        return up + (f0 + self.B) * y - 0.5 * S * y * y

    def cycles(self, t):
        """phi(t) / (2 pi) at absolute instants (adequate where |t| f is moderate: scaled scenes, transition samples)."""
        t = np.asarray(t, dtype=float)
        n, x, seg = self.local(t)
        if self.kind == "sfcw":
            k = seg
            fk = self.f0 + k * self.df
            if self.model == "continuous":
                Crep = self.N * self.f0 * self.Ts + self.df * self.Ts * self.N * (self.N - 1) / 2.0
                Ck = k * self.f0 * self.Ts + self.df * self.Ts * k * (k - 1) / 2.0
                return (n // self.N) * Crep + Ck + fk * x
            if self.model == "coherent":
                return fk * t
            return fk * x
        Crep =self.f0 * self.Tc + 0.5 * self.B * self.Tc + self.f0 * self.Tidle if self.kind == "sawtooth" else 2.0 * self.f0 * self.Tc + self.B * self.Tc
        if self.model == "vco":
            return n * Crep + self.P(x)
        return self.P(x)

    def same_segment_cycles(self, t_lo, D):
        """phi(t_lo)/2pi - phi(t_lo - D)/2pi for a pair of instants in the SAME segment of the SAME repetition (exact quadratic difference)."""
        n, x, seg = self.local(t_lo)
        if self.kind == "sfcw":
            return (self.f0 + seg * self.df) * D
        if self.kind == "sawtooth":
            return np.where(seg == 0, D * (self.f0 + self.S * x) - 0.5 * self.S * D * D, self.f0 * D)
        return np.where(seg == 0, D * (self.f0 + self.S * x) - 0.5 * self.S * D * D,
                        D * (self.f0 + self.B - self.S * (x - self.Tc)) + 0.5 * self.S * D * D)

    def boundaries(self, lo, hi):
        """Generator-time segment boundaries in [lo, hi]."""
        p = self.period
        n0, n1 = int(math.floor(lo / self.T)) - 1, int(math.floor(hi / self.T)) + 1
        if self.kind == "sfcw":
            j0, j1 = int(math.floor(lo / self.Ts)) - 1, int(math.floor(hi / self.Ts)) + 1
            b = np.arange(j0, j1 + 1) * self.Ts
        else:
            b = np.concatenate([np.arange(n0, n1 + 1) * self.T + o for o in self.offsets])
        b = np.unique(b)
        return b[(b >= lo) & (b <= hi)]


# ------------------------------------------------------------------------------------------------------ the exact beat input
class Scene:
    """The independent description of an oscillating-swept scene + the exact real difference-channel input u(t) = g a(t) cos(Phi(t))."""

    def __init__(self, wave, osc, *, tau_rx, tau_lo, p, g, c_off, C=None, A_in=None):
        self.w, self.o, self.tau_rx, self.tau_lo, self.p, self.g, self.c_off = wave, osc, tau_rx, tau_lo, p, g, c_off
        self.C = C

    def parts(self, t):
        """(D, t_lo, t_tx, f_e, R_r, same) at mixer instants t."""
        t = np.asarray(t, dtype=float)
        u = t - self.tau_rx
        tau = self.o.tau(u)
        D = self.tau_rx + tau - self.tau_lo
        t_lo = t - self.tau_lo
        t_tx = u - tau
        n1, x1, s1 = self.w.local(t_lo)
        n2, x2, s2 = self.w.local(t_tx)
        same = (n1 == n2) & (s1 == s2) if self.w.kind != "sfcw" else (n1 == n2)
        Rr, vr, ar = self.o.reflection(u)
        beta = vr / self.o.c
        kap = (1.0 - beta) / (1.0 + beta)
        fe = kap * self.w.freq(t_tx)
        return D, t_lo, t_tx, fe, Rr, same

    def cycles(self, t):
        D, t_lo, t_tx, fe, Rr, same = self.parts(t)
        cyc_same = self.w.same_segment_cycles(t_lo, D)
        cyc_gen = self.w.cycles(t_lo) - self.w.cycles(t_tx)
        return np.where(same, cyc_same, cyc_gen)

    def amplitude(self, t):
        D, t_lo, t_tx, fe, Rr, same = self.parts(t)
        return self.C * fe ** (-self.p) / Rr ** 2

    kfac = 1.0
    offset = 0.0

    def u(self, t):
        return self.kfac * self.g * self.amplitude(t) * np.cos(TWO_PI * self.cycles(t) + self.c_off) + self.offset

    def branch(self, name, cfg):
        """The same scene seen by the I or Q branch of the accepted 5.2 quadrature mixer (read from the CONFIG): I = the real channel + gamma;
        Q = (1 + eps) x the real channel with the LO phase theta_LO + pi/2 + phi_e (the phase of the Q mixer) + kappa."""
        import copy
        s = copy.copy(self)
        iqc = cfg.iq
        if name == "I":
            s.offset = iqc.dc_offset_i_v
        elif name == "Q":
            s.kfac = 1.0 + iqc.gain_error
            s.c_off = self.c_off + math.pi / 2.0 + iqc.phase_error_rad
            s.offset = iqc.dc_offset_q_v
        return s


def scene_of(cfg, res, kind, model, *, index=0):
    """Build the independent Scene of the E5 result `res` (config `cfg`) from CONFIGURATION values only, except the amplitude constant C,
    which is fitted by least squares on the E5 envelope (cos^2 weighting is avoided: C is taken from the E5 target phasor magnitude at the
    sample instants with the oracle R and f_e; the result is the test of the model a ~ f^-p R^-2)."""
    sc = cfg.scene
    tr = sc.targets[index].trajectory
    w = sc.waveform
    if kind in ("sawtooth", "triangle"):
        cc = w.cfg
        wave = Wave(kind, model, f0=cc.f0, B=cc.B, Tc=cc.Tc, Tidle=cc.T_idle)
    elif kind == "sfcw":
        wave = Wave("sfcw", model, f0=w.f0, df=w.df, N=w.N, Ts=w.T_step)
    else:
        raise ValueError(kind)
    osc = Osc(tr.range_mean_m, tr.amplitude_m, tr.frequency_hz, tr.phase_rad, tr.t_ref_s, sc.c)
    p = 1 if cfg.antenna.law == "constant_gain" else 0
    gam = sc.targets[index].reflection
    theta = cfg.chain.total_insertion_phase_rad if cfg.chain is not None else 0.0
    c_off = -cmath.phase(gam) + theta + cfg.mixer.lo_phase_rad
    s = Scene(wave, osc, tau_rx=cfg.delays.rx_delay_s, tau_lo=cfg.delays.lo_delay_s, p=p, g=float(res.voltage_conversion), c_off=c_off)
    t = np.asarray(res.t_s, dtype=float)
    env = np.abs(np.asarray(res.target_rf_phasor_v[index]))
    D, t_lo, t_tx, fe, Rr, same = s.parts(t)
    ok = np.isfinite(env) & ~np.asarray(res.uncertain)
    prod = env[ok] * Rr[ok] ** 2 * fe[ok] ** p
    s.C = float(np.median(prod))
    s.C_spread = float((prod.max() - prod.min()) / prod.max())
    return s


# ------------------------------------------------------------------------------------------------------ exact LTI response (jumps exact)
def chain_ss(chain):
    """(A, B, C, D) of the continuous-time chain from the SCIPY analog designs (independent of if_cascade / if_iq)."""
    b, a = E.scipy_chain_tf(chain)
    A, B, C, D = sps.tf2ss(b, a)
    return np.asarray(A), np.asarray(B).reshape(-1), np.asarray(C).reshape(-1), float(np.asarray(D).reshape(-1)[0])


def _foh_maps(A, B, h, cache):
    key = float(h)
    m = cache.get(key)
    if m is None:
        n = A.shape[0]
        M = np.zeros((n + 2, n + 2))
        M[:n, :n] = A * h
        M[:n, n] = B * h
        M[n, n + 1] = h
        Ex = sla.expm(M)
        m = (Ex[:n, :n], Ex[:n, n], Ex[:n, n + 1] / h)
        cache[key] = m
    return m


def oracle_response(chain, t_nodes, u_left, u_right, sample_idx):
    """Exact response (from rest at t_nodes[0]) of `chain` to the piecewise-linear input that equals u_right[k] at the START of segment k and
    u_left[k+1] at its END (so a jump at a node = u_left[k] != u_right[k]); the state is continuous across a jump. Returns y at the nodes
    `sample_idx` (indices into t_nodes), y = C x + D u_right (the right limit at a node, as the project convention)."""
    A, B, C, D = chain_ss(chain)
    n = A.shape[0]
    x = np.zeros(n)
    cache = {}
    y = np.empty(t_nodes.shape[0])
    for k in range(t_nodes.shape[0] - 1):
        y[k] = C @ x + D * u_right[k]
        h = t_nodes[k + 1] - t_nodes[k]
        Phi, G1, G2 = _foh_maps(A, B, h, cache)
        x = Phi @ x + G1 * u_right[k] + G2 * (u_left[k + 1] - u_right[k])
    y[-1] = C @ x + D * u_right[-1]
    return y[sample_idx]


def dense_nodes(t, refine, jumps):
    """Dense node set: the sample instants refined `refine` times plus the jump instants, with their node index and the sample indices.
    Returns (nodes, is_jump_node mask, sample_index)."""
    t = np.asarray(t, dtype=float)
    pieces = [t[:-1, None] + (t[1:] - t[:-1])[:, None] * (np.arange(refine)[None, :] / refine)]
    base = np.concatenate([pieces[0].reshape(-1), t[-1:]])
    jmp = np.asarray(sorted(set(float(j) for j in jumps if t[0] < j < t[-1])), dtype=float)
    allt = np.unique(np.concatenate([base, jmp]))
    idx = np.searchsorted(allt, t)
    assert np.array_equal(allt[idx], t)
    return allt, jmp, idx


def exact_input(scene, nodes, jmp, rel=1e-9):
    """(u_left, u_right) of the exact beat at the dense nodes: left / right one-sided limits at a jump node (evaluated at node -/+ rel x the
    local spacing, error <= L rel h, negligible), the value itself elsewhere."""
    u_l = scene.u(nodes)
    u_r = u_l.copy()
    if jmp.size:
        j = np.searchsorted(nodes, jmp)
        hl = nodes[j] - nodes[j - 1]
        hr = nodes[j + 1] - nodes[j]
        u_l[j] = scene.u(nodes[j] - rel * hl)
        u_r[j] = scene.u(nodes[j] + rel * hr)
    return u_l, u_r


def jump_instants(scene, t0, t1):
    """Mixer-time instants where the exact input may jump: the LO boundaries b + tau_lo and the echo boundaries E_b (forward retarded-time
    root solved HERE by bisection on t_a - tau(t_a) = b, bracket [b + 2 R_lo / c, b + 2 R_hi / c])."""
    w, o = scene.w, scene.o
    lo = t0 - 4.0 * w.T - 1.0
    hi = t1 + 4.0 * w.T + 1.0
    b = w.boundaries(lo, hi)
    out = []
    for bb in b:
        out.append(bb + scene.tau_lo)
        a, z = bb + 2.0 * (o.Rm - o.xr) / o.c, bb + 2.0 * (o.Rm + o.xr) / o.c
        for _ in range(200):
            m = 0.5 * (a + z)
            G = m - o.tau(m) - bb
            if G < 0.0:
                a = m
            else:
                z = m
            if z - a <= 4.0 * EPS * max(abs(m), 1e-30):
                break
        out.append(0.5 * (a + z) + scene.tau_rx)
    out = np.asarray(out)
    return out[(out > t0) & (out < t1)]


def oracle_transitions(scene, t0, t1):
    """Transition intervals [min, max) of the oracle (pairs of the LO boundary b + tau_lo and the echo instant E_b, bisection here) meeting
    [t0, t1]."""
    w, o = scene.w, scene.o
    b = w.boundaries(t0 - 4.0 * w.T - 1.0, t1 + 4.0 * w.T + 1.0)
    out = []
    for bb in b:
        a, z = bb + 2.0 * (o.Rm - o.xr) / o.c, bb + 2.0 * (o.Rm + o.xr) / o.c
        for _ in range(200):
            m = 0.5 * (a + z)
            if m - o.tau(m) - bb < 0.0:
                a = m
            else:
                z = m
            if z - a <= 4.0 * EPS * max(abs(m), 1e-30):
                break
        e = 0.5 * (a + z) + scene.tau_rx
        lo, hi = min(bb + scene.tau_lo, e), max(bb + scene.tau_lo, e)
        if hi > t0 and lo <= t1 and hi > lo:
            out.append((lo, hi))
    return sorted(out)


def brute_force_sups(scene, t, h_amp=None):
    """Brute-force suprema of the EXACT model on the instants t (array), split OUTSIDE (LO and transmit instants in the same segment) and INSIDE:
    |Theta'| / 2 pi = |f(t - tau_lo) - kappa f(t_tx)| (the instantaneous frequency of the exact phase), |Theta''| (central difference of Theta'),
    |a'/a| and |a''/a| of the exact amplitude (central differences). Points within 1e-6 s of a jump are excluded from the derivative stencils.
    Returns a dict of floats."""
    t = np.asarray(t, dtype=float)
    hd = HD
    ha =h_amp if h_amp is not None else min(1.0e-3 / max(scene.o.w, 1e-3), 2.0e-4)

    def beat(tt):
        D, t_lo, t_tx, fe, Rr, same = scene.parts(tt)
        return TWO_PI * (scene.w.freq(t_lo) - fe), same

    om, same = beat(t)
    omm, sm = beat(t - hd)
    omp, sp = beat(t + hd)
    allsame = same & sm & sp
    inside = ~same & ~sm & ~sp
    dd = np.abs(omp - omm) / (2.0 * hd)
    a0, a_m, a_p = scene.amplitude(t), scene.amplitude(t - ha), scene.amplitude(t + ha)
    if scene.p == 0:
        samea = np.ones(t.shape, dtype=bool)                                    # a ~ R^-2 is smooth everywhere
    else:                                                                       # a ~ f_e^-1 jumps where the transmit instant changes segment
        keys = []
        for tt in (t - ha, t, t + ha):
            n2, x2, s2 = scene.w.local(scene.parts(tt)[2])
            keys.append(n2 * 1000 + s2 if scene.w.kind != "sfcw" else n2)
        samea = (keys[0] == keys[1]) & (keys[1] == keys[2])
    l1 = np.abs(a_p - a_m) / (2.0 * ha * a0)
    l2 = np.abs(a_p - 2.0 * a0 + a_m) / (ha * ha * a0)
    return dict(omega_out=float(np.max(np.abs(om[same]))), omega_in=float(np.max(np.abs(om[inside]))) if inside.any() else math.nan,
                omega_dot_out=float(np.max(dd[allsame])), omega_dot_in=float(np.max(dd[inside])) if inside.any() else math.nan,
                r=float(np.max(l1[samea])), r2=float(np.max(l2[samea])), u_sup=float(np.max(np.abs(scene.u(t)))))


# ------------------------------------------------------------------------------------------------------ scenes
WAVES ={"sawtooth": dict(kind="sawtooth", model="vco"), "triangle": dict(kind="triangle", model="vco"),
         "sfcw": dict(kind="sfcw", model="coherent")}
SPAN = {"sawtooth": (6400, E.DT / 4), "triangle": (6400, E.DT / 4), "sfcw": (8000, 2.0e-6)}


def osc_spec(R=0.5, x=0.01, f=0.2, ph=0.3, refl=1.0, rcs=1.0):
    return C5.MS(C5.OSC(R, x, f, ph), refl, rcs)


def scaled_cfg(kind, specs, *, model=None, iq=None, ant=None, wave=None, delays=True, mixer=None, leakage=None, c=C_S, **kw):
    """E5 configuration of a scaled scene (E.scaled_cfg with an optional receive antenna / waveform / propagation speed override)."""
    from fmcwsim import ext_mixer as em
    from fmcwsim import mixer_delay as md
    from fmcwsim import mixer_leakage as ml
    from fmcwsim import motion_scene as ms
    model = WAVES[kind]["model"] if model is None else model
    w = E.scaled_waveform(kind) if wave is None else wave
    sc = ms.MotionSceneConfig(w, C5.TXC, C5.ANT, 0.3, tuple(specs), phase_model=model, c=c)
    return em.ExtendedMixerConfig(sc, E.scaled_antenna() if ant is None else ant, C5.MIX_MULT if mixer is None else mixer, chain=C5.EX_CHAIN,
                                  iq=iq, delays=md.DelayConfig(E.TAU_RX, E.TAU_LO) if delays else md.DelayConfig(),
                                  leakage=ml.LeakageConfig() if leakage is None else leakage, **kw)


def run_scene(kind, model=None, spec=None, iq=None, n=None, dt=None, refine=1, specs=None, **kw):
    """E5 result of a scaled (c = 1000 m/s) oscillating scene on `kind`; returns (cfg, result)."""
    from fmcwsim import ext_mixer as em
    nn, ddt = SPAN[kind]
    n = nn if n is None else n
    dt = ddt if dt is None else dt
    cfg = scaled_cfg(kind, [osc_spec() if spec is None else spec] if specs is None else specs, model=model, iq=iq, **kw)
    return cfg, em.simulate(cfg, E.scaled_t(n * refine, dt / refine))
