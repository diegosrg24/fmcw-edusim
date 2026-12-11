"""Stage 3 — Propagation and target (NB-B2). Increment 3.4: SEVERAL STATIONARY point targets, coherent superposition
of their echoes at the radar's aperture plane. SYNTHETIC.

Derivation, sources, numerical design and predictions: docs/reviews/3.4_multi_target_validation.md.

Model (DERIVED; general form Richards 2nd ed. eq. (2.49)-(2.51), PDF p. 110-111, read visually 2026-11-12).
Target i alone gives at the aperture plane (increments 3.1-3.3)
    w_i(t) = a_i cos(phi_TX(t) - L_i(t))            [W^0.5/m]
    a_i    = sqrt(2 Q_b,i)                           3.2 `RadarEquation.wave_amplitude_at_radar` (|Gamma_i| enters
                                                     ONLY here, through sigma_i = |Gamma_i|^2 sigma_ref,i)
    L_i(t) = psi_i(t) - arg(Gamma_i)                 3.3 `MovingEcho.phase_lag` with velocity 0 (arg Gamma_i
                                                     enters ONLY here); psi_i = phi_TX(t) - phi_TX(t - 2 R_i / c)
Superposition of fields, every target illuminated as if alone:
    w(t) = sum_i w_i(t) = Re{ z(t) exp(j phi_TX(t)) },     z(t) = sum_i a_i exp(-j L_i(t))   [W^0.5/m]
z is the wave at the aperture plane RELATIVE TO THE PHASE BEING TRANSMITTED AT THE SAME INSTANT ("transmitter-
referenced phasor"). It is NOT a received voltage, an IF or beat signal, a mixer output or a target profile: no
antenna, load, gain, filter, noise or sampling is modelled.
Power:  Q_coh(t) = |z|^2 / 2 = sum_i Q_b,i + sum_{i<k} a_i a_k cos(L_i - L_k)   [W/m^2]
the short-time mean square of w over windows long against the carrier period and short against the changes of |z|
(resolution 3.4 T-07). |z| changes at the pairwise rates 2 pi |f_echo,i - f_echo,k|: S dtau inside a ramp, but about
the frequency jump (B for a chirp reset, df or (N - 1) df for SFCW) while a jump at b separates the echoes, i.e. for
b + tau_min <= t < b + tau_max; there Q_coh is not a mean square. With one target |z| is constant. The incoherent sum
sum_i Q_b,i equals Q_coh only on average over the relative phases (ensemble) or over time when the interference
terms turn many times (swept waveforms, range differences >> c / (2 B)); for CW and stationary targets the
interference term is constant.

Numerical design (review 3.3 S-01, S-02 are OPEN; this module does not fix them, it avoids or masks them):
* z, Q_coh and the interference term are formed from L_i only; phi_TX(t), `phase`, `signal`, `echo_wave` (S-02)
  are never used.
* `uncertain(t)`: the local time x of t, or x - tau_i of any target with a_i > 0, lies within
  m(t) = 2 (16 eps max(|t|, T_rep + tau_max) + eps |t|) of a segment boundary (chirp: 0 and T_c modulo T_rep;
  SFCW: multiples of T_step). There the 3.3 phase may be that of the other side of a boundary (S-01, S-03, S-05).
  CW: never. By default the outputs are NaN at uncertain instants (exclude_uncertain=True).
* `error_bound(t)`: |delta z| <= sum_i a_i (b_i(t) + 4 eps (|phi0| + |theta|) + (72 + N) eps), b_i the 3.3 bound of
  the lag (section 4.1 of the record); phi0 (generator keyword) and theta (TX insertion phase) cancel in the lag but
  are rounded first (resolution 3.4 T-01). Absolute: near a null |z| and Q_coh have NO guaranteed relative accuracy.
  CORRECTED 2026-11-12 (increment 3.6c, review 3.6 R-01; record docs/reviews/3.6c_r01_bound_correction.md):
  when x and x - tau_i lie on segments of different slope (triangle apex/valley windows: ds = 2 S; sawtooth
  ramp/idle: ds = S), the shared local-time shift dx (|dx| <= D = eps max(|t|, T_rep)) no longer cancels in the
  code frequencies used here and adds pi (s1 - s2) dx^2 to the lag; b_i gains
  Delta b_i = 2 pi ds_i (D 2 eps |t| + D^2 / 2) (zero for equal slopes: CW, SFCW, sawtooth without idle).
* `phase_lags` is masked like the other outputs (NaN at uncertain instants by default; resolution 3.4 T-04).
* Targets are stored in a canonical order, so permuting the input gives bitwise-identical results.
NOT in this increment: moving targets (3.5), clutter, multipath, multiple bounce, shadowing, angles, polarization,
receive antenna, voltage, noise, mixer, IF, spectra, detection.
"""
from __future__ import annotations

import math

import numpy as np

from . import moving_target as mv
from . import radar_equation as rq
from . import target as tg
from . import tx_chain as ch
from . import waveform as wf

TWO_PI = 2.0 * math.pi
_EPS = float(np.finfo(float).eps)


def _slope_mismatch(echo: mv.MovingEcho, t) -> np.ndarray:
    """ds(t) = |df/dt at x - df/dt at x - tau| [Hz/s] of a 3.3 `MovingEcho` at the reception instants t, from the
    Stage 1 segment labels of the two repetition-local instants that the echo itself uses (review 3.6 R-01; record
    3.6c section 1). Linear FM: +S on the (up-)ramp, -S on the triangle down-ramp, 0 on the sawtooth idle; 0 for
    CW and SFCW. The labels are exact outside the uncertainty mask (the only place the bound is used)."""
    t = np.asarray(t, dtype=float)
    w = echo.transmitter.waveform
    if not isinstance(w, wf.LinearFMWaveform):
        return np.zeros(t.shape)
    t_, n, x = echo._labels(t)
    with np.errstate(invalid="ignore"):
        xd = x - echo._delay(t_, n)
    fin = np.isfinite(t)
    S = w.cfg.B / w.cfg.Tc
    other = -S if w.cfg.waveform == "triangle" else 0.0

    def slope(y):
        seg = w.segment(np.where(fin, y, 0.0))[2]
        return np.where(seg == 0, S, other)
    return np.where(fin, np.abs(slope(x) - slope(xd)), 0.0)


def _local_time_term(echo: mv.MovingEcho, t) -> np.ndarray:
    """Delta b(t) = 2 pi ds (D 2 eps |t| + D^2 / 2) [rad], D = eps max(|t|, T_rep) (record 3.6c section 1):
    frequency-evaluation error of the delay part plus the exact second-order term of the shared local-time
    rounding, where the two local instants lie on segments of different slope. Zero where ds = 0."""
    t = np.asarray(t, dtype=float)
    w = echo.transmitter.waveform
    if not isinstance(w, wf.LinearFMWaveform):
        return np.zeros(t.shape)
    D = _EPS * np.maximum(np.abs(t), float(w.T_rep))
    with np.errstate(invalid="ignore"):
        return TWO_PI * _slope_mismatch(echo, t) * (D * 2.0 * _EPS * np.abs(t) + 0.5 * D * D)


class StationaryScene:
    """Coherent superposition of the echoes of N >= 0 stationary point targets at the radar's aperture plane.

    chain: Stage 2 `TransmitChain` (shared by all targets). targets: iterable of (PointTarget, rcs_ref_m2) pairs
    (3.1 targets; sigma_i = |Gamma_i|^2 rcs_ref_i as in 3.2). c: one propagation speed for the whole scene [m/s].
    Read-only after construction."""

    def __init__(self, chain: ch.TransmitChain, targets=(), c=tg.C0):
        if not isinstance(chain, ch.TransmitChain):
            raise TypeError("chain must be a TransmitChain")
        items = []
        for item in targets:
            if not (isinstance(item, tuple) and len(item) == 2):
                raise TypeError("each target must be a (PointTarget, rcs_ref_m2) pair")
            t_, s_ = item
            if isinstance(t_, mv.MovingPointTarget):
                raise TypeError("moving targets belong to increment 3.5 (not authorized): only stationary "
                                "PointTarget objects are accepted")
            if not isinstance(t_, tg.PointTarget):
                raise TypeError("each target must be a PointTarget (increment 3.1)")
            items.append((t_, rq._nonneg(s_, "rcs_ref_m2")))
        items.sort(key=lambda p: (p[0].range_m, p[1], p[0].reflection.real, p[0].reflection.imag))
        self._chain, self._c = chain, tg._speed(c)
        self._targets = tuple(items)
        self._rq = tuple(rq.RadarEquation(chain, t_, s_, self._c) for t_, s_ in items)       # amplitude (3.2)
        self._ph = tuple(mv.MovingEcho(chain, mv.MovingPointTarget(t_.range_m, 0.0, t_.reflection), self._c)
                         for t_, _ in items)                                                   # stable lag (3.3)
        self._a = np.array([r.wave_amplitude_at_radar for r in self._rq], dtype=float)
        self._q = np.array([r.power_density_at_radar for r in self._rq], dtype=float)
        self._tau = np.array([tg.round_trip_delay(t_.range_m, self._c) for t_, _ in items], dtype=float)

    chain = property(lambda self: self._chain)
    c = property(lambda self: self._c, doc="Propagation speed [m/s].")
    targets = property(lambda self: self._targets, doc="((PointTarget, rcs_ref), ...) in canonical order")
    n_targets = property(lambda self: len(self._targets))

    @property
    def amplitudes(self) -> np.ndarray:
        """a_i = sqrt(2 Q_b,i) [W^0.5/m] (3.2), canonical order."""
        return self._a.copy()

    @property
    def power_densities(self) -> np.ndarray:
        """Q_b,i [W/m^2] of each target alone (3.2), canonical order."""
        return self._q.copy()

    @property
    def incoherent_power_density(self) -> float:
        """sum_i Q_b,i [W/m^2]: the noncoherent sum (Richards PDF p. 95); equals Q_coh only on average."""
        return float(np.sum(self._q))

    @property
    def max_coherent_power_density(self) -> float:
        """(sum_i a_i)^2 / 2 [W/m^2]: all echoes in phase; <= N sum_i Q_b,i."""
        return float(np.sum(self._a)) ** 2 / 2.0

    # ---- labels and the uncertainty mask
    def _local(self, t):
        w = self._chain.waveform
        t = np.asarray(t, dtype=float)
        if isinstance(w, wf.CWWaveform):
            return t, None
        if isinstance(w, wf.SteppedFrequencyWaveform):
            _, u, k = w.segment(t)
            return t, k * w.T_step + u
        _, x, _ = w.segment(t)
        return t, x

    def _boundary_distance(self, y):
        """Distance of local times y to the nearest segment boundary (periodic)."""
        w = self._chain.waveform
        if isinstance(w, wf.SteppedFrequencyWaveform):
            P = float(w.T_step)
            return np.abs(np.mod(y + 0.5 * P, P) - 0.5 * P)
        P, Tc = float(w.T_rep), float(w.cfg.Tc)
        d0 = np.abs(np.mod(y + 0.5 * P, P) - 0.5 * P)
        d1 = np.abs(np.mod(y - Tc + 0.5 * P, P) - 0.5 * P)
        return np.minimum(d0, d1)

    def uncertain(self, t):
        """Boolean mask: instants whose 3.3 phase classification is uncertain (see the module docstring). False for
        CW, for an empty scene, for targets with a_i = 0 only, and for non-finite instants (those give NaN)."""
        wf.sampling_guard(t, None, 1.0, False)                         # Stage 1 time rule T1
        t, x = self._local(t)
        live = self._a > 0.0
        if x is None or not np.any(live):
            return np.zeros(t.shape, dtype=bool)
        fin = np.isfinite(t)
        tau = self._tau[live]
        T_rep = float(self._chain.waveform.T_rep)
        with np.errstate(invalid="ignore"):
            m = 2.0 * (16.0 * _EPS * np.maximum(np.abs(t), T_rep + float(np.max(tau))) + _EPS * np.abs(t))
            near = self._boundary_distance(x) <= m
            for tau_i in tau:
                near = near | (self._boundary_distance(x - tau_i) <= m)
        return near & fin

    # ---- phases, phasor, power
    def phase_lags(self, t, *, exclude_uncertain: bool = True, **kw):
        """L_i(t) = psi_i(t) - arg(Gamma_i) [rad], shape (N,) + shape(t), canonical order (3.3, velocity 0). NaN at
        uncertain instants unless exclude_uncertain=False: there the lag may be that of the other side of a boundary
        (review 3.3 S-01, not fixed), so an unmasked value is NOT reliable."""
        t = np.asarray(t, dtype=float)
        if not self._ph:
            return np.zeros((0,) + t.shape)
        L = np.stack([np.asarray(e.phase_lag(t, **kw), dtype=float) for e in self._ph])
        return self._mask(L, t, exclude_uncertain)

    def _mask(self, out, t, exclude_uncertain):
        if exclude_uncertain:
            bad = self.uncertain(t)
            if np.any(bad):
                out = np.where(bad, np.nan, out)
        return out

    def phasor(self, t, *, exclude_uncertain: bool = True, **kw):
        """z(t) = sum_i a_i exp(-j L_i(t)) [W^0.5/m] (complex; not a voltage, not an IF signal). NaN at uncertain
        instants unless exclude_uncertain=False. Keyword arguments (model, phi0) go to the generator."""
        t = np.asarray(t, dtype=float)
        L = self.phase_lags(t, exclude_uncertain=False, **kw)
        z = np.zeros(t.shape, dtype=complex)
        for a_i, L_i in zip(self._a, L):
            z = z + a_i * np.exp(-1j * L_i)
        if not self._ph:
            z = np.where(np.isfinite(t), z, np.nan + 0j)
        out = self._mask(z, t, exclude_uncertain)
        return out.astype(complex) if isinstance(out, np.ndarray) else out

    def coherent_power_density(self, t, *, exclude_uncertain: bool = True, **kw):
        """Q_coh(t) = |z(t)|^2 / 2 [W/m^2]: short-time mean square of the combined wave (conditions in the module
        docstring). >= 0; no relative accuracy near a null."""
        z = self.phasor(t, exclude_uncertain=exclude_uncertain, **kw)
        return 0.5 * (z.real * z.real + z.imag * z.imag)

    def interference_term(self, t, *, exclude_uncertain: bool = True, **kw):
        """sum_{i<k} a_i a_k cos(L_i - L_k) [W/m^2] = Q_coh - sum_i Q_b,i, formed from the lag differences."""
        t = np.asarray(t, dtype=float)
        L = self.phase_lags(t, exclude_uncertain=False, **kw)
        out = np.zeros(t.shape)
        for i in range(len(self._a)):
            for k in range(i + 1, len(self._a)):
                out = out + self._a[i] * self._a[k] * np.cos(L[i] - L[k])
        out = np.where(np.isfinite(t), out, np.nan)
        return self._mask(out, t, exclude_uncertain)

    def error_bound(self, t, **kw):
        """Absolute bound on |z_computed - z_exact| [W^0.5/m] at non-uncertain instants (NaN at uncertain and
        non-finite ones): sum_i a_i (b_i(t) + 4 eps (|phi0| + |theta|) + (72 + N) eps), b_i the 3.3 bound of the lag,
        phi0 the generator keyword, theta the TX insertion phase (they cancel in the lag but are rounded first)."""
        t = np.asarray(t, dtype=float)
        w = self._chain.waveform
        N = len(self._a)
        off0 = 4.0 * _EPS * (abs(wf._phi0(kw.get("phi0", 0.0))) + abs(float(self._chain.transmitter.cfg.phase_rad)))
        tot = np.zeros(t.shape)
        for a_i, tau_i, e in zip(self._a, self._tau, self._ph):
            if isinstance(w, wf.CWWaveform):
                b = np.full(t.shape, 4.0 * _EPS * TWO_PI * w.f0 * tau_i)
            else:
                off = np.abs(np.asarray(e.frequency_offset(t), dtype=float))
                b = 16.0 * _EPS * TWO_PI * w.f_max * (float(w.T_rep) + tau_i) + TWO_PI * off * 2.0 * _EPS * np.abs(t)
                b = b + _local_time_term(e, t)                          # review 3.6 R-01 (record 3.6c)
                if isinstance(w, wf.SteppedFrequencyWaveform) and kw.get("model") == "coherent":
                    b = b + np.where(off > 0.0, 8.0 * _EPS * TWO_PI * w.bandwidth * np.abs(t), 0.0)
            tot = tot + a_i * (b + off0 + (72.0 + N) * _EPS)
        tot = np.where(np.isfinite(t), tot, np.nan)
        return self._mask(tot, t, True)
