"""Stage 3 — Propagation and target (NB-B2). Increment 3.5: SEVERAL MOVING point targets (constant radial velocities),
coherent superposition of their echoes at the radar's aperture plane. SYNTHETIC.

Derivation, sources, numerical design and predictions: docs/reviews/3.5_multi_moving_target_validation.md.

Model (DERIVED; one moving target: Richards 2nd ed. eq. (2.86)-(2.99), PDF p. 147-153, via increment 3.3; several
scatterers: eq. (2.49)-(2.51), PDF p. 110-111, via increment 3.4). Every target is evaluated at the SAME reception
instant t (the superposition happens at the aperture plane at t); each echo left the radar at its own t - tau_i(t).
    R_i(t)      = R_ref,i + v_i (t - t_ref,i)                    [m]   v > 0 RECEDING (3.3 convention)
    tau_i(t)    = 2 R_i(t) / (c + v_i)                           [s]   'exact' (or the 3.3 'first_order', 'stop_and_hop')
    a_i(t)      = sqrt(2 Q_b,i(t)), Q_b,i at R_refl,i = c tau_i / 2   [W^0.5/m]  3.3 MovingRadarEquation (|Gamma| and
                                                                       the antenna gain (via EIRP) enter ONLY here);
                                                                       ZEROTH ORDER in v/c (3.3 review S-10)
    L_i(t)      = phi_TX(t) - phi_TX(t - tau_i(t)) - arg(Gamma_i)  [rad] 3.3 MovingEcho.phase_lag (repetition-local)
    w(t)        = sum_i a_i cos(phi_TX - L_i) = Re{ z(t) exp(j phi_TX(t)) },   z(t) = sum_i a_i(t) exp(-j L_i(t))
z is the wave at the aperture plane relative to the phase being transmitted at t. NOT a received voltage, an IF or
beat signal, a mixer output, a range or Doppler profile, or a detection.
Q_coh(t) = |z|^2 / 2 = sum_i Q_b,i(t) + sum_{i<k} a_i a_k cos(L_i - L_k) [W/m^2]: short-time mean square while |z|
changes slowly (amplitudes; pairwise rates off_i - off_k = delay part + Doppler part; frequency jumps between echoes:
record section 3.4-3.5). Q_inc(t) = sum_i Q_b,i(t) equals Q_coh only on average over relative phases.

Numerical design (review 3.3 S-01, S-02 and the 3.4 echo snap zone are OPEN; avoided or masked, not fixed):
* only a_i(t) and the stable lags L_i(t) are used (never phi_TX, `phase`, `signal`, `echo_wave`).
* `uncertain(t)`: x (local time of t) within m(t) = 2 (16 eps max(|t|, T_rep + tau_max(t)) + eps |t|) of a segment
  boundary, or x - tau_i(t) of a live target within m(t) + 2 dtau_i(t), dtau_i = 2 dR_i / (c - |v_i|) + 4 eps tau_i,
  dR_i = 2 eps max(R_ref,i, |v_i| (|t - t_ref,i| + T_rep)) (+ eps |v_i| |t| for stop-and-hop: rounding of n T_rep)
  (rounding of R_i(t)). CW: never. Outputs are NaN there by
  default (exclude_uncertain=True), phase_lags included. Masking refuses a value; it does not repair it.
* `error_bound(t)`: |delta z| <= sum_i a_i(t) (b_i(t) + rho_i(t)) (record section 4.3), absolute: no relative
  accuracy near a coherent null.
  CORRECTED 2026-11-12 (increment 3.6c, review 3.6 R-01; record docs/reviews/3.6c_r01_bound_correction.md):
  when x and x - tau_i lie on segments of different slope (triangle apex/valley windows: ds = 2 S; sawtooth
  ramp/idle: ds = S), the shared local-time shift dx (|dx| <= D = eps max(|t|, T_rep)) no longer cancels in the
  code frequencies used here and adds pi (s1 - s2) dx^2 to the lag; b_i gains
  Delta b_i = 2 pi ds_i (D 2 eps |t| + D^2 / 2) (zero for equal slopes: CW, SFCW, sawtooth without idle).
* Targets are stored in a canonical order (permutations give bitwise-identical results).
NOT in this increment: acceleration, interaction between targets, multipath, clutter, angles, receive antenna,
voltage, noise, mixer, IF, spectra, range-Doppler maps, detection.
"""
from __future__ import annotations

import math

import numpy as np

from . import moving_target as mv
from . import multi_target as mt
from . import target as tg
from . import tx_chain as ch
from . import waveform as wf
from . import radar_equation as rq

TWO_PI = 2.0 * math.pi
_EPS = float(np.finfo(float).eps)


class MovingScene:
    """Coherent superposition of the echoes of N >= 0 point targets with constant radial velocities.

    chain: Stage 2 `TransmitChain` (shared). targets: iterable of (MovingPointTarget or PointTarget, rcs_ref_m2)
    pairs; a 3.1 PointTarget is read as velocity 0, t_ref 0. c: one propagation speed [m/s]. delay_model: one of the
    3.3 models for every target ('exact' default). Read-only after construction."""

    def __init__(self, chain: ch.TransmitChain, targets=(), c=tg.C0, delay_model: str = "exact"):
        if not isinstance(chain, ch.TransmitChain):
            raise TypeError("chain must be a TransmitChain")
        items = []
        for item in targets:
            if not (isinstance(item, tuple) and len(item) == 2):
                raise TypeError("each target must be a (MovingPointTarget or PointTarget, rcs_ref_m2) pair")
            t_, s_ = item
            if isinstance(t_, tg.PointTarget):
                t_ = mv.MovingPointTarget(t_.range_m, 0.0, t_.reflection)
            if not isinstance(t_, mv.MovingPointTarget):
                raise TypeError("each target must be a MovingPointTarget (3.3) or a PointTarget (3.1)")
            items.append((t_, rq._nonneg(s_, "rcs_ref_m2")))
        items.sort(key=lambda p: (p[0].range_ref_m, p[0].velocity_mps, p[0].t_ref_s, p[1],
                                  p[0].reflection.real, p[0].reflection.imag))
        self._chain, self._c, self._model = chain, tg._speed(c), delay_model
        self._targets = tuple(items)
        self._mre = tuple(mv.MovingRadarEquation(chain, t_, s_, self._c, delay_model) for t_, s_ in items)
        self._echo = tuple(m.echo for m in self._mre)
        self._live = np.array([m.rcs > 0.0 for m in self._mre], dtype=bool)

    chain = property(lambda self: self._chain)
    c = property(lambda self: self._c, doc="Propagation speed [m/s].")
    delay_model = property(lambda self: self._model)
    targets = property(lambda self: self._targets, doc="((MovingPointTarget, rcs_ref), ...) in canonical order")
    n_targets = property(lambda self: len(self._targets))
    echoes = property(lambda self: self._echo, doc="the 3.3 MovingEcho of each target (canonical order)")

    # ---- per-target quantities, shape (N,) + shape(t)
    def _stack(self, f, t):
        t = np.asarray(t, dtype=float)
        if not self._targets:
            return np.zeros((0,) + t.shape)
        return np.stack([np.asarray(f(i, t), dtype=float) for i in range(len(self._targets))])

    def delays(self, t):
        """tau_i(t) [s] of the scene's delay model."""
        return self._stack(lambda i, t: self._echo[i].delay(t), t)

    def amplitudes(self, t):
        """a_i(t) = sqrt(2 Q_b,i(t)) [W^0.5/m] (3.3, at the range of reflection; zeroth order in v/c)."""
        return self._stack(lambda i, t: self._mre[i].wave_amplitude_at_radar(t), t)

    def power_densities(self, t):
        """Q_b,i(t) [W/m^2] of each target alone (3.3)."""
        return self._stack(lambda i, t: self._mre[i].power_density_at_radar(t), t)

    def incoherent_power_density(self, t):
        """Q_inc(t) = sum_i Q_b,i(t) [W/m^2]; equals Q_coh only on average over the relative phases."""
        return np.sum(self.power_densities(t), axis=0)

    def max_coherent_power_density(self, t):
        """(sum_i a_i(t))^2 / 2 [W/m^2]: all echoes in phase."""
        return np.sum(self.amplitudes(t), axis=0) ** 2 / 2.0

    # ---- the uncertainty mask
    def _local(self, t):
        w = self._chain.waveform
        if isinstance(w, wf.CWWaveform):
            return None
        if isinstance(w, wf.SteppedFrequencyWaveform):
            _, u, k = w.segment(t)
            return k * w.T_step + u
        return w.segment(t)[1]

    def _boundary_distance(self, y):
        w = self._chain.waveform
        if isinstance(w, wf.SteppedFrequencyWaveform):
            P = float(w.T_step)
            return np.abs(np.mod(y + 0.5 * P, P) - 0.5 * P)
        P, Tc = float(w.T_rep), float(w.cfg.Tc)
        d0 = np.abs(np.mod(y + 0.5 * P, P) - 0.5 * P)
        d1 = np.abs(np.mod(y - Tc + 0.5 * P, P) - 0.5 * P)
        return np.minimum(d0, d1)

    def _dR(self, i, t):
        """Rounding bound of R_i(t) = R_ref + v (t - t_ref) [m] (record 4.2 (c))."""
        p = self._targets[i][0]
        w = self._chain.waveform
        Tr = float(w.T_rep) if math.isfinite(float(w.T_rep)) else 0.0
        with np.errstate(invalid="ignore"):
            dR = 2.0 * _EPS * np.maximum(p.range_ref_m, abs(p.velocity_mps) * (np.abs(t - p.t_ref_s) + Tr))
            if self._model == "stop_and_hop":
                dR = dR + _EPS * abs(p.velocity_mps) * np.abs(t)              # rounding of the product n T_rep
            return dR

    def _dtau(self, i, t, tau_i):
        v = abs(self._targets[i][0].velocity_mps)
        return 2.0 * self._dR(i, t) / (self._c - v) + 4.0 * _EPS * tau_i

    def uncertain(self, t):
        """Boolean mask of instants whose phase classification is uncertain (module docstring). False for CW, an
        empty scene, zero-reflection targets only, and non-finite instants (those give NaN)."""
        wf.sampling_guard(t, None, 1.0, False)                         # Stage 1 time rule T1
        t = np.asarray(t, dtype=float)
        x = self._local(t)
        if x is None or not np.any(self._live):
            return np.zeros(t.shape, dtype=bool)
        fin = np.isfinite(t)
        idx = [i for i in range(len(self._targets)) if self._live[i]]
        taus = [np.asarray(self._echo[i].delay(t), dtype=float) for i in idx]
        T_rep = float(self._chain.waveform.T_rep)
        with np.errstate(invalid="ignore"):
            tau_max = np.max(np.stack(taus), axis=0)
            m = 2.0 * (16.0 * _EPS * np.maximum(np.abs(t), T_rep + tau_max) + _EPS * np.abs(t))
            near = self._boundary_distance(x) <= m
            for i, tau_i in zip(idx, taus):
                near = near | (self._boundary_distance(x - tau_i) <= m + 2.0 * self._dtau(i, t, tau_i))
        return near & fin

    def _mask(self, out, t, exclude_uncertain):
        if exclude_uncertain:
            bad = self.uncertain(t)
            if np.any(bad):
                out = np.where(bad, np.nan, out)
        return out

    # ---- phases, phasor, power
    def phase_lags(self, t, *, exclude_uncertain: bool = True, **kw):
        """L_i(t) = psi_i(t) - arg(Gamma_i) [rad], shape (N,) + shape(t), canonical order (3.3). NaN at uncertain
        instants unless exclude_uncertain=False (then the value may be that of the other side of a boundary)."""
        L = self._stack(lambda i, t: self._echo[i].phase_lag(t, **kw), t)
        return self._mask(L, np.asarray(t, dtype=float), exclude_uncertain) if self._targets else L

    def phasor(self, t, *, exclude_uncertain: bool = True, **kw):
        """z(t) = sum_i a_i(t) exp(-j L_i(t)) [W^0.5/m] (complex; not a voltage, not an IF signal). Keyword
        arguments (model, phi0) go to the generator."""
        t = np.asarray(t, dtype=float)
        z = np.zeros(t.shape, dtype=complex)
        if self._targets:
            a = self.amplitudes(t)
            L = self.phase_lags(t, exclude_uncertain=False, **kw)
            for a_i, L_i in zip(a, L):
                z = z + a_i * np.exp(-1j * L_i)
        z = np.where(np.isfinite(t), z, np.nan + 0j)
        out = self._mask(z, t, exclude_uncertain)
        return out.astype(complex) if isinstance(out, np.ndarray) else out

    def coherent_power_density(self, t, *, exclude_uncertain: bool = True, **kw):
        """Q_coh(t) = |z(t)|^2 / 2 [W/m^2]; >= 0; no relative accuracy near a null."""
        z = self.phasor(t, exclude_uncertain=exclude_uncertain, **kw)
        return 0.5 * (z.real * z.real + z.imag * z.imag)

    def interference_term(self, t, *, exclude_uncertain: bool = True, **kw):
        """sum_{i<k} a_i(t) a_k(t) cos(L_i - L_k) [W/m^2] = Q_coh - Q_inc."""
        t = np.asarray(t, dtype=float)
        out = np.zeros(t.shape)
        if len(self._targets) > 1:
            a = self.amplitudes(t)
            L = self.phase_lags(t, exclude_uncertain=False, **kw)
            for i in range(len(self._targets)):
                for k in range(i + 1, len(self._targets)):
                    out = out + a[i] * a[k] * np.cos(L[i] - L[k])
        out = np.where(np.isfinite(t), out, np.nan)
        return self._mask(out, t, exclude_uncertain)

    def error_bound(self, t, **kw):
        """Absolute bound on |z_computed - z_exact| [W^0.5/m] at non-uncertain instants (NaN at uncertain and
        non-finite ones): sum_i a_i(t) (b_i(t) + rho_i(t)), record section 4.3."""
        t = np.asarray(t, dtype=float)
        w = self._chain.waveform
        N = len(self._targets)
        tot = np.zeros(t.shape)
        if N:
            off0 = 4.0 * _EPS * (abs(wf._phi0(kw.get("phi0", 0.0))) + abs(float(self._chain.transmitter.cfg.phase_rad)))
            a_all = self.amplitudes(t)
            with np.errstate(invalid="ignore"):
                for i in range(N):
                    e = self._echo[i]
                    tau_i = np.asarray(e.delay(t), dtype=float)
                    off = np.abs(np.asarray(e.frequency_offset(t), dtype=float))
                    f_now, f_then = e._f_pair(t)                            # different steps <=> f_now != f_then (SFCW)
                    dR = self._dR(i, t)
                    if isinstance(w, wf.CWWaveform):
                        b = 4.0 * _EPS * TWO_PI * w.f0 * tau_i + TWO_PI * w.f0 * (2.0 / self._c) * dR
                    else:
                        b = (16.0 * _EPS * TWO_PI * w.f_max * (float(w.T_rep) + tau_i)
                             + TWO_PI * w.f_max * (2.0 / self._c) * dR)
                        if isinstance(w, wf.SteppedFrequencyWaveform) and kw.get("model") == "coherent":
                            b = b + np.where(f_now != f_then, 8.0 * _EPS * TWO_PI * w.bandwidth * np.abs(t), 0.0)
                        b = b + TWO_PI * off * 2.0 * _EPS * np.abs(t)           # 3.4/3.3 term, kept (conservative)
                        # rounding of the local instant x enters through d psi / dx = 2 pi (f(x) - f(x - tau)), the
                        # DELAY part only (review 3.5 Q-01: |off| fails when delay and Doppler parts cancel)
                        b = b + TWO_PI * np.abs(f_now - f_then) * 2.0 * _EPS * np.abs(t)
                        b = b + mt._local_time_term(e, t)              # review 3.6 R-01 (record 3.6c)
                    R_refl = 0.5 * self._c * tau_i
                    rho = 3.0 * dR / R_refl + (88.0 + N) * _EPS
                    tot = tot + a_all[i] * (b + off0 + rho)
        tot = np.where(np.isfinite(t), tot, np.nan)
        return self._mask(tot, t, True)
