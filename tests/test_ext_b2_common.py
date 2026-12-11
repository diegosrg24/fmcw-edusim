"""PB2 -- shared fixtures, the channel ORACLE (assembly of the independent phases of `test_ext_b2_oracle_lib` into I, Q, z, real,
sum, leakage, feedthrough) and the DERIVED tolerance builder. SYNTHETIC.

What is independent. Retarded time, TX phase of every waveform and phase model, LO delay, receiver delay, branch LO phases, I/Q
gain / phase imbalance and offsets, leakage C1 / C2 and feedthrough C3a / C3b are re-derived here from the CONFIGURATION objects
(no `ext_mixer`, `mixer*`, `iq`, `motion_*` code is called to build the reference). The per-target RF amplitudes V_i are DATA: the
accepted Stage 4 `target_output_voltage_peak_v` (input of the mixer; the radar-equation amplitude is E3b's test (d)).

Tolerance (DERIVED, per instant) for a quantity  X = sum_m a_m cos(arg_m)  whose arguments carry independent phase errors e_m:
    |X_code - X_oracle| <= sum_m |a_m| (e_m + 4 eps (|arg_m| + 2))  +  8 eps sum_m |a_m|
(first-order |cos(a + e) - cos(a)| <= |e|; the second term is the rounding of the cosine argument assembled from reduced phases
and of the sum). e_m for a target row is the E3b DERIVED phase-lag bound (`phase_lag_error_bound_rad`, exposed by PB2) plus the
accepted Stage 5.3 hardware-phase bound; where E3b does not evaluate it (triangle, sawtooth with idle, static / constant
velocity rows of an oscillating scene) the SAME budget is transcribed from the E3b module docstring (`lag_budget`), labelled
EMPIRICAL-EXTENSION; a test checks that the transcription reproduces the exposed DERIVED bound where both exist.
"""
import cmath
import math

import numpy as np

import test_ext_e5_common as C
import test_ext_b2_oracle_lib as O
from fmcwsim import ext_mixer as em
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import waveform as wf

EPS = C.EPS
TWO_PI = 2.0 * math.pi
MS, STATIC, CV, OSC = C.MS, C.STATIC, C.CV, C.OSC
F_LAB = 2.1475e9

# ------------------------------------------------------------------------------------------------ waveforms (EXAMPLES)
SAW_LAB = wf.make_waveform(wf.example_lab_like())                         # 2.1475 GHz, 505 MHz, 20 ms, no idle
SAW_IDLE = wf.SawtoothFMCW(2.1475e9, 505e6, 2.0 ** -6, 2.0 ** -8)         # ramp 15.625 ms + idle 3.906 ms (binary exact)
TRI_LAB = wf.TriangleFMCW(2.1475e9, 505e6, 20e-3)
SFCW_LAB = wf.example_sfcw_band_matched()                                 # 100 x 5.05 MHz steps of 200 us
CW_LAB = wf.CWWaveform(2.4e9)
# scaled: c = 1000 m/s, kHz carrier. T_rep and the periods are binary exact so that the accepted repetition labels are unambiguous
SAW_SC = wf.SawtoothFMCW(1000.0, 4000.0, 2.0 ** -7, 2.0 ** -9)
TRI_SC = wf.TriangleFMCW(1000.0, 4000.0, 2.0 ** -7)
SFCW_SC = wf.SteppedFrequencyWaveform(1000.0, 500.0, 8, 2.0 ** -8)
CW_SC = wf.CWWaveform(1000.0)
C_SC = 1000.0

# the lab-like scenes: oscillation = the researcher's 0.2 Hz (every other value an EXAMPLE)
LAB_OSC = MS(OSC(1.5, 3.0e-3, 0.2, 0.7, 0.3), 0.7 * cmath.exp(1j), 2.0)
LAB_HET = [LAB_OSC, MS(STATIC(2.2), 0.4 * cmath.exp(-2j), 0.5), MS(CV(1.8, 0.05, 0.2), 1.0, 1.0),
           MS(OSC(2.6, 0.01, 0.2, 1.9, 0.0), 0.5 * cmath.exp(0.4j), 1.0)]


def ant(f_ref):
    return C.rx_ant(f_ref=f_ref)


def lab_cfg(w, model, specs, *, mixer=C.MIX_MULT, iq=None, delays=None, leakage=None, c=None, f_ref=None, scene_kw=None, **kw):
    sc_kw = dict(scene_kw or {})
    if c is not None:
        sc_kw["c"] = c
    return C.cfgx(w, specs, model, mixer=mixer, iq=iq, delays=delays, leakage=leakage,
                  antenna=ant(float(w.f_min) + 0.5 * float(w.bandwidth) if f_ref is None else f_ref), scene_kw=sc_kw, **kw)

def lab_instants(n=240, t0=0.1, t1=15.0, seed=7, margin=2.0e-6, cfg=None):
    """Random instants in [t0, t1] s (the lab record: 3 periods of 0.2 Hz); instants whose waveform segment boundaries (of t - tau_lo, of
    u = t - tau_rx, of every echo transmit time and of every leakage path delay) are closer than `margin` are redrawn: they are
    masked / ambiguous in the accepted code (Stage 1 coincidence tolerance, Stage 3.5 mask)."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(t0, t1, 3 * n))
    if cfg is not None:
        d = cfg.delays
        extra = [float(p.delay_s) if p.mechanism == "tx_rx_coupling" else float(d.lo_delay_s + p.delay_s) for p in cfg.leakage.paths]
        ph = O.SceneOracle(cfg.scene).phases(t, d.rx_delay_s, d.lo_delay_s, extra_delays=extra)
        t = t[ph["boundary"] > margin]
    return t[:n]

# ------------------------------------------------------------------------------------------------ the E3b phase budget
def lag_budget(sc, orc, ph, t, tau_rx):
    """(N, n) EMPIRICAL-EXTENSION transcription of the E3b phase-lag budget (module docstring of motion_scene) for every row:
        CW:    4 eps 2 pi f0 tau + 2 pi f0 dtau + off0
        other: 16 eps 2 pi f_max (T_rep + tau) + 2 pi f_max dtau + 2 pi |f(u) - f_echo| 2 eps |t| + 2 pi |f(u) - f(t_tx)| 2 eps |t|
               [SFCW coherent, f(u) != f(t_tx): + 8 eps 2 pi B |t|] + off0
        off0 = 4 eps (|phi0| + |theta_TX|), dtau = 64 eps range_scale / (c - vmax) (E3a delay budget; Stage 3.5 margin for the
        constant-velocity rows is of the same order: used as the same formula).  f_echo = kappa f(t_tx)."""
    N, n = ph["tau"].shape
    w = orc.wave
    out = np.zeros((N, n))
    c = orc.c
    phi0, th = float(w.phi0), float(w.theta_tx)
    off0 = 4.0 * EPS * (abs(phi0) + abs(th))
    for i, td in enumerate(orc.targets):
        if td.kind == "osc":
            vmax, scale = TWO_PI * float(td.fm) * float(td.xr), float(td.Rm + td.xr)
        elif td.kind == "cv":
            vmax, scale = abs(float(td.v)), float(td.R) + abs(float(td.v)) * 20.0
        else:
            vmax, scale = 0.0, float(td.R)
        dtau = 64.0 * EPS * scale / (c - vmax)
        for k in range(n):
            tau = ph["tau"][i, k]
            if w.kind == "cw":
                out[i, k] = 4.0 * EPS * TWO_PI * w.f_max * tau + TWO_PI * w.f_max * dtau + off0
                continue
            u = float(t[k]) - tau_rx
            t_tx = u - tau
            f_now, f_then = float(w.frequency(O.mpf(u))), float(w.frequency(O.mpf(t_tx)))
            beta = vmax / c
            f_echo_gap = abs(f_now - f_then * (1.0 - beta) / (1.0 + beta)) if td.kind == "osc" else abs(f_now - f_then)
            b = 16.0 * EPS * TWO_PI * w.f_max * (w.T_rep + tau) + TWO_PI * w.f_max * dtau
            b += TWO_PI * f_echo_gap * 2.0 * EPS * abs(u) + TWO_PI * abs(f_now - f_then) * 2.0 * EPS * abs(u)
            if w.kind == "sfcw" and w.model == "coherent" and f_now != f_then:
                b += 8.0 * EPS * TWO_PI * (w.f_max - w.f_min) * abs(u)
            out[i, k] = b + off0
    return out


# ------------------------------------------------------------------------------------------------ the oracle of the channels
class Oracle:
    """Independent channels of an ExtendedMixerConfig at the instants t. `r` is only used for the amplitudes V_i (accepted Stage 4)
    and for the bounds that enter the tolerance; every phase / combination is re-derived here."""

    def __init__(self, cfg, r, t, quasi_static=False):
        self.cfg, self.r, self.t = cfg, r, np.asarray(t, dtype=float)
        self.sc = cfg.scene
        self.orc = O.SceneOracle(self.sc, quasi_static)
        d, mix, L = cfg.delays, cfg.mixer, cfg.leakage
        self.tau_rx, self.tau_lo = d.rx_delay_s, d.lo_delay_s
        self.tauL = []
        for p in L.paths:
            self.tauL.append(float(p.delay_s) if p.mechanism == "tx_rx_coupling" else float(self.tau_lo + p.delay_s))
        self.ph = self.orc.phases(self.t, self.tau_rx, self.tau_lo, extra_delays=self.tauL)
        chain = cfg.chain if cfg.chain is not None else None
        self.Theta = 0.0 if chain is None else float(sum(s.insertion_phase_rad for s in chain.stages))
        self.R_RF = float(r.stage4.output_impedance_ohm)
        if mix.model == "multiplier":
            self.g, self.A_lo = mix.k_m_per_v * mix.lo_amplitude_v / 2.0, mix.lo_amplitude_v
        else:
            self.g, self.A_lo = math.sqrt(10.0 ** (mix.conversion_gain_db / 10.0) * mix.if_impedance_ohm / self.R_RF), float("nan")
        self.rho = 1.0 if mix.sum_to_difference_ratio is None else mix.sum_to_difference_ratio
        self.V = np.asarray(r.stage4.chain_result.target_output_voltage_peak_v, dtype=float)
        iq = cfg.iq
        self.branches = {"i": (mix.lo_phase_rad, 1.0)}
        self.offsets = {"i": 0.0, "q": 0.0}
        if iq is not None:
            self.branches["q"] = (mix.lo_phase_rad + math.pi / 2.0 + iq.phase_error_rad, 1.0 + iq.gain_error)
            self.offsets = {"i": iq.dc_offset_i_v, "q": iq.dc_offset_q_v}

    # ---- per-branch terms
    def target_diff(self, br):
        th, k = self.branches[br]
        return k * self.g * self.V * np.cos(self.ph["P"] - self.Theta - th)                 # (N, n)

    def target_sum(self, br):
        th, k = self.branches[br]
        return k * self.rho * self.g * self.V * np.cos(self.ph["S"] - self.Theta + th)

    def _leak_consts(self, p, th_k):
        th_port = self.branches[p.lo_port][0]
        if p.mechanism == "tx_rx_coupling":
            return th_k - p.phase_rad, p.phase_rad
        return (th_k - th_port) - p.phase_rad, th_port + p.phase_rad

    def leak_diff(self, br):
        th, k = self.branches[br]
        rows = []
        for j, p in enumerate(self.cfg.leakage.paths):
            ck, _ = self._leak_consts(p, th)
            rows.append(k * self.g * p.amplitude_v * np.cos(self.ph["LO"] - self.ph["phi_extra"][self.tauL[j]] + ck))
        return np.array(rows).reshape((len(rows), self.t.size))

    def leak_sum(self, br):
        th, k = self.branches[br]
        rows = []
        for j, p in enumerate(self.cfg.leakage.paths):
            _, aeff = self._leak_consts(p, th)
            rows.append(k * self.rho * self.g * p.amplitude_v * np.cos(self.ph["phi_extra"][self.tauL[j]] + self.ph["LO"] + th + aeff))
        return np.array(rows).reshape((len(rows), self.t.size))

    def feedthrough(self, br):
        th, _ = self.branches[br]
        rows = []
        for fp in self.cfg.leakage.feedthrough:
            a, chi = fp.voltage_ratio, fp.phase_rad
            if fp.source == "lo":
                rows.append(a * self.A_lo * np.cos(self.ph["LO"] + th + chi))
            else:
                v = np.sum(self.V * np.cos(self.ph["E"] - self.Theta + chi), axis=0)
                for j, p in enumerate(self.cfg.leakage.paths):
                    _, aeff = self._leak_consts(p, th)
                    v = v + p.amplitude_v * np.cos(self.ph["phi_extra"][self.tauL[j]] + aeff + chi)
                rows.append(a * v)
        return np.array(rows).reshape((len(rows), self.t.size))

    # ---- channels
    def difference(self, br):
        return np.sum(self.target_diff(br), axis=0) + np.sum(self.leak_diff(br), axis=0) + self.offsets[br]

    def total(self, br):
        return self.difference(br) + np.sum(self.target_sum(br), axis=0) + np.sum(self.leak_sum(br), axis=0) \
            + np.sum(self.feedthrough(br), axis=0)

    def z(self):
        return self.difference("i") + 1j * self.difference("q")

    def z_total(self):
        return self.total("i") + 1j * self.total("q")

    def z_targets(self):
        """per-target representation z_i = diff_I,i + j diff_Q,i (offsets excluded)"""
        return self.target_diff("i") + 1j * self.target_diff("q")

    # ---- DERIVED tolerance of the difference channel
    def row_phase_error(self):
        """(N, n) phase error budget of each target row: exposed E3b DERIVED bound where finite, else the transcribed budget; plus the
        accepted 5.3 hardware bound; plus rounding of the delay path 8 eps (|P| + |Theta| + 8)."""
        r = self.r
        exposed = np.asarray(r.phase_lag_error_bound_rad, dtype=float)
        trans = lag_budget(self.sc, self.orc, self.ph, self.t, self.tau_rx)
        lag = np.where(np.isfinite(exposed), exposed, trans)
        T = r.targets
        hw = np.asarray((T.i_branch if r.architecture == "iq" else T).hardware_phase_error_bound_rad, dtype=float)
        hw = np.where(np.isfinite(hw), hw, 0.0)
        return lag + hw[None, :] + self.instant_rounding_phase() + 8.0 * EPS * (np.abs(self.ph["P"]) + abs(self.Theta) + 8.0)

    def instant_rounding(self):
        """r_k = (t_k - tau_rx) - fl(t_k - tau_rx): the EXACT rounding of the antenna-port instant u_hat the accepted blocks evaluate the scene at
        (exact rational arithmetic; the accepted result reports it as `rf_instant_rounding_s`)."""
        from fractions import Fraction as Fr
        return np.array([float(Fr(float(tk)) - Fr(self.tau_rx) - Fr(float(tk - self.tau_rx))) for tk in self.t])

    def instant_rounding_phase(self):
        """(N, n) DERIVED phase error of a target row caused by evaluating the scene at u_hat instead of u = u_hat + r: the Taylor expansion of the
        phase lag L(u): |L(u_hat) - L(u)| <= |dL/du| |r| + (1/2) max|d2L/du2| r^2, dL/du = 2 pi (f_TX(u) - f_echo(u)) (oracle) and
        |d2L/du2| <= 2 pi (slope + |kappa'| f) ~ 2 pi slope (inside a segment). Zero for r = 0 (|t| < 2^20 s with a power-of-two delay)."""
        r = np.abs(self.instant_rounding())
        return np.abs(self.ph["dLdu"]) * r[None, :] + math.pi * (self.orc.wave.slope_max + 1.0) * (r ** 2)[None, :]

    def tol_difference(self, br):
        th, k = self.branches[br]
        amp = k * self.g * self.V
        tol = np.sum(amp * (self.row_phase_error() + 4.0 * EPS * (np.abs(self.ph["P"]) + abs(self.Theta) + abs(th) + 2.0)), axis=0)
        tol = tol + 8.0 * EPS * np.sum(amp, axis=0)
        for j, p in enumerate(self.cfg.leakage.paths):
            lb = np.asarray(self.r.signal.leakage_phase_error_bound_rad, dtype=float)[j]
            lb = np.where(np.isfinite(lb), lb, 0.0)
            tol = tol + k * self.g * p.amplitude_v * (lb + 8.0 * EPS * (np.abs(self.ph["LO"]) + abs(th) + 8.0))
            tol = tol + 8.0 * EPS * k * self.g * p.amplitude_v
        return tol + 8.0 * EPS * (abs(self.offsets[br]) + 1.0e-3 * 0.0)

    def tol_sum(self, br):
        """sum term: the sum phase carries the error of the TX phase at two instants: 2 x the row budget + sampling-guard-free."""
        th, k = self.branches[br]
        amp = k * self.rho * self.g * self.V
        tol = np.sum(amp * (2.0 * self.row_phase_error() + 4.0 * EPS * (np.abs(self.ph["S"]) + abs(self.Theta) + abs(th) + 2.0)), axis=0)
        for j, p in enumerate(self.cfg.leakage.paths):
            tol = tol + k * self.rho * self.g * p.amplitude_v * 4.0 * EPS * (np.abs(self.ph["LO"]) + abs(th) + 8.0)
        return tol + 8.0 * EPS * np.sum(amp, axis=0)

    def tol_feed(self, br):
        th, k = self.branches[br]
        tol = np.zeros(self.t.size)
        for fp in self.cfg.leakage.feedthrough:
            a, chi = fp.voltage_ratio, fp.phase_rad
            if fp.source == "lo":
                tol = tol + a * self.A_lo * (4.0 * EPS * (np.abs(self.ph["LO"]) + abs(th) + abs(chi) + 8.0) + 8.0 * EPS)
            else:
                tol = tol + a * np.sum(self.V * (self.row_phase_error() + 4.0 * EPS * (np.abs(self.ph["E"]) + abs(self.Theta) + abs(chi) + 2.0)), axis=0)
                for j, p in enumerate(self.cfg.leakage.paths):
                    tol = tol + a * p.amplitude_v * 4.0 * EPS * (np.abs(self.ph["phi_extra"][self.tauL[j]]) + 16.0)
                tol = tol + 8.0 * EPS * a * np.sum(self.V, axis=0)
        return tol

    def tol_total(self, br):
        return self.tol_difference(br) + self.tol_sum(br) + self.tol_feed(br)

def pair_err(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.abs(a - b)


def run(cfg, t, **kw):
    return em.simulate(cfg, t, **kw)


def test_fixture_lab_scene_runs_and_oracle_agrees_for_cw():
    cfg = lab_cfg(CW_LAB, None, LAB_HET, iq=C.IQ_BAD, delays=md.DelayConfig(2e-9, 1e-9))
    t = lab_instants(40, cfg=cfg)
    r = run(cfg, t)
    o = Oracle(cfg, r, t)
    assert np.all(np.isfinite(r.z_v)) and np.max(np.abs(r.z_v - o.z())) <= np.max(o.tol_difference("i") + o.tol_difference("q"))





