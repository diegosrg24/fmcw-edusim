"""A1a_compute test helpers (fmcwsim/lab_compute_a.py): cached states and plot data, a fingerprint of a plot (for 'does this control move this output'), and the INDEPENDENT oracles
(direct fmcwsim calls with a hand-built configuration, closed forms). No test here; SYNTHETIC."""
import hashlib
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_lab_chain_common as T  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_a as A  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402

C0 = 299792458.0
FOUR_PI = 4.0 * math.pi
ALL_PLOTS = tuple(p for ps in A.PLOT_IDS.values() for p in ps)
_PD = {}
_RUN = {}


def lab():
    return L.default_state("lab_class_example")


def scaled():
    return L.default_state("scaled_educational")


def scaled_view():
    """The scaled default scene with the generator view fitted to the scene (whole repetitions: envelope, f_s = 8 kHz, 196 samples)."""
    st = scaled()
    return L.set_fields(st, A.suggest_view(st))


def scaled_rf():
    """The scaled scene with an RF view of two whole repetitions (f_s = 20 kHz, 490 samples)."""
    st = L.set_field(scaled(), "generator.spectrum_representation", "rf")
    return L.set_fields(st, A.suggest_view(st))


def preset(name):
    return L.preset_state(name)


def sets(state, items):
    return L.set_fields(state, dict(items))


def pd(plot_id, state, options=None, results=None):
    """A cached PlotData (cache key: the state JSON, the plot, the options); results is not part of the key (pass it only when it is the natural one)."""
    key = (plot_id, state.to_json(), repr(sorted((options or {}).items())), results is None)
    if key not in _PD:
        _PD[key] = A.plot_data(plot_id, state, results, options)
    return _PD[key]


def run_upto(state, block="B3", explicit=False):
    k = (state.to_json(), block, explicit)
    if k not in _RUN:
        _RUN[k] = C.ChainRunner().run(state, block, explicit=explicit)
    return _RUN[k]


def fingerprint(plot) -> str:
    """A hash of everything a plot shows: status, every series (name, unit, x, y), annotations and the derived values."""
    h = hashlib.sha256()
    h.update(plot.status.encode())
    for s in plot.series:
        h.update(s.name.encode())
        h.update(np.ascontiguousarray(s.x).tobytes())
        h.update(np.ascontiguousarray(s.y).tobytes())
    for a in plot.annotations:
        h.update(repr((a.kind, a.name, a.x, a.y, a.panel)).encode())
    for k in sorted(plot.derived):
        d = plot.derived[k]
        h.update(repr((k, d.value, d.status)).encode())
    return h.hexdigest()


def fingerprint_all(state, options=None) -> dict:
    opt = options or {}
    return {p: fingerprint(A.plot_data(p, state, None, opt.get(p))) for p in ALL_PLOTS}


# ============================================================================== independent oracles
def d_wave(state):
    return T.d_waveform(state)


def law_time(state):
    """The default time axis of the frequency plot, written from the raw state: 3 repetitions (1 ms for CW), 1201 points."""
    g = state.generator
    if g.kind == "cw":
        span = 1.0e-3
    elif g.kind == "sfcw":
        span = 3.0 * (g.sfcw_n_steps * g.sfcw_t_step_s)
    elif g.kind == "triangle":
        span = 3.0 * (2.0 * g.chirp_s)
    else:
        span = 3.0 * (g.chirp_s + g.idle_s)
    return np.linspace(0.0, span, 1201)


def closed_form_frequency(state, t):
    """f(t) of the generator from the DEFINITION of the waveform (left-closed segments), independent of fmcwsim."""
    g = state.generator
    if g.kind == "cw":
        return np.full_like(t, g.f0_hz)
    if g.kind == "sfcw":
        T_rep = g.sfcw_n_steps * g.sfcw_t_step_s
        tau = np.mod(t, T_rep)
        k = np.floor(tau / g.sfcw_t_step_s)
        return g.f0_hz + k * g.sfcw_step_hz
    S = g.bandwidth_hz / g.chirp_s
    if g.kind == "sawtooth":
        tau = np.mod(t, g.chirp_s + g.idle_s)
        return np.where(tau < g.chirp_s, g.f0_hz + S * tau, g.f0_hz)
    tau = np.mod(t, 2.0 * g.chirp_s)
    return np.where(tau < g.chirp_s, g.f0_hz + S * tau, g.f0_hz + g.bandwidth_hz - S * (tau - g.chirp_s))


def boundary_free(state, t, tol):
    """Boolean mask of the instants farther than `tol` from every segment boundary of the generator (where a floating-point rounding of the left-closed rule cannot matter)."""
    g = state.generator
    if g.kind == "cw":
        return np.ones_like(t, dtype=bool)
    if g.kind == "sfcw":
        edge = g.sfcw_t_step_s
        tau = np.mod(t, edge)
    elif g.kind == "sawtooth":
        tau = np.mod(t, g.chirp_s + g.idle_s)
        d = np.minimum(np.abs(tau - g.chirp_s), np.minimum(tau, g.chirp_s + g.idle_s - tau))
        return d > tol
    else:
        tau = np.mod(t, g.chirp_s)
        edge = g.chirp_s
    return np.minimum(tau, edge - tau) > tol


def first_ramp_phase(state, t):
    """The phase of the generator on the FIRST up-ramp (0 <= t < Tc) of a chirp: phi0 + 2 pi (f0 t + S t^2 / 2): the integral of the frequency, written from the definition."""
    g = state.generator
    S = g.bandwidth_hz / g.chirp_s
    return g.phi0_rad + 2.0 * np.pi * (g.f0_hz * t + 0.5 * S * t ** 2)


def saw_phase(state, t):
    """The phase of a SAWTOOTH generator (with idle time, any number of repetitions) from the definition: the integral of f(t) = f0 + S tau on the ramp and f0 in the idle
    segment. phase_model 'vco' accumulates the phase of the earlier repetitions; 'reset' restarts at phi0 at every repetition. Independent of fmcwsim."""
    g = state.generator
    assert g.kind == "sawtooth"
    S = g.bandwidth_hz / g.chirp_s
    T = g.chirp_s + g.idle_s
    ramp = 2.0 * np.pi * (g.f0_hz * g.chirp_s + 0.5 * S * g.chirp_s ** 2)               # phase gained on one ramp
    rep = ramp + 2.0 * np.pi * g.f0_hz * g.idle_s                                          # phase gained over one repetition
    k = np.floor(t / T)
    tau = t - k * T
    local = np.where(tau < g.chirp_s, 2.0 * np.pi * (g.f0_hz * tau + 0.5 * S * tau ** 2), ramp + 2.0 * np.pi * g.f0_hz * (tau - g.chirp_s))
    base = k * rep if g.phase_model == "vco" else 0.0
    return g.phi0_rad + base + local


def tx_chain_oracle(state, A_in=None):
    """tx_chain.TransmitChain written from the raw fields (not through lab_chain)."""
    from fmcwsim import antenna as ea
    from fmcwsim import transmitter as et
    from fmcwsim import tx_chain as ec
    t = state.tx
    w = d_wave_for(state)
    if t.chain_declared:
        return ec.TransmitChain(w, et.TxConfig(gain_db=t.gain_db, phase_rad=t.phase_rad, R_load=t.r_load_ohm), ea.AntennaConfig(t.antenna_directivity_dbi, t.antenna_efficiency),
                                A_in=t.a_in_v if A_in is None else A_in)
    return ec.TransmitChain(w, None, None, A_in=t.a_in_v if A_in is None else A_in)


def d_wave_for(state):
    return T.d_waveform(state)


def phase_kwargs(state):
    g = state.generator
    kw = {"phi0": g.phi0_rad}
    if not (g.kind == "cw" and g.phase_model == "vco"):
        kw["model"] = g.phase_model
    return kw
