"""Shared helpers of the A0c lab-chain tests (fmcwsim/lab_chain.py): cached chain runs, field-by-field comparison of engine objects, and an INDEPENDENT construction of the engine objects
of a LabState (the oracle: written here from the raw field values, it does not call any builder of lab_chain). No test here; SYNTHETIC."""
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmcwsim import adc as eadc  # noqa: E402
from fmcwsim import antenna as eant  # noqa: E402
from fmcwsim import ext_chain as ec  # noqa: E402
from fmcwsim import ext_mixer as em  # noqa: E402
from fmcwsim import if_cascade as ecas  # noqa: E402
from fmcwsim import if_filter as eflt  # noqa: E402
from fmcwsim import iq as eiq  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import mixer as emx  # noqa: E402
from fmcwsim import mixer_delay as emd  # noqa: E402
from fmcwsim import motion_scene as ems  # noqa: E402
from fmcwsim import motion_target as emt  # noqa: E402
from fmcwsim import receiver as erx  # noqa: E402
from fmcwsim import rx_chain as erc  # noqa: E402
from fmcwsim import transmitter as etx  # noqa: E402
from fmcwsim import waveform as ewf  # noqa: E402

BLK = L.BLOCKS
SCALED_SAW = "ref_sawtooth_iq_single_scaled_noif"
SCALED_SAW_IF = "ref_sawtooth_iq_single_scaled_if"
_RUNS = {}


def setm(state, **kv):
    """set_field for dotted paths given as keyword-friendly dict keys with '__' instead of '.' (targets[t1] paths use `setp`)."""
    for k, v in kv.items():
        state = L.set_field(state, k.replace("__", "."), v)
    return state


def setp(state, items):
    for k, v in items:
        state = L.set_field(state, k, v)
    return state


def preset(name):
    """A preset state (lab_core.preset_state)."""
    return L.preset_state(name)


def short(state, n_rep=40):
    """The same state with a SHORT record of whole repetitions (chirp / SFCW) of n_rep repetitions (fast tests)."""
    g, rec = state.generator, state.record
    if g.kind in ("sawtooth", "triangle", "sfcw"):
        spb = int(round(g.t_rep_s * rec.fs_hz))
        return L.set_field(state, "record.n_samples", max(16, spb * n_rep))
    return L.set_field(state, "record.n_samples", 400)


def run_state(state, key=None, **kw):
    """A cached full ChainRun (explicit=True) of a state (cache key: the JSON of the state + kw)."""
    k = (state.to_json(), tuple(sorted(kw.items())) if key is None else key)
    if k not in _RUNS:
        _RUNS[k] = C.ChainRunner().run(state, "B9", explicit=True, **kw)
    return _RUNS[k]


def run_preset(name):
    return run_state(preset(name))


def same(a, b):
    """Bitwise equality of two arrays (NaN equal NaN)."""
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def walk(a, b, path="", out=None, rtol=0.0):
    """Differences between two engine objects (dataclasses / plain objects of fmcwsim): [(path, a, b)] where floats differ by more than `rtol` (relative)."""
    out = [] if out is None else out
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        if type(a) is not type(b):
            out.append((path, type(a).__name__, type(b).__name__))
            return out
        for f in dataclasses.fields(a):
            walk(getattr(a, f.name), getattr(b, f.name), path + "." + f.name, out, rtol)
    elif isinstance(a, (tuple, list)) and not isinstance(a, str):
        if not isinstance(b, (tuple, list)) or len(a) != len(b):
            out.append((path, "len", len(a), None if not isinstance(b, (tuple, list)) else len(b)))
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out, rtol)
    elif isinstance(a, np.ndarray):
        if not (isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")):
            out.append((path, "array", "array"))
    elif isinstance(a, (int, float, complex)) and not isinstance(a, bool):
        both_nan = isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)
        if a != b and not both_nan and not (isinstance(b, (int, float, complex)) and abs(a - b) <= rtol * max(abs(a), abs(b))):
            out.append((path, a, b))
    elif hasattr(a, "__dict__") and type(a).__module__.startswith("fmcwsim"):
        if type(a) is not type(b):
            out.append((path, type(a).__name__, type(b).__name__))
            return out
        for k, v in vars(a).items():
            walk(v, getattr(b, k, None), path + "." + k, out, rtol)
    elif hasattr(a, "items") and hasattr(b, "items"):
        if set(a) != set(b):
            out.append((path, sorted(a), sorted(b)))
        else:
            for k in a:
                walk(a[k], b[k], f"{path}[{k!r}]", out, rtol)
    else:
        try:
            if bool(a != b):
                out.append((path, repr(a)[:50], repr(b)[:50]))
        except Exception:
            pass
    return out


# ============================================================================== independent construction of the engine objects of a state (the oracle)
def d_waveform(st):
    g = st.generator
    if g.kind == "cw":
        return ewf.CWWaveform(g.f0_hz)
    if g.kind == "sfcw":
        return ewf.SteppedFrequencyWaveform(g.f0_hz, g.sfcw_step_hz, g.sfcw_n_steps, g.sfcw_t_step_s)
    idle = g.idle_s if g.kind == "sawtooth" else 0.0
    return ewf.make_waveform(ewf.ChirpConfig(f0=g.f0_hz, B=g.bandwidth_hz, Tc=g.chirp_s, T_idle=idle, waveform=g.kind, K_v=g.k_v_hz_per_v, V0=g.v0_v))


def d_targets(st):
    out = []
    for t in st.targets.enabled:
        gam = complex(t.reflection_mag * math.cos(t.reflection_phase_rad), t.reflection_mag * math.sin(t.reflection_phase_rad))
        if t.motion == "static":
            tr = emt.StaticTrajectory(t.range_m)
        elif t.motion == "constant_velocity":
            tr = emt.ConstantVelocityTrajectory(t.range_m, t.velocity_mps)
        else:
            tr = emt.SinusoidalTrajectory(t.range_m, t.osc_amplitude_m, t.osc_frequency_hz, t.osc_phase_rad, 0.0)
        out.append(emt.MotionTargetSpec(tr, gam, t.rcs_m2))
    return tuple(out)


def d_scene(st):
    t, g = st.tx, st.generator
    tx_cfg = etx.TxConfig(gain_db=t.gain_db, phase_rad=t.phase_rad, R_load=t.r_load_ohm) if t.chain_declared else None
    ant_cfg = eant.AntennaConfig(t.antenna_directivity_dbi, t.antenna_efficiency) if t.chain_declared else None
    pm = None if g.kind == "cw" else g.phase_model                                               # the reference scenarios pass no phase model for the CW generator
    return ems.MotionSceneConfig(d_waveform(st), tx_cfg, ant_cfg, t.a_in_v, d_targets(st), st.propagation.delay_model, pm, g.phi0_rad, st.propagation.c_mps)


def d_rx_chain(st):
    r = st.rx
    stg = [erc.RxStage.from_db("LNA", r.lna_gain_db), erc.RxStage.from_db("cable", -r.cable_loss_db)]
    if r.matching_r_out_ohm is not None:
        stg.append(erc.RxStage("1:4 transformer", 1.0, r_out_ohm=r.matching_r_out_ohm))
    stg.append(erc.RxStage("phase stage", 1.0, insertion_phase_rad=r.phase_stage_rad))
    return erc.ReceiverChainConfig(r.reference_impedance_ohm, tuple(stg))


def d_mixer_config(st, scene=None):
    r, m = st.rx, st.mixer
    ant = erx.ReceiveAntennaConfig(10.0 ** (r.gain_dbi / 10.0), r.f_ref_hz, r.law, aperture_size_m=r.aperture_size_m)
    if m.model == "multiplier":
        mx = emx.MixerConfig("multiplier", k_m_per_v=m.k_m_per_v, lo_amplitude_v=m.lo_amplitude_v, if_impedance_ohm=m.if_impedance_ohm, lo_phase_rad=m.lo_phase_rad)
    else:
        mx = emx.MixerConfig("conversion_gain", conversion_gain_db=m.conversion_gain_db, if_impedance_ohm=m.if_impedance_ohm, lo_phase_rad=m.lo_phase_rad,
                             sum_to_difference_ratio=m.sum_to_difference_ratio)
    iq = eiq.IQConfig(m.iq_gain_error, m.iq_phase_error_rad, m.iq_dc_offset_i_v, m.iq_dc_offset_q_v) if m.architecture == "iq" else None
    return em.ExtendedMixerConfig(d_scene(st) if scene is None else scene, ant, mx, chain=d_rx_chain(st), iq=iq, delays=emd.DelayConfig(m.rx_delay_s, m.lo_delay_s), output=m.output)


def d_if_chain(st):
    f = st.if_chain
    lp = eflt.design(f.lpf_family, f.lpf_order, f.lpf_fc_hz, kind="lowpass", ripple_db=f.lpf_ripple_db if f.lpf_family == "chebyshev1" else None)
    hp = eflt.design(f.hpf_family, f.hpf_order, f.hpf_fc_hz, kind="highpass") if f.hpf_enabled else None
    return ecas.IFChain(hpf=hp, gain_v=f.gain_v, lpf=lp, e_n_v_per_sqrt_hz=f.e_n_v_per_sqrt_hz)


def d_scenario(st, with_dsp=False):
    """ext_chain.Scenario of a state without E2 patterns / noise (independent construction); IF chain as OscSweptIFSpec for a swept waveform, ADC ideal (no impairments)."""
    cfg = d_mixer_config(st)
    f, a, rec = st.if_chain, st.adc, st.record
    ifs = None
    if f.enabled:
        kw = dict(output_tolerance_v=f.output_tolerance_v, initial_state=f.initial_state, period_s=f.period_s, input_error_bound_v=f.input_error_bound_v, noise=f.noise,
                  settling_ratio=f.settling_ratio, settling_policy=f.settling_policy)
        if st.generator.kind != "cw" and f.oscillating_swept == "derived":
            ifs = ec.OscSweptIFSpec(d_if_chain(st), oscillating_swept="derived", **kw)
        else:
            ifs = ec.IFSpec(d_if_chain(st), **kw)
    adc = ec.ADCSpec(eadc.ADCConfig(a.n_bits, a.v_ref_v, a.input_range), clock=a.clock, oversample=rec.oversample, analog_noise_sigma_v=a.analog_noise_sigma_v) if a.enabled else None
    pol = "placeholder_zero" if st.generator.kind in ("sawtooth", "triangle") else "refuse"
    return ec.Scenario(cfg, rec.fs_hz, rec.n_samples, rec.t0_s, "oracle", None, ifs, adc, (), (), pol)


def d_grid(st):
    rec = st.record
    M, n = rec.oversample, rec.n_samples
    return rec.t0_s + np.arange(n * M, dtype=float) / (M * rec.fs_hz), rec.t0_s + np.arange(n, dtype=float) / rec.fs_hz
