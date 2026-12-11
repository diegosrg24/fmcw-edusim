"""PB6b -- shared fixtures and the INDEPENDENT ORACLE of the PERIODIC START of an oscillating swept / stepped scene (ext_if.propagate(..., initial_state='periodic')).
SYNTHETIC; every scene, chain and gain is an EXAMPLE; laboratory values are UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case.

The oracle never calls ext_if, ext_if_swept, ext_mixer, if_iq or motion_target. It reuses the PB1 oracle (tests/test_ext_b1_common.py: retarded-time root solved
there and checked against mpmath, Stage 1 phase definitions re-derived, exact beat input, exact first-order-hold LTI response of the SCIPY analog designs with the
input jumps exact) and adds ONLY the periodic steady state:
    x_0 = (I - e^{A T_p})^-1 x_rest(T_p),     e^{A T_p} = scipy.linalg.expm of the WHOLE period (not a product of cell maps),
    x_rest(T_p) = the exact state at t_0 + T_p of the response FROM REST to the exact input over [t_0, t_0 + T_p] (jumps exact),
which is the exact state of the chain at t_0 when the input repeats with T_p for all time. The response from x_0 is then compared with the module.
"""
import math

import numpy as np
import scipy.linalg as sla

import test_ext_b1_common as B
import test_ext_e5_common as C5
import test_ext_e6_common as E
from fmcwsim import ext_if as ei
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import waveform as wf

EPS = B.EPS
TWO_PI = B.TWO_PI
T0 = 3.0 * 2.0 ** -24
# ------------------------------------------------------------------------------------------------------ scaled waveforms with power-of-two periods
# T_rep = 5 * 2^-9 (sawtooth with idle: Tc = 2^-7, T_idle = 2^-9), 2^-7 (sawtooth without idle), 2^-6 (triangle), 20 ms (SFCW example_sfcw_scaled(2.5 ms)).
# Power-of-two durations make a sample grid of step 2^-17 hit t_0 + T_p exactly, which the accepted propagator requires.
WAVES = {
    "saw_idle": (lambda: wf.make_waveform(wf.ChirpConfig(f0=1.0e3, B=4.0e3, Tc=2.0 ** -7, T_idle=2.0 ** -9, waveform="sawtooth", K_v=1.0e3, V0=0.0)),
                 "sawtooth", "vco", 2.0 ** -18),
    "saw_noidle": (lambda: wf.make_waveform(wf.ChirpConfig(f0=1.0e3, B=4.0e3, Tc=2.0 ** -7, T_idle=0.0, waveform="sawtooth", K_v=1.0e3, V0=0.0)),
                   "sawtooth", "vco", 2.0 ** -18),
    "saw_reset": (lambda: wf.make_waveform(wf.ChirpConfig(f0=1.0e3, B=4.0e3, Tc=2.0 ** -7, T_idle=2.0 ** -9, waveform="sawtooth", K_v=1.0e3, V0=0.0)),
                  "sawtooth", "reset", 2.0 ** -18),
    "triangle": (lambda: wf.make_waveform(wf.ChirpConfig(f0=1.0e3, B=4.0e3, Tc=2.0 ** -7, T_idle=0.0, waveform="triangle", K_v=1.0e3, V0=0.0)),
                 "triangle", "vco", 2.0 ** -18),
    "sfcw_coherent": (lambda: wf.example_sfcw_scaled(2.5e-3), "sfcw", "coherent", 2.0e-6),
    "sfcw_continuous": (lambda: wf.example_sfcw_scaled(2.5e-3), "sfcw", "continuous", 2.0e-6),
    "sfcw_reset": (lambda: wf.example_sfcw_scaled(2.5e-3), "sfcw", "reset", 2.0e-6),
    # df T_step = 1.15 (T_step = 2.3 ms): df T_rep = 9.2 is NOT an integer, df (5 T_rep) = 46 is
    "sfcw_coherent_2p3": (lambda: wf.example_sfcw_scaled(2.3e-3), "sfcw", "coherent", 2.0e-6),
    "sfcw_continuous_2p3": (lambda: wf.example_sfcw_scaled(2.3e-3), "sfcw", "continuous", 2.0e-6),
}
CH_LP = cas.IFChain(lpf=flt.design("butterworth", 4, 1500.0))
CH_HP = cas.IFChain(hpf=flt.design("butterworth", 1, 100.0, kind="highpass"), lpf=flt.design("butterworth", 2, 1500.0), gain_v=2.0)
CH_3S = cas.IFChain(hpf=flt.design("butterworth", 1, 100.0, kind="highpass"), lpf=flt.design("butterworth", 2, 2000.0), gain_v=2.0,
                    post=(flt.design("bessel", 2, 3000.0),))
REFINE = 4


def case(name, *, N=1, M=1, x=0.01, R=0.5, phase=0.3, n_periods=2, iq=None, extra_specs=(), dt=None, t0=T0, cycles_override=None, ant=None, delays=True):
    """E5 result of a scaled (c = 1000 m/s) scene with ONE oscillating target of f_m = M / T_p, T_p = N T_rep, on the waveform `name`, over `n_periods` periods
    (n_periods T_p / dt + 1 samples; the grid contains t_0 + T_p). cycles_override: f_m T_rep given directly (a NON-commensurate scene). Returns
    (cfg, r, T_p, kind, model)."""
    mk, kind, model, dtd = WAVES[name]
    w = mk()
    dt = dtd if dt is None else dt
    T_rep = float(w.T_rep)
    T_p = N * T_rep
    f_m = M / T_p if cycles_override is None else cycles_override / T_rep
    specs = [B.osc_spec(R=R, x=x, f=f_m, ph=phase)] + list(extra_specs)
    cfg = B.scaled_cfg(kind, specs, wave=w, model=model, iq=iq, ant=ant, delays=delays)
    m = int(round(T_p / dt))
    n = n_periods * m + 1
    r = em.simulate(cfg, t0 + dt * np.arange(n))
    return cfg, r, T_p, kind, model


class SumScene:
    """Sum of the exact beat inputs of several targets (the mixer output is linear in the echoes): u = sum_j u_j; DC offsets of the I branch are in the
    first scene only (every `branch` view adds its own offset, so the offsets of the others are zeroed)."""

    def __init__(self, scenes):
        self.scenes = list(scenes)
        self.w, self.o = self.scenes[0].w, self.scenes[0].o

    def u(self, t):
        return sum(s.u(t) for s in self.scenes)


def static_scene_of(cfg, res, kind, model, index):
    """B.scene_of for a StaticTrajectory / v = 0 ConstantVelocityTrajectory target: the oracle trajectory has zero amplitude at the fixed range."""
    import cmath
    sc = cfg.scene
    spec = sc.targets[index]
    tr = spec.trajectory
    R0 = tr.range_m if isinstance(tr, C5.STATIC) else tr.range_ref_m
    w = sc.waveform
    if kind in ("sawtooth", "triangle"):
        cc = w.cfg
        wave = B.Wave(kind, model, f0=cc.f0, B=cc.B, Tc=cc.Tc, Tidle=cc.T_idle)
    else:
        wave = B.Wave("sfcw", model, f0=w.f0, df=w.df, N=w.N, Ts=w.T_step)
    osc = B.Osc(R0, 0.0, 1.0, 0.0, 0.0, sc.c)
    p = 1 if cfg.antenna.law == "constant_gain" else 0
    theta = cfg.chain.total_insertion_phase_rad if cfg.chain is not None else 0.0
    c_off = -cmath.phase(spec.reflection) + theta + cfg.mixer.lo_phase_rad
    s = B.Scene(wave, osc, tau_rx=cfg.delays.rx_delay_s, tau_lo=cfg.delays.lo_delay_s, p=p, g=float(res.voltage_conversion), c_off=c_off)
    t = np.asarray(res.t_s, dtype=float)
    env = np.abs(np.asarray(res.target_rf_phasor_v[index]))
    D, t_lo, t_tx, fe, Rr, same = s.parts(t)
    ok = np.isfinite(env) & ~np.asarray(res.uncertain)
    s.C = float(np.median(env[ok] * Rr[ok] ** 2 * fe[ok] ** p))
    return s


def multi_scene(cfg, res, kind, model, branch=None):
    """The independent description of a scene with several targets: sum over the targets (oscillating: B.scene_of; static / v = 0: static_scene_of)."""
    scs = []
    for j, spec in enumerate(cfg.scene.targets):
        scs.append(B.scene_of(cfg, res, kind, model, index=j) if isinstance(spec.trajectory, C5.OSC) else static_scene_of(cfg, res, kind, model, j))
    if branch is None:
        return SumScene(scs)
    return SumScene([s.branch(branch, cfg) if i == 0 else _no_offset(s.branch(branch, cfg)) for i, s in enumerate(scs)])


def _no_offset(s):
    s.offset = 0.0
    return s


def jumps_of(scn, t0, t1):
    out = np.unique(np.concatenate([B.jump_instants(s, t0, t1) for s in getattr(scn, "scenes", [scn])]))
    return out


# ------------------------------------------------------------------------------------------------------ oracle: periodic steady state
def periodic_oracle(chain, nodes, ul, ur, idx, k_end):
    """Exact response of `chain` (scipy designs) to the piecewise-linear exact input (one-sided limits at jumps) started in the PERIODIC STEADY STATE of the
    input over [nodes[0], nodes[k_end]] (the input repeats with T_p = nodes[k_end] - nodes[0] for all time): x_0 = (I - expm(A T_p))^-1 x_rest(T_p).
    Returns (y at the sample nodes idx, x_0, x_rest(T_p))."""
    A, Bv, C, D = B.chain_ss(chain)
    n = A.shape[0]
    cache = {}
    x = np.zeros(n)
    for k in range(k_end):
        Phi, G1, G2 = B._foh_maps(A, Bv, nodes[k + 1] - nodes[k], cache)
        x = Phi @ x + G1 * ur[k] + G2 * (ul[k + 1] - ur[k])
    x_rest = x.copy()
    T_p = float(nodes[k_end] - nodes[0])
    x0 = np.linalg.solve(np.eye(n) - sla.expm(A * T_p), x_rest)
    x = x0.copy()
    y = np.empty(nodes.shape[0])
    for k in range(nodes.shape[0] - 1):
        y[k] = C @ x + D * ur[k]
        Phi, G1, G2 = B._foh_maps(A, Bv, nodes[k + 1] - nodes[k], cache)
        x = Phi @ x + G1 * ur[k] + G2 * (ul[k + 1] - ur[k])
    y[-1] = C @ x + D * ur[-1]
    return y[idx], x0, x_rest


def exact_nodes(scn, t, refine=REFINE):
    J = jumps_of(scn, t[0], t[-1])
    nodes, jmp, idx = B.dense_nodes(t, refine, J)
    ul, ur = B.exact_input(scn, nodes, jmp)
    return nodes, jmp, idx, ul, ur


def check_periodic(cfg, r, kind, model, chain, T_p, tol, *, branch=None, frac_bound=0.3, refine=REFINE, multi=False, **pkw):
    """Propagate with initial_state='periodic' and compare with the periodic-steady-state oracle. Acceptance (DERIVED, stated once): |y_module - y_exact| <=
    output_error_bound_v (the accepted periodic-start bound, DERIVED_CONDITIONAL, input-sample error EXCLUDED) + h1 (h / refine)^2 K / 8 (the FOH error of the
    ORACLE grid with the declared curvature) + 1e-9 max|y| (EMPIRICAL: rounding of expm and of the E5 input samples). The bound must be informative. Returns
    a dict with the pieces."""
    p = ei.propagate(r, chain, output_tolerance_v=tol, oscillating_swept="derived", initial_state="periodic", period_s=T_p, settling_policy="flag", **pkw)
    if multi:
        scn = multi_scene(cfg, r, kind, model, branch)
    else:
        scn = B.scene_of(cfg, r, kind, model)
        if branch is not None:
            scn = scn.branch(branch, cfg)
    bk = "real" if branch is None else branch
    t = np.asarray(r.t_s)
    o = p.outputs[bk]
    nodes, jmp, idx, ul, ur = exact_nodes(scn, t, refine)
    m = p.periodic_start.grid_index
    k_end = int(np.searchsorted(nodes, t[m]))
    assert nodes[k_end] == t[m]
    yo, x0, xr = periodic_oracle(p.chains[bk], nodes, ul, ur, idx, k_end)
    ym = np.asarray(o.output_v)
    ok = ~np.asarray(o.masked)
    d = p.declared[bk]
    h = np.diff(t)
    foh_or = o.norms.h1_sp_upper * (h.max() / refine) ** 2 * np.max(d.curvature_v_per_s2) / 8.0
    dev = np.abs(ym[ok] - yo[ok])
    bound = np.asarray(o.output_error_bound_v)[ok]
    allow = bound + foh_or + 1e-9 * np.max(np.abs(yo))
    assert ok.sum() >= 0.99 * t.size
    assert np.all(dev <= allow), (kind, model, float(np.max(dev - allow)))
    assert np.max(bound) <= frac_bound * np.max(np.abs(yo[ok]))
    assert o.initial_state_mode == "periodic" and not np.any(np.asarray(o.warm_up))
    return dict(p=p, o=o, ym=ym, yo=yo, ok=ok, dev=dev, bound=bound, foh_or=foh_or, m=m, scn=scn, t=t, x0=x0, d=d)

