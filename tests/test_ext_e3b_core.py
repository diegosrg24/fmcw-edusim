"""E3b -- configuration, canonical order, Stage3Config convention, refusals (g), ground-truth separation. SYNTHETIC.

Oracles are the accepted Stage 3 modules (stage3.simulate, moving_scene, moving_target) and closed forms. Every tolerance is
derived next to its use or the comparison is bitwise (same functions on the same arguments).
"""
import dataclasses
import itertools
import math

import numpy as np
import pytest

from fmcwsim import antenna as an
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import mixer as mx
from fmcwsim import receiver as rx
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
C0 = tg.C0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)          # EXAMPLE values (NB-B1 chain)
ANT = an.AntennaConfig(20.0, 0.8)
A_IN = 0.3
SAW = wf.make_waveform(wf.example_lab_like())
SAW_IDLE = wf.SawtoothFMCW(2.1475e9, 505e6, 2.0 ** -6, 2.0 ** -8)
TRI = wf.TriangleFMCW(2.1475e9, 505e6, 20e-3)
SFCW = wf.example_sfcw_band_matched()
CW = wf.CWWaveform(2.4e9)
MS = mt.MotionTargetSpec
STATIC, CV, OSC = mt.StaticTrajectory, mt.ConstantVelocityTrajectory, mt.SinusoidalTrajectory
T_IN = np.array([0.0031, 0.0123, 0.5071])


def cfg(w=CW, targets=(), **kw):
    return ms.MotionSceneConfig(w, TXC, ANT, A_IN, tuple(targets), **kw)


def hetero():
    return (MS(CV(1.5, 0.5), 1.0), MS(OSC(1.62, 0.02, 0.2, 0.4), 0.7 * np.exp(1j), 2.0), MS(STATIC(2.31), 0.4 * np.exp(-2j), 0.5),
            MS(OSC(1.1, 0.003, 0.2, 1.0, 0.5), 0.9, 1.0))


# --------------------------------------------------------------------------- construction and refusals (g)
def test_g_refusals_name_the_parameter():
    def parameter(**kw):
        base = dict(waveform=CW, tx_config=TXC, antenna_config=ANT, A_in=A_IN, targets=(MS(STATIC(1.5)),))
        base.update(kw)
        with pytest.raises(ms.MotionSceneRefusal) as e:
            ms.MotionSceneConfig(**base)
        assert isinstance(e.value, ValueError) and isinstance(e.value, mt.MotionRefusal)
        return e.value.parameter

    assert parameter(waveform="saw") == "waveform"
    assert parameter(targets=(s3.TargetSpec(1.5),)) == "targets"
    assert parameter(targets=("x",)) == "targets"
    assert parameter(delay_model="first_order") == "delay_model"
    assert parameter(delay_model="stop_and_hop") == "delay_model"
    assert parameter(targets=(MS(CV(10.0, C0 * 1.01)),)) == "velocity"
    assert parameter(targets=(MS(CV(10.0, -C0)),)) == "velocity"
    assert parameter(c=-1.0) == "c"
    assert parameter(c=float("nan")) == "c"
    assert parameter(phase_model="bogus") == "phase_model"
    assert parameter(phase_model="reset") == "phase_model"                  # CW has the continuous model only
    assert parameter(phi0=float("nan")) == "phi0"
    assert parameter(A_in=-1.0) == "tx_chain"
    assert parameter(tx_config="x") == "tx_chain"
    # oscillation: peak speed from the OSCILLATION itself against a small c
    assert parameter(targets=(MS(OSC(400.0, 340.0, 0.5, 0.0)),), c=1000.0) == "velocity"


def test_g_velocity_is_checked_against_the_c_given():
    cfg(CW, [MS(CV(10.0, 900.0))], c=1000.0)                                  # allowed in a scaled scene (900 < c = 1000)
    with pytest.raises(ms.MotionSceneRefusal) as e:
        cfg(CW, [MS(CV(10.0, 1000.0))], c=1000.0)
    assert e.value.parameter == "velocity"

def test_g_instants_refusals():
    c = cfg(CW, [MS(CV(1.5, -0.5)), MS(OSC(1.5, 0.01, 0.2))])
    for bad, param in ((np.array([1j]), "t_s"), ("a", "t_s")):
        with pytest.raises(mt.MotionRefusal) as e:
            ms.simulate(c, bad)
        assert e.value.parameter == param
        with pytest.raises(mt.MotionRefusal):
            ms.ground_truth(c, bad)
    # the constant-velocity target reaches the radar at t = 3 s: refused, never extrapolated to a negative range
    with pytest.raises(mt.MotionRefusal) as e:
        ms.simulate(c, np.array([1.0, 3.5]))
    assert e.value.parameter == "t_s"
    # refused by the explicit pre-check of the trajectory (E3a wording), BEFORE any accepted component runs: not a re-labelled
    # Stage 3.3 ValueError (which says "negative or not finite")
    assert e.value.__cause__ is None and "negative at some instant" in str(e.value)
    with pytest.raises(mt.MotionRefusal) as e:
        ms.ground_truth(c, np.array([1.0, 3.5]))
    assert e.value.parameter == "t_s"
    with pytest.raises(TypeError):
        ms.simulate("config", 0.0)
    with pytest.raises(TypeError):
        ms.ground_truth(s3.Stage3Config(CW), 0.0)


def test_g_target_touching_the_radar_is_refused_by_the_range_equation_with_a_name():
    # E3a allows delta = 0 (R = 0); the Stage 3.2 range equation is singular there and refuses
    c = cfg(CW, [MS(OSC(0.01, 0.01, 0.2, -math.pi / 2))])                      # R(0) = 0.01 + 0.01 sin(-pi/2) = 0
    with pytest.raises(ms.MotionSceneRefusal) as e:
        ms.simulate(c, np.array([0.0]))
    assert e.value.parameter == "range_m"


def test_g_non_finite_instants_give_nan_not_refusal():
    c = cfg(SAW, hetero())
    t = np.array([0.0031, np.nan, np.inf, -np.inf, 0.0123])
    r = ms.simulate(c, t)
    s = r.stage3
    bad = ~np.isfinite(t)
    for name in ("delays_s", "reflection_ranges_m", "frequency_offsets_hz", "amplitudes", "power_densities",
                 "phase_lags_rad", "delay_error_bound_s"):
        a = getattr(s, name, None)
        a = getattr(r, name) if a is None else a
        assert np.all(np.isnan(a[:, bad])), name
        assert np.all(np.isfinite(a[:, ~bad])) or name == "frequency_offsets_hz", name
    assert np.all(np.isnan(s.phasor[bad])) and np.all(np.isnan(r.phase_lag_error_bound_rad[1][bad]))
    g = ms.ground_truth(c, t)
    assert np.all(np.isnan(g.position_m[:, bad])) and np.all(np.isfinite(g.position_m[:, ~bad]))


def test_scalar_instant_and_empty_scene():
    c = cfg(CW, hetero())
    r = ms.simulate(c, 1.2345)
    assert r.stage3.phasor.shape == () and r.stage3.delays_s.shape == (4,) and r.delay_error_bound_s.shape == (4,)
    e = ms.simulate(cfg(SAW, ()), T_IN)                                       # no target at all
    ref = s3.simulate(s3.Stage3Config(SAW, TXC, ANT, A_IN, ()), T_IN)
    assert e.stage3.delays_s.shape == (0, 3) and np.all(e.stage3.phasor == 0)
    for f in dataclasses.fields(ref):
        a, b = getattr(ref, f.name), getattr(e.stage3, f.name)
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b, equal_nan=True), f.name
    g = ms.ground_truth(cfg(SAW, ()), T_IN)
    assert g.position_m.shape == (0, 3)


# --------------------------------------------------------------------------- Stage3Config convention
def test_stage3_config_holds_one_entry_per_target_in_input_order():
    specs = hetero()
    c = cfg(SAW, specs)
    s3c = c.stage3_config()
    assert isinstance(s3c, s3.Stage3Config) and len(s3c.targets) == len(specs)
    assert c.oscillating_indices == (1, 3) and not c.static_or_constant_velocity_only
    for j, (sp, ts) in enumerate(zip(specs, s3c.targets)):
        assert ts.reflection == sp.reflection and ts.rcs_ref_m2 == sp.rcs_ref_m2
        if j in (1, 3):
            tr = sp.trajectory
            assert isinstance(ts, ms.OscillationEnvelopeSpec) and ts.scene_index == j
            assert ts.range_m == 8.0 * tr.range_scale and ts.velocity_mps == tr.max_speed and ts.t_ref_s == tr.t_ref_s
            assert not hasattr(ts, "trajectory")                             # the envelope carries no trajectory
        else:
            assert type(ts) is s3.TargetSpec
    assert (s3c.waveform, s3c.tx_config, s3c.antenna_config, s3c.A_in, s3c.delay_model, s3c.phi0, s3c.c) == \
           (SAW, TXC, ANT, A_IN, "exact", 0.0, C0)
    # constant velocity / static: the genuine specs
    t0 = s3c.targets[0]
    assert (t0.range_m, t0.velocity_mps, t0.t_ref_s) == (1.5, 0.5, 0.0)
    t2 = s3c.targets[2]
    assert (t2.range_m, t2.velocity_mps) == (2.31, 0.0)
    r = ms.simulate(c, T_IN)
    assert r.stage3.config == s3c and r.oscillating_indices == (1, 3)


def test_envelope_spec_refuses_to_become_a_constant_velocity_target():
    c = cfg(SAW, hetero())
    env = c.stage3_config().targets[1]
    with pytest.raises(ms.MotionSceneRefusal) as e:
        env.point_target()
    assert e.value.parameter == "trajectory"
    # every accepted routine that rebuilds a constant-velocity echo from Stage3Config.targets REFUSES the scene
    with pytest.raises(ms.MotionSceneRefusal) as e:
        s3.simulate(c.stage3_config(), T_IN)
    assert e.value.parameter == "trajectory"
    ant4 = rx.ReceiveAntennaConfig(gain=10.0, f_ref_hz=2.4e9)
    with pytest.raises(ms.MotionSceneRefusal):
        s4.simulate(s4.Stage4Config(stage3=c.stage3_config(), antenna=ant4), T_IN)
    # and a scene without oscillation is simulated by the accepted routine unchanged
    c2 = cfg(SAW, [hetero()[0], hetero()[2]])
    s3.simulate(c2.stage3_config(), T_IN)


def test_mixer_path_refuses_the_oscillating_scene_and_runs_the_constant_velocity_one():
    # the accepted Stage 5 mixer rebuilds each target's Doppler from Stage3Config.targets
    ant4 = rx.ReceiveAntennaConfig(gain=10.0, f_ref_hz=2.4e9)
    c_cv = cfg(CW, [MS(CV(1.5, 0.5)), MS(STATIC(2.0), 0.5)])
    r4 = s4.simulate(s4.Stage4Config(stage3=c_cv.stage3_config(), antenna=ant4), np.array([0.0031]))
    mx.mix_real(r4, mx.example_conversion_gain_mixer())
    c_osc = cfg(CW, [MS(CV(1.5, 0.5)), MS(OSC(2.0, 0.01, 0.2))])
    with pytest.raises(ms.MotionSceneRefusal):
        s4.simulate(s4.Stage4Config(stage3=c_osc.stage3_config(), antenna=ant4), np.array([0.0031]))


def test_result_objects_are_frozen_read_only_with_units_kinds_labels():
    c = cfg(SAW, hetero())
    r = ms.simulate(c, T_IN)
    g = ms.ground_truth(c, T_IN)
    for obj in (r, g):
        assert obj.label == "SYNTHETIC" and obj.conventions and obj.validity_note and obj.scope
        with pytest.raises(dataclasses.FrozenInstanceError):
            obj.label = "x"
    assert "SIMULATION side" in r.role and g.role.startswith("GROUND TRUTH")
    for f in ("t_s", "position_m", "displacement_m", "radial_velocity_mps", "doppler_hz", "delay_s"):
        a = getattr(g, f)
        assert not a.flags.writeable and f in g.units and f in g.kinds
        with pytest.raises(ValueError):
            a[...] = 0
    for f in dataclasses.fields(r.stage3):
        a = getattr(r.stage3, f.name)
        if isinstance(a, np.ndarray):
            assert not a.flags.writeable, f.name
    for f in ("delay_error_bound_s", "phase_lag_error_bound_rad"):
        assert not getattr(r, f).flags.writeable
    assert r.kinds["error_bound"] == "bound" and r.kinds["delay_error_bound_s"] == "bound"
    assert set(r.kinds.values()) <= {"deterministic_value", "bound", "estimate", "indicator", "parameter", "coordinate",
                                     "representation", "realization", "model_prediction"}
    assert set(g.kinds.values()) <= {"deterministic_value", "coordinate"}
    for name in r.kinds:
        assert name in r.units
    assert "oscillating" in r.stage3_config_convention and "0.2" not in r.validity_note
    assert "frequency resolution" in r.validity_note and "lambda/4" in r.validity_note


# --------------------------------------------------------------------------- canonical order, permutations
def test_permutations_of_a_heterogeneous_scene_are_bitwise_identical_in_the_scene_arrays():
    specs = hetero()
    base = ms.simulate(cfg(SAW, specs), T_IN)
    for perm in itertools.permutations(range(4)):
        r = ms.simulate(cfg(SAW, [specs[j] for j in perm]), T_IN)
        for name in ("phasor", "coherent_power_density", "incoherent_power_density", "interference_term", "uncertain",
                     "error_bound"):
            assert np.array_equal(getattr(r.stage3, name), getattr(base.stage3, name), equal_nan=True), (perm, name)
        for name in ("delays_s", "reflection_ranges_m", "frequency_offsets_hz", "amplitudes", "power_densities",
                     "phase_lags_rad"):
            a, b = getattr(r.stage3, name), getattr(base.stage3, name)
            # per-target arrays follow the INPUT order: row k of r is target perm[k] of the original
            assert np.array_equal(a, b[list(perm)], equal_nan=True), (perm, name)
        assert np.array_equal(r.delay_error_bound_s, base.delay_error_bound_s[list(perm)], equal_nan=True)
        assert r.oscillating_indices == tuple(k for k, j in enumerate(perm) if j in (1, 3))


def test_identical_targets_give_identical_rows():
    s = MS(OSC(1.5, 0.01, 0.2, 0.3), 0.8)
    r = ms.simulate(cfg(CW, [s, MS(STATIC(2.0)), s]), T_IN)
    assert np.array_equal(r.stage3.delays_s[0], r.stage3.delays_s[2])
    assert np.array_equal(r.stage3.phase_lags_rad[0], r.stage3.phase_lags_rad[2])


def test_canonical_key_for_static_and_cv_is_the_stage35_order():
    # scene of static / CV targets: canonical order = moving_scene's sort key, so the engine's rows equal MovingScene's rows
    specs = [MS(CV(2.0, 0.1, 0.3), 0.6), MS(STATIC(1.0), 0.5j, 3.0), MS(CV(1.0, -0.2), 1.0), MS(STATIC(1.0, 0.1), 1.0)]
    engine, order = cfg(SAW, specs)._engine()
    keys = [(p.range_ref_m, p.velocity_mps, p.t_ref_s) for p, _ in engine.targets]
    assert keys == sorted(keys)
    assert len(set(order.tolist())) == 4


# --------------------------------------------------------------------------- ground truth separation
def test_ground_truth_is_a_separate_object_and_matches_the_trajectories_and_echo_numbers():
    specs = hetero()
    c = cfg(CW, specs)
    t = np.linspace(0.0, 11.0, 23)
    r = ms.simulate(c, t, exclude_uncertain=False)
    g = ms.ground_truth(c, t)
    assert not any(f.name in ("position_m", "displacement_m", "radial_velocity_mps", "doppler_hz")
                   for f in dataclasses.fields(r)) and not hasattr(r.stage3, "position_m")
    for j, sp in enumerate(specs):
        np.testing.assert_array_equal(g.position_m[j], sp.trajectory.range(t))
        np.testing.assert_array_equal(g.displacement_m[j], sp.trajectory.displacement(t))
        np.testing.assert_array_equal(g.radial_velocity_mps[j], sp.trajectory.velocity(t))
        np.testing.assert_array_equal(g.delay_s[j], r.stage3.delays_s[j])
        # Doppler of the same echo objects: for CW f_tx - f_echo = frequency_offset = -f_D, same operations -> bitwise
        np.testing.assert_array_equal(g.doppler_hz[j], -r.stage3.frequency_offsets_hz[j])
    # first-order relation f_D ~ -2 v / lambda. Exact: f_D + 2 v_r f / c = -2 beta_r^2 f / (1 + beta_r) (E3a); v at the
    # RECEPTION instant differs from v_r by <= a_max delta, so |f_D + 2 v f / c| <= 2 f beta_max^2 / (1 - beta_max)
    # + 2 f a_max delta / c (+ 8 eps f beta for rounding); delta <= R_scale / (c - vmax) (one-way delay)
    f0 = 2.4e9
    for j, sp in enumerate(specs):
        tr = sp.trajectory
        vmax = tr.max_speed if not isinstance(tr, CV) else abs(tr.velocity_mps)
        beta = vmax / C0
        delta = float(np.nanmax(g.delay_s[j])) / 2
        tol = 2 * f0 * beta ** 2 / (1 - beta) + 2 * f0 * tr.max_acceleration * delta / C0 + 8 * EPS * f0 * beta
        lam = C0 / f0
        assert np.max(np.abs(g.doppler_hz[j] + 2.0 * g.radial_velocity_mps[j] / lam)) <= tol * 1.0001 + 1e-300
    # sign: receding (v > 0) -> negative Doppler
    v = g.radial_velocity_mps
    for j in range(len(specs)):
        m = np.abs(v[j]) > 1e-5
        assert np.all(np.sign(g.doppler_hz[j][m]) == -np.sign(v[j][m]))

def test_signal_side_result_does_not_depend_on_the_ground_truth_object():
    c = cfg(SAW, hetero())
    t = np.array([0.0031, 0.0123, 0.5071])
    before = ms.simulate(c, t)
    g = ms.ground_truth(c, t)
    with pytest.raises(ValueError):
        g.position_m[0, 0] = 0.0                                              # the truth cannot be altered in place
    other = ms.ground_truth(cfg(SAW, hetero()[:2]), t)                        # a different scene's truth, never an input
    after = ms.simulate(c, t)
    for f in dataclasses.fields(before.stage3):
        a, b = getattr(before.stage3, f.name), getattr(after.stage3, f.name)
        if isinstance(a, np.ndarray):
            assert np.array_equal(a, b, equal_nan=True), f.name
    assert other.position_m.shape[0] == 2


def _toy_estimator(z, *, guard=True):
    """A digitalized-signal-only estimator stand-in (test tool): unwrapped phase of a complex record."""
    if guard:
        ms.reject_ground_truth(z)
    return np.unwrap(np.angle(np.asarray(z)))


def test_estimate_unchanged_when_truth_is_altered_or_absent_and_truth_is_refused():
    c = cfg(CW, [MS(OSC(1.5, 3e-3, 0.2, 0.7))])
    t = np.linspace(0.0, 10.0, 201)
    z = ms.simulate(c, t).stage3.phasor
    est0 = _toy_estimator(z)
    g = ms.ground_truth(c, t)                                                 # truth present
    g2 = ms.ground_truth(cfg(CW, [MS(OSC(1.5, 6e-3, 0.3, 0.1))]), t)         # a DIFFERENT truth (altered)
    est1 = _toy_estimator(z)
    assert np.array_equal(est0, est1) and not np.array_equal(g.position_m, g2.position_m)
    # the estimate recovers the displacement shape (sanity of the toy estimator on the signal only)
    d = (est0 - est0[0]) * (C0 / 2.4e9) / (-4 * math.pi)
    assert np.max(np.abs(d - (g.displacement_m[0] - g.displacement_m[0, 0]))) < 1e-6
    # truth objects, trajectories, specs, configs and scene results are refused by the guard (also nested)
    sim = ms.simulate(c, t)
    for obj in (g, c, sim, c.targets[0], c.targets[0].trajectory, mt.solve_retarded_time(c.targets[0].trajectory, t),
                mt.laboratory_oscillation_case(), {"x": [g]}, (np.zeros(3), (c,)), ms.OscillationEnvelopeSpec(1.0, 0.0)):
        with pytest.raises(ms.MotionSceneRefusal) as e:
            _toy_estimator(obj)
        assert e.value.parameter == "inputs"
    with pytest.raises(ms.MotionSceneRefusal) as e:
        ms.reject_ground_truth(g, parameter="record")
    assert e.value.parameter == "record"
    ms.reject_ground_truth(z, t, {"a": np.zeros(2)}, "text", 3.0, None, [1, 2])       # plain data passes
    # depth: the envelope sits 4 levels below a Stage 3 result of an oscillating scene
    ms.reject_ground_truth(sim.stage3, depth=2)
    with pytest.raises(ms.MotionSceneRefusal):
        ms.reject_ground_truth(sim.stage3, depth=5)
    cv_only = ms.simulate(cfg(CW, [MS(CV(1.5, 0.3))]), t)
    ms.reject_ground_truth(cv_only.stage3, depth=6)


def test_signal_role_states_what_the_signal_side_result_really_carries():
    # E3-02: the signal-side result is NOT free of simulation-side truth; the role text must say what it holds, and what it says must
    # be true: the scene definition (a reachable trajectory) and the envelope parameters 2 pi f_m x_r and 8 (R_mean + x_r)
    tr = OSC(1.5, 3e-3, 0.2, 0.7)
    sim = ms.simulate(cfg(CW, [MS(tr)]), np.linspace(0.0, 5.0, 11))
    assert "NO ground-truth" not in sim.role and "contains NO" not in sim.role
    assert "config" in sim.role and "envelope" in sim.role and "never an estimator input" in sim.role
    assert sim.config.targets[0].trajectory is tr
    env = sim.stage3.config.targets[0]
    assert isinstance(env, ms.OscillationEnvelopeSpec)
    assert env.velocity_mps == tr.max_speed and env.range_m == 8.0 * tr.range_scale
    # the guard flags the scene result and the envelope spec, whatever the depth allows to reach
    for o in (sim, env):
        with pytest.raises(ms.MotionSceneRefusal):
            ms.reject_ground_truth(o)
    assert "NOT detected" in ms.reject_ground_truth.__doc__


def test_laboratory_scene_config_uses_the_laboratory_case_and_appends_targets():
    case = mt.laboratory_oscillation_case()
    c = ms.laboratory_scene_config(case, extra_targets=[MS(STATIC(3.0), 0.5)], tx_config=TXC, antenna_config=ANT, A_in=A_IN)
    assert c.waveform.f0 == case.carrier_hz and c.targets[0] is case.spec and len(c.targets) == 2
    assert c.targets[0].trajectory.frequency_hz == 0.2 and c.c == case.c
    c0 = ms.laboratory_scene_config()
    assert len(c0.targets) == 1 and c0.oscillating_indices == (0,)
    with pytest.raises(TypeError):
        ms.laboratory_scene_config("case")



