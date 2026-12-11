"""PB2 -- (2) the E3b delay / phase-lag bounds and their statuses exposed by ExtendedMixerResult; (3) the trajectory arrays I(t), Q(t), z(t),
the real-versus-I/Q relation; the mixer descriptors against the oracle; leakage superposition; masks; ground-truth separation. SYNTHETIC.

Nothing is derived here: the exposed arrays are E3b's (DERIVED there, tested at 60 digits by E3a / E3b); this file checks that
  * they are the E3b arrays at the antenna-port instants (bitwise equal to `motion_scene.simulate(scene, rf_instant_s)`),
  * the statuses say DERIVED exactly where E3b derives the bound (CW, SFCW, plain sawtooth, oscillating rows) and NOT_EVALUATED elsewhere
    (triangle, sawtooth with idle, static / constant-velocity rows), with NaN (never a number) where NOT_EVALUATED,
  * the delay bound of an oscillating row equals the E3a formula 64 eps (R_mean + x_r) / (c - v_max) written here from the trajectory numbers,
  * the exposed phase-lag bound CONTAINS the phase error of the mixer's per-target row against the 60-digit oracle (CW: 1.2e-12 rad level).
"""
import cmath
import math

import numpy as np
import pytest

import test_ext_b2_common as K
import test_ext_b2_oracle_lib as O
import test_ext_e5_common as C
from fmcwsim import ext_mixer as em
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import motion_scene as ms

EPS = C.EPS
DEL = md.DelayConfig(2.0e-9, 1.0e-9)
IQ_OFF = C.iqm.IQConfig(0.1, 0.3, 1.0e-4, -2.0e-4)                    # imbalance + offsets
IQ_NOOFF = C.iqm.IQConfig(0.1, 0.3, 0.0, 0.0)                  # imbalance only (gamma = kappa = 0)
LEAK_I = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 1.0e-9), ml.LeakagePath("lo_self_mixing", 2.0e-3, 0.5, 2.0e-9)))


def instants(w, model, specs, n=48, **kw):
    cfg = K.lab_cfg(w, model, specs, **kw)
    return cfg, K.lab_instants(n, cfg=cfg, seed=21)


WAVES = [("cw", K.CW_LAB, None, True), ("saw", K.SAW_LAB, "vco", True), ("saw-reset", K.SAW_LAB, "reset", True),
         ("sfcw-coherent", K.SFCW_LAB, "coherent", True), ("sfcw-continuous", K.SFCW_LAB, "continuous", True),
         ("sfcw-reset", K.SFCW_LAB, "reset", True), ("saw-idle", K.SAW_IDLE, "vco", False), ("tri", K.TRI_LAB, "vco", False)]


@pytest.mark.parametrize("name,w,model,derived", WAVES, ids=[x[0] for x in WAVES])
@pytest.mark.parametrize("iq", [None, C.IQ_BAD], ids=["real", "iq"])
def test_exposed_bounds_are_the_e3b_arrays_at_the_antenna_port_instants_with_the_e3b_statuses(name, w, model, derived, iq):
    cfg, t = instants(w, model, K.LAB_HET, iq=iq, delays=DEL)
    r = em.simulate(cfg, t)
    sc = ms.simulate(cfg.scene, r.rf_instant_s)                       # E3b at u_hat = fl(t - tau_rx): the instants of the Stage 3 / 4 blocks
    assert np.array_equal(r.delay_error_bound_s, sc.delay_error_bound_s, equal_nan=True)
    assert np.array_equal(r.phase_lag_error_bound_rad, sc.phase_lag_error_bound_rad, equal_nan=True)
    assert r.phase_lag_error_bound_status == tuple(sc.bound_status) and r.scene_error_bound_status == sc.error_bound_status
    N = len(cfg.scene.targets)
    assert r.delay_error_bound_s.shape == r.phase_lag_error_bound_rad.shape == (N,) + t.shape
    assert not r.delay_error_bound_s.flags.writeable and not r.phase_lag_error_bound_rad.flags.writeable
    assert r.kinds["delay_error_bound_s"] == r.kinds["phase_lag_error_bound_rad"] == "bound"
    assert r.units["delay_error_bound_s"].startswith("s ") and r.units["phase_lag_error_bound_rad"].startswith("rad ")
    osc = set(r.oscillating_indices)
    assert osc == {0, 3}
    for j in range(N):
        row = r.phase_lag_error_bound_rad[j]
        if j in osc and derived:
            assert r.phase_lag_error_bound_status[j].startswith("DERIVED") and np.all(np.isfinite(row)) and np.all(row > 0.0)
        else:                                            # NOT_EVALUATED: NaN with a reason, never a number
            assert r.phase_lag_error_bound_status[j].startswith("NOT_EVALUATED") and np.all(np.isnan(row))
        assert np.all(np.isfinite(r.delay_error_bound_s[j])) and np.all(r.delay_error_bound_s[j] > 0.0)
        assert r.delay_error_bound_status[j].startswith("DERIVED")
        assert ("E3a" in r.delay_error_bound_status[j]) == (j in osc) and ("Stage 3.5" in r.delay_error_bound_status[j]) == (j not in osc)
    assert r.scene_error_bound_status.startswith("NOT_EVALUATED") and "oscillating" in r.scene_error_bound_status
    assert "NOT_EVALUATED" in r.exposed_bounds_note and "No bound is invented" in r.exposed_bounds_note
    if not derived:
        assert "triangle" in r.phase_lag_error_bound_status[0] and "idle" in r.phase_lag_error_bound_status[0]


def test_delay_bound_of_an_oscillating_row_is_the_e3a_formula_written_from_the_trajectory_numbers():
    cfg, t = instants(K.SAW_LAB, "vco", K.LAB_HET)
    r = em.simulate(cfg, t)
    for j in r.oscillating_indices:
        tr = cfg.scene.targets[j].trajectory
        vmax = 2.0 * math.pi * tr.frequency_hz * tr.amplitude_m
        want = 64.0 * EPS * (tr.range_mean_m + tr.amplitude_m) / (cfg.scene.c - vmax)
        assert np.allclose(r.delay_error_bound_s[j], want, rtol=1e-12, atol=0.0)


def test_exposed_bounds_are_nan_only_where_uncertain_and_reported_at_the_boundary_instants():
    cfg = K.lab_cfg(K.SAW_LAB, "vco", K.LAB_HET, iq=C.IQ_BAD)
    t = np.array([0.0999, 0.1, 0.1001, 0.2345])                      # 0.1 = 5 x 20 ms: an exact repetition boundary
    r = em.simulate(cfg, t)
    assert r.uncertain.tolist() == [False, True, False, False]
    lag = r.phase_lag_error_bound_rad
    for j in r.oscillating_indices:
        assert np.isnan(lag[j, 1]) and np.all(np.isfinite(lag[j, [0, 2, 3]]))
    assert np.all(np.isfinite(r.delay_error_bound_s))               # the delay budget is defined at every finite instant (E3b)
    assert np.isnan(r.z_v[1]) and np.all(np.isfinite(r.z_v[[0, 2, 3]]))


@pytest.mark.parametrize("name,w,model,derived", [x for x in WAVES if x[3]], ids=[x[0] for x in WAVES if x[3]])
def test_derived_lag_bound_contains_the_per_target_phase_error_against_the_60_digit_oracle(name, w, model, derived):
    """Per-target phase error of the I/Q row z_i (ideal quadrature, theta_LO = 0): |arg(z_i,code / z_i,oracle)| <= exposed E3b bound + accepted
    5.3 hardware bound + 8 eps (|P| + |Theta| + 8) (formation of the argument). For CW the bound is 1.2e-12 rad and the oracle error ~1e-14: the
    containment is a statement at the 1e-12 rad level, three orders below the 2e-9 rad retardation of the oscillation."""
    mixer = C.mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, if_impedance_ohm=50.0, lo_phase_rad=0.0)
    cfg, t = instants(w, model, K.LAB_HET, iq=C.IQ_IDEAL, delays=DEL, mixer=mixer)
    r = em.simulate(cfg, t)
    o = K.Oracle(cfg, r, t)
    zi_code = r.target_complex_difference_v                          # a z0 + b conj z0 = z0 for ideal quadrature
    zi_orc = np.exp(1j * (o.ph["P"] - o.Theta)) * (o.g * o.V)
    dphi = np.abs(O.wrap(np.angle(zi_code) - np.angle(zi_orc)))
    hw = np.asarray(r.targets.i_branch.hardware_phase_error_bound_rad)
    for j in r.oscillating_indices:
        bound = r.phase_lag_error_bound_rad[j] + hw + 8.0 * EPS * (np.abs(o.ph["P"][j]) + abs(o.Theta) + 8.0)
        assert np.all(np.isfinite(bound)) and np.all(dphi[j] <= bound), (j, float(np.max(dphi[j] / bound)))
        assert np.max(dphi[j]) > 0.0                                  # not a vacuous equality
    if name == "cw":
        assert np.max(r.phase_lag_error_bound_rad[0]) < 5.0e-12      # the CW budget is the 1e-12 rad one; the check above is at that level


# ------------------------------------------------------------------------------------------------ descriptors of the mixer result
@pytest.mark.parametrize("name,w,model", [("saw", K.SAW_LAB, "vco"), ("tri", K.TRI_LAB, "reset"), ("sfcw", K.SFCW_LAB, "coherent")])
def test_descriptors_phasors_hardware_phase_and_differential_delay_against_the_oracle(name, w, model):
    cfg, t = instants(w, model, K.LAB_HET, iq=C.IQ_BAD, delays=md.DelayConfig(2.0e-9, 1.0e-9))
    r = em.simulate(cfg, t)
    o = K.Oracle(cfg, r, t)
    N = len(cfg.scene.targets)
    phi_u = o.orc.phi_reduced(t, o.tau_rx)                            # phi_TX(u), u = t - tau_rx
    # RF phasor relative to phi_TX(u): arg = E - phi(u) - Theta (v~ = V e^{-j (L + Theta)}, L = phi(u) - phi(t_tx) - arg Gamma)
    want = O.wrap(o.ph["E"] - phi_u[None, :] - o.Theta)
    hw = np.asarray(r.targets.i_branch.hardware_phase_error_bound_rad)
    row = o.row_phase_error()
    got = np.angle(r.target_rf_phasor_v)
    assert np.all(np.abs(O.wrap(got - want)) <= row + 8.0 * EPS)
    assert np.allclose(np.abs(r.target_rf_phasor_v), o.V, rtol=16 * EPS, atol=0)
    # coherent sum of the per-target phasors = the accepted Stage 4 coherent phasor
    assert np.max(np.abs(np.sum(r.target_rf_phasor_v, axis=0) - r.coherent_rf_phasor_v)) <= 16 * EPS * np.sum(o.V, axis=0).max() * (N + 4)
    # hardware phase Delta = phi(t - tau_lo) - phi(u) (record 2.4), modulo 2 pi
    assert np.all(np.abs(O.wrap(r.hardware_phase_rad - (o.ph["LO"] - phi_u))) <= hw + 8.0 * EPS)
    # D_i = tau_i + tau_rx - tau_lo
    assert np.all(np.abs(r.differential_delay_s - (o.ph["tau"] + o.tau_rx - o.tau_lo)) <= 1.0e-18 + 64 * EPS * 5e-8)
    # echo frequency at the port = kappa f(t_tx) (E3a); exact to 64 eps f_max
    assert np.all(np.abs(r.echo_frequency_hz - o.ph["f_echo"]) <= 64.0 * EPS * o.orc.wave.f_max + 1e-9)


# ------------------------------------------------------------------------------------------------ superposition of leakage / targets
@pytest.mark.parametrize("name,w,model", [("saw", K.SAW_LAB, "vco"), ("tri", K.TRI_LAB, "vco"), ("sfcw", K.SFCW_LAB, "continuous")])
def test_leakage_is_target_independent_and_superposes_on_the_oscillating_scene(name, w, model):
    leak = ml.LeakageConfig(paths=LEAK_I.paths)
    cfg_t = K.lab_cfg(w, model, K.LAB_HET, mixer=C.MIX_MULT, iq=IQ_OFF, delays=DEL)
    cfg_tl = K.lab_cfg(w, model, K.LAB_HET, mixer=C.MIX_MULT, iq=cfg_t.iq, delays=DEL, leakage=leak)
    cfg_l = K.lab_cfg(w, model, [], mixer=C.MIX_MULT, iq=cfg_t.iq, delays=DEL, leakage=leak)
    cfg_0 = K.lab_cfg(w, model, [], mixer=C.MIX_MULT, iq=cfg_t.iq, delays=DEL)
    t = K.lab_instants(60, cfg=cfg_tl, seed=2)
    z_t, z_tl, z_l, z_0 = (em.simulate(c, t).z_v for c in (cfg_t, cfg_tl, cfg_l, cfg_0))
    # targets + leakage = (targets) + (leakage alone) - (offsets alone): offsets are part of both target-free runs and enter once
    lhs = z_tl
    rhs = z_t + z_l - z_0
    assert np.max(np.abs(lhs - rhs)) <= 8.0 * EPS * (np.max(np.abs(z_t)) + np.max(np.abs(z_l)) + np.max(np.abs(z_0)))
    assert np.max(np.abs(z_l - z_0)) > 1.0e-4                                               # leakage is really there
    # the target-free scene has no oscillating row and no exposed lag bound row (shape (0, n))
    rl = em.simulate(cfg_l, t)
    assert rl.phase_lag_error_bound_rad.shape == (0,) + t.shape and rl.oscillating_indices == ()


# ------------------------------------------------------------------------------------------------ trajectory arrays and the real-vs-I/Q relation
def test_trajectory_arrays_are_the_result_fields_read_only_wrapped_and_carry_no_scene_object_but_do_carry_ground_truth_kinematics():
    """PB2-R1: no scene OBJECT, but beat_frequency_hz / doppler_frequency_hz (v(t) of each target) and the per-target rows are
    simulation-side ground truth; the class docstring and role say so (the shallow reject_ground_truth guard does not catch arrays)."""
    assert "NOT an estimator or ADC input" in em.MixerTrajectory.__dataclass_fields__["role"].default
    doc = " ".join(em.MixerTrajectory.__doc__.split())                 # line wrapping is not part of the statement
    assert "ground-truth kinematics" in doc and "PLOTTING / EVALUATION object" in doc
    assert "Holds no scene and no ground truth" not in doc
    cfg, t = instants(K.SAW_LAB, "vco", K.LAB_HET, iq=IQ_OFF, delays=DEL)
    r = em.simulate(cfg, t)
    tr = r.trajectory()
    assert tr.label == "SYNTHETIC" and tr.architecture == "iq" and tr.output == "difference" and tr.noise_included is False
    for f in ("t_s", "rf_instant_s", "i_v", "q_v", "z_v", "magnitude_v", "phase_rad", "i_signal_v", "q_signal_v", "z_signal_v",
              "target_complex_difference_v", "beat_frequency_hz", "doppler_frequency_hz", "real_equivalent_v", "uncertain"):
        a = getattr(tr, f)
        assert isinstance(a, np.ndarray) and not a.flags.writeable, f
    assert np.array_equal(tr.z_v, tr.i_v + 1j * tr.q_v) and np.array_equal(tr.i_v, r.z_v.real) and np.array_equal(tr.q_v, r.z_v.imag)
    assert np.array_equal(tr.magnitude_v, np.abs(tr.z_v)) and np.array_equal(tr.phase_rad, np.angle(tr.z_v))
    assert np.all((tr.phase_rad > -math.pi) & (tr.phase_rad <= math.pi))                      # WRAPPED, never unwrapped
    assert not any("unwrap" in f for f in tr.__dataclass_fields__)
    assert np.array_equal(tr.real_equivalent_v, tr.z_v.real)                                    # real = Re z
    assert set(tr.__dataclass_fields__).isdisjoint({"config", "scene", "stage4", "signal", "targets", "trajectory_truth"})
    ms.reject_ground_truth(tr, r.channels())                                                    # estimator-side guard: no truth object reachable
    assert tr.dc_offset_i_v == cfg.iq.dc_offset_i_v and tr.dc_offset_q_v == cfg.iq.dc_offset_q_v
    assert "real channel = Re z" in tr.real_versus_iq
    with pytest.raises(Exception):
        tr.z_v = None                                                                         # frozen


@pytest.mark.parametrize("leak", [None, LEAK_I], ids=["noleak", "leak"])
def test_iq_targets_difference_is_complex_includes_the_configured_offsets_and_excludes_leakage(leak):
    """PB2-R2: for I/Q `targets_difference_v` = sum of the per-target complex rows + (gamma + j kappa) (configured, independent value), complex,
    and z_signal = targets_difference + leakage sum; for the real architecture it is real. Tolerance (DERIVED, formation rounding): the accepted
    block forms the difference from the COHERENT phasor (N-1 additions, then the I/Q map: ~4 complex roundings) while the oracle sum maps each row
    first, so the two routes differ by about (N+4) roundings of size eps |term| per complex operation, taken as 16 eps (N+4) sum|term|
    (the convention of the descriptor test above; observed ratio ~1/10 of it); the offsets (2.2e-4 V) are 9 orders above it."""
    cfg, t = instants(K.SAW_LAB, "vco", K.LAB_HET, iq=IQ_OFF, delays=DEL, leakage=leak)
    r = em.simulate(cfg, t)
    rows = np.asarray(r.target_complex_difference_v)
    off = complex(cfg.iq.dc_offset_i_v, cfg.iq.dc_offset_q_v)
    assert abs(off) > 1.0e-4 and np.iscomplexobj(r.targets_difference_v)
    scale = np.sum(np.abs(rows), axis=0) + abs(off)
    tol = 16.0 * EPS * (rows.shape[0] + 4) * scale
    assert np.all(np.abs(r.targets_difference_v - (np.sum(rows, axis=0) + off)) <= tol)
    assert np.max(tol) < 1.0e-12                                                              # non-vacuous against the 2.2e-4 V offsets
    assert np.max(np.abs(r.targets_difference_v - np.sum(rows, axis=0))) > 1.0e-4            # the offsets really are inside
    if leak is None:
        assert np.all(np.abs(r.z_signal_v - r.targets_difference_v) <= tol)
    else:
        assert np.max(np.abs(r.z_signal_v - r.targets_difference_v)) > 1.0e-4                # leakage is outside it, in z_signal
    assert "COMPLEX" in r.units["targets_difference_v"] and "EXCLUDES leakage" in r.units["targets_difference_v"]
    cfg_r, t_r = instants(K.SAW_LAB, "vco", K.LAB_HET, iq=None, delays=DEL)
    rr = em.simulate(cfg_r, t_r)
    assert not np.iscomplexobj(rr.targets_difference_v)


@pytest.mark.parametrize("name,w,model,leak", [("cw", K.CW_LAB, None, None), ("saw", K.SAW_LAB, "vco", None), ("saw-leak", K.SAW_LAB, "vco", LEAK_I),
                                               ("tri", K.TRI_LAB, "vco", None), ("sfcw", K.SFCW_LAB, "coherent", LEAK_I)])
@pytest.mark.parametrize("iq", [C.IQ_IDEAL, IQ_NOOFF])
def test_real_channel_is_re_z_of_the_same_configuration(name, w, model, leak, iq):
    """The real mixer IS the I branch of the quadrature mixer (same MixerConfig, scene, delays, I-port leakage): its channel equals Re z (offset
    gamma = 0) bit for bit when the scene is the only term and within the pairwise summation rounding with leakage paths; the imbalance (eps, phi_e)
    acts on Q only. Tolerance with leakage DERIVED: (J + 2) eps of the sum of the magnitudes (sequential vs pairwise sum of J + 1 terms)."""
    lk = ml.LeakageConfig() if leak is None else leak
    cfg_iq = K.lab_cfg(w, model, K.LAB_HET, mixer=C.MIX_MULT, iq=iq, delays=DEL, leakage=lk)
    cfg_re = K.lab_cfg(w, model, K.LAB_HET, mixer=C.MIX_MULT, iq=None, delays=DEL, leakage=lk)
    t = K.lab_instants(80, cfg=cfg_iq, seed=4)
    ri, rr = em.simulate(cfg_iq, t), em.simulate(cfg_re, t)
    tr_i, tr_r = ri.trajectory(), rr.trajectory()
    assert tr_r.architecture == "real" and tr_r.z_v is None and tr_r.q_v is None and np.array_equal(tr_r.real_equivalent_v, rr.if_v)
    if leak is None:
        assert np.array_equal(tr_i.real_equivalent_v, rr.if_v)                                  # bitwise
    else:
        J = len(lk.paths)
        assert np.max(np.abs(tr_i.real_equivalent_v - rr.if_v)) <= (J + 2) * EPS * np.max(np.abs(rr.if_v)) * 2.0
    # Im z has no real counterpart: the sign of the beat. A static target at +f and at -f gives the same real channel but opposite z (cos even)
    assert np.max(np.abs(tr_i.q_v)) > 0.0 and tr_i.q_v is not None


def test_real_channel_equals_re_z_minus_the_offset_gamma_with_offsets():
    iq = C.iqm.IQConfig(0.1, 0.3, 4.0e-3, -2.0e-3)
    cfg_iq = K.lab_cfg(K.SAW_LAB, "vco", K.LAB_HET, mixer=C.MIX_MULT, iq=iq, delays=DEL)
    cfg_re = K.lab_cfg(K.SAW_LAB, "vco", K.LAB_HET, mixer=C.MIX_MULT, iq=None, delays=DEL)
    t = K.lab_instants(80, cfg=cfg_iq, seed=6)
    ri, rr = em.simulate(cfg_iq, t), em.simulate(cfg_re, t)
    tr = ri.trajectory()
    assert tr.dc_offset_i_v == 4.0e-3
    assert np.max(np.abs((tr.real_equivalent_v - tr.dc_offset_i_v) - rr.if_v)) <= 4.0 * EPS * (np.max(np.abs(rr.if_v)) + 4.0e-3)
    assert np.max(np.abs(tr.real_equivalent_v - rr.if_v)) > 1.0e-3                              # the offset is NOT in the real mixer
    # the same line seen by the I/Q mixer and by the real mixer: the sign of the beat is observable only with I/Q (static target, beat f_b)
    w = K.TRI_SC
    spec = [C.MS(C.STATIC(3.0), 1.0, 1.0)]
    t2 = 0.0123 + np.arange(4096) / 65536.0
    zi = em.simulate(K.lab_cfg(w, "vco", spec, mixer=C.MIX_MULT, iq=C.IQ_IDEAL, c=1000.0, f_ref=3000.0), t2).z_v
    zr = em.simulate(K.lab_cfg(w, "vco", spec, mixer=C.MIX_MULT, iq=None, c=1000.0, f_ref=3000.0), t2).if_v
    assert np.array_equal(zi.real, zr) or np.max(np.abs(zi.real - zr)) <= 4 * EPS * np.max(np.abs(zr))

# ------------------------------------------------------------------------------------------------ large instants: the rounding of the antenna-port instant
LATE_WAVES = [("cw", K.CW_LAB, None), ("saw", K.SAW_LAB, "vco"), ("tri", K.TRI_LAB, "reset"), ("sfcw-coherent", K.SFCW_LAB, "coherent")]


@pytest.mark.parametrize("T0", [1.0e5, 1.0e7])
@pytest.mark.parametrize("name,w,model", LATE_WAVES, ids=[x[0] for x in LATE_WAVES])
def test_late_instants_the_mixer_phase_error_is_the_exposed_bound_plus_the_derived_instant_rounding_term(name, w, model, T0):
    """At |t| = 1e5 .. 1e7 s the float instants are 1.5e-11 .. 1.9e-9 s apart and u_hat = fl(t - tau_rx) differs from u = t - tau_rx by r (reported by the
    accepted 5.3 block as rf_instant_rounding_s). The accepted blocks evaluate the scene at u_hat, so the per-target phase error of the mixer row has the exposed E3b
    part (at u_hat) PLUS |dL/du| |r| (first-order Taylor, dL/du = 2 pi (f_TX - f_echo)). The row budget of the oracle contains both; the exposed bound ALONE
    is exceeded by the CW rows (1e-12 rad level) at 1e7 s: PB2 states it in `exposed_bounds_note` (the bound is that of the Stage 3 lag, not of the mixer output)."""
    mixer = C.mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, if_impedance_ohm=50.0, lo_phase_rad=0.0)
    specs = [K.LAB_OSC, C.MS(C.STATIC(2.2), 0.4, 0.5), C.MS(C.CV(1.8, 0.05, T0), 1.0, 1.0), K.LAB_HET[3]]
    cfg = K.lab_cfg(w, model, specs, iq=C.IQ_IDEAL, delays=DEL, mixer=mixer)
    t = K.lab_instants(60, t0=T0, t1=T0 + 15.0, cfg=cfg, seed=5)
    r = em.simulate(cfg, t)
    o = K.Oracle(cfg, r, t)
    zi_orc = np.exp(1j * (o.ph["P"] - o.Theta)) * (o.g * o.V)
    dphi = np.abs(O.wrap(np.angle(r.target_complex_difference_v) - np.angle(zi_orc)))
    row = o.row_phase_error()
    assert np.all(np.isfinite(dphi)) and np.all(dphi <= row), float(np.max(dphi / row))
    # the instant-rounding term is the one that explains the late-time error of the oscillating rows (first order, to 10 %)
    inst = o.instant_rounding_phase()
    osc = list(r.oscillating_indices)
    lag_hw = np.asarray(r.phase_lag_error_bound_rad) + np.asarray(r.targets.i_branch.hardware_phase_error_bound_rad)[None, :]
    if name == "cw":
        if T0 == 1.0e5:
            # PB2-R3: the FIRST exceedance of the exposed Stage 3 lag bound by the mixer-row phase error is at |t| ~ 1e5 s (not 1e7 s)
            assert np.max(dphi[osc]) > np.max(lag_hw[osc]), float(np.max(dphi[osc]) / np.max(lag_hw[osc]))
        if T0 == 1.0e7:
            assert np.max(dphi[osc]) > 5.0 * np.max(lag_hw[osc]), "the exposed Stage 3 bound alone must NOT cover the mixer-level phase error here"
            assert 0.2 * np.max(inst[osc]) <= np.max(dphi[osc]) <= np.max(inst[osc]) + np.max(lag_hw[osc])
        assert "NOT the mixer output" in r.exposed_bounds_note
        assert "|t| ~ 1e5 s" in r.exposed_bounds_note and "bound of the Stage 3 lag ONLY" in r.exposed_bounds_note
        assert "ONLY, not a bound of the mixer-row phase" in r.units["phase_lag_error_bound_rad"]


def test_trajectory_with_noise_keeps_signal_and_total_apart_for_both_architectures():
    """noise-free `*_signal_v` and noise-included channels are distinct arrays; real_equivalent_v follows the SELECTED (noisy) channel and
    real_equivalent_signal_v the noise-free one; the noise is the E4 realization (present once)."""
    import test_ext_b2_scaled as SC
    t = SC.grid(2048)                                                     # 400 Hz band = 12 bins at df = 32 Hz (E4: >= 8)
    for iq in (None, C.IQ_BAD):
        r = em.simulate(SC.noise_cfg(K.SAW_SC, "vco", SC.SPECS_MOD, 9, iq=iq), t)
        tr = r.trajectory()
        assert tr.noise_included is True
        if iq is None:
            assert tr.z_v is None and np.array_equal(tr.real_equivalent_v, r.if_v) and np.array_equal(tr.real_equivalent_signal_v, r.if_signal_v)
            assert np.array_equal(tr.real_equivalent_v, tr.real_equivalent_signal_v + r.if_noise_v)
        else:
            assert np.array_equal(tr.real_equivalent_v, r.z_v.real) and np.array_equal(tr.real_equivalent_signal_v, r.z_signal_v.real)
            assert np.array_equal(tr.z_v, tr.z_signal_v + r.z_noise_v) and np.array_equal(tr.i_signal_v, r.i_signal_v)
        assert np.max(np.abs(tr.real_equivalent_v - tr.real_equivalent_signal_v)) > 0.0


@pytest.mark.parametrize("iq", [C.IQ_BAD, IQ_NOOFF], ids=["bad", "nooff"])
def test_iq_rows_are_a_z0_plus_b_conj_z0_with_a_and_b_derived_from_the_branch_definitions(iq):
    """z_i = I_i + j Q_i with Q = (1 + eps) Re{z0 e^{-j(pi/2 + phi_e)}}: z_i = a z0_i + b conj(z0_i), a = [1 + (1 + eps) e^{-j phi_e}] / 2,
    b = [1 - (1 + eps) e^{+j phi_e}] / 2 (re-derived here, Richards-type widely linear form); z0_i = g V e^{j (P - Theta - theta_LO)} from the oracle."""
    cfg, t = instants(K.SAW_LAB, "vco", K.LAB_HET, iq=iq, delays=DEL)
    r = em.simulate(cfg, t)
    o = K.Oracle(cfg, r, t)
    e, ph = iq.gain_error, iq.phase_error_rad
    a = (1.0 + (1.0 + e) * cmath.exp(-1j * ph)) / 2.0
    b = (1.0 - (1.0 + e) * cmath.exp(1j * ph)) / 2.0
    z0 = o.g * o.V * np.exp(1j * (o.ph["P"] - o.Theta - cfg.mixer.lo_phase_rad))
    want = a * z0 + b * np.conj(z0)
    row = o.row_phase_error()
    tol = (abs(a) + abs(b)) * o.g * o.V * (row + 4.0 * EPS * (np.abs(o.ph["P"]) + 8.0)) + 16.0 * EPS * o.g * o.V
    assert np.all(np.abs(r.target_complex_difference_v - want) <= tol)
    assert np.allclose(want, o.z_targets(), rtol=0.0, atol=16 * EPS * float(np.max(o.g * o.V)))       # the oracle's own consistency


