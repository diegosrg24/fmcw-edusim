"""Extension E2 - polarization states and polarization loss factor (fmcwsim.polarization).

ORACLES (independent of the code under test): (1) a TIME-DOMAIN trace E(t) = Re{J exp(+j w t)} sampled over one period
gives the axial ratio (max/min of |E|), the tilt (angle of the maximum) and the rotation sense (sign of the signed area
swept in the xy plane; clockwise looking ALONG the propagation = counter-clockwise seen from +z = positive area for
propagation along +z, IEEE RHC); (2) the closed forms cos^2(delta), 1/2, 0; (3) the Poincare-sphere form
PLF = (1 + s_w . s_a) / 2 with Stokes vectors computed in this file; (4) the reciprocity bilinear form
V = (S p_t) . e_rx written WITHOUT any conjugate. Tolerances: closed forms 1e-14 (a few eps); time-domain estimates use
2000 samples per period, error of the sampled max/min of a sinusoid <= 1 - cos(pi/2000) ~ 1.2e-6 relative (DERIVED), so
1e-5 is asserted. SYNTHETIC.
"""
import dataclasses
import math

import numpy as np
import pytest

from fmcwsim import polarization as pl

PI = math.pi
RNG = np.random.default_rng(11)
S = pl.PolarizationState


def trace(J, n=2000):
    t = np.linspace(0.0, 2 * PI, n, endpoint=False)
    E = np.real(np.outer(np.exp(1j * t), J))
    return t, E


def trace_descriptors(J):
    """(axial ratio, tilt in (-pi/2, pi/2], sense seen ALONG +n: 'RHC' clockwise, 'LHC' counter-clockwise, 'LINEAR')"""
    t, E = trace(J)
    mag = np.linalg.norm(E, axis=1)
    ar = mag.max() / max(mag.min(), 1e-300)
    k = int(np.argmax(mag))
    tilt = math.atan2(E[k, 1], E[k, 0])
    tilt = (tilt + PI / 2) % PI - PI / 2
    area = np.sum(E[:-1, 0] * E[1:, 1] - E[:-1, 1] * E[1:, 0]) + (E[-1, 0] * E[0, 1] - E[-1, 1] * E[0, 0])
    if abs(area) < 1e-9:
        sense = "LINEAR"
    else:
        sense = "RHC" if area > 0 else "LHC"          # positive area = CCW seen from +z = CW looking along +z (propagation)
    return ar, tilt, sense


def stokes(J):
    x, y = J
    return np.array([abs(x) ** 2 + abs(y) ** 2, abs(x) ** 2 - abs(y) ** 2, 2 * (np.conj(x) * y).real, -2 * (np.conj(x) * y).imag])


def rand_state():
    return S.from_jones(RNG.normal(size=2) + 1j * RNG.normal(size=2))


# ----------------------------------------------------------------------------------------- constructors, time-domain oracle
def test_circular_senses_against_time_domain_trace():
    for name in ("RHC", "LHC"):
        ar, _, sense = trace_descriptors(S.circular(name).jones)
        assert abs(ar - 1.0) < 1e-5 and sense == name
    assert np.max(np.abs(S.circular("RHC").jones - np.array([1, -1j]) / math.sqrt(2))) < 4e-16      # <= 2 ulp of 0.707


@pytest.mark.parametrize("ar", [1.0, 1.5, 3.0, 10.0])
@pytest.mark.parametrize("tilt", [-1.2, -0.4, 0.0, 0.7, 1.4])
@pytest.mark.parametrize("sense", ["RHC", "LHC"])
def test_elliptical_state_reproduces_requested_ellipse_in_time_domain(ar, tilt, sense):
    st = S.elliptical(ar, tilt, sense)
    ar_t, tilt_t, sense_t = trace_descriptors(st.jones)
    assert abs(ar_t / ar - 1.0) < 1e-5
    if ar > 1.0:
        d = (tilt_t - tilt + PI / 2) % PI - PI / 2
        assert abs(d) < 2 * PI / 2000
    assert sense_t == sense
    # the module's Stokes-based descriptors agree with the same requested values (independent route)
    assert abs(st.axial_ratio / ar - 1.0) < 1e-9
    assert st.sense == sense
    if ar > 1.0 + 1e-6:
        assert abs(((st.tilt_rad - tilt + PI / 2) % PI) - PI / 2) < 1e-12
    assert abs(np.linalg.norm(st.jones) - 1.0) < 1e-15
    assert np.max(np.abs(st.stokes - stokes(st.jones))) < 1e-15


def test_linear_state_descriptors():
    for a in (-1.3, 0.0, 0.5, 1.5):
        st = S.linear(a)
        ar, tilt, sense = trace_descriptors(st.jones)
        assert sense == "LINEAR" and st.sense == "LINEAR" and st.axial_ratio == math.inf
        assert abs(((st.tilt_rad - a + PI / 2) % PI) - PI / 2) < 1e-12
        assert abs(st.linear(a + PI).jones[0] + st.jones[0]) < 1e-15            # alpha + pi is the same state up to a sign


def test_state_is_read_only_and_unit_norm_enforced():
    st = S.circular("RHC")
    assert not st.jones.flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        st.label = "x"
    with pytest.raises(pl.PolarizationRefusal) as e:
        S(np.array([1.0, 1.0]))
    assert e.value.parameter == "jones"
    with pytest.raises(pl.PolarizationRefusal) as e:
        S.from_jones([0, 0])
    assert e.value.parameter == "jones"
    for bad in ([1, 2, 3], [np.nan, 1], "ab", [[1, 0], [0, 1]]):
        with pytest.raises(pl.PolarizationRefusal):
            S.from_jones(bad)


def test_constructor_refusals_name_the_parameter():
    cases = [(lambda: S.circular("RHCP"), "sense"), (lambda: S.elliptical(0.5, 0.0, "RHC"), "axial_ratio"),
             (lambda: S.elliptical(2.0, 0.0, "left"), "sense"), (lambda: S.elliptical(float("inf"), 0.0, "RHC"), "axial_ratio"),
             (lambda: S.elliptical(2.0, float("nan"), "RHC"), "tilt_rad"), (lambda: S.linear("a"), "angle_rad"),
             (lambda: S.linear(True), "angle_rad")]
    for make, par in cases:
        with pytest.raises(pl.PolarizationRefusal) as e:
            make()
        assert e.value.parameter == par and isinstance(e.value, ValueError)


# ----------------------------------------------------------------------------------------- PLF canonical values
@pytest.mark.parametrize("delta", np.linspace(-PI, PI, 25))
def test_linear_mismatch_gives_cos_squared(delta):
    a = 0.37
    plf = pl.polarization_loss_factor(S.linear(a + delta), S.linear(a))
    assert abs(plf - math.cos(delta) ** 2) < 1e-14


def test_circular_linear_gives_one_half_and_orthogonal_circular_zero():
    for sense in ("RHC", "LHC"):
        for a in np.linspace(-PI, PI, 13):
            assert abs(pl.polarization_loss_factor(S.circular(sense), S.linear(a)) - 0.5) < 1e-14
            assert abs(pl.polarization_loss_factor(S.linear(a), S.circular(sense)) - 0.5) < 1e-14
    assert pl.polarization_loss_factor(S.circular("RHC"), S.circular("LHC")) < 1e-15
    assert pl.polarization_loss_factor(S.circular("LHC"), S.circular("RHC")) < 1e-15
    assert abs(pl.polarization_loss_factor(S.circular("RHC"), S.circular("RHC")) - 1.0) < 1e-15
    assert abs(pl.polarization_loss_factor(S.linear(0.2), S.linear(0.2 + PI / 2))) < 1e-15


def test_plf_equals_poincare_sphere_formula_for_random_states():
    for _ in range(300):
        a, b = rand_state(), rand_state()
        sa, sb = stokes(a.jones), stokes(b.jones)
        want = 0.5 * (1.0 + float(sa[1:] @ sb[1:]))
        assert abs(pl.polarization_loss_factor(a, b) - want) < 1e-13
        assert abs(pl.polarization_loss_factor(a, b) - pl.polarization_loss_factor(b, a)) < 1e-15   # symmetric
        assert abs(pl.polarization_loss_factor(a, a) - 1.0) < 1e-15                                  # matched to itself
        assert pl.polarization_loss_factor(a, b) + pl.polarization_loss_factor(a, b.orthogonal()) == pytest.approx(1.0, abs=1e-14)


def test_plf_is_invariant_to_a_global_phase_of_either_state():
    a, b = rand_state(), rand_state()
    ph = S(np.exp(1j * 0.77) * a.jones)
    assert abs(pl.polarization_loss_factor(ph, b) - pl.polarization_loss_factor(a, b)) < 1e-15


def test_orthogonal_state_has_zero_overlap_and_opposite_stokes():
    for _ in range(100):
        a = rand_state()
        o = a.orthogonal()
        assert pl.polarization_loss_factor(a, o) < 1e-15
        assert np.max(np.abs(stokes(o.jones)[1:] + stokes(a.jones)[1:])) < 1e-13
    assert S.circular("RHC").orthogonal().sense == "LHC" and S.linear(0.3).orthogonal().sense == "LINEAR"


def test_plf_function_type_refusals():
    with pytest.raises(pl.PolarizationRefusal) as e:
        pl.polarization_loss_factor([1, 0], S.linear(0.0))
    assert e.value.parameter == "wave"
    with pytest.raises(pl.PolarizationRefusal) as e:
        pl.polarization_loss_factor(S.linear(0.0), np.array([1, 0]))
    assert e.value.parameter == "antenna"


# ----------------------------------------------------------------------------------------- reflection and the monostatic link
def test_odd_bounce_reverses_circular_sense_in_time_domain_and_in_the_module():
    # Physical oracle: the reflected wave has components S p_t in the fixed basis but travels along -n; its sense seen
    # ALONG ITS OWN propagation is the opposite of the sense computed with the +n rule.
    for name, other in (("RHC", "LHC"), ("LHC", "RHC")):
        tx = S.circular(name)
        Sm = pl.ScatteringMatrix.identity()
        comps = Sm.matrix @ tx.jones
        _, _, sense_plus_n = trace_descriptors(comps)
        own = {"RHC": "LHC", "LHC": "RHC"}[sense_plus_n]
        assert own == other
        refl, frac = Sm.reflect(tx)
        assert refl.sense == other and frac == pytest.approx(1.0, abs=1e-15)


def test_monostatic_same_circular_antenna_gets_zero_and_opposite_sense_gets_one():
    for name, other in (("RHC", "LHC"), ("LHC", "RHC")):
        same = pl.monostatic_link(S.circular(name))                 # one antenna for transmit and receive
        assert same.plf < 1e-15 and same.matched_receive.sense == other
        cross = pl.monostatic_link(S.circular(name), S.circular(other))
        assert abs(cross.plf - 1.0) < 1e-15
        assert abs(pl.monostatic_link(S.circular(name), same.matched_receive).plf - 1.0) < 1e-15


def test_monostatic_linear_cases():
    for a in (0.0, 0.4, 1.3):
        assert abs(pl.monostatic_link(S.linear(a)).plf - 1.0) < 1e-15                      # co-polarized monostatic antenna
        for d in (0.2, 0.9, 1.5, PI / 2):
            assert abs(pl.monostatic_link(S.linear(a), S.linear(a + d)).plf - math.cos(d) ** 2) < 1e-14
    assert pl.monostatic_link(S.linear(0.0), S.circular("RHC")).plf == pytest.approx(0.5, abs=1e-15)


def test_link_matches_reciprocity_bilinear_form_without_conjugation():
    # V = (S p_t) . e_rx  (plain bilinear product of components in the fixed basis, from reciprocity); PLF = |V|^2.
    for _ in range(300):
        tx, rx = rand_state(), rand_state()
        M = RNG.normal(size=(2, 2)) + 1j * RNG.normal(size=(2, 2))
        M /= max(np.linalg.norm(M, 2), 1.0) * 1.0000001
        Sm = pl.ScatteringMatrix(M)
        V = np.dot(M @ tx.jones, rx.jones)
        assert abs(pl.monostatic_link(tx, rx, Sm).plf - abs(V) ** 2) < 1e-14


def test_energy_conservation_over_an_orthonormal_pair_of_receive_antennas():
    for _ in range(300):
        tx, rx = rand_state(), rand_state()
        M = RNG.normal(size=(2, 2)) + 1j * RNG.normal(size=(2, 2))
        M /= np.linalg.norm(M, 2) * (1.0 + RNG.uniform(0, 2))          # passive: spectral norm < 1
        r = pl.monostatic_link(tx, rx, pl.ScatteringMatrix(M))
        assert abs(r.reflected_power_fraction - np.linalg.norm(M @ tx.jones) ** 2) < 1e-14
        assert abs(r.plf + r.plf_cross_polar_antenna - r.reflected_power_fraction) < 1e-14 and r.energy_balance_residual < 1e-14
        assert 0.0 <= r.plf <= r.reflected_power_fraction <= 1.0
        mr = pl.monostatic_link(tx, r.matched_receive, pl.ScatteringMatrix(M))
        assert abs(mr.plf - r.reflected_power_fraction) < 1e-14             # the matched antenna collects all of it


def test_scattering_matrix_must_be_passive_and_finite():
    for bad in (2.0 * np.eye(2), np.array([[1.0, 1.0], [0.0, 1.0]]), np.array([[np.nan, 0], [0, 1]]), np.eye(3), "x"):
        with pytest.raises(pl.PolarizationRefusal) as e:
            pl.ScatteringMatrix(bad)
        assert e.value.parameter == "matrix"
    pl.ScatteringMatrix(np.eye(2))                                          # norm exactly 1 is allowed
    assert not pl.ScatteringMatrix.identity().matrix.flags.writeable


@pytest.mark.parametrize("norm", [1.05, 1.001, 1.0 + 1e-9])
def test_scattering_matrix_with_spectral_norm_slightly_above_one_is_refused(norm):
    # E2-R5: the passivity guard must be sharp (spectral norm <= 1 + 1e-12, the float64 slack of the norm evaluation), not a
    # loose bound: a matrix with ||S||_2 = norm > 1 amplifies the worst-case input by `norm` in field, norm^2 in power.
    S2 = norm * np.array([[0.6, 0.8j], [0.8j, 0.6]])                          # unitary times norm: ||S||_2 = norm exactly
    assert abs(np.linalg.norm(S2, 2) - norm) < 1e-14
    with pytest.raises(pl.PolarizationRefusal) as e:
        pl.ScatteringMatrix(S2)
    assert e.value.parameter == "matrix"
    pl.ScatteringMatrix(S2 / norm * (1.0 + 1e-14))                           # at the rounding level of 1 it is accepted


def test_target_that_returns_nothing_gives_zero_plf_and_no_reflected_state():
    Sm = pl.ScatteringMatrix(np.diag([1.0, 0.0]))                           # keeps only the x component
    r = pl.monostatic_link(S.from_jones([0.0, 1.0]), scattering=Sm)      # exactly y-polarized (linear(pi/2) has x = 6e-17)
    assert r.plf == 0.0 and r.reflected is None and r.reflected_power_fraction == 0.0 and r.matched_receive is None
    half = pl.monostatic_link(S.linear(PI / 4), scattering=Sm)               # half the power survives, in the x state
    assert half.reflected_power_fraction == pytest.approx(0.5, abs=1e-15) and half.plf == pytest.approx(0.25, abs=1e-15)
    assert half.matched_receive.sense == "LINEAR"


def test_link_result_contract_and_refusals():
    r = pl.monostatic_link(S.circular("RHC"), S.circular("LHC"))
    assert r.label == "SYNTHETIC" and "NOT a validated antenna model" in r.scope and "UNKNOWN" in r.validity_note
    assert set(r.units) <= set(r.kinds) and r.kinds["plf"] == "model_prediction"
    assert "exp(+j w t)" in r.conventions["time"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.plf = 0.3
    for args, par in (((np.array([1, 0]),), "tx"), ((S.linear(0), "rx"), "rx"), ((S.linear(0), None, "S"), "scattering")):
        with pytest.raises(pl.PolarizationRefusal) as e:
            pl.monostatic_link(*args)
        assert e.value.parameter == par


