"""Extension E2 - integration of patterns and polarization with the ACCEPTED engine (stage3, stage4, receiver, tx_chain).

The new modules change nothing in the engine: Gamma_eff = Gamma sqrt(f_t f_r PLF) is fed to `stage3.TargetSpec.reflection`
and the scalar PEAK gains to `antenna.AntennaConfig` / `receiver.ReceiveAntennaConfig`. ORACLE: the radar range equation
with angle-dependent gains written out in this file (P = P_t G_t(theta) G_r(theta) PLF lambda^2 sigma / ((4 pi)^3 R^4),
Richards eq. (2.8) form with separate receive gain; the repository's own `received_power_same_antenna` is used for the
identity case), with the pattern values from closed forms, the rotation from scipy.spatial.transform.Rotation and the
directivities from an independent tensor Gauss-Legendre integral. Tolerances: engine-vs-formula with the module's own D
is a few tens of eps (DERIVED: ~12 floating-point operations plus the R = c tau / 2 round trip): 1e-12 asserted;
formula with the independent D: EMPIRICAL 1e-8 (two quadratures of ~1e-9). SYNTHETIC.
"""
import math

import numpy as np
import pytest
from scipy import special
from scipy.spatial.transform import Rotation

from fmcwsim import antenna as an
from fmcwsim import antenna_pattern as ap
from fmcwsim import polarization as pl
from fmcwsim import radar_equation as rq
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import transmitter as txm
from fmcwsim import waveform as wf

PI = math.pi
C0 = 299792458.0
F0 = 2.4e9
LAM = C0 / F0
FOUR_PI = 4 * PI
RNG = np.random.default_rng(99)
A_IN, G_PA_DB, R_LOAD = 1.0, 20.0, 50.0
P_T = (A_IN ** 2 / (2 * R_LOAD)) * 10 ** (G_PA_DB / 10)        # independent: P_in = A^2/(2R), P_t = G_PA P_in = 1 W


def F_rect(u, a, b, lam):
    s = lambda x: np.where(np.abs(x) < 1e-300, 1.0, np.sin(x) / np.where(np.abs(x) < 1e-300, 1.0, x))
    return np.where(u[..., 0] >= 0, (s(PI * a * u[..., 1] / lam) * s(PI * b * u[..., 2] / lam)) ** 2, 0.0)


def F_circ(u, d, lam):
    r = np.sqrt(u[..., 1] ** 2 + u[..., 2] ** 2)
    v = PI * d * r / lam
    vv = np.where(v < 1e-12, 1.0, v)
    return np.where(u[..., 0] >= 0, np.where(v < 1e-12, 1.0, (2 * special.jv(1, vv) / vv) ** 2), 0.0)


def omega_front(F, n=500):
    xa, wa = np.polynomial.legendre.leggauss(n)
    az, el = 0.5 * PI * xa, 0.5 * PI * xa
    AZ, EL = np.meshgrid(az, el, indexing="ij")
    u = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], axis=-1)
    return float(np.sum(F(u) * np.cos(EL) * (0.5 * PI * wa)[:, None] * (0.5 * PI * wa)[None, :]))


RECT = dict(a=0.30, b=0.15)
CIRC = dict(d=0.22)
ETA_T, ETA_R = 0.8, 0.9
TXP = ap.RectangularAperturePattern(RECT["a"], RECT["b"], LAM)
RXP = ap.CircularAperturePattern(CIRC["d"], LAM)
TXM = ap.AntennaModel(TXP, ETA_T)
RXM = ap.AntennaModel(RXP, ETA_R)
TX_OR = ap.Orientation(math.radians(10), math.radians(5), math.radians(15))
RX_OR = ap.Orientation(math.radians(-8), math.radians(2), math.radians(70))
D_TX_IND = FOUR_PI / omega_front(lambda u: F_rect(u, RECT["a"], RECT["b"], LAM))
D_RX_IND = FOUR_PI / omega_front(lambda u: F_circ(u, CIRC["d"], LAM))


def ind_pattern(u_radar, orient, kind):
    """independent pattern value: rotate with scipy, evaluate the closed form"""
    uA = Rotation.from_euler("ZYX", [orient.azimuth_rad, -orient.elevation_rad, orient.roll_rad]).inv().apply(u_radar)
    return float(F_rect(uA, RECT["a"], RECT["b"], LAM)) if kind == "rect" else float(F_circ(uA, CIRC["d"], LAM))


def make_cfg(specs):
    return s4.Stage4Config(
        stage3=s3.Stage3Config(wf.CWWaveform(F0), txm.TxConfig(gain_db=G_PA_DB, R_load=R_LOAD), TXM.antenna_config(), A_IN, tuple(specs)),
        antenna=RXM.receive_config(F0), tx_aperture_size_m=TXP.aperture_size_m)


def run(specs, t=(0.0031,)):
    return s4.simulate(make_cfg(specs), np.asarray(t, dtype=float))


def radar_equation_power(Gt, Gr, plf, sigma, R):
    return P_T * Gt * Gr * plf * LAM ** 2 * sigma / (FOUR_PI ** 3 * R ** 4)


LINK = pl.monostatic_link(pl.PolarizationState.linear(0.2), pl.PolarizationState.linear(0.5))      # PLF = cos^2(0.3)
GAMMA = 0.8 * np.exp(0.7j)
SIGMA_REF = 2.0


def one_target(pos, link=LINK, gamma=GAMMA, tx_or=TX_OR, rx_or=RX_OR):
    g = ap.target_direction(pos)
    eff = ap.effective_target_reflection(gamma, ap.PlacedAntenna(TXP, tx_or), ap.PlacedAntenna(RXP, rx_or), g.direction, link)
    return g, eff


def test_polarization_link_value_is_cos_squared():
    assert LINK.plf == pytest.approx(math.cos(0.3) ** 2, abs=1e-15)


def test_effective_reflection_is_a_valid_stage3_reflection_and_preserves_phase():
    g, eff = one_target([30.0, 4.0, 1.5])
    assert abs(eff.gamma_eff) <= abs(GAMMA) + 1e-16 and abs(eff.gamma_eff) <= 1.0
    assert abs(np.angle(eff.gamma_eff) - np.angle(GAMMA)) < 1e-15
    assert eff.power_factor == pytest.approx(eff.pattern_factor_tx * eff.pattern_factor_rx * eff.polarization_loss_factor, rel=1e-15)
    spec = eff.target_spec(g.range_m, rcs_ref_m2=SIGMA_REF)
    assert isinstance(spec, s3.TargetSpec) and spec.reflection == eff.gamma_eff
    assert abs(abs(eff.gamma_eff) ** 2 - abs(GAMMA) ** 2 * eff.power_factor) < 1e-15
    assert "EXACTLY" in eff.statement and "PHASE" in eff.statement and eff.label == "SYNTHETIC"
    assert set(eff.units) == set(eff.kinds)
    assert not eff.direction.flags.writeable


def test_engine_port_power_equals_range_equation_with_angle_dependent_gains():
    pos = [30.0, 4.0, 1.5]
    g, eff = one_target(pos)
    res = run([eff.target_spec(g.range_m, rcs_ref_m2=SIGMA_REF)])
    P_engine = float(np.asarray(res.available_power_w).ravel()[0])
    sigma = abs(GAMMA) ** 2 * SIGMA_REF
    # (1) with the module's own peak gains and pattern factors: the coupling itself, to rounding
    Gt, Gr = TXM.gain, RXM.gain
    P1 = radar_equation_power(Gt * eff.pattern_factor_tx, Gr * eff.pattern_factor_rx, eff.polarization_loss_factor, sigma, g.range_m)
    assert abs(P_engine / P1 - 1.0) < 1e-12
    # (2) fully independent evaluation: rotation by scipy, closed-form patterns, directivity from the independent integral
    ft = ind_pattern(g.direction, TX_OR, "rect")
    fr = ind_pattern(g.direction, RX_OR, "circ")
    P2 = radar_equation_power(ETA_T * D_TX_IND * ft, ETA_R * D_RX_IND * fr, math.cos(0.3) ** 2, sigma, g.range_m)
    assert abs(P_engine / P2 - 1.0) < 1e-8          # EMPIRICAL: two independent quadratures (~1e-9 each) plus 1e-12 coupling
    assert abs(eff.pattern_factor_tx / ft - 1.0) < 1e-11 and abs(eff.pattern_factor_rx / fr - 1.0) < 1e-11
    assert 0.0 < eff.power_factor < 1.0


def test_boresight_gains_times_pattern_factor_reproduce_stage3_eirp_and_richards_identity():
    # on the common boresight, f = 1 and PLF = 1: the engine reduces to the accepted scalar chain, and the same-antenna
    # monostatic formula of radar_equation (Richards (2.8)) is the oracle
    same = ap.AntennaModel(ap.CircularAperturePattern(0.22, LAM), 0.85)
    cfg3 = s3.Stage3Config(wf.CWWaveform(F0), txm.TxConfig(gain_db=G_PA_DB, R_load=R_LOAD), same.antenna_config(), A_IN,
                           (s3.TargetSpec(25.0, reflection=0.6, rcs_ref_m2=3.0),))
    cfg4 = s4.Stage4Config(stage3=cfg3, antenna=same.receive_config(F0))
    r = s4.simulate(cfg4, np.array([0.0031]))
    assert abs(r.stage3.eirp_w / same.eirp(P_T) - 1.0) < 1e-13                                   # EIRP = G P_t (Stage 2 chain)
    want = rq.received_power_same_antenna(P_T, same.gain, LAM, 0.6 ** 2 * 3.0, 25.0)
    assert abs(float(np.asarray(r.available_power_w).ravel()[0]) / want - 1.0) < 1e-12
    eff = ap.effective_target_reflection(0.6, same.pattern, same.pattern, np.array([1.0, 0.0, 0.0]), 1.0)
    assert eff.gamma_eff == 0.6 and eff.power_factor == 1.0


def test_pattern_loss_appears_only_through_sigma_and_scales_aperture_plane_density():
    g, eff = one_target([30.0, 4.0, 1.5])
    ref = run([s3.TargetSpec(g.range_m, reflection=GAMMA, rcs_ref_m2=SIGMA_REF)])
    new = run([eff.target_spec(g.range_m, rcs_ref_m2=SIGMA_REF)])
    ratio_port = float(np.asarray(new.available_power_w).ravel()[0] / np.asarray(ref.available_power_w).ravel()[0])
    assert abs(ratio_port / eff.power_factor - 1.0) < 1e-12
    # the Stage 3 aperture-plane density is scaled too (documented caveat: the loss lives in sigma)
    ratio_q = float(np.asarray(new.stage3.power_densities).ravel()[0] / np.asarray(ref.stage3.power_densities).ravel()[0])
    assert abs(ratio_q / eff.power_factor - 1.0) < 1e-12
    # echo phase is untouched: the phasors differ only by the real positive factor sqrt(power_factor)
    za, zb = np.asarray(ref.stage3.phasor).ravel()[0], np.asarray(new.stage3.phasor).ravel()[0]
    assert abs(zb / za - math.sqrt(eff.power_factor)) < 1e-12


def test_two_targets_at_different_angles_sum_incoherently_to_per_target_range_equations():
    pos = [[30.0, 4.0, 1.5], [18.0, -3.0, -0.8]]
    gam = [GAMMA, 0.5 * np.exp(-1.1j)]
    sig = [2.0, 0.7]
    specs, want = [], 0.0
    for p, gm, sg in zip(pos, gam, sig):
        g, eff = one_target(p, gamma=gm)
        specs.append(eff.target_spec(g.range_m, rcs_ref_m2=sg))
        ft, fr = ind_pattern(g.direction, TX_OR, "rect"), ind_pattern(g.direction, RX_OR, "circ")
        want += radar_equation_power(ETA_T * D_TX_IND * ft, ETA_R * D_RX_IND * fr, math.cos(0.3) ** 2, abs(gm) ** 2 * sg, g.range_m)
    res = run(specs)
    got = float(np.asarray(res.port.incoherent_available_power_w).ravel()[0])
    assert abs(got / want - 1.0) < 1e-8                                       # same EMPIRICAL margin as above


def test_far_field_indicator_agrees_with_stage4_port_indicator():
    g, eff = one_target([30.0, 4.0, 1.5])
    res = run([eff.target_spec(g.range_m, rcs_ref_m2=SIGMA_REF)])
    ind_tx = ap.far_field_indicator(TXP.aperture_size_m, LAM, g.range_m)
    ind_rx = ap.far_field_indicator(RXP.aperture_size_m, LAM, g.range_m)
    assert ind_tx.in_far_field and ind_rx.in_far_field
    P = res.port
    fl = float(np.asarray(P.far_field_min_range_m).ravel()[0])                     # the N_LAMBDA lambda floor of receiver.py
    for ind, thr in ((ind_tx, P.far_field_threshold_tx_m), (ind_rx, P.far_field_threshold_rx_m)):
        assert ind.threshold_m == pytest.approx(max(float(np.asarray(thr).ravel()[0]), fl), rel=1e-12)
    assert bool(np.all(P.far_field_rx)) == ind_rx.in_far_field and bool(np.all(P.far_field_tx)) == ind_tx.in_far_field
    near = ap.far_field_indicator(TXP.aperture_size_m, LAM, 1.0)
    assert near.in_far_field is False


def test_pattern_factor_never_amplifies_for_random_geometry_and_polarization():
    for _ in range(300):
        u = RNG.normal(size=3)
        u[0] = abs(u[0]) + 3.0                      # within ~55 deg of x: always in front of both tilted apertures
        u /= np.linalg.norm(u)
        o1 = ap.Orientation(RNG.uniform(-0.5, 0.5), RNG.uniform(-0.5, 0.5), RNG.uniform(-PI, PI))
        o2 = ap.Orientation(RNG.uniform(-0.5, 0.5), RNG.uniform(-0.5, 0.5), RNG.uniform(-PI, PI))
        gm = RNG.uniform(0, 1) * np.exp(1j * RNG.uniform(-PI, PI))
        plf = RNG.uniform(0, 1)
        eff = ap.effective_target_reflection(gm, ap.PlacedAntenna(TXP, o1), ap.PlacedAntenna(RXP, o2), u, plf)
        assert abs(eff.gamma_eff) <= abs(gm) + 1e-16
        if abs(gm) > 1e-3 and eff.power_factor > 1e-12:
            assert abs(np.angle(eff.gamma_eff / gm)) < 1e-12
        s3.TargetSpec(10.0, reflection=eff.gamma_eff)                         # accepted by Stage 3 validation


def test_gamma_zero_and_zero_power_factor_are_valid_reflections():
    eff0 = ap.effective_target_reflection(0.0, TXP, RXP, np.array([1.0, 0, 0]), 1.0)
    assert eff0.gamma_eff == 0
    eff1 = ap.effective_target_reflection(0.7, TXP, RXP, np.array([1.0, 0, 0]), 0.0)
    assert eff1.gamma_eff == 0 and eff1.power_factor == 0.0
    s3.TargetSpec(10.0, reflection=eff1.gamma_eff)


def test_polarization_link_object_and_float_are_interchangeable():
    u = np.array([1.0, 0.0, 0.0])
    a = ap.effective_target_reflection(0.5, TXP, RXP, u, LINK)
    b = ap.effective_target_reflection(0.5, TXP, RXP, u, LINK.plf)
    assert a.gamma_eff == b.gamma_eff


def test_circular_tx_rx_same_antenna_kills_the_echo_but_opposite_sense_keeps_it():
    # the monostatic consequence of the reflection convention (odd bounce): one RHC antenna receives nothing, an LHC one all
    u = np.array([1.0, 0.0, 0.0])
    st = pl.PolarizationState
    zero = ap.effective_target_reflection(0.9, TXP, RXP, u, pl.monostatic_link(st.circular("RHC")))
    full = ap.effective_target_reflection(0.9, TXP, RXP, u, pl.monostatic_link(st.circular("RHC"), st.circular("LHC")))
    assert abs(zero.gamma_eff) < 1e-15 and abs(full.gamma_eff - 0.9) < 1e-15


def test_refusals_in_the_coupling_name_the_parameter():
    u = np.array([1.0, 0.0, 0.0])
    cases = [
        (lambda: ap.effective_target_reflection(1.01, TXP, RXP, u, 1.0), "gamma"),
        (lambda: ap.effective_target_reflection(float("nan"), TXP, RXP, u, 1.0), "gamma"),
        (lambda: ap.effective_target_reflection(0.5, TXP, RXP, u, 1.2), "pol_factor"),
        (lambda: ap.effective_target_reflection(0.5, TXP, RXP, u, -0.1), "pol_factor"),
        (lambda: ap.effective_target_reflection(0.5, TXP, RXP, np.array([0.0, 0.0, 2.0]), 1.0), "direction"),
        (lambda: ap.effective_target_reflection(0.5, TXP, RXP, np.array([[1.0, 0, 0], [1.0, 0, 0]]), 1.0), "direction"),
        (lambda: ap.effective_target_reflection(0.5, TXP, RXP, np.array([-1.0, 0.0, 0.0]), 1.0), "direction"),   # behind both
        (lambda: ap.effective_target_reflection(0.5, "pattern", RXP, u, 1.0), "tx_pattern"),
        (lambda: ap.effective_target_reflection(0.5, TXP, None, u, 1.0), "rx_pattern"),
        (lambda: ap.effective_target_reflection(True, TXP, RXP, u, 1.0), "gamma"),
    ]
    for make, par in cases:
        with pytest.raises(ap.PatternRefusal) as e:
            make()
        assert e.value.parameter == par


def test_direction_behind_only_one_antenna_is_refused_not_silently_zeroed():
    tx_back = ap.PlacedAntenna(TXP, ap.Orientation(PI, 0.0, 0.0))           # transmit aperture faces -x
    with pytest.raises(ap.PatternRefusal) as e:
        ap.effective_target_reflection(0.5, tx_back, RXP, np.array([1.0, 0.0, 0.0]), 1.0)
    assert e.value.parameter == "direction"


def test_stage2_chain_consistency_of_peak_values():
    from fmcwsim import tx_chain as ch
    chain = ch.TransmitChain(wf.CWWaveform(F0), txm.TxConfig(gain_db=G_PA_DB, R_load=R_LOAD), TXM.antenna_config(), A_in=A_IN)
    b = chain.budget()
    assert abs(b.P_t / P_T - 1.0) < 1e-14
    assert abs(b.eirp / TXM.eirp(P_T) - 1.0) < 1e-13 and abs(b.P_rad / TXM.radiated_power(P_T) - 1.0) < 1e-13
    assert abs(b.gain_t_dbi - TXM.gain_dbi) < 1e-12


# ------------------------------------------------------------------------------------------ tabulated pattern in the engine (E2-R1)
def _trap_w(x):
    w = np.zeros_like(x)
    dx = np.diff(x)
    w[:-1] += 0.5 * dx
    w[1:] += 0.5 * dx
    return w


def _bilinear(az, el, p, a, e):
    j = min(max(int(np.searchsorted(az, a, side="right")) - 1, 0), len(az) - 2)
    i = min(max(int(np.searchsorted(el, e, side="right")) - 1, 0), len(el) - 2)
    s, t = (a - az[j]) / (az[j + 1] - az[j]), (e - el[i]) / (el[i + 1] - el[i])
    return (1 - t) * ((1 - s) * p[i, j] + s * p[i, j + 1]) + t * ((1 - s) * p[i + 1, j] + s * p[i + 1, j + 1])


def test_tabulated_patterns_drive_the_engine_with_float_factors_and_the_range_equation_holds():
    # A resolved tabulated pattern (cos^6, 5-degree grid, ~11 grid steps per half-power width) used for TX and RX through
    # effective_target_reflection and the accepted Stage 3/4 engine. Oracles written here: explicit bilinear formula, nodal
    # trapezoid D from hand-built weights, the range equation. Tolerance: 1e-12 (rounding of ~12 operations).
    az = np.radians(np.linspace(-180, 180, 73))
    el = np.radians(np.linspace(-90, 90, 37))
    AZ, EL = np.meshgrid(az, el)
    cb = np.cos(EL) * np.cos(AZ)
    tab = np.where(cb > 0, np.clip(cb, 0, 1) ** 6.0, 0.0)
    t = ap.TabulatedPattern(az, el, tab, provenance="COMPUTED_EXTERNAL", provenance_note="cos^6 stand-in generated in the test")
    eta = 0.85
    model = ap.AntennaModel(t, eta)
    omega = float(np.sum(_trap_w(el)[:, None] * np.cos(el)[:, None] * _trap_w(az)[None, :] * t.power))
    assert abs(model.D / (4 * PI / omega) - 1.0) < 1e-12 and abs(model.D / 14.0 - 1.0) < 1e-3     # exact D = 2 (n + 1) = 14
    pos = [30.0, 5.0, 2.0]
    g = ap.target_direction(pos)
    eff = ap.effective_target_reflection(GAMMA, t, t, g.direction, LINK)
    assert type(eff.pattern_factor_tx) is float and type(eff.pattern_factor_rx) is float
    f = _bilinear(az, el, t.power, g.azimuth_rad, g.elevation_rad)
    assert abs(eff.pattern_factor_tx / f - 1.0) < 1e-12 and abs(eff.pattern_factor_rx / f - 1.0) < 1e-12
    cfg = s4.Stage4Config(stage3=s3.Stage3Config(wf.CWWaveform(F0), txm.TxConfig(gain_db=G_PA_DB, R_load=R_LOAD),
                                                 model.antenna_config(), A_IN,
                                                 (eff.target_spec(g.range_m, rcs_ref_m2=SIGMA_REF),)),
                          antenna=model.receive_config(F0))
    P_engine = float(np.asarray(s4.simulate(cfg, np.array([0.0031])).available_power_w).ravel()[0])
    want = radar_equation_power(model.gain * f, model.gain * f, LINK.plf, abs(GAMMA) ** 2 * SIGMA_REF, g.range_m)
    assert abs(P_engine / want - 1.0) < 1e-10
