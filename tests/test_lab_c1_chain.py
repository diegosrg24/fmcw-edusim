"""C1 (campaign C) -- each new lab field changes the engine output it should, checked against DIRECT fmcwsim calls with the identical configuration (the engine object built here
with the engine's own constructors, not with the lab mapping under test) and against closed forms: TX line loss (tx_chain.PowerBudget of the equivalent configuration), boresight
orientation (antenna_pattern.PlacedAntenna), polarization states (polarization.monostatic_link, the PLF REPLACES the scalar), mixer leakage (mixer_leakage through ext_chain.run),
IF post sections (if_cascade.IFChain.post through ext_chain.run, and the analytic response). Refusals replayed against the engine. SYNTHETIC.

TOLERANCES (eps = 2.22e-16, float64): EXACT equality wherever both sides call the same engine function on the same inputs. Closed forms: DERIVED bounds stated at each use."""
import dataclasses
import math

import numpy as np
import pytest

import test_lab_core_common  # noqa: F401  (sys.path to the repository)
from fmcwsim import antenna as AN
from fmcwsim import antenna_pattern as AP
from fmcwsim import ext_chain as EC
from fmcwsim import ext_mixer as EM
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as IF
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import mixer_leakage as ML
from fmcwsim import polarization as POL
from fmcwsim import transmitter as TX
from fmcwsim import tx_chain as TXC

EPS = np.finfo(float).eps
LAB = L.set_fields(L.preset_state("ref_sawtooth_iq_single_lab_noif"), {"record.n_samples": 4000})            # lab-class sawtooth I/Q, 2 s of record
SCALED_IF = L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_if"), {"record.n_samples": 3000})
REAL_SCALED = L.set_fields(L.preset_state("ref_sawtooth_real_single_scaled_noif"), {"record.n_samples": 3000})


def run(st, upto):
    r = C.run_chain(st, upto, explicit=True)
    return r


def same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


# ================================================================================================ (1) TX line loss
def test_line_loss_budget_is_the_power_budget_of_the_equivalent_configuration():
    loss = 3.0
    st = L.set_field(LAB, "tx.line_loss_db", loss)
    b2, b2_0 = run(st, "B2")["B2"], run(LAB, "B2")["B2"]
    t = st.tx
    oracle = TXC.TransmitChain(C.build_waveform(st), TX.TxConfig(gain_db=t.gain_db - loss, phase_rad=t.phase_rad, R_load=t.r_load_ohm),
                               AN.AntennaConfig(t.antenna_directivity_dbi, t.antenna_efficiency), A_in=t.a_in_v).budget()
    for k, v in (("p_t_w", oracle.P_t), ("p_rad_w", oracle.P_rad), ("eirp_w", oracle.eirp), ("p_loss_w", oracle.P_loss), ("p_in_w", oracle.P_in), ("gain_pa_db", oracle.gain_pa_db)):
        assert b2.value(k) == v, k                                                       # same engine function, same inputs: exact
    # closed forms. DERIVED rtol = 16 eps: each side is <= 6 correctly rounded operations (pow, products, a quotient), plus the argument rounding of 10**(x/10), amplified
    # by ln(10) |x| / 10 < 2 for |x| <= 13 dB
    rt = 16 * EPS
    assert b2.value("p_t_w") == pytest.approx(b2_0.value("p_t_w") * 10.0 ** (-loss / 10.0), rel=rt)            # P_t = G_PA P_in / L
    assert b2.value("p_pa_out_w") == pytest.approx(b2_0.value("p_t_w"), rel=rt)                                # amplifier output = the pre-loss P_t
    assert b2.value("p_rad_w") == pytest.approx(t.antenna_efficiency * b2.value("p_t_w"), rel=rt)              # P_rad = eta P_t
    assert b2.value("p_line_loss_w") + b2.value("p_antenna_loss_w") == pytest.approx(b2.value("p_pa_out_w") - b2.value("p_rad_w"), rel=rt)
    assert b2.value("line_loss_db") == loss and b2.value("gain_pa_nominal_db") == t.gain_db
    # without a loss the composition is the identity: P_PA = P_t, no line dissipation
    assert b2_0.value("p_pa_out_w") == b2_0.value("p_t_w") and b2_0.value("p_line_loss_w") == 0.0


def test_line_loss_scales_the_echo_amplitude_by_the_voltage_ratio():
    loss = 6.0
    a1 = np.asarray(run(L.set_field(LAB, "tx.line_loss_db", loss), "B3")["B3"].arrays["amplitudes"])
    a0 = np.asarray(run(LAB, "B3")["B3"].arrays["amplitudes"])
    ok = np.isfinite(a0) & np.isfinite(a1) & (a0 > 0)
    assert ok.sum() > 0.9 * a0.size
    # DERIVED rtol = 32 eps: the two runs differ only in the amplifier gain; the Stage 2 / 3 amplitude is a chain of <= 20 correctly rounded operations per run (each <= eps / 2),
    # plus the pow-argument amplification (< 2 eps)
    np.testing.assert_allclose(a1[ok] / a0[ok], 10.0 ** (-loss / 20.0), rtol=32 * EPS, atol=0)


# ================================================================================================ (2) antenna orientation
@pytest.fixture
def rotation_released(monkeypatch):
    """C1 fix sci-C1-R01, round 2: a rotated boresight is REFUSED by lab_core.validate while lab_core.BORESIGHT_ROTATION_RELEASED is False. At C1 the display consumers outside
    C1 were not yet rotation-aware, so the switch was off; C2a / C2b made them rotation-aware and C3 turned it on (released). The engine MAPPING tested below is what the release
    exposes; the fixture pins the switch on (monkeypatch, restored after the test) so that these mapping tests do not depend on the switch, e.g. after a rollback."""
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", True)


def test_a_rotated_boresight_produces_block_results_the_displays_agree_with():
    """C1 fix sci-C1-R01, round 2, on the reviewer's case (lab-class default, n = 4000, rectangular aperture, tx boresight azimuth 30 deg, t1 at azimuth 30 deg). Before C1: B2 f_t = 1
    while the scope-3 'Q_t toward' series used 0.0623 and _b2_inconsistent was True for the CURRENT result. C1 round 2 then REFUSED the configuration; since C2a made the lab_compute_a
    consumers rotation-aware and C3 released the rotation (gap-pin change, build_lab/C3/IMPLEMENTATION_NOTES.md), B2 / B3 EVALUATE and every consumer shows the B2 factor.
    Receive side: B4 / B5 EVALUATE likewise. At the identity orientation the same consumers evaluate (control)."""
    from fmcwsim import lab_compute_a as CA
    st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 30.0, "targets[t1].azimuth_deg": 30.0})
    res = run(st, "B3")
    assert res["B2"].status == "EVALUATED" and res["B3"].status == "EVALUATED"
    f_b2 = float(res["B2"].arrays["target_pattern_factor_tx"][0])
    assert f_b2 >= 1.0 - 1e-15 and not CA._b2_inconsistent(res["B2"], st)               # on the rotated boresight (DERIVED as test_a_target_on_the_rotated_boresight_gets_the_peak_factor)
    blocks = {"B1": res["B1"], "B2": res["B2"], "B3": res["B3"]}
    dq = CA.derived_quantities("scope2_tx", st, blocks)
    assert dq["t1.pattern_factor_tx"].value == f_b2                                       # the display row IS the B2 factor (not the unrotated 0.0623)
    pd = CA.plot_b3_power_distance(st, blocks)
    assert pd.status == "EVALUATED" and np.array_equal(pd.series_named("Q_t toward t1").y, f_b2 * pd.series_named("Q_t at the target (boresight)").y)
    assert CA.plot_b2_pattern(st, blocks).status == "EVALUATED"
    # control: identity orientation, same target -> the consumers evaluate and agree with B2 (the pre-C1 path)
    s0 = L.set_field(st, "tx.boresight_azimuth_deg", 0.0)
    r0 = run(s0, "B3")
    assert r0["B2"].status != "REFUSED" and not CA._b2_inconsistent(r0["B2"], s0)
    assert CA.derived_quantities("scope2_tx", s0, {"B1": r0["B1"], "B2": r0["B2"]})["t1.pattern_factor_tx"].value == r0["B2"].arrays["target_pattern_factor_tx"][0]
    # receive side
    rx = L.set_fields(LAB, {"rx.pattern": "circular_aperture", "rx.boresight_azimuth_deg": -6.0})
    rr = run(rx, "B5")
    assert rr["B2"].status != "REFUSED" and rr["B4"].status == "EVALUATED" and rr["B5"].status == "EVALUATED"
    assert not any(r.parameter == "orientation" for r in rr["B4"].reasons)


def test_tx_and_rx_boresight_orientation_reach_the_engine_as_placed_antennas(rotation_released):
    st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 10.0, "tx.boresight_elevation_deg": 4.0,
                            "rx.pattern": "circular_aperture", "rx.boresight_azimuth_deg": -6.0, "rx.boresight_elevation_deg": 2.0,
                            "targets[t1].azimuth_deg": 3.0, "targets[t1].elevation_deg": -2.0})
    r = run(st, "B5")
    lam = st.propagation.c_mps / st.generator.f0_hz
    u = AP.direction_from_angles(math.radians(3.0), math.radians(-2.0))
    ft = AP.PlacedAntenna(AP.RectangularAperturePattern(0.22, 0.22, lam), AP.Orientation(math.radians(10.0), math.radians(4.0), 0.0)).pattern_factor(u)
    fr = AP.PlacedAntenna(AP.CircularAperturePattern(0.22, lam), AP.Orientation(math.radians(-6.0), math.radians(2.0), 0.0)).pattern_factor(u)
    assert r["B2"].arrays["target_pattern_factor_tx"][0] == ft
    assert r["B5"].arrays["target_pattern_factor_tx"][0] == ft and r["B5"].arrays["target_pattern_factor_rx"][0] == fr
    # the unrotated factors differ (the orientation is not decorative)
    r0 = run(L.set_fields(st, {"tx.boresight_azimuth_deg": 0.0, "tx.boresight_elevation_deg": 0.0, "rx.boresight_azimuth_deg": 0.0, "rx.boresight_elevation_deg": 0.0}), "B5")
    assert r0["B5"].arrays["target_pattern_factor_tx"][0] != ft and r0["B5"].arrays["target_pattern_factor_rx"][0] != fr


def test_a_target_on_the_rotated_boresight_gets_the_peak_factor(rotation_released):
    """Closed form: toward the boresight F = 1. DERIVED: the rotated direction is (1, d, d) with |d| <= 4 eps; sinc^2(w d / lambda) >= 1 - (pi w d / lambda)^2 / 3 > 1 - 1e-30."""
    st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 25.0, "tx.boresight_elevation_deg": -10.0,
                            "targets[t1].azimuth_deg": 25.0, "targets[t1].elevation_deg": -10.0})
    assert run(st, "B2")["B2"].arrays["target_pattern_factor_tx"][0] >= 1.0 - 1e-15


def test_the_rotation_aware_display_geometry_agrees_with_the_block_arrays(rotation_released):
    """C1 fix sci-C1-R01: lab_chain.placed_antenna / target_antenna_geometry (what the display consumers must read) give, for the same state, EXACTLY the per-target factors of
    B2 / B5 and the angles of the ROTATED antenna (oracle: the engine PlacedAntenna built here). The reviewer's case: rectangular aperture, boresight azimuth 30 deg, t1 at azimuth
    30 deg (on the rotated boresight): factor 1, 0 deg off the boresight, marker at antenna-frame azimuth 0 (the unrotated rebuild gives 0.0623 and 30 deg).
    DERIVED bounds: |1 - u_A,x| <= 4 eps (one 3 x 3 rotation of a unit vector), so arccos(u_A,x) <= sqrt(8 eps) = 4.2e-8 rad; atan2(u_y, u_x) with |u_y| <= 4 eps: <= 4 eps rad."""
    st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 30.0, "targets[t1].azimuth_deg": 30.0})
    b2 = run(st, "B2")["B2"]
    g = C.target_antenna_geometry(st, "tx")[0]
    lam = st.propagation.c_mps / st.generator.f0_hz
    pat = AP.RectangularAperturePattern(0.22, 0.22, lam)
    u = AP.direction_from_angles(math.radians(30.0), 0.0)
    oracle = AP.PlacedAntenna(pat, AP.Orientation(math.radians(30.0), 0.0, 0.0))
    assert g["pattern_factor"] == b2.arrays["target_pattern_factor_tx"][0] == float(oracle.pattern_factor(u)) and g["valid"]
    assert g["pattern_factor"] >= 1.0 - 1e-15
    assert abs(g["off_boresight_deg"]) <= math.degrees(math.sqrt(8 * EPS)) and abs(g["antenna_azimuth_deg"]) <= math.degrees(4 * EPS)
    assert float(AP.PlacedAntenna(pat).pattern_factor(u)) < 0.1                            # the unrotated rebuild (what the stale consumers show) is a different number
    placed = C.placed_antenna(st, "tx")
    assert isinstance(placed, AP.PlacedAntenna) and float(placed.pattern_factor(u)) == g["pattern_factor"]
    # receive side: the B5 factor of a rotated receive pattern
    st2 = L.set_fields(LAB, {"rx.pattern": "circular_aperture", "rx.boresight_azimuth_deg": -6.0, "rx.boresight_elevation_deg": 2.0,
                             "targets[t1].azimuth_deg": 3.0, "targets[t1].elevation_deg": -2.0})
    gr = C.target_antenna_geometry(st2, "rx")[0]
    assert gr["pattern_factor"] == run(st2, "B5")["B5"].arrays["target_pattern_factor_rx"][0]
    # a target behind the rotated antenna: not valid, as the L-PATTERN-DIRECTION rule says (no factor)
    behind = C.target_antenna_geometry(L.set_fields(LAB, {"tx.pattern": "circular_aperture", "tx.boresight_azimuth_deg": 100.0}), "tx")[0]
    # DERIVED atol 1e-12 deg: arccos is well conditioned at 100 deg (error <= 4 eps / sin 100 deg rad = 5e-14 deg)
    assert not behind["valid"] and math.isnan(behind["pattern_factor"]) and behind["off_boresight_deg"] == pytest.approx(100.0, abs=1e-12)
    # neutral orientation: the antenna frame is the radar frame and the factor is the pre-C1 PlacedAntenna(pattern) one, bit for bit
    s0 = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "targets[t1].azimuth_deg": 3.0, "targets[t1].elevation_deg": -2.0})
    g0 = C.target_antenna_geometry(s0, "tx")[0]
    u0 = AP.direction_from_angles(math.radians(3.0), math.radians(-2.0))
    assert g0["pattern_factor"] == float(AP.PlacedAntenna(pat).pattern_factor(u0)) == run(s0, "B2")["B2"].arrays["target_pattern_factor_tx"][0]
    assert math.radians(g0["antenna_azimuth_deg"]) == pytest.approx(math.radians(3.0), abs=8 * EPS * math.pi)
    assert math.radians(g0["antenna_elevation_deg"]) == pytest.approx(math.radians(-2.0), abs=8 * EPS * math.pi)
    with pytest.raises(L.LabRefusal):
        C.placed_antenna(st, "lo")


# ================================================================================================ (3) polarization states
@pytest.mark.parametrize("tx,txa,rx,rxa,plf", [("RHC", 0.0, "LHC", 0.0, 1.0), ("LHC", 0.0, "RHC", 0.0, 1.0), ("RHC", 0.0, "RHC", 0.0, 0.0), ("LHC", 0.0, "LHC", 0.0, 0.0),
                                               ("linear", 0.0, "linear", 0.0, 1.0), ("linear", 0.0, "linear", 60.0, 0.25), ("linear", 30.0, "linear", -60.0, 0.0),
                                               ("RHC", 0.0, "linear", 45.0, 0.5)])
def test_the_derived_plf_is_the_engine_link_and_the_closed_form(tx, txa, rx, rxa, plf):
    """Odd-bounce target (identity S): the same circular sense on transmit and receive gives PLF = 0, the opposite sense 1; linear co / cross cos^2(delta); circular -> linear 1/2.
    DERIVED atol = 4 eps: |<a, w>|^2 of unit Jones vectors, <= 4 correctly rounded operations of magnitude <= 1."""
    st = L.set_fields(LAB, {"rx.polarization_model": "states", "rx.pol_tx_state": tx, "rx.pol_tx_angle_deg": txa, "rx.pol_rx_state": rx, "rx.pol_rx_angle_deg": rxa})
    s_tx = POL.PolarizationState.linear(math.radians(txa)) if tx == "linear" else POL.PolarizationState.circular(tx)
    s_rx = POL.PolarizationState.linear(math.radians(rxa)) if rx == "linear" else POL.PolarizationState.circular(rx)
    oracle = POL.monostatic_link(s_tx, s_rx).plf
    assert C.effective_plf(st) == oracle == L.effective_plf(st.rx)
    assert oracle == pytest.approx(plf, abs=4 * EPS)
    if tx != "linear" and tx == rx:
        assert oracle == 0.0                                                             # exactly: the reflected wave is the orthogonal state


def test_the_derived_plf_replaces_the_scalar_never_both():
    """The states model feeds the engine the link PLF INSTEAD of rx.pol_factor: its mixer output equals, bit for bit, the scalar model with pol_factor = that PLF (a double count
    would scale the echo by PLF twice), and rx.pol_factor has no effect under the states model."""
    states = L.set_fields(LAB, {"rx.polarization_model": "states", "rx.pol_rx_angle_deg": 60.0})
    plf = L.effective_plf(states.rx)
    a = run(states, "B6")
    b = run(L.set_fields(LAB, {"rx.pol_factor": plf}), "B6")
    c = run(L.set_field(states, "rx.pol_factor", 0.3), "B6")
    for k in ("z_v", "i_v", "q_v"):
        assert same(a["B6"].arrays[k], b["B6"].arrays[k]) and same(a["B6"].arrays[k], c["B6"].arrays[k]), k
    assert a["B5"].value("polarization_loss_factor") == plf and a["B5"].value("plf_derived") == plf
    assert not same(a["B6"].arrays["z_v"], run(LAB, "B6")["B6"].arrays["z_v"])          # PLF 0.25 != 1: the echo changes


def test_the_b4_echo_amplitudes_carry_the_derived_plf_like_b6():
    """C1 fix sci-C1-R02: B4 (the echo amplitudes) must apply the SAME effective PLF as B6 under the states model with rx.pol_factor left at 1 (the B4 reuse of the B3 echoes is keyed
    on the effective PLF, not on rx.pol_factor): B4 equals, bit for bit, the scalar run with pol_factor = the derived PLF, and is sqrt(PLF) times the PLF = 1 run.
    DERIVED rtol 8 eps: the two amplitudes differ by the factor sqrt(PLF) inside Gamma sqrt(f_t f_r PLF) (a sqrt and a product, <= 2 u each) and the ratio adds u."""
    states = L.set_fields(LAB, {"rx.polarization_model": "states", "rx.pol_rx_angle_deg": 60.0})
    assert states.rx.pol_factor == 1.0
    plf = L.effective_plf(states.rx)
    a = np.asarray(run(states, "B4")["B4"].arrays["echo_amplitudes"])
    b = np.asarray(run(L.set_field(LAB, "rx.pol_factor", plf), "B4")["B4"].arrays["echo_amplitudes"])
    a0 = np.asarray(run(LAB, "B4")["B4"].arrays["echo_amplitudes"])
    assert same(a, b)
    ok = np.isfinite(a) & np.isfinite(a0) & (a0 > 0)
    assert ok.sum() > 0.9 * a0.size
    np.testing.assert_allclose(a[ok] / a0[ok], math.sqrt(plf), rtol=8 * EPS, atol=0)


def test_a_zero_derived_plf_is_refused_before_any_run():
    st = L.set_fields(LAB, {"rx.polarization_model": "states", "rx.pol_tx_state": "RHC", "rx.pol_rx_state": "RHC"})
    r = run(st, "B6")
    assert r["B5"].status == "REFUSED" and any(x.parameter == "pol_factor" for x in r["B5"].reasons)


# ================================================================================================ (4) mixer leakage
def _engine_run_with(st0, upto, *, leakage=None, post=None):
    """ext_chain.run of the lab's scenario of `st0` (no C1 feature) with the C1 engine object substituted by DIRECT engine constructors."""
    sc = C.build_scenario(st0, upto)
    if leakage is not None:
        sc = dataclasses.replace(sc, mixer=dataclasses.replace(sc.mixer, leakage=leakage))
    if post is not None:
        sc = dataclasses.replace(sc, if_spec=dataclasses.replace(sc.if_spec, chain=dataclasses.replace(sc.if_spec.chain, post=post)))
    return EC.run(sc)


def test_leakage_path_matches_the_engine_with_the_identical_leakage_config():
    edits = {"mixer.leakage_enabled": True, "mixer.leak_mechanism": "tx_rx_coupling", "mixer.leak_amplitude_v": 0.01, "mixer.leak_phase_rad": 0.4, "mixer.leak_delay_s": 2.0e-6}
    st = L.set_fields(LAB, edits)
    lab = run(st, "B6")["B6"]
    er = _engine_run_with(LAB, "B6", leakage=ML.LeakageConfig(paths=(ML.LeakagePath("tx_rx_coupling", 0.01, 0.4, 2.0e-6, name="leak"),)))
    assert same(lab.arrays["z_v"], er.mixer.z_v) and same(lab.arrays["leakage_complex_difference_v"], er.mixer.leakage_complex_difference_v)
    # composition (ext_mixer: targets + leakage difference terms, voltages added): z(leak) - z(no leak) = z_L. DERIVED atol = 4 eps max|z| (one addition per sample on each side)
    z0 = np.asarray(run(LAB, "B6")["B6"].arrays["z_v"])
    d = np.asarray(lab.arrays["z_v"]) - z0
    zl = np.asarray(lab.arrays["leakage_complex_difference_v"])[0]
    ok = np.isfinite(d) & np.isfinite(zl)
    np.testing.assert_allclose(d[ok], zl[ok], rtol=0, atol=4 * EPS * float(np.nanmax(np.abs(z0))))
    assert np.nanmax(np.abs(zl)) > 0.0


def test_self_mixing_and_lo_feedthrough_match_the_engine_on_the_real_total_output():
    edits = {"mixer.leakage_enabled": True, "mixer.leak_mechanism": "lo_self_mixing", "mixer.leak_amplitude_v": 0.02, "mixer.leak_delay_s": 1.0e-4,
             "mixer.feedthrough_enabled": True, "mixer.feed_source": "lo", "mixer.feed_voltage_ratio": 0.05, "mixer.feed_phase_rad": 0.3}
    base = L.set_fields(REAL_SCALED, {"mixer.output": "total", "record.fs_hz": 2.0e6, "record.n_samples": 4000})
    st = L.set_fields(base, edits)
    lab = run(st, "B6")["B6"]
    assert lab.status == "EVALUATED", lab.summary()
    leak = ML.LeakageConfig(paths=(ML.LeakagePath("lo_self_mixing", 0.02, 0.0, 1.0e-4, name="leak"),), feedthrough=(ML.FeedthroughPath("lo", 0.05, 0.3, name="feed"),))
    er = _engine_run_with(base, "B6", leakage=leak)
    assert same(lab.arrays["if_v"], er.mixer.if_v) and same(lab.arrays["feedthrough_v"], er.mixer.feedthrough_v)
    assert not same(lab.arrays["if_v"], run(base, "B6")["B6"].arrays["if_v"])


@pytest.mark.parametrize("edits", [
    {"mixer.model": "conversion_gain", "mixer.feedthrough_enabled": True, "mixer.feed_source": "lo"},
    {"mixer.architecture": "real", "mixer.leak_mechanism": "lo_self_mixing", "mixer.leak_lo_port": "q"},
    {"mixer.feedthrough_enabled": True, "mixer.feed_source": "rf", "mixer.noise_mode": "rf", "mixer.noise_stage4_budget": True, "rx.noise_enabled": True,
     "mixer.noise_additive_density_v2_hz": 0.0},
])
def test_the_leakage_refusals_of_validate_are_the_engine_refusals(edits):
    st = L.set_fields(REAL_SCALED, dict(edits, **{"mixer.leakage_enabled": True}))
    scene, _ = C.build_scene(st)
    with pytest.raises(L.LabRefusal) as e:
        C.build_mixer_config(st, scene)
    assert e.value.parameter == "leakage" and e.value.engine_class == "ExtMixerRefusal"
    hits = [f for f in L.validate(st).blocks["B6"].findings if f.status == "REFUSED" and f.id.startswith("L-LEAKAGE")]
    assert len(hits) == 1 and hits[0].parameter == "leakage"          # (the RF-noise case is also refused for its sample rate, R-NOISE-RF-GHZ: a separate, pre-C1 rule)


def test_the_self_mixing_delay_rule_is_the_engine_rule():
    st = L.set_fields(REAL_SCALED, {"mixer.leakage_enabled": True, "mixer.leak_mechanism": "lo_self_mixing", "mixer.lo_delay_s": 0.6, "mixer.leak_delay_s": 0.5})
    scene, _ = C.build_scene(st)
    cfg = C.build_mixer_config(st, scene)                               # constructible: the engine refuses at the mixing
    with pytest.raises(ValueError) as e:
        EM.simulate(cfg, np.array([1.0, 1.0 + 1.0e-4]))
    assert "DELAY_MAX_S" in str(e.value)
    assert any(f.id == "L-LEAKAGE-DELAY" for f in L.validate(st).blocks["B6"].findings)


# ================================================================================================ (5) IF post sections
def test_post_sections_match_the_engine_chain_with_identical_post_designs():
    n = 2
    st = L.set_field(SCALED_IF, "if_chain.post_sections", n)
    lab = run(st, "B7")["B7"]
    assert lab.status == "EVALUATED", lab.summary()
    f = st.if_chain
    post = tuple(IF.design(f.lpf_family, f.lpf_order, f.lpf_fc_hz, kind="lowpass") for _ in range(n))
    er = _engine_run_with(SCALED_IF, "B7", post=post)
    # the masked (segment-boundary) instants: NaN in the lab's analog view, the declared placeholder 0 in ext_chain.run's analog record (masked_policy 'placeholder_zero'; the
    # same pre-C1 behaviour without post sections). Every other sample: exact.
    masked = np.asarray(lab.arrays["masked"])
    assert np.array_equal(np.flatnonzero(masked), np.asarray(er.masked_indices))
    for k, b in (("analog_i_v", "I"), ("analog_q_v", "Q")):
        assert same(np.asarray(lab.arrays[k])[~masked], np.asarray(er.analog[b])[~masked]), k
    assert not same(lab.arrays["analog_i_v"], run(SCALED_IF, "B7")["B7"].arrays["analog_i_v"])


def test_post_sections_multiply_the_analytic_response():
    """Closed form of the series chain: |H| in dB = 20 log10|G| + (N + 1) x the LPF (if_cascade: sum of the 6.1 log-domain magnitudes). DERIVED atol = 8 eps max|terms| (a sum of
    at most 5 terms)."""
    f_hz = np.geomspace(10.0, 3.0e4, 200)
    st = L.set_fields(SCALED_IF, {"if_chain.post_sections": 3})
    ch = C.design_if_chain(st)
    assert len(ch.post) == 3 and all((p.family, p.order, p.fc_hz) == (ch.lpf.family, ch.lpf.order, ch.lpf.fc_hz) for p in ch.post)
    lpf_db = CAS.chain_response(CAS.IFChain(lpf=ch.lpf), f_hz).mag_db
    want = 20.0 * math.log10(abs(ch.gain_v)) + 4.0 * np.asarray(lpf_db) + (np.asarray(CAS.chain_response(CAS.IFChain(hpf=ch.hpf), f_hz).mag_db) if ch.hpf is not None else 0.0)
    got = np.asarray(CAS.chain_response(ch, f_hz).mag_db)
    np.testing.assert_allclose(got, want, rtol=0, atol=8 * EPS * float(np.max(np.abs(want)) + 1.0))


def test_chebyshev_post_sections_carry_the_lpf_ripple():
    """C1 fix sci-C1-R04: a Chebyshev type-I LPF with a ripple that is not the engine default (0.5 dB): every post section is the DIRECT if_filter.design of the same family, order,
    corner AND ripple (exact response: same engine function, same inputs), and the chain response is (N + 1) x that section (closed form, DERIVED atol as above)."""
    f_hz = np.geomspace(10.0, 3.0e4, 200)
    st = L.set_fields(SCALED_IF, {"if_chain.lpf_family": "chebyshev1", "if_chain.lpf_ripple_db": 0.5, "if_chain.post_sections": 2})
    f = st.if_chain
    ch = C.design_if_chain(st)
    oracle = IF.design("chebyshev1", f.lpf_order, f.lpf_fc_hz, kind="lowpass", ripple_db=0.5)
    want_sec = np.asarray(CAS.chain_response(CAS.IFChain(lpf=oracle), f_hz).mag_db)
    assert len(ch.post) == 2
    for p in ch.post:
        assert same(CAS.chain_response(CAS.IFChain(lpf=p), f_hz).mag_db, want_sec)
    # the ripple is not decorative: a 1 dB design has another response
    other = IF.design("chebyshev1", f.lpf_order, f.lpf_fc_hz, kind="lowpass", ripple_db=1.0)
    assert not same(CAS.chain_response(CAS.IFChain(lpf=other), f_hz).mag_db, want_sec)
    want = 20.0 * math.log10(abs(ch.gain_v)) + 3.0 * want_sec + (np.asarray(CAS.chain_response(CAS.IFChain(hpf=ch.hpf), f_hz).mag_db) if ch.hpf is not None else 0.0)
    np.testing.assert_allclose(np.asarray(CAS.chain_response(ch, f_hz).mag_db), want, rtol=0, atol=8 * EPS * float(np.max(np.abs(want)) + 1.0))


@pytest.mark.parametrize("family", ["butterworth", "chebyshev1"])
def test_the_b7_time_response_window_grows_with_the_post_sections(family):
    """C1 fix sci-C1-R07: the impulse / step display window is (N + 1) x 8 / (2 pi f_c) (N + 1 identical sections in series: their durations add; N = 0 the pre-C1 window). The
    window must show the cascade at least as settled as the single section in its own window: |step(t_end) - H(0)| (N = 2) <= the same for N = 0. EMPIRICAL criterion (the pre-C1
    window is the reference; measured 7.8e-4 -> 7.1e-6 Butterworth, 1.4e-2 -> 1.7e-4 Chebyshev 1 dB, relative to H(0)); the endpoint itself is the closed form (linspace end exact)."""
    res = {}
    for n in (0, 2):
        st = L.set_fields(SCALED_IF, {"if_chain.lpf_family": family, "if_chain.post_sections": n})
        b7 = run(st, "B7")["B7"]
        assert b7.status == "EVALUATED", b7.summary()
        t = np.asarray(b7.arrays["response_t_s"])
        assert t[-1] == (n + 1) * 8.0 / (2.0 * math.pi * st.if_chain.lpf_fc_hz) if n else t[-1] == 8.0 / (2.0 * math.pi * st.if_chain.lpf_fc_hz)
        res[n] = abs(float(np.asarray(b7.arrays["step_response"])[-1]) - b7.value("dc_gain")) / abs(b7.value("dc_gain"))
    assert res[2] <= res[0], res


def test_while_the_scope7_description_omits_the_post_sections_b7_states_the_evaluated_topology():
    """C1 fix sci-C1-R07 residual (round 3). HISTORY: at C1 round 3 the cause lay outside C1: lab_compute_c._s7_derived_all built 'chain_description' from ch.hpf / ch.gain_v /
    ch.lpf only (never ch.post), so with post sections the text understated the EVALUATED chain, and C1 added the INFORMATIONAL L-IF-POST-DESCRIPTION. The text has since been
    corrected ('; post low-pass k <family> order <n> f_c = ...' for every section, lab_compute_c) and I3 retired the finding. GATE read from the ACTUAL consumer output (still
    enforced): the evaluated chain of the B7 block has N post sections, each the direct if_filter.design of the LPF (oracle); whenever the scope-7 description does not NAME every one
    of them ('post low-pass 1' ... 'post low-pass N' in its value; B1c, I3-RV-01: the note's boilerplate 'IFChain(hpf, gain_v, lpf, post)' never counts), the B7 validation must
    carry the INFORMATIONAL L-IF-POST-DESCRIPTION stating 'N x post LPF'. With the finding retired, a description that drops a section fails here (KeyError). Same gate for the
    note of the 'chain total' curve."""
    from fmcwsim import lab_compute_c as CC
    n = 2
    st = L.set_field(SCALED_IF, "if_chain.post_sections", n)
    r = run(st, "B7")
    b7 = r["B7"]
    assert b7.status == "EVALUATED", b7.summary()
    f = st.if_chain
    oracle = IF.design(f.lpf_family, f.lpf_order, f.lpf_fc_hz, kind="lowpass")
    ch = b7.objects["chain"]
    assert len(ch.post) == n and all((p.family, p.order, p.fc_hz) == (oracle.family, oracle.order, oracle.fc_hz) for p in ch.post)
    desc = CC.derived_quantities("S7", st, r)["chain_description"]
    assert desc.status == "EVALUATED" and isinstance(desc.value, str)
    if not all(f"post low-pass {k}" in desc.value for k in range(1, n + 1)):                    # I3-RV-01: the specific wording of every section, in the value only
        g = {x.id: x for x in L.validate(st).blocks["B7"].findings}["L-IF-POST-DESCRIPTION"]
        assert g.informational and f"{n} x post LPF" in g.summary and "chain_description" in g.summary
    # round 4 (reviewer: 'so does the chain total note'): the note of the 'chain total' curve of the response plot is a second consumer text; same gate
    pd = CC.plot_data("s7_response", st, r)
    assert pd.status == "EVALUATED", pd.reason
    tot = [s for s in pd.series if s.name == "chain total"]
    assert len(tot) == 1
    if "post" not in tot[0].note.lower():
        g = {x.id: x for x in L.validate(st).blocks["B7"].findings}["L-IF-POST-DESCRIPTION"]
        assert "'chain total'" in g.summary and "s7_response" in g.summary


# ================================================================================================ presets / scenario mapping
def test_a_scenario_with_leakage_and_post_sections_maps_back_to_the_same_fields():
    st = L.set_fields(SCALED_IF, {"if_chain.post_sections": 2, "mixer.leakage_enabled": True, "mixer.leak_mechanism": "lo_self_mixing", "mixer.leak_lo_port": "q",
                                  "mixer.leak_amplitude_v": 0.003, "mixer.feedthrough_enabled": True, "mixer.feed_source": "rf", "mixer.feed_voltage_ratio": 0.2})
    back = L._state_from_scenario(C.build_scenario(st, "B9"), st.scale, st.name)
    assert back.mixer == st.mixer and back.if_chain == st.if_chain
    # a chain whose post section differs from the LPF is not representable: refused by name
    sc = C.build_scenario(SCALED_IF, "B9")
    other = IF.design("butterworth", 1, 123.0, kind="lowpass")
    sc = dataclasses.replace(sc, if_spec=dataclasses.replace(sc.if_spec, chain=dataclasses.replace(sc.if_spec.chain, post=(other,))))
    with pytest.raises(L.LabRefusal) as e:
        L._state_from_scenario(sc, "scaled_educational", "x")
    assert e.value.parameter == "if_chain.post"
