"""C2a (campaign C, 2026-11-30) - scopes 1-3 of the laboratory: the C1 controls of scope 2, the rotation-aware scope-2 / 3 consumers, the scope-3 mirror of scope 4's target
controls and the explicit spreading / gap rows. SYNTHETIC; every value is an EXAMPLE.

ORACLES are independent of the code under test: the accepted Stage 2 engine built directly from the raw numbers (tx_chain.TransmitChain with TxConfig(G - L)), closed forms
(P_PA = 10^(G/10) A^2 / 2R, 4 pi R^2), polarization.monostatic_link and antenna_pattern objects built in the test. Tolerances are DERIVED (stated next to each) or exact."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import antenna as an  # noqa: E402
from fmcwsim import antenna_pattern as ap  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_a as A  # noqa: E402
from fmcwsim import lab_compute_b as CB  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_a as T  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import polarization as pol  # noqa: E402
from fmcwsim import transmitter as tx  # noqa: E402
from fmcwsim import tx_chain as ch  # noqa: E402
from fmcwsim import waveform as wf  # noqa: E402

EPS = float(np.finfo(float).eps)
C0 = 299792458.0


def lab():
    return L.default_state("lab_class_example")


def sets(st, items):
    return L.set_fields(st, dict(items))


@pytest.fixture
def released(monkeypatch):
    """The boresight release switch ON for one test (the C1 fixture idiom): what the consumers will show once lab_text_b is rotation-aware too (DECISIONS_PENDING)."""
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", True)
    yield


# ============================================================================== scope 2: the feed-line budget against the engine and closed forms
BUDGET_CASES = [(13.0, 0.0, 0.3, 50.0, 20.0, 0.8), (13.0, 3.0, 0.3, 50.0, 20.0, 0.8), (20.0, 7.5, 1.0, 75.0, 10.0, 0.5), (6.0, 12.0, 0.05, 50.0, 25.0, 0.95),
                (-3.0, 0.25, 2.0, 100.0, 3.0, 0.3), (30.0, 60.0, 0.5, 50.0, 30.0, 1.0)]


@pytest.mark.parametrize("g,l_db,a_in,r,d,eta", BUDGET_CASES)
def test_scope2_budget_rows_are_the_power_budget_of_the_equivalent_configuration(g, l_db, a_in, r, d, eta):
    st = sets(lab(), {"tx.gain_db": g, "tx.line_loss_db": l_db, "tx.a_in_v": a_in, "tx.r_load_ohm": r, "tx.antenna_directivity_dbi": d, "tx.antenna_efficiency": eta})
    dq = A.derived_quantities("scope2_tx", st)
    # ORACLE 1: the accepted Stage 2 chain built here from the raw numbers with the EQUIVALENT amplifier gain G - L (the waveform does not enter the budget)
    b = ch.TransmitChain(wf.CWWaveform(1e3), tx.TxConfig(g - l_db, 0.7, r), an.AntennaConfig(d, eta), A_in=a_in).budget()
    for key, val in (("p_t", b.P_t), ("p_rad", b.P_rad), ("p_loss", b.P_loss), ("eirp", b.eirp), ("gain_t_dbi", b.gain_t_dbi), ("p_in", b.P_in), ("a_out", b.A_out)):
        assert dq[key].value == val and dq[key].status == "EVALUATED", key                                 # identical engine inputs: bit for bit
    assert dq["p_antenna_loss"].value == b.P_loss and dq["directivity_declared_dbi"].value == d and dq["efficiency"].value == eta and dq["line_loss_db"].value == l_db
    # ORACLE 2: closed forms along the PHYSICAL path. P_PA = 10^(G/10) A^2 / (2R); DERIVED rtol 64 eps: two pow calls (|exponent| <= 6, ln(10) x 6 u each), the products, and the
    # engine's route through 10^((G-L)/20) squared (the same budget as ORACLE 1) -- a handful of roundings, x2 margin
    p_pa = 10.0 ** (g / 10.0) * a_in * a_in / (2.0 * r)
    assert dq["p_pa_out"].value == pytest.approx(p_pa, rel=64 * EPS * (1 + abs(g) / 10 + l_db / 10))
    assert dq["p_line_loss"].value == pytest.approx(p_pa * (1.0 - 10.0 ** (-l_db / 10.0)), rel=64 * EPS * (1 + abs(g) / 10 + l_db / 10), abs=64 * EPS * p_pa)
    # energy balance P_PA = P_rad + P_line + P_antenna and P_diss = P_PA - P_rad: sums of three values each within 1 u of its definition (DERIVED atol 8 eps P_PA)
    tot = dq["p_rad"].value + dq["p_line_loss"].value + dq["p_antenna_loss"].value
    assert abs(tot - dq["p_pa_out"].value) <= 8 * EPS * dq["p_pa_out"].value
    assert abs(dq["p_loss_total"].value - (dq["p_pa_out"].value - dq["p_rad"].value)) <= 8 * EPS * dq["p_pa_out"].value
    # the EIRP consistency row of the validity panel is satisfied and its residual is inside the DERIVED bound
    res = {r_.key: r_ for r_ in T.evaluate_validity("scope2_tx", st)}["eirp_consistent"]
    assert res.status == "SATISFIED" and res.value <= T.eirp_consistency_tolerance(g, l_db, d, eta, b.gain_t_dbi)


@pytest.mark.parametrize("g,l_db", [(13.0, 3.0), (20.0, 7.5), (13.0, 0.0)])
def test_scope2_equivalent_amplifier_rows_say_what_their_numbers_are(g, l_db):
    """Review C2a-REV-01: under a feed-line loss the rows p_t, gain_pa_db, amplitude_gain (table of scope 2 and of b2.spectra) and gain_pa_db_engine (b2.spectra) carry the
    EQUIVALENT amplifier G_PA - L_dB. Their notes must name the line, and the number shown must equal the closed form the note states (independent of the engine route)."""
    st = sets(lab(), {"tx.gain_db": g, "tx.line_loss_db": l_db})
    dq = A.derived_quantities("scope2_tx", st)
    sp = A.plot_data("b2.spectra", st).derived
    # closed forms written in the notes; DERIVED rtol 64 eps (two / three pow calls, |exponent| <= 2, and one product / quotient each, x2 margin as in the budget test)
    assert dq["amplitude_gain"].value == pytest.approx(10.0 ** ((g - l_db) / 20.0), rel=64 * EPS)
    assert dq["p_t"].value == pytest.approx(10.0 ** (g / 10.0) * dq["p_in"].value / 10.0 ** (l_db / 10.0), rel=64 * EPS)
    assert dq["gain_pa_db"].value == pytest.approx(g - l_db, abs=64 * EPS * max(1.0, abs(g)))
    assert sp["gain_pa_db_engine"].value == dq["gain_pa_db"].value and sp["amplitude_gain"].value == dq["amplitude_gain"].value
    for d in (dq, sp):
        assert "10^((G_PA - L_dB)/20)" in d["amplitude_gain"].note and "10^(G_PA/20):" not in d["amplitude_gain"].note
        assert "G_p P_in / L_line" in d["p_t"].note and "L_line = 10^(L_dB/10)" in d["p_t"].note
        assert "equivalent amplifier G_PA - L_dB" in d["gain_pa_db"].note and d["gain_pa_db"].note != "amplifier power gain"
    assert "equivalent amplifier G_PA - L_dB" in sp["gain_pa_db_engine"].note
    units = {u.symbol: u.meaning for u in T._S2_UNITS}                                                            # the source rows of the scope-2 unit table
    assert "10^((G_PA - L_dB)/20)" in units["g"] and "g^2 = G_p / L_line" in units["G_p"]
    spectra = [p for p in T._S2_PLOTS if p.plot_id == "b2.spectra"][0]
    assert "G_PA - L_dB" in spectra.patterns[0] and "G_PA - L_dB" in spectra.amplitude_color


def test_scope2_budget_rows_without_a_declared_chain_name_the_reason_and_invent_nothing():
    st = sets(lab(), {"tx.chain_declared": False})
    dq = A.derived_quantities("scope2_tx", st)
    for key in ("p_pa_out", "line_loss_db", "p_line_loss"):
        assert dq[key].value is None and dq[key].status == "NOT_EVALUATED" and "chain_declared" in dq[key].note, key
    b = ch.TransmitChain(wf.CWWaveform(1e3), None, None, A_in=0.3).budget()
    assert dq["p_t"].value == b.P_t and dq["p_loss_total"].value == b.P_loss == 0.0


def test_the_eirp_consistency_row_is_not_vacuous_and_its_bound_is_derived():
    """The predicate fails for a residual just above the DERIVED bound (an inconsistent budget would be flagged) and the measured residual of a broad random sample stays below it."""
    cond = {c.key: c for c in T.CONDITIONS["scope2_tx"]}["eirp_consistent"]
    tol = T.eirp_consistency_tolerance(13.0, 3.0, 20.0, 0.8, 19.03)
    assert T.evaluate_expression(cond.expr, {"eirp_rel_residual": 0.5 * tol, "eirp_tol": tol}) and not T.evaluate_expression(cond.expr, {"eirp_rel_residual": 2.0 * tol, "eirp_tol": tol})
    assert 2 * EPS < tol < 1e-13                                                                            # a few parts in 1e15: the bound is a rounding bound, not a tolerance band
    rng = np.random.default_rng(20261130)
    worst, n_ok = 0.0, 0
    for _ in range(150):
        g, l_db, d, eta, a_in = rng.uniform(-20, 50), rng.uniform(0, 100), rng.uniform(-5, 45), rng.uniform(0.05, 1.0), rng.uniform(0.01, 5.0)
        try:
            st = sets(lab(), {"tx.gain_db": g, "tx.line_loss_db": l_db, "tx.antenna_directivity_dbi": d, "tx.antenna_efficiency": eta, "tx.a_in_v": a_in})
        except L.LabRefusal:
            continue                                                                                            # a configuration the lab refuses by name (domain): not a budget
        n_ok += 1
        v, _ = T.scope_variables(st, "scope2_tx")
        assert v["eirp_rel_residual"] <= v["eirp_tol"], (g, l_db, d, eta, a_in)
        worst = max(worst, v["eirp_rel_residual"] / v["eirp_tol"])
    assert worst < 1.0 and n_ok >= 100


# ============================================================================== scope 2: the polarization of the link
PAIRS = [("linear", 0.0, "linear", 0.0), ("linear", 0.0, "linear", 30.0), ("linear", 45.0, "linear", -45.0), ("RHC", 0.0, "RHC", 0.0), ("RHC", 0.0, "LHC", 0.0),
         ("LHC", 0.0, "linear", 10.0), ("linear", 90.0, "RHC", 0.0)]


def _state_of(kind, ang):
    return pol.PolarizationState.linear(math.radians(ang)) if kind == "linear" else pol.PolarizationState.circular(kind)


@pytest.mark.parametrize("tk,ta,rk,ra", PAIRS)
def test_scope2_plf_is_the_monostatic_link_of_the_two_states(tk, ta, rk, ra):
    st = sets(lab(), {"rx.polarization_model": "states", "rx.pol_tx_state": tk, "rx.pol_rx_state": rk, "rx.pol_tx_angle_deg": ta if tk == "linear" else 0.0,
                      "rx.pol_rx_angle_deg": ra if rk == "linear" else 0.0, "rx.pol_factor": 0.37})          # the scalar is IGNORED under 'states' (never both)
    d = A.derived_quantities("scope2_tx", st)
    link = pol.monostatic_link(_state_of(tk, ta), _state_of(rk, ra), pol.ScatteringMatrix.identity())
    assert d["plf_link"].value == link.plf and d["plf_link"].status == "MODEL"                                 # identical engine inputs: exact
    assert d["plf_cross_polar"].value == link.plf_cross_polar_antenna
    assert d["plf_link"].value == C.effective_plf(st)                                                         # the ONE value the echo receives
    closed = abs(complex(np.dot(_state_of(tk, ta).jones, _state_of(rk, ra).jones))) ** 2                    # |p_t^T a_r|^2 (lab_text_a 'plf_link'); 4 eps rounding of unit vectors
    assert d["plf_link"].value == pytest.approx(closed, abs=4 * EPS)
    if link.plf > 0:
        assert d["plf_link_db"].value == pytest.approx(10 * math.log10(link.plf), abs=1e-12)
    assert tk.split()[0] in d["pol_tx_state"].value and "Jones" in d["pol_tx_state"].value


def test_scope2_scalar_model_shows_the_scalar_and_no_state():
    st = sets(lab(), {"rx.pol_factor": 0.37})
    d = A.derived_quantities("scope2_tx", st)
    assert d["polarization_model"].value == "scalar" and d["plf_link"].value == 0.37 and d["plf_link"].status == "EVALUATED"
    assert d["pol_tx_state"].value is None and d["pol_tx_state"].status == "NOT_EVALUATED" and "scalar" in d["pol_tx_state"].note


def test_the_pattern_plot_hash_and_derived_follow_every_polarization_field():
    base = sets(lab(), {"rx.polarization_model": "states"})
    for path, value in (("rx.polarization_model", "scalar"), ("rx.pol_tx_state", "RHC"), ("rx.pol_tx_angle_deg", 20.0), ("rx.pol_rx_state", "LHC"), ("rx.pol_rx_angle_deg", 15.0)):
        new = sets(base, {path: value})
        assert A.plot_hash("b2.pattern", base) != A.plot_hash("b2.pattern", new), path
        d0, d1 = A.plot_data("b2.pattern", base).derived, A.plot_data("b2.pattern", new).derived
        assert any(d0[k].value != d1[k].value for k in A.S2_POLARIZATION_KEYS), path
    sc = lab()
    assert A.plot_hash("b2.pattern", sc) != A.plot_hash("b2.pattern", sets(sc, {"rx.pol_factor": 0.5}))      # the scalar is shown under 'scalar'
    assert A.plot_hash("b2.signals", base) == A.plot_hash("b2.signals", sets(base, {"rx.pol_tx_state": "RHC"}))  # the TX signal does not depend on the polarization


# ============================================================================== scope 2 / 3: rotation-aware consumers (C1 residual sci-C1-R01)
def _rect_rotated(az_b, az_t, el_b=0.0, el_t=0.0):
    return sets(lab(), {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.44, "tx.pattern_height_m": 0.22, "targets[t1].range_m": 3.0,
                        "tx.boresight_azimuth_deg": az_b, "tx.boresight_elevation_deg": el_b, "targets[t1].azimuth_deg": az_t, "targets[t1].elevation_deg": el_t})


def _oracle_placed(st):
    lam = C0 / st.generator.f0_hz                                                                               # the pattern wavelength of the lab: c / f0 (the lowest frequency)
    pat = ap.RectangularAperturePattern(st.tx.pattern_width_m, st.tx.pattern_height_m, lam)
    return ap.PlacedAntenna(pat, ap.Orientation(math.radians(st.tx.boresight_azimuth_deg), math.radians(st.tx.boresight_elevation_deg), 0.0))


@pytest.mark.parametrize("az_b,el_b,az_t,el_t", [(30.0, 0.0, 20.0, 0.0), (-20.0, 10.0, 5.0, -3.0), (60.0, 0.0, 100.0, 0.0)])
def test_rotated_boresight_scope2_consumers_agree_with_b2_and_the_engine(released, az_b, el_b, az_t, el_t):
    st = _rect_rotated(az_b, az_t, el_b, el_t)
    run = C.ChainRunner().run(st, "B2")
    b2 = run.blocks["B2"]
    assert b2.status == "EVALUATED"
    f_b2 = float(b2.array("target_pattern_factor_tx")[0])
    placed = _oracle_placed(st)
    u = ap.direction_from_angles(math.radians(az_t), math.radians(el_t))
    f_or = float(placed.pattern_factor(u))
    assert f_b2 == f_or                                                                                         # the engine factor (identical inputs: exact)
    try:
        unrot = float(ap.PlacedAntenna(placed.pattern).pattern_factor(u))
    except ap.PatternRefusal:
        unrot = None                                                                                            # behind the UNROTATED antenna: the rebuild would even refuse
    assert unrot is None or abs(unrot - f_or) > 1e-3                                                           # the case discriminates the unrotated rebuild
    p = A.plot_data("b2.pattern", st, run)
    assert p.status == "EVALUATED" and not p.stale                                                              # _b2_inconsistent is rotation-aware: the CURRENT result is current
    assert p.derived["t1.pattern_factor_tx"].value == f_b2
    # the angle off the boresight against the engine and, for an azimuth-only rotation, the closed form |az_t - az_b| (DERIVED abs 1e-11 deg: acos error 4 eps / sin(theta) rad)
    off = math.degrees(float(placed.off_boresight_angle(u)))
    assert p.derived["t1.off_boresight_deg"].value == pytest.approx(off, abs=1e-11)
    if el_b == 0.0 and el_t == 0.0:
        assert off == pytest.approx(abs(az_t - az_b), abs=1e-11)
    # the markers sit at the ANTENNA-frame angles (engine: PlacedAntenna.direction_in_antenna_frame, angles_from_direction)
    az_a, el_a = (math.degrees(float(x)) for x in ap.angles_from_direction(placed.direction_in_antenna_frame(u)))
    mk = {a.name: a for a in p.annotations}
    assert mk["t1 on the azimuth cut"].x == pytest.approx(az_a, abs=1e-11) and mk["t1 on the elevation cut"].x == pytest.approx(el_a, abs=1e-11)
    assert p.derived["t1.antenna_azimuth_deg"].value == pytest.approx(az_a, abs=1e-11)
    # scope 3: the 'Q_t toward the target' series uses the same rotated factor
    p3 = A.plot_data("b3.power_distance", st)
    assert p3.status == "EVALUATED"
    qt, tow = p3.series_named("Q_t at the target (boresight)").y, p3.series_named("Q_t toward t1").y
    assert np.array_equal(tow, f_b2 * qt)


def test_rotated_boresight_is_released_and_the_release_condition_is_satisfied():
    # C3 (gap-pin change, build_lab/C3/IMPLEMENTATION_NOTES.md): the rotation is released (lab_core.BORESIGHT_ROTATION_RELEASED True), so the plot EVALUATES and the condition holds
    st = _rect_rotated(30.0, 20.0)
    p = A.plot_data("b2.pattern", st)
    assert p.status == "EVALUATED" and not any(r.parameter == "orientation" for r in p.reasons)
    cond = {r.key: r for r in T.evaluate_validity("scope2_tx", st)}
    assert cond["boresight_release"].status == "SATISFIED"
    assert {r.key: r for r in T.evaluate_validity("scope2_tx", _rect_rotated(0.0, 20.0))}["boresight_release"].status == "SATISFIED"


def test_identity_boresight_markers_and_factors_are_the_pre_c2a_ones():
    st = sets(lab(), {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44, "targets[t1].azimuth_deg": 10.0, "targets[t1].elevation_deg": -4.0, "targets[t1].range_m": 3.0})
    p = A.plot_data("b2.pattern", st)
    mk = {a.name: a for a in p.annotations}
    assert mk["t1 on the azimuth cut"].x == 10.0 and mk["t1 on the elevation cut"].x == -4.0                   # declared angles, bit for bit
    pat = ap.CircularAperturePattern(0.44, C0 / st.generator.f0_hz)
    assert p.derived["t1.pattern_factor_tx"].value == float(ap.PlacedAntenna(pat).pattern_factor(ap.direction_from_angles(math.radians(10.0), math.radians(-4.0))))
    assert "t1.antenna_azimuth_deg" not in p.derived


@pytest.mark.parametrize("az_b,az_t,inside", [(60.0, 100.0, True), (-30.0, 70.0, False), (0.0, 89.0, True), (0.0, 91.0, False)])
def test_the_front_half_space_condition_is_judged_in_the_antenna_frame(released, az_b, az_t, inside):
    st = _rect_rotated(az_b, az_t)
    res = {r.key: r for r in T.evaluate_validity("scope2_tx", st)}["pattern_direction"]
    placed = _oracle_placed(st)
    u = ap.direction_from_angles(math.radians(az_t), 0.0)
    assert bool(placed.pattern.is_valid_direction(placed.orientation.to_antenna_frame(u))) == inside             # the engine's rule (oracle)
    assert (res.status == "SATISFIED") == inside
    refused = any(f.id == "L-PATTERN-DIRECTION" for f in L.validate(st).findings)
    assert refused == (not inside)                                                                               # the text and lab_core's rule agree


# ============================================================================== scope 3: controls (one authoritative value) and rows
def test_scope3_controls_are_the_propagation_controls_and_mirrors_of_scope4():
    st = lab()
    assert A.control_paths("scope3_propagation", st) == ("propagation.c_mps", "propagation.delay_model", "propagation.clutter", "targets[t1].range_m")
    pat = sets(st, {"tx.pattern": "circular_aperture"})
    assert A.control_paths("scope3_propagation", pat)[-3:] == ("targets[t1].range_m", "targets[t1].azimuth_deg", "targets[t1].elevation_deg")
    iso = pat.with_mode("isolated")
    assert "targets[t1].azimuth_deg" not in A.control_paths("scope3_propagation", iso)                         # isolated: B3 runs on the canonical TX (no pattern): not inputs
    multi = L.preset_state("ref_sawtooth_iq_multi_lab_noif")
    s4 = {s.path: s for s in CB.controls("B4", multi)}
    for sid in ("scope2_tx", "scope3_propagation"):
        for s in A.controls(sid, sets(multi, {"tx.pattern": "circular_aperture"})):
            if s.path.startswith("targets["):
                o = s4[s.path]
                for attr in ("kind", "unit", "display_unit", "scale", "lo", "hi", "lo_open", "hi_open", "slider", "choices", "widget", "invalidates_integrated", "invalidates_isolated", "fmcw"):
                    assert getattr(s, attr) == getattr(o, attr), (sid, s.path, attr)                               # the SAME control, only the label differs


def test_scope3_linked_fields_are_documented_reach_the_propagation_and_are_read_only_rows():
    assert set(A.S3_LINKED_TARGET_FIELDS) == set(T.S3_LINKED_FIELDS)
    reg = L.field_registry(lab())
    for f in A.S3_LINKED_TARGET_FIELDS + A.S3_MIRRORED_TARGET_FIELDS:
        assert "B3" in reg[f"targets[t1].{f}"].invalidates_integrated, f                                        # they reach the propagation: scope 3 documents them
    st = sets(lab(), {"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": 0.25})
    rows = A.linked_target_rows(st)
    assert len(rows) == 1 and rows[0]["id"] == "t1" and "scope 4" in rows[0]["hint"]
    assert "velocity_mps = 0.25 m/s" in rows[0]["text"] and "osc_frequency_hz" not in rows[0]["text"]          # active fields only
    assert all(rows[0]["values"][p] == L.get_field(st, p) for p in rows[0]["paths"])                             # copies of the state, nothing computed
    assert not set(rows[0]["paths"]) & set(A.control_paths("scope3_propagation", st))                         # never a second control


def test_scope3_spreading_rows_are_free_space_closed_forms_and_the_gaps_are_explicit():
    st = sets(lab(), {"targets[t1].motion": "static", "targets[t1].range_m": 2.5})
    d = A.derived_quantities("scope3_propagation", st)
    rr = d["t1.reflection_range_m"].value
    assert rr == pytest.approx(2.5, rel=1e-12)
    # DERIVED abs 1e-12 dB: ratios of engine products within a few eps, 10 log10 of a relative error delta is 4.3 delta dB
    assert d["t1.spreading_one_way_db_m2"].value == pytest.approx(10 * math.log10(4 * math.pi * rr ** 2), abs=1e-12)
    assert d["t1.spreading_two_way_db_m4"].value == pytest.approx(10 * math.log10((4 * math.pi * rr ** 2) ** 2), abs=1e-12)
    assert d["t1.spreading_two_way_db_m4"].value == pytest.approx(2 * d["t1.spreading_one_way_db_m2"].value, abs=1e-12)     # two legs, each counted once
    assert d["t1.delay_s"].value == pytest.approx(2 * 2.5 / C0, rel=1e-12)                                         # round trip, once
    for k in ("atmospheric_loss", "clutter"):
        assert d[k].value is None and d[k].status == "NOT_EVALUATED" and "GAP" in d[k].note, k
    zero = sets(st, {"targets[t1].reflection_mag": 0.0})
    dz = A.derived_quantities("scope3_propagation", zero)
    if dz["t1.spreading_two_way_db_m4"].value is None:
        assert dz["t1.spreading_two_way_db_m4"].status == "NOT_EVALUATED"


def test_scope2_new_controls_have_their_widget_types_units_legal_rails_and_activation():
    st = lab()
    specs = {s.path: s for s in A.controls("scope2_tx", st)}
    reg = L.field_registry(st)
    for path, kind, unit in (("tx.line_loss_db", "float", "dB"), ("tx.boresight_azimuth_deg", "float", "deg"), ("tx.boresight_elevation_deg", "float", "deg"),
                             ("rx.polarization_model", "choice", "1"), ("rx.pol_tx_state", "choice", "1"), ("rx.pol_tx_angle_deg", "float", "deg")):
        s = specs[path]
        assert s.kind == kind and s.unit == unit == reg[path].unit and s.lo == reg[path].lo and s.hi == reg[path].hi, path
        if kind == "float":
            assert s.widget == "slider" and reg[path].lo <= s.slider[0] < s.slider[1] <= reg[path].hi, path             # the rail lies inside the legal range
        else:
            assert s.widget == "toggle_buttons" and tuple(s.choices) == tuple(reg[path].choices), path
    for path, base, why in (("tx.line_loss_db", sets(st, {"tx.chain_declared": False}), "chain_declared"), ("tx.boresight_azimuth_deg", st, "pattern"),
                            ("rx.pol_tx_state", st, "polarization_model"), ("rx.pol_tx_angle_deg", sets(st, {"rx.polarization_model": "states", "rx.pol_tx_state": "RHC"}), "pol_tx_state")):
        active, reason = U._is_active(base, path)
        assert not active and why in reason, path
    assert U._is_active(sets(st, {"rx.polarization_model": "states"}), "rx.pol_tx_angle_deg")[0]
    assert not U._is_active(sets(st, {"rx.polarization_model": "states"}), "rx.pol_factor")[0]                  # the scalar is inactive under 'states' (never both)


def test_line_loss_scales_the_after_tx_signal_and_moves_nothing_upstream():
    base = lab()
    new = sets(base, {"tx.line_loss_db": 6.0})
    a0, a1 = A.plot_data("b2.signals", base), A.plot_data("b2.signals", new)
    y0, y1 = a0.series_named("after TX (antenna terminals) I").y, a1.series_named("after TX (antenna terminals) I").y
    k = 10.0 ** (-6.0 / 20.0)
    big = np.abs(y0) > 1e-3 * np.max(np.abs(y0))
    assert np.allclose(y1[big] / y0[big], k, rtol=64 * EPS, atol=0.0)                                           # DERIVED: two pow calls and one product per sample
    assert np.array_equal(a0.series_named("before TX (amplifier input) I").y, a1.series_named("before TX (amplifier input) I").y)
    assert A.plot_hash("b1.inst_frequency", base) == A.plot_hash("b1.inst_frequency", new)
