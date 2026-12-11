"""AUDIT fix pass 1 (campaign C, 2026-11-30), finding RV-AUD-03: VALUE oracles. SYNTHETIC; values are EXAMPLES; no production code touched.

The audit's engine-mapping check (b) (tests/test_lab_audit_controls.py::test_engine_mapping) proves WHICH engine leaf a control moves, not its VALUE: a sign error, a factor 2 in a dB
law, swapped angles, a double-counted polarization factor or a wrong scaling on the right leaf passes it (reviewer rv2_value_mutants.py: 5 / 5 survived). Here, for every control with a
unit conversion, a sign convention or a dB law, a NON-default value is set through lab_core.set_field and the engine object lab_chain.build_scenario(state, 'B9') hands to the engine is
compared with the object built by DIRECT fmcwsim calls on the same numbers, or with a closed form written here (the reviewer's rv1_value_oracles.py cases, both scales).

Tolerances: EXACT where the product and the oracle evaluate the same operation on the same operands; otherwise DERIVED from the number of correctly rounded floating-point operations
(u = eps / 2 per operation; libm pow / sin / cos / sqrt <= 1 ulp), stated at each assertion. Every oracle is checked non-vacuous: the mutant value differs by far more than the tolerance.
"""
from __future__ import annotations

import cmath
import math

import numpy as np
import pytest

import test_lab_audit_controls as T
from fmcwsim import antenna_pattern as AP
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U
from fmcwsim import polarization as POL
from fmcwsim import rx_chain as RC

EPS = float(np.finfo(float).eps)
SCALES = L.SCALES


def scenario(st):
    return C.build_scenario(st, "B9")


def close(got, want, rel):
    return abs(complex(got) - complex(want)) <= rel * abs(complex(want))


# ====================================================================================================== dB laws and the TX line loss
@pytest.mark.parametrize("scale", SCALES)
def test_tx_line_loss_is_subtracted_from_the_amplifier_gain(scale):
    """C1: TxConfig has no line-loss parameter; the lab hands the engine the equivalent amplifier G - L (power dB). EXACT: 13 - 3 = 10 is one exactly representable subtraction."""
    st = L.set_fields(L.default_state(scale), {"tx.chain_declared": True, "tx.gain_db": 13.0, "tx.line_loss_db": 3.0})
    g = scenario(st).mixer.scene.tx_config.gain_db
    assert g == 10.0                                    # a sign error (G + L) gives 16, a missing loss 13


@pytest.mark.parametrize("scale", SCALES)
def test_rx_antenna_gain_is_a_power_ratio(scale):
    """ReceiveAntennaConfig.gain = 10^(dBi / 10) (power). DERIVED rel 2 eps: one correctly rounded quotient (identical in product and oracle) and one libm pow (<= 1 ulp)."""
    st = L.set_field(L.default_state(scale), "rx.gain_dbi", 6.0)
    g = scenario(st).mixer.antenna.gain
    assert close(g, 10.0 ** 0.6, 2 * EPS)
    assert abs(10.0 ** 0.6 - 10.0 ** 0.3) > 1.0       # non-vacuous: the amplitude law 10^(dBi/20) is far outside the tolerance


@pytest.mark.parametrize("scale", SCALES)
def test_rx_cable_loss_is_a_power_attenuation(scale):
    """Stage 'cable' gain = 10^(-L / 10): EXACTLY rx_chain.RxStage.from_db('cable', -L) (the accepted constructor, same operands), and the closed form within rel 2 eps (one pow)."""
    st = L.set_field(L.default_state(scale), "rx.cable_loss_db", 2.0)
    stg = [s for s in scenario(st).mixer.chain.stages if s.name == "cable"]
    assert len(stg) == 1
    assert stg[0].gain == RC.RxStage.from_db("cable", -2.0).gain
    assert close(stg[0].gain, 10.0 ** -0.2, 2 * EPS)


@pytest.mark.parametrize("scale", SCALES)
def test_rx_lna_gain_is_a_power_gain(scale):
    """Stage 'LNA' gain = 10^(G / 10): EXACTLY RxStage.from_db('LNA', G) (same accepted constructor)."""
    st = L.set_field(L.default_state(scale), "rx.lna_gain_db", 17.0)
    stg = [s for s in scenario(st).mixer.chain.stages if s.name == "LNA"]
    assert len(stg) == 1 and stg[0].gain == RC.RxStage.from_db("LNA", 17.0).gain
    assert close(stg[0].gain, 10.0 ** 1.7, 2 * EPS)


# ====================================================================================================== angles (deg -> rad) and the E2 effective reflection
def _aperture(st):
    lam = float(L.pattern_wavelength_m(st))
    return round(3.0 * lam, 3)                         # 3 wavelengths: inside the engine's validity (antenna_pattern.MIN_APERTURE_WAVELENGTHS = 1)


@pytest.mark.parametrize("side", ["tx", "rx"])
@pytest.mark.parametrize("scale", SCALES)
def test_boresight_orientation_and_target_direction_reach_the_e2_factor(scale, side):
    """Scene reflection = Gamma sqrt(f) with f = PlacedAntenna(RectangularAperturePattern(d, d, c / f0), Orientation(radians(12), radians(-4), 0)).pattern_factor(
    direction_from_angles(radians(10), radians(5))) (DIRECT antenna_pattern calls; the other side has no pattern, PLF 1). DERIVED rel 4 eps: the product of up to three factors, one
    sqrt and one complex scaling (<= 4 roundings of u, doubled). Non-vacuous: azimuth <-> elevation swapped changes f by > 0.3."""
    st0 = L.default_state(scale)
    d = _aperture(st0)
    t1 = st0.targets.targets[0]
    items = {f"{side}.pattern": "rectangular_aperture", f"{side}.pattern_width_m": d, f"{side}.pattern_height_m": d, f"{side}.boresight_azimuth_deg": 12.0,
             f"{side}.boresight_elevation_deg": -4.0, f"targets[{t1.id}].azimuth_deg": 10.0, f"targets[{t1.id}].elevation_deg": 5.0}
    st = L.set_fields(st0, items)
    assert (st.tx.pattern == "none") == (side == "rx") and (st.rx.pattern == "none") == (side == "tx")
    pat = AP.RectangularAperturePattern(d, d, C.pattern_wavelength_m(st))
    u = AP.direction_from_angles(math.radians(10.0), math.radians(5.0))
    f = AP.PlacedAntenna(pat, AP.Orientation(math.radians(12.0), math.radians(-4.0), 0.0)).pattern_factor(u)
    f_swapped = AP.PlacedAntenna(pat, AP.Orientation(math.radians(-4.0), math.radians(12.0), 0.0)).pattern_factor(u)
    assert abs(f - f_swapped) > 0.3
    gam = complex(st.targets.targets[0].reflection)
    got = scenario(st).mixer.scene.targets[0].reflection
    assert close(got, gam * math.sqrt(f), 4 * EPS), (got, gam * math.sqrt(f), gam * math.sqrt(f_swapped))


@pytest.mark.parametrize("scale", SCALES)
def test_target_reflection_magnitude_and_phase_form_the_complex_coefficient(scale):
    """MotionTargetSpec.reflection = |Gamma| exp(j arg Gamma) (sign convention +j). No pattern, scalar PLF 1: the E2 factor is 1. DERIVED rel 4 eps: cos / sin (<= 1 ulp each) and
    one product. Non-vacuous: the conjugate convention exp(-j 0.4) differs by 2 |Gamma| sin 0.4 = 0.55."""
    st0 = L.default_state(scale)
    t1 = st0.targets.targets[0]
    st = L.set_fields(st0, {f"targets[{t1.id}].reflection_mag": 0.7, f"targets[{t1.id}].reflection_phase_rad": 0.4})
    assert st.tx.pattern == "none" and st.rx.pattern == "none" and L.effective_plf(st.rx) == 1.0
    got = scenario(st).mixer.scene.targets[0].reflection
    assert close(got, 0.7 * cmath.exp(0.4j), 4 * EPS), got


# ====================================================================================================== polarization: the states model REPLACES the scalar factor
@pytest.mark.parametrize("scale", SCALES)
def test_polarization_states_give_the_link_plf_and_are_never_double_counted(scale):
    """states linear 0 deg (TX) / linear 60 deg (RX): polarization.monostatic_link(...).plf (DIRECT call) = cos^2 60 deg = 1/4 (closed form; DERIVED abs 8 eps: radians (u), the Jones
    components cos / sin (<= 1 ulp), the inner product and |.|^2 (3 roundings), doubled), and the scene reflection = Gamma sqrt(PLF) (DERIVED rel 4 eps as above). The scalar pol_factor
    set to 0.3 while the model is 'states' must not enter (EXACT equality: the same configuration). The scalar model gives Gamma sqrt(0.3)."""
    st0 = L.default_state(scale)
    st = L.set_fields(st0, {"rx.polarization_model": "states", "rx.pol_tx_state": "linear", "rx.pol_tx_angle_deg": 0.0, "rx.pol_rx_state": "linear", "rx.pol_rx_angle_deg": 60.0})
    link = POL.monostatic_link(POL.PolarizationState.linear(0.0), POL.PolarizationState.linear(math.radians(60.0)), POL.ScatteringMatrix.identity())
    assert abs(link.plf - 0.25) <= 8 * EPS
    gam = complex(st.targets.targets[0].reflection)
    r_states = scenario(st).mixer.scene.targets[0].reflection
    assert close(r_states, gam * math.sqrt(link.plf), 4 * EPS)
    st2 = L.set_field(st, "rx.pol_factor", 0.3)
    assert scenario(st2).mixer.scene.targets[0].reflection == r_states          # no double counting (pol_factor x PLF would give Gamma sqrt(0.075))
    st3 = L.set_fields(st0, {"rx.polarization_model": "scalar", "rx.pol_factor": 0.3})
    assert close(scenario(st3).mixer.scene.targets[0].reflection, gam * math.sqrt(0.3), 4 * EPS)


# ====================================================================================================== mixer leakage: the typed numbers reach ONE LeakagePath / FeedthroughPath
@pytest.mark.parametrize("scale", SCALES)
def test_leakage_and_feedthrough_fields_reach_the_engine_unchanged(scale):
    """EXACT: the lab passes the floats through (no conversion)."""
    items = {"mixer.leakage_enabled": True, "mixer.leak_mechanism": "tx_rx_coupling", "mixer.leak_amplitude_v": 1.0e-3, "mixer.leak_phase_rad": 0.4,
             "mixer.leak_delay_s": 2.0e-9, "mixer.feedthrough_enabled": True, "mixer.feed_source": "rf", "mixer.feed_voltage_ratio": 0.01, "mixer.feed_phase_rad": -0.3}
    lk = scenario(L.set_fields(L.default_state(scale), items)).mixer.leakage
    assert len(lk.paths) == 1 and len(lk.feedthrough) == 1
    p, f = lk.paths[0], lk.feedthrough[0]
    assert (p.mechanism, p.amplitude_v, p.phase_rad, p.delay_s) == ("tx_rx_coupling", 1.0e-3, 0.4, 2.0e-9)
    assert (f.source, f.voltage_ratio, f.phase_rad) == ("rf", 0.01, -0.3)


# ====================================================================================================== ADC and the 0.2 Hz oscillation case
@pytest.mark.parametrize("scale", SCALES)
def test_adc_resolution_reference_and_range_reach_adcconfig(scale):
    st = L.set_fields(L.default_state(scale), {"adc.enabled": True, "adc.n_bits": 10, "adc.v_ref_v": 1.1, "adc.input_range": "unipolar"})
    cfg = scenario(st).adc.config
    assert (cfg.n_bits, cfg.v_ref_v, cfg.input_range) == (10, 1.1, "unipolar")


@pytest.mark.parametrize("scale", SCALES)
def test_oscillation_typed_in_millimetres_reaches_the_trajectory_in_metres(scale):
    """The researcher's 0.2 Hz oscillation case: the scope-4 amplitude widget shows mm; typing 4 (mm) writes 0.004 m, the engine SinusoidalTrajectory gets amplitude_m = 0.004 and
    frequency_hz = 0.2 (EXACT: lab_ui.clean_float of 4 x 0.001 is the decimal 0.004)."""
    st0 = L.default_state(scale)
    t1 = st0.targets.targets[0]
    path = f"targets[{t1.id}].osc_amplitude_m"
    st = L.set_fields(st0, {f"targets[{t1.id}].motion": "oscillating", f"targets[{t1.id}].osc_frequency_hz": 0.2})
    spec = {s.path: s for sc, s in T.all_controls(scale) if sc == "B4"}[path]
    assert spec.display_unit == "mm"
    w, to_state, to_widget, _k = U._make_widget(spec, L.get_field(st, path))
    try:
        st = L.set_field(st, path, to_state(4.0))
    finally:
        w.close()
    tr = scenario(st).mixer.scene.targets[0].trajectory
    assert (tr.amplitude_m, tr.frequency_hz) == (0.004, 0.2)


# ====================================================================================================== display scaling of every presented float control
PREFIX = {"": 1.0, "G": 1.0e9, "M": 1.0e6, "k": 1.0e3, "m": 1.0e-3, "µ": 1.0e-6, "u": 1.0e-6, "n": 1.0e-9}


def _prefix_factor(unit: str, display: str):
    """The SI prefix factor of `display` relative to `unit` (oracle table written here), or None when the display unit is not a prefixed form of the SI unit."""
    if display == unit or (unit == "1" and display == ""):
        return 1.0
    if display.endswith(unit) and display[: len(display) - len(unit)] in PREFIX:
        return PREFIX[display[: len(display) - len(unit)]]
    return None


FLOAT_PARAMS = [pytest.param(scale, scope, s, id=f"{scale}-{scope}-{s.path}") for scale in SCALES for scope, s in T.all_controls(scale) if s.kind == "float"]

# AUD-05 (NOTE, owner lab_core defaults / C1): two default values are NOT 15-significant-digit decimals (rx.cable_loss_db = 3.0000000000000004, a computed value; rx.phase_stage_rad =
# pi / 3). lab_ui.clean_float (15 significant digits) turns them into 3.0 / 1.0471975511966 on a widget round trip: a change <= 5e-15 relative, after a user interaction with that very
# widget only (scientifically negligible; the hash then moves once). Pinned here so that a NEW unclean default is noticed.
UNCLEAN_DEFAULTS = {"rx.cable_loss_db", "rx.phase_stage_rad"}


@pytest.mark.parametrize("scale,scope,spec", FLOAT_PARAMS)
def test_display_scale_is_the_si_prefix_of_the_display_unit(scale, scope, spec):
    """Every float widget: display = SI value / scale with scale = the SI prefix of the display unit (independent table). The displayed number is the SI value / prefix within rel 1e-14
    (DERIVED: one division (u) and the 15-significant-digit rounding of lab_ui.clean_float (<= 5e-15 relative)). The state value survives the widget round trip EXACTLY when it is a
    15-significant-digit decimal; otherwise (UNCLEAN_DEFAULTS, AUD-05) it becomes its 15-digit decimal, within 5e-15 relative (DERIVED: the clean_float rounding)."""
    f = _prefix_factor(spec.unit, spec.display_unit)
    assert f is not None, f"display unit {spec.display_unit!r} is not an SI-prefixed {spec.unit!r}"
    assert spec.scale == f
    v = L.get_field(L.default_state(scale), spec.path)
    if v is None:
        return
    w, to_state, to_widget, _k = U._make_widget(spec, v)
    try:
        shown = to_widget(v)
        assert shown == pytest.approx(v / f, rel=1.0e-14, abs=0.0)
        back = to_state(shown)
        if T.fkey(spec.path) in UNCLEAN_DEFAULTS:
            assert v != float(f"{v:.15g}") and back == float(f"{v:.15g}") and abs(back - v) <= 5.0e-15 * abs(v)
        else:
            assert back == v
    finally:
        w.close()
