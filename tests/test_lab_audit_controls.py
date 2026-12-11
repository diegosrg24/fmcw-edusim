"""AUDIT (campaign C, researcher P3, 2026-11-30): evidence-based audit of EVERY control of the nine scopes of NB-LAB, on BOTH scene presets (lab_class_example,
scaled_educational). SYNTHETIC; laboratory values are EXAMPLES; no formal acceptance claim; real Colab PENDING. No production code is touched by this file.

What is checked, per control (the parametrization is the control list of the PRODUCT: lab_compute_a.controls, lab_compute_b.controls('B4'|'B5'|'B6'), lab_compute_c.controls('S7'|'S8'|'S9')
and lab_compute_c.view_controls, plus the scope-8 / scope-9 convenience editors):
  (a) `test_spec_matches_registry`: the ControlSpec is a lab_core.field_registry field with the registry's kind, unit, bounds (open / closed), default (= the state value); the value of
      EVERY preset of the scale lies in the legal range and, for a slider, inside the (unwidened) rail of the presented widget: no clipping, no reliance on the 'rail widens' fallback.
      The presentation is the views' (lab_view_a: target mirrors + UNIT_OVERRIDES; lab_view_b.present_spec; lab_view_c.CONTROL_LOOK / SLIDER_CONTROLS); the widget class is the one
      lab_ui._make_widget really builds (ipywidgets in process, no kernel, no browser).
  (b) `test_engine_mapping`: a legal NON-default value set through lab_core.set_field changes EXACTLY the engine configuration leaf named by the field's 'fmcw' metadata in the configuration
      lab_chain.build_scenario builds (scene / TxConfig / AntennaConfig / ReceiveAntennaConfig / receiver chain / ExtendedMixerConfig / IFSpec + IFChain / ADCSpec / DSPStep / the E2
      antenna factors), and nothing else except the DOCUMENTED derived consequences (ORACLE below, written from the 'fmcw' strings and the engine signatures, not from lab_chain) -
      or the configuration is REFUSED BY NAME where the engine refuses (EXPECT_REFUSED).
  (c) `test_invalidation_matches_hash_brute_force`: lab_core.invalidated_blocks(path, mode) against the blocks whose lab_core.block_hashes change (brute force), in both modes: never a
      changed block outside the declared set; equality except the declared conservative supersets (SUPERSET, each with its reason).
  (d) `test_cost_class_and_update_rule`: lab_core.cost_class of every invalidated block equals the declared rule ('run' iff an RF-rate noise realization from B6 on, or the EMPIRICAL
      estimate > AUTO_BUDGET_S), and the update behaviour (auto / Run) is reported in the matrix.
  (e) convenience editors (`test_acquisition_editor_*`, `test_adc_example_*`): they WRITE the authoritative LabState fields only (record.fs_hz / record.n_samples; adc.enabled / n_bits /
      v_ref_v / input_range / offset_v), with closed-form values (exact rational arithmetic) and named refusals.
No engine run is needed: configuration inspection is the oracle of (b). The same check functions build build_lab/AUDIT/CONTROL_MATRIX.{md,json}. Generator of the committed matrix:
build_lab/B2t/make_matrix_b2t.py (it runs build_lab/AUDIT/make_matrix.py with the CURRENT status tables); running make_matrix.py DIRECTLY regenerates a STALE matrix (pre-B1a/B1b/B2p
status: if_chain.period_s PARTIALLY_CONNECTED, AUD-01/02/03 open) until its owner folds those tables in (build_lab/B2t/DECISIONS_PENDING.md row 1).
"""
from __future__ import annotations

import dataclasses
import enum
import functools
import hashlib
import math
import re
from fractions import Fraction

import numpy as np
import pytest

from fmcwsim import lab_chain as C
from fmcwsim import lab_compute_a as A
from fmcwsim import lab_compute_b as B
from fmcwsim import lab_compute_c as K
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U
from fmcwsim import lab_view_a as VA
from fmcwsim import lab_view_b as VB
from fmcwsim import lab_view_c as VC
from fmcwsim.lab_core import LabRefusal

SCALES = L.SCALES
SCOPES = tuple(A.SCOPES) + ("B4", "B5", "B6", "S7", "S8", "S9")
SCOPE_NUMBER = {A.SCOPES[0]: 1, A.SCOPES[1]: 2, A.SCOPES[2]: 3, "B4": 4, "B5": 5, "B6": 6, "S7": 7, "S8": 8, "S9": 9}


# ====================================================================================================== presented controls
def presented_controls(scope: str, st: L.LabState) -> tuple:
    """The ControlSpecs a scope panel really builds widgets from (the compute layer's specs passed through the view's presentation, read from the views' public constants)."""
    if scope in A.SCOPES:
        out = []
        for s in A.controls(scope, st):
            if s.path.startswith("targets["):
                s = dataclasses.replace(VB.present_spec(s), label=s.label)                          # lab_view_a._specs: the scope-4 presentation of a target mirror
            if s.path in VA.UNIT_OVERRIDES and s.kind == "float":
                s = dataclasses.replace(s, display_unit=VA.UNIT_OVERRIDES[s.path], scale=1.0)
            out.append(s)
        return tuple(out)
    if scope in ("B4", "B5", "B6"):
        return tuple(map(VB.present_spec, B.controls(scope, st)))
    out = []
    for s in K.controls(scope, st):                                                                 # lab_view_c.ScopePanel._control_specs
        look = VC.CONTROL_LOOK.get(s.path)
        if look:
            s = U.control_spec(s.path, st, **look)
        if VC.SLIDER_CONTROLS.get(s.path) == "logslider":
            v = L.get_field(st, s.path)
            disp = float(v) / s.scale if v else 1.0
            s = dataclasses.replace(s, widget="logslider", slider=(disp / 100.0, disp * 100.0, None))
        out.append(s)
    return tuple(out)


@functools.lru_cache(maxsize=None)
def all_controls(scale: str) -> tuple:
    """((scope, presented ControlSpec), ...) of the nine scopes on the default scene of the scale."""
    st = L.default_state(scale)
    return tuple((scope, s) for scope in SCOPES for s in presented_controls(scope, st))


def fkey(path: str) -> str:
    """'targets[t1].range_m' -> 'target.range_m' (the oracle tables are per field, not per target)."""
    return re.sub(r"^targets\[[^\]]+\]", "target", path)


def widget_class(spec, value) -> tuple:
    """(ipywidgets class name, (min, max) or None) of the widget lab_ui._make_widget builds for this spec and state value (closed right away)."""
    w, _to_state, to_widget, _kind = U._make_widget(spec, value)
    try:
        rail = (float(w.min), float(w.max)) if hasattr(w, "min") and hasattr(w, "max") else None
        return type(w).__name__, rail, to_widget(value)
    finally:
        w.close()


# ====================================================================================================== engine configuration as flat leaves
def flat(obj, prefix="", out=None, depth=0, seen=None) -> dict:
    """{leaf path: canonical text} of an engine configuration object (dataclasses, plain objects, dicts, tuples, numpy arrays by SHA-256; floats by float.hex: exact)."""
    out = {} if out is None else out
    seen = set() if seen is None else seen
    if depth > 12:
        raise AssertionError(f"configuration deeper than 12 levels at {prefix}")
    if obj is None or isinstance(obj, (bool, int, str, complex, np.integer, np.bool_, enum.Enum)):
        out[prefix] = repr(obj)
        return out
    if isinstance(obj, (float, np.floating)):
        out[prefix] = float(obj).hex()
        return out
    if isinstance(obj, np.ndarray):
        out[prefix] = "array:" + hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest() + str(obj.shape)
        return out
    if id(obj) in seen:                                                     # a cycle (an ancestor of this node): never a shared leaf such as the empty tuple
        return out
    seen = seen | {id(obj)}
    if dataclasses.is_dataclass(obj):
        out[prefix + ".<type>"] = type(obj).__name__
        for f in dataclasses.fields(obj):
            flat(getattr(obj, f.name), f"{prefix}.{f.name}", out, depth + 1, seen)
        return out
    if isinstance(obj, dict) or (hasattr(obj, "items") and callable(obj.items) and not isinstance(obj, type)):
        for k, v in obj.items():
            flat(v, f"{prefix}[{k}]", out, depth + 1, seen)
        return out
    if isinstance(obj, (tuple, list)):
        out[prefix + ".len"] = repr(len(obj))
        for i, v in enumerate(obj):
            flat(v, f"{prefix}[{i}]", out, depth + 1, seen)
        return out
    d = getattr(obj, "__dict__", None)
    if d is not None:
        out[prefix + ".<type>"] = type(obj).__name__
        for k, v in d.items():
            if not k.startswith("__") and not callable(v):
                flat(v, f"{prefix}.{k}", out, depth + 1, seen)
        return out
    out[prefix] = repr(obj)
    return out


def engine_config(st: L.LabState):
    """(flat leaves of lab_chain.build_scenario(st, 'B9'), None) or (None, refusal (parameter, text)): the configuration the lab hands to ext_chain.run."""
    try:
        return flat(C.build_scenario(st, "B9")), None
    except LabRefusal as exc:
        return None, (str(getattr(exc, "parameter", "")), str(exc))
    except (AttributeError, TypeError, ValueError, KeyError) as exc:          # NOT a named refusal: recorded as such (a configuration the validation must refuse first)
        return None, ("<unnamed " + type(exc).__name__ + ">", str(exc))


def leaf_diff(a: dict, b: dict) -> tuple:
    return tuple(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)))


def refused_findings(st: L.LabState) -> tuple:
    """(parameter, controls, id, block) of every REFUSED finding of lab_core.validate."""
    rep = L.validate(st)
    return tuple((str(f.parameter), tuple(f.controls), f.id, f.block) for f in rep.findings if f.status == "REFUSED")


def names_field(path: str, parameter: str, controls=()) -> bool:
    """True when a refusal names the field: its parameter is the path, the field name, or the field is among the finding's controls."""
    name = path.rsplit(".", 1)[1]
    return parameter in (path, name) or parameter.endswith("." + name) or path in controls or any(str(c).endswith("." + name) for c in controls)


# ====================================================================================================== ORACLE (b): field -> engine leaves (written from the 'fmcw' metadata + engine signatures)
# Each entry: (PRIMARY regexes: at least one leaf matching one of them MUST change; ALLOWED regexes: the documented derived consequences that MAY change too; note). A leaf that changes
# and matches neither is a wiring defect (the control moves an engine parameter it does not name). Scenario leaf prefixes: '.mixer' = ExtendedMixerConfig, '.mixer.scene' =
# MotionSceneConfig, '.generator' = GeneratorSpec, '.if_spec' = IFSpec / OscSweptIFSpec, '.adc' = ADCSpec, '.dsp[k]' = DSPStep, '.antenna_factors' = E2 EffectiveReflection.
WF = r"\.mixer\.scene\.waveform\."
TGT = r"\.mixer\.scene\.targets\[\d+\]\."
E2 = (r"\.antenna_factors", TGT + r"reflection$")                       # the E2 effective reflection Gamma sqrt(f_t f_r PLF) (antenna_pattern.effective_target_reflection)
NOISE_CENTRE = (r"\.mixer\.stage4_noise\.passband_center_hz$", r"\.mixer\.noise\.stage4_passband_center_hz$")
DSP_DERIVED = r"\.dsp\[\d+\]\.params\[(carrier_hz_at_window_centre|wavelength_m|t_rep_s|slope_hz_per_s|c_mps|plan)\]"
GEN_FC = r"\.generator\.f_c_hz$"
VCO_ROUNDING = r"\.dsp\[\d+\]\.params\[carrier_hz_at_window_centre\]$"         # f(t) = f0 + K_v (V(t) - V0) with V(t) - V0 = (B / K_v) t / Tc: independent of K_v, V0 up to rounding
# I1 (campaign C, 2026-11-30): G1 (independently verified; build_lab/G1/PHYSICS.md, lab_chain.build_receive_antenna / _tx_aperture_kw) hands the engine the aperture SIZE of a selected
# pattern for its far-field indicator (Stage 4.1, receiver.CONVENTIONS['far_field']: d = the largest DECLARED aperture dimension). Declared ONLY for the pattern fields that drive it;
# each changed value is checked against the closed-form rule (APERTURE_LEAF_RULES, in check_engine) and by the perturbation oracle test_i1_aperture_leaves_follow_the_g1_rule_*.
TX_SIZE = r"\.mixer\.tx_aperture_size_m$"                                    # ExtendedMixerConfig.tx_aperture_size_m: the TX pattern's aperture_size_m (None with tx.pattern 'none')
RX_SIZE = r"\.mixer\.antenna\.aperture_size_m$"                              # ReceiveAntennaConfig.aperture_size_m: max(rx.aperture_size_m, the RX pattern's aperture_size_m)


def _pattern_size_m(blk):
    """antenna_pattern's `aperture_size_m` of the selected pattern, restated in closed form: rectangular max(width, height), circular the diameter, 'none' None."""
    if blk.pattern == "rectangular_aperture":
        return max(blk.pattern_width_m, blk.pattern_height_m)
    if blk.pattern == "circular_aperture":
        return blk.pattern_diameter_m
    assert blk.pattern == "none", blk.pattern
    return None


def _rx_size_rule(st):
    d, p = st.rx.aperture_size_m, _pattern_size_m(st.rx)
    return d if p is None else (p if d is None else max(d, p))


APERTURE_LEAF_RULES = {TX_SIZE: lambda st: _pattern_size_m(st.tx), RX_SIZE: _rx_size_rule}   # leaf regex -> expected value of the state (G1 rule), None = not passed / not declared
APERTURE_FIELDS = {TX_SIZE: ("tx.pattern", "tx.pattern_width_m", "tx.pattern_height_m", "tx.pattern_diameter_m"),
                   RX_SIZE: ("rx.pattern", "rx.pattern_width_m", "rx.pattern_height_m", "rx.pattern_diameter_m")}


def leaf_text(v) -> str:
    """The canonical text `flat` gives an engine leaf value (float.hex, or repr for None)."""
    return repr(v) if v is None else float(v).hex()


ORACLE = {
    # ---- B1 generator
    "generator.kind": ((WF + r"<type>$",), (WF, GEN_FC, r"\.dsp", r"\.masked_policy$", r"\.mixer\.scene\.phase_model$") + NOISE_CENTRE, "waveform family"),
    "generator.f0_hz": ((WF + r"(cfg\.)?f0$",), (GEN_FC, DSP_DERIVED) + NOISE_CENTRE + E2, "f0; band centre, carrier / wavelength of the DSP step, pattern wavelength c / f0"),
    "generator.bandwidth_hz": ((WF + r"cfg\.B$",), (GEN_FC, DSP_DERIVED) + NOISE_CENTRE, "B; band centre and slope"),
    "generator.chirp_s": ((WF + r"cfg\.Tc$",), (DSP_DERIVED,), "Tc; T_rep, slope, carrier of the kept window"),
    "generator.idle_s": ((WF + r"cfg\.T_idle$",), (DSP_DERIVED,), "T_idle; T_rep"),
    "generator.k_v_hz_per_v": ((WF + r"cfg\.K_v$",), (VCO_ROUNDING,), "K_v (the kept-window carrier through the VCO law: rounding only, test_vco_law_moves_the_carrier_only_by_rounding)"),
    "generator.v0_v": ((WF + r"cfg\.V0$",), (VCO_ROUNDING,), "V0 (the kept-window carrier through the VCO law: rounding only)"),
    "generator.sfcw_step_hz": ((WF + r"_?df$",), (WF, GEN_FC, DSP_DERIVED) + NOISE_CENTRE, "SFCW df"),
    "generator.sfcw_n_steps": ((WF + r"_?N$",), (WF, GEN_FC, DSP_DERIVED) + NOISE_CENTRE, "SFCW N"),
    "generator.sfcw_t_step_s": ((WF + r"_?T(_step)?$",), (WF, DSP_DERIVED), "SFCW T_step"),
    "generator.phase_model": ((r"\.mixer\.scene\.phase_model$",), (DSP_DERIVED,), "MotionSceneConfig.phase_model (SFCW plan phase convention)"),
    "generator.phi0_rad": ((r"\.mixer\.scene\.phi0$",), (), "MotionSceneConfig.phi0"),
    "generator.spectrum_representation": ((r"\.generator\.representation$",), (GEN_FC,), "GeneratorSpec.representation (f_c only for 'envelope')"),
    "generator.spectrum_fs_hz": ((r"\.generator\.fs_hz$",), (), "GeneratorSpec.fs_hz"),
    "generator.spectrum_n_samples": ((r"\.generator\.n_samples$",), (), "GeneratorSpec.n_samples"),
    "generator.spectrum_window": ((r"\.generator\.window$",), (), "GeneratorSpec.window"),
    "generator.spectrum_f_c_hz": ((GEN_FC,), (), "GeneratorSpec.f_c_hz"),
    # ---- B2 transmitter
    "tx.chain_declared": ((r"\.mixer\.scene\.tx_config", r"\.mixer\.scene\.antenna_config"), (), "TxConfig / AntennaConfig declared or None"),
    "tx.gain_db": ((r"\.mixer\.scene\.tx_config\.gain_db$",), (), "TxConfig.gain_db"),
    "tx.line_loss_db": ((r"\.mixer\.scene\.tx_config\.gain_db$",), (), "TxConfig.gain_db of the equivalent amplifier G - L (C1)"),
    "tx.phase_rad": ((r"\.mixer\.scene\.tx_config\.phase_rad$",), (), "TxConfig.phase_rad"),
    "tx.r_load_ohm": ((r"\.mixer\.scene\.tx_config\.R_load$",), (), "TxConfig.R_load"),
    "tx.a_in_v": ((r"\.mixer\.scene\.A_in$",), (), "MotionSceneConfig.A_in"),
    "tx.antenna_directivity_dbi": ((r"\.mixer\.scene\.antenna_config\.directivity_dbi$",), (), "AntennaConfig.directivity_dbi"),
    "tx.antenna_efficiency": ((r"\.mixer\.scene\.antenna_config\.efficiency$",), (), "AntennaConfig.efficiency"),
    "tx.pattern": (E2, (TX_SIZE,), "E2 transmit pattern factor f_t; G1: the pattern's aperture_size_m -> ExtendedMixerConfig.tx_aperture_size_m (APERTURE_LEAF_RULES)"),
    "tx.pattern_width_m": (E2, (TX_SIZE,), "RectangularAperturePattern.width_m -> f_t; G1: max(width, height) -> tx_aperture_size_m"),
    "tx.pattern_height_m": (E2, (TX_SIZE,), "RectangularAperturePattern.height_m -> f_t; G1: max(width, height) -> tx_aperture_size_m"),
    "tx.pattern_diameter_m": (E2, (TX_SIZE,), "CircularAperturePattern.diameter_m -> f_t; G1: diameter -> tx_aperture_size_m"),
    "tx.boresight_azimuth_deg": (E2, (), "PlacedAntenna Orientation.azimuth -> f_t"),
    "tx.boresight_elevation_deg": (E2, (), "PlacedAntenna Orientation.elevation -> f_t"),
    # ---- B3 propagation
    "propagation.c_mps": ((r"\.mixer\.scene\.c$",), (DSP_DERIVED,) + E2, "MotionSceneConfig.c (DSP c / wavelength, pattern wavelength c / f0)"),
    "propagation.delay_model": ((r"\.mixer\.scene\.delay_model$",), (), "MotionSceneConfig.delay_model"),
    "propagation.clutter": ((r"\.dsp\[\d+\]\.params\[clutter\]$",), (), "range_doppler DSPStep clutter request (REFUSED)"),
    # ---- B4 targets (per target)
    "target.enabled": ((r"\.mixer\.scene\.targets\.len$",), (TGT, r"\.mixer\.scene\.targets\[\d+\]"), "scene membership"),
    "target.name": ((), (), "display label: never reaches the engine"),
    "target.motion": ((TGT + r"trajectory\.",), (), "Static / ConstantVelocity / Sinusoidal trajectory"),
    "target.range_m": ((TGT + r"trajectory\.(range_m|range_ref_m|range_mean_m)$",), (), "trajectory range"),
    "target.velocity_mps": ((TGT + r"trajectory\.velocity_mps$",), (), "ConstantVelocityTrajectory.velocity_mps"),
    "target.osc_amplitude_m": ((TGT + r"trajectory\.amplitude_m$",), (), "SinusoidalTrajectory.amplitude_m"),
    "target.osc_frequency_hz": ((TGT + r"trajectory\.frequency_hz$",), (), "SinusoidalTrajectory.frequency_hz"),
    "target.osc_phase_rad": ((TGT + r"trajectory\.phase_rad$",), (), "SinusoidalTrajectory.phase_rad"),
    "target.reflection_mag": ((TGT + r"reflection$",), E2, "MotionTargetSpec.reflection |Gamma|"),
    "target.reflection_phase_rad": ((TGT + r"reflection$",), E2, "MotionTargetSpec.reflection arg Gamma"),
    "target.rcs_m2": ((TGT + r"rcs_ref_m2$",), E2, "MotionTargetSpec.rcs_ref_m2"),
    "target.azimuth_deg": (E2, (), "direction_from_angles -> E2 factor only"),
    "target.elevation_deg": (E2, (), "direction_from_angles -> E2 factor only"),
    # ---- B5 receiver
    "rx.gain_dbi": ((r"\.mixer\.antenna\.gain$",), (), "ReceiveAntennaConfig.gain = 10^(dBi/10)"),
    "rx.f_ref_hz": ((r"\.mixer\.antenna\.f_ref_hz$",), (), "ReceiveAntennaConfig.f_ref_hz"),
    "rx.law": ((r"\.mixer\.antenna\.law$",), (), "ReceiveAntennaConfig.law"),
    "rx.aperture_size_m": ((r"\.mixer\.antenna\.aperture_size_m$",), (r"\.mixer\.antenna\.aperture_size_source$",), "ReceiveAntennaConfig.aperture_size_m"),
    "rx.lna_gain_db": ((r"\.mixer\.chain\.stages\[0\]\.gain$",), (), "RxStage('LNA').gain"),
    "rx.cable_loss_db": ((r"\.mixer\.chain\.stages\[1\]\.gain$",), (), "RxStage('cable').gain = 10^(-L/10)"),
    "rx.phase_stage_rad": ((r"\.mixer\.chain\.stages\[\d\]\.insertion_phase_rad$",), (), "RxStage('phase stage').insertion_phase_rad"),
    "rx.matching_r_out_ohm": ((r"\.mixer\.chain\.stages",), (r"\.mixer\.stage4_noise",), "RxStage('1:4 transformer').r_out_ohm (stage present / absent)"),
    "rx.reference_impedance_ohm": ((r"\.mixer\.chain\.reference_impedance_ohm$",), (), "ReceiverChainConfig.reference_impedance_ohm"),
    "rx.noise_enabled": ((r"\.mixer\.stage4_noise",), (), "rx_noise.NoiseConfig declared or None"),
    "rx.noise_bandwidth_hz": ((r"\.mixer\.stage4_noise\.noise_bandwidth_hz$",), (), "NoiseConfig.noise_bandwidth_hz"),
    "rx.antenna_temperature_k": ((r"\.mixer\.stage4_noise\.antenna_temperature_k$",), (), "NoiseConfig.antenna_temperature_k"),
    "rx.lna_noise_figure_db": ((r"\.mixer\.stage4_noise\.stage_noise\[0\]\.noise_figure_db$",), (), "StageNoise.active_nf('LNA').noise_figure_db"),
    "rx.pattern": (E2, (RX_SIZE,), "E2 receive pattern factor f_r; G1: max(rx.aperture_size_m, pattern aperture_size_m) -> ReceiveAntennaConfig.aperture_size_m (APERTURE_LEAF_RULES)"),
    "rx.pattern_width_m": (E2, (RX_SIZE,), "RectangularAperturePattern.width_m -> f_r; G1: max(declared, max(width, height)) -> antenna.aperture_size_m"),
    "rx.pattern_height_m": (E2, (RX_SIZE,), "RectangularAperturePattern.height_m -> f_r; G1: max(declared, max(width, height)) -> antenna.aperture_size_m"),
    "rx.pattern_diameter_m": (E2, (RX_SIZE,), "CircularAperturePattern.diameter_m -> f_r; G1: max(declared, diameter) -> antenna.aperture_size_m"),
    "rx.boresight_azimuth_deg": (E2, (), "PlacedAntenna Orientation.azimuth -> f_r"),
    "rx.boresight_elevation_deg": (E2, (), "PlacedAntenna Orientation.elevation -> f_r"),
    "rx.pol_factor": (E2, (), "effective_target_reflection(pol_factor)"),
    "rx.polarization_model": (E2, (), "PLF source: scalar pol_factor or monostatic_link(...).plf"),
    "rx.pol_tx_state": (E2, (), "PolarizationState of the TX antenna -> PLF"),
    "rx.pol_tx_angle_deg": (E2, (), "PolarizationState.linear(angle) -> PLF"),
    "rx.pol_rx_state": (E2, (), "PolarizationState of the RX antenna -> PLF"),
    "rx.pol_rx_angle_deg": (E2, (), "PolarizationState.linear(angle) -> PLF"),
    # ---- B6 mixer
    "mixer.architecture": ((r"\.mixer\.iq",), (r"\.dsp",), "ExtendedMixerConfig.iq: IQConfig() or None"),
    "mixer.model": ((r"\.mixer\.mixer\.model$",), (r"\.mixer\.mixer\.",), "MixerConfig.model"),
    "mixer.k_m_per_v": ((r"\.mixer\.mixer\.k_m_per_v$",), (), "MixerConfig.k_m_per_v"),
    "mixer.lo_amplitude_v": ((r"\.mixer\.mixer\.lo_amplitude_v$",), (), "MixerConfig.lo_amplitude_v"),
    "mixer.conversion_gain_db": ((r"\.mixer\.mixer\.conversion_gain_db$",), (), "MixerConfig.conversion_gain_db"),
    "mixer.sum_to_difference_ratio": ((r"\.mixer\.mixer\.sum_to_difference_ratio$",), (), "MixerConfig.sum_to_difference_ratio"),
    "mixer.if_impedance_ohm": ((r"\.mixer\.mixer\.if_impedance_ohm$",), (), "MixerConfig.if_impedance_ohm"),
    "mixer.lo_phase_rad": ((r"\.mixer\.mixer\.lo_phase_rad$",), (), "MixerConfig.lo_phase_rad"),
    "mixer.iq_gain_error": ((r"\.mixer\.iq\.gain_error$",), (), "IQConfig.gain_error"),
    "mixer.iq_phase_error_rad": ((r"\.mixer\.iq\.phase_error_rad$",), (), "IQConfig.phase_error_rad"),
    "mixer.iq_dc_offset_i_v": ((r"\.mixer\.iq\.dc_offset_i_v$",), (), "IQConfig.dc_offset_i_v"),
    "mixer.iq_dc_offset_q_v": ((r"\.mixer\.iq\.dc_offset_q_v$",), (), "IQConfig.dc_offset_q_v"),
    "mixer.output": ((r"\.mixer\.output$",), (), "ExtendedMixerConfig.output"),
    "mixer.rx_delay_s": ((r"\.mixer\.delays\.rx_delay_s$",), (DSP_DERIVED,), "DelayConfig.rx_delay_s (SFCW plan delays)"),
    "mixer.lo_delay_s": ((r"\.mixer\.delays\.lo_delay_s$",), (DSP_DERIVED,), "DelayConfig.lo_delay_s (SFCW plan delays)"),
    "mixer.noise_mode": ((r"\.mixer\.noise",), (), "NoiseInsertion.mode (None when off)"),
    "mixer.noise_seed": ((r"\.mixer\.noise\.seed$",), (), "NoiseInsertion.seed"),
    "mixer.noise_additive_density_v2_hz": ((r"\.mixer\.noise\.additive_density_v2_hz$",), (), "NoiseInsertion.additive_density_v2_hz"),
    "mixer.noise_additive_band_hz": ((r"\.mixer\.noise\.additive_band_hz$",), (), "NoiseInsertion.additive_band_hz"),
    "mixer.noise_stage4_budget": ((r"\.mixer\.noise\.stage4_budget$",), (r"\.mixer\.noise\.stage4_passband_center_hz$", r"\.mixer\.noise\.allow_unrealized_stage4_noise$"),
                                  "NoiseInsertion.stage4_budget"),
    "mixer.leakage_enabled": ((r"\.mixer\.leakage\.",), (), "ExtendedMixerConfig.leakage = LeakageConfig(...)"),
    "mixer.leak_mechanism": ((r"\.mixer\.leakage\.paths\[0\]\.mechanism$",), (r"\.mixer\.leakage\.paths\[0\]\.lo_port$",), "LeakagePath.mechanism"),
    "mixer.leak_amplitude_v": ((r"\.mixer\.leakage\.paths\[0\]\.amplitude_v$",), (), "LeakagePath.amplitude_v"),
    "mixer.leak_phase_rad": ((r"\.mixer\.leakage\.paths\[0\]\.phase_rad$",), (), "LeakagePath.phase_rad"),
    "mixer.leak_delay_s": ((r"\.mixer\.leakage\.paths\[0\]\.delay_s$",), (), "LeakagePath.delay_s"),
    "mixer.leak_lo_port": ((r"\.mixer\.leakage\.paths\[0\]\.lo_port$",), (), "LeakagePath.lo_port"),
    "mixer.feedthrough_enabled": ((r"\.mixer\.leakage\.feedthrough",), (), "LeakageConfig.feedthrough = (FeedthroughPath,) or ()"),
    "mixer.feed_source": ((r"\.mixer\.leakage\.feedthrough\[0\]\.source$",), (), "FeedthroughPath.source"),
    "mixer.feed_voltage_ratio": ((r"\.mixer\.leakage\.feedthrough\[0\]\.voltage_ratio$",), (), "FeedthroughPath.voltage_ratio"),
    "mixer.feed_phase_rad": ((r"\.mixer\.leakage\.feedthrough\[0\]\.phase_rad$",), (), "FeedthroughPath.phase_rad"),
    # ---- B7 IF chain
    "if_chain.enabled": ((r"\.if_spec",), (), "Scenario.if_spec is not None"),
    "if_chain.lpf_family": ((r"\.if_spec\.chain\.lpf\.",), (r"\.if_spec\.chain\.post",), "if_filter.design(family) (post sections are the same design)"),
    "if_chain.lpf_order": ((r"\.if_spec\.chain\.lpf\.",), (r"\.if_spec\.chain\.post",), "if_filter.design(order)"),
    "if_chain.lpf_fc_hz": ((r"\.if_spec\.chain\.lpf\.",), (r"\.if_spec\.chain\.post",), "if_filter.design(fc_hz)"),
    "if_chain.lpf_ripple_db": ((r"\.if_spec\.chain\.lpf\.",), (r"\.if_spec\.chain\.post",), "if_filter.design(ripple_db)"),
    "if_chain.hpf_enabled": ((r"\.if_spec\.chain\.hpf",), (), "IFChain.hpf is not None"),
    "if_chain.hpf_family": ((r"\.if_spec\.chain\.hpf\.",), (), "if_filter.design(family, kind='highpass')"),
    "if_chain.hpf_order": ((r"\.if_spec\.chain\.hpf\.",), (), "if_filter.design(order, kind='highpass')"),
    "if_chain.hpf_fc_hz": ((r"\.if_spec\.chain\.hpf\.",), (), "if_filter.design(fc_hz, kind='highpass')"),
    "if_chain.gain_v": ((r"\.if_spec\.chain\.gain_v$",), (), "IFChain.gain_v"),
    "if_chain.post_sections": ((r"\.if_spec\.chain\.post",), (), "IFChain.post = N x design(LPF)"),
    "if_chain.e_n_v_per_sqrt_hz": ((r"\.if_spec\.chain\.e_n_v_per_sqrt_hz$",), (), "IFChain.e_n_v_per_sqrt_hz"),
    "if_chain.output_tolerance_v": ((r"\.if_spec\.output_tolerance_v$",), (), "IFSpec.output_tolerance_v"),
    "if_chain.initial_state": ((r"\.if_spec\.initial_state$",), (r"\.if_spec\.period_s$",), "IFSpec.initial_state; 'periodic' ACTIVATES if_chain.period_s, which reaches IFSpec only then (B1a, RV-AUD-01 "
                               "closed; the allowance is legitimate only for that activation: test_the_initial_state_edit_moves_the_period_only_by_activating_it)"),
    "if_chain.period_s": ((r"\.if_spec\.period_s$",), (), "IFSpec.period_s"),
    "if_chain.noise": ((r"\.if_spec\.noise$",), (), "IFSpec.noise"),
    "if_chain.oscillating_swept": ((r"\.if_spec\.(<type>|oscillating_swept)$",), (), "OscSweptIFSpec.oscillating_swept ('refuse': plain IFSpec)"),
    "if_chain.settling_policy": ((r"\.if_spec\.settling_policy$",), (), "IFSpec.settling_policy"),
    "if_chain.settling_ratio": ((r"\.if_spec\.settling_ratio$",), (), "IFSpec.settling_ratio"),
    "if_chain.input_error_bound_v": ((r"\.if_spec\.input_error_bound_v$",), (), "IFSpec.input_error_bound_v"),
    # ---- shared time base
    "record.fs_hz": ((r"^\.fs_hz$",), (), "Scenario.fs_hz"),
    "record.n_samples": ((r"^\.n_samples$",), (), "Scenario.n_samples"),
    "record.t0_s": ((r"^\.t0_s$",), (), "Scenario.t0_s"),
    "record.oversample": ((r"\.adc\.oversample$",), (), "ADCSpec.oversample"),
    # ---- B8 ADC
    "adc.enabled": ((r"^\.adc",), (r"^\.dsp",), "Scenario.adc is not None (no DSP step without an ADC)"),
    "adc.n_bits": ((r"\.adc\.config\.n_bits$",), (r"\.dsp\[\d+\]\.params\[quantization_step_v\]$",), "ADCConfig.n_bits"),
    "adc.v_ref_v": ((r"\.adc\.config\.v_ref_v$",), (r"\.dsp\[\d+\]\.params\[quantization_step_v\]$",), "ADCConfig.v_ref_v"),
    "adc.input_range": ((r"\.adc\.config\.input_range$",), (r"\.dsp\[\d+\]\.params\[quantization_step_v\]$",), "ADCConfig.input_range"),
    "adc.clock": ((r"\.adc\.clock$",), (), "ADCSpec.clock"),
    "adc.analog_noise_sigma_v": ((r"\.adc\.analog_noise_sigma_v$",), (), "ADCSpec.analog_noise_sigma_v"),
    "adc.jitter_sigma_s": ((r"\.adc\.impairments_i\.jitter\.",), (r"\.adc\.impairments_i",), "Impairments.jitter (gaussian sigma_s)"),
    "adc.aperture_t_a_s": ((r"\.adc\.impairments_i\.aperture\.",), (r"\.adc\.impairments_i",), "Impairments.aperture.t_a_s"),
    "adc.gain_error": ((r"\.adc\.impairments_i\.gain_offset\.gain_error$",), (r"\.adc\.impairments_i",), "Impairments.gain_offset.gain_error"),
    "adc.offset_v": ((r"\.adc\.impairments_i\.gain_offset\.offset_v$",), (r"\.adc\.impairments_i",), "Impairments.gain_offset.offset_v"),
    "adc.dither_amplitude_lsb": ((r"\.adc\.impairments_i\.dither\.",), (r"\.adc\.impairments_i",), "Impairments.dither.amplitude_lsb"),
    "adc.dither_subtractive": ((r"\.adc\.impairments_i\.dither\.subtractive$",), (), "Impairments.dither.subtractive"),
    "adc.impairment_seed": ((r"\.adc\.impairments_i\.(jitter|dither)\.seed$",), (), "JitterSpec.seed / DitherSpec.seed"),
    # ---- B9 DSP
    "dsp.route": ((r"^\.dsp",), (), "DSPStep.route"),
    "dsp.window": ((r"\.dsp\[\d+\]\.params\[(window|spectrum_window|window_range|window_doppler)\]$",), (), "DSPStep window parameter"),
    "dsp.n_fft": ((r"\.dsp\[\d+\]\.params\[(n_fft|spectrum_n_fft|n_fft_range|n_fft_doppler)\]$",), (), "DSPStep n_fft parameter"),
    "dsp.dc": ((r"\.dsp\[\d+\]\.params\[dc\]$",), (), "DSPStep.params['dc']"),
    "dsp.taper_correction": ((r"\.dsp\[\d+\]\.params\[taper_correction\]$",), (), "DSPStep.params['taper_correction']"),
    "dsp.beat_sign": ((r"\.dsp\[\d+\]\.params\[beat_sign\]$",), (), "DSPStep.params['beat_sign'] (real record)"),
    "dsp.declared_range_m": ((r"\.dsp\[\d+\]\.params\[range_m\]$",), (), "DSPStep.params['range_m']"),
    "dsp.keep_start_s": ((r"\.dsp\[\d+\]\.params\[t_keep_start_s\]$",), (r"\.dsp\[\d+\]\.params\[carrier_hz_at_window_centre\]$",), "DSPStep.params['t_keep_start_s']"),
    "dsp.keep_stop_s": ((r"\.dsp\[\d+\]\.params\[t_keep_stop_s\]$",), (r"\.dsp\[\d+\]\.params\[carrier_hz_at_window_centre\]$",), "DSPStep.params['t_keep_stop_s']"),
    "dsp.record_start_s": ((r"\.dsp\[\d+\]\.params\[record_window_s\]",), (), "DSPStep.params['record_window_s'][0]"),
    "dsp.record_stop_s": ((r"\.dsp\[\d+\]\.params\[record_window_s\]",), (), "DSPStep.params['record_window_s'][1]"),
    "dsp.f_bracket_lo_hz": ((r"\.dsp\[\d+\]\.params\[(fit_bracket_hz|f_bracket_hz)\]\[0\]$",), (), "fit_bracket_hz[0] / f_bracket_hz[0]"),
    "dsp.f_bracket_hi_hz": ((r"\.dsp\[\d+\]\.params\[(fit_bracket_hz|f_bracket_hz)\]\[1\]$",), (), "fit_bracket_hz[1] / f_bracket_hz[1]"),
    "dsp.iq_imbalance_correction": ((r"\.dsp\[\d+\]\.params\[iq_imbalance_correction\]$",), (), "range_doppler iq_imbalance_correction (REFUSED by the engine)"),
    "dsp.stft_segment_length": ((r"\.dsp\[\d+\]\.params\[segment_length\]$",), (), "DSPStep.params['segment_length']"),
    "dsp.stft_hop": ((r"\.dsp\[\d+\]\.params\[hop\]$",), (), "DSPStep.params['hop']"),
    "dsp.sfcw_settle_s": ((r"\.dsp\[\d+\]\.params\[plan\]\.settle_s$",), (r"\.dsp\[\d+\]\.params\[plan\]\.",), "SfcwPlan.settle_s"),
    "dsp.sfcw_max_range_m": ((r"\.dsp\[\d+\]\.params\[plan\]\.max_range_m$",), (r"\.dsp\[\d+\]\.params\[plan\]\.",), "SfcwPlan.max_range_m"),
}

# Controls whose legal non-default value the ENGINE (or lab_core.validate replaying the engine's rule) refuses: the test requires the refusal to NAME the field.
EXPECT_REFUSED = {
    "propagation.delay_model": "MotionSceneConfig supports only the retarded-time 'exact' delay (first_order / stop_and_hop refused by name)",
    "propagation.clutter": "clutter is DEFERRED: 'requested' is refused by name",
    "dsp.iq_imbalance_correction": "range_doppler refuses the I/Q imbalance correction by name",
}

# Cross-block CONTEXT that makes a control reach the engine (lab_core `when` conditions only read the field's own block; these are the other blocks' conditions, each one the field's
# documented precondition: lab_ui.NO_EFFECT_RULES, lab_compute_c._inactive_by_context, lab_core.DSP_FIELD_ROUTES / DSP_*_ROUTES, the pairs that are declared together).
def _pattern_dims(st):
    lam = float(L.pattern_wavelength_m(st))
    d = round(3.0 * lam, 3)                       # 3 wavelengths: inside the engine's validity (>= 1 wavelength, antenna_pattern.MIN_APERTURE_WAVELENGTHS)
    out = {f"{s}.pattern_{n}_m": d for s in ("tx", "rx") for n in ("width", "height", "diameter")}
    for t in st.targets.targets:                  # OFF the boresight: at the boresight every aperture gives the factor 1, so an aperture edit could not show
        out[f"targets[{t.id}].azimuth_deg"] = 10.0
        out[f"targets[{t.id}].elevation_deg"] = 5.0
    return out


def _jitter(st, **extra):
    """Sampling jitter on: the engine needs a dense analog record (oversample >= 4) whose guard samples do not start before t = 0 (t0 >= lab_core.min_t0_for_guard_s)."""
    items = dict({"adc.jitter_sigma_s": 1.0e-7, "record.oversample": 4}, **extra)
    s1 = L.set_fields(st, items)
    items["record.t0_s"] = float(L.min_t0_for_guard_s(s1)) * 2.0
    return items


def _sfcw_plan(st):
    """An SFCW profile route with a declared plan inside the engine's unambiguous range: R_max = c / (2 df) / 4."""
    r_max = 0.25 * st.propagation.c_mps / (2.0 * st.generator.sfcw_step_hz)
    return {"generator.kind": "sfcw", "dsp.route": "sfcw_profile", "dsp.sfcw_settle_s": 1.0e-4, "dsp.sfcw_max_range_m": float(f"{r_max:.6g}")}


def _static_targets(st):
    return {f"targets[{t.id}].motion": "static" for t in st.targets.targets}


def _record_s(st):
    return st.record.n_samples / st.record.fs_hz


CONTEXT = {
    "tx.pattern_width_m": lambda st: dict(_pattern_dims(st), **{"tx.pattern": "rectangular_aperture"}),
    "tx.pattern_height_m": lambda st: dict(_pattern_dims(st), **{"tx.pattern": "rectangular_aperture"}),
    "tx.pattern_diameter_m": lambda st: dict(_pattern_dims(st), **{"tx.pattern": "circular_aperture"}),
    "tx.pattern": lambda st: _pattern_dims(st),
    "tx.boresight_azimuth_deg": lambda st: dict(_pattern_dims(st), **{"tx.pattern": "rectangular_aperture"}),
    "tx.boresight_elevation_deg": lambda st: dict(_pattern_dims(st), **{"tx.pattern": "rectangular_aperture"}),
    "rx.pattern_width_m": lambda st: dict(_pattern_dims(st), **{"rx.pattern": "rectangular_aperture"}),
    "rx.pattern_height_m": lambda st: dict(_pattern_dims(st), **{"rx.pattern": "rectangular_aperture"}),
    "rx.pattern_diameter_m": lambda st: dict(_pattern_dims(st), **{"rx.pattern": "circular_aperture"}),
    "rx.pattern": lambda st: _pattern_dims(st),
    "rx.boresight_azimuth_deg": lambda st: dict(_pattern_dims(st), **{"rx.pattern": "rectangular_aperture"}),
    "rx.boresight_elevation_deg": lambda st: dict(_pattern_dims(st), **{"rx.pattern": "rectangular_aperture"}),
    "target.azimuth_deg": lambda st: dict(_pattern_dims(st), **{"tx.pattern": "rectangular_aperture"}),      # the angles enter ONLY the E2 factor (lab_ui.ANGLE_NOTE)
    "target.elevation_deg": lambda st: dict(_pattern_dims(st), **{"tx.pattern": "rectangular_aperture"}),
    "generator.sfcw_step_hz": lambda st: {"generator.kind": "sfcw", "dsp.route": "none"},
    "generator.sfcw_n_steps": lambda st: {"generator.kind": "sfcw", "dsp.route": "none"},
    "generator.sfcw_t_step_s": lambda st: {"generator.kind": "sfcw", "dsp.route": "none"},
    "mixer.noise_mode": lambda st: {"mixer.noise_additive_band_hz": 100.0},
    "mixer.noise_seed": lambda st: {"mixer.noise_mode": "rf", "mixer.noise_additive_band_hz": 100.0},
    "mixer.noise_additive_density_v2_hz": lambda st: {"mixer.noise_mode": "rf", "mixer.noise_additive_band_hz": 100.0},
    "mixer.noise_additive_band_hz": lambda st: {"mixer.noise_mode": "rf", "mixer.noise_additive_band_hz": 100.0},
    "mixer.noise_stage4_budget": lambda st: {"mixer.noise_mode": "rf", "mixer.noise_additive_band_hz": 100.0, "rx.noise_enabled": True},
    "mixer.if_impedance_ohm": lambda st: {"mixer.model": "conversion_gain"},                                  # lab_ui.NO_EFFECT_RULES
    "adc.clock": _jitter,                                                                                   # NO_EFFECT_RULES / _inactive_by_context
    "adc.impairment_seed": _jitter,
    "adc.jitter_sigma_s": lambda st: _jitter(st, **{"adc.jitter_sigma_s": 1.0e-7}),
    "adc.aperture_t_a_s": lambda st: _jitter(st, **{"adc.jitter_sigma_s": 0.0, "adc.aperture_t_a_s": 1.0e-7}),
    "adc.dither_subtractive": lambda st: {"adc.dither_amplitude_lsb": 0.5},
    "dsp.beat_sign": lambda st: {"mixer.architecture": "real"},                                              # a declared beat sign acts on a REAL record only
    "dsp.record_start_s": lambda st: {"dsp.record_start_s": 0.0, "dsp.record_stop_s": round(0.5 * _record_s(st), 6)},    # the window is declared as a PAIR
    "dsp.record_stop_s": lambda st: {"dsp.record_start_s": 0.0, "dsp.record_stop_s": round(0.5 * _record_s(st), 6)},
    "dsp.stft_segment_length": lambda st: {"dsp.route": "stft_ridge", "dsp.stft_segment_length": 128, "dsp.stft_hop": 32},
    "dsp.stft_hop": lambda st: {"dsp.route": "stft_ridge", "dsp.stft_segment_length": 128, "dsp.stft_hop": 32},
    "dsp.iq_imbalance_correction": lambda st: {"dsp.route": "range_doppler"},
    "propagation.clutter": lambda st: {"dsp.route": "range_doppler"},
    "dsp.sfcw_settle_s": lambda st: _sfcw_plan(st),
    "dsp.sfcw_max_range_m": lambda st: _sfcw_plan(st),
    # a periodic initial state is verified by the engine only for commensurate scenes (ext_if_swept.PERIODIC_CONDITIONS): static targets, period = T_rep
    "if_chain.period_s": lambda st: dict(_static_targets(st), **{"if_chain.enabled": True, "if_chain.initial_state": "periodic", "if_chain.period_s": float(st.generator.t_rep_s)}),
    "if_chain.initial_state": lambda st: dict(_static_targets(st), **{"if_chain.enabled": True, "if_chain.period_s": float(st.generator.t_rep_s)}),
    "rx.polarization_model": lambda st: {"rx.pol_rx_angle_deg": 60.0},      # states linear 0 / linear 60: PLF = cos^2(60 deg) = 1/4, not the scalar 1
}
ROUTE_PREFERENCE = ("fmcw_displacement", "range_doppler", "range_time", "stft_ridge", "iq_identifiability")


def _block_obj(st, path):
    kind, _b, attr, fname, tid = L._parse_path(path)
    return (st.targets.by_id(tid) if kind == "targets" else getattr(st, attr)), fname, (f"targets[{tid}]" if kind == "targets" else attr)


def context_state(st: L.LabState, path: str) -> L.LabState:
    """`st` with the cross-block CONTEXT of the field applied and its own-block `when` conditions satisfied (the field ACTIVE)."""
    ctx = CONTEXT.get(fkey(path))
    if ctx is not None:
        st = L.set_fields(st, ctx(st))
    for _ in range(4):
        obj, fname, pre = _block_obj(st, path)
        todo = {}
        for a, vals in type(obj).specs()[fname]["when"]:
            if getattr(obj, a) not in vals:
                pick = next((r for r in ROUTE_PREFERENCE if r in vals), vals[0]) if a == "route" else vals[0]
                todo[f"{pre}.{a}"] = pick
        if not todo:
            return st
        st = L.set_fields(st, todo)
    raise AssertionError(f"{path}: could not activate the field")


def candidates(spec, cur, rail) -> list:
    """Legal-looking non-default STATE values, in order of preference (inside the presented rail first)."""
    if spec.kind == "toggle":
        return [not cur]
    if spec.kind == "text":
        return [str(cur) + " (renamed)"]
    if spec.kind == "choice":
        return [c for c in spec.choices if c != cur]
    if spec.kind == "int":
        base = [cur + 1, cur - 1, 2 * cur] if cur is not None else []
        return base + [8, 64, 256, 1024, 1, 3]
    out = []
    if rail is not None and rail[2]:
        lo, hi, step = rail
        for k in (0.25, 0.75, 0.4, 0.6):
            v = lo + round(k * (hi - lo) / step) * step
            out.append(U.clean_float(v * spec.scale))
    if cur is not None and cur != 0.0:
        out += [U.clean_float(cur * 1.25), U.clean_float(cur * 0.8)]
    out += [0.5, 1.0e-3, 1.0, 0.1, 10.0, 1.0e-6, 1.0e-4, 100.0, 1.0e3, -0.5]
    return out


@dataclasses.dataclass
class Case:
    scale: str
    scope: str
    path: str
    spec: object
    base: object = None
    value: object = None
    new: object = None
    set_refusal: object = None
    build_refusal: object = None
    validation_refusals: tuple = ()
    diff: tuple = ()
    tried: tuple = ()

    def summary(self) -> str:
        if self.new is None:
            return f"NO LEGAL VALUE tried={self.tried}"
        r = f" BUILD-REFUSED {self.build_refusal}" if self.build_refusal else ""
        v = f" VALREF {[x for x in self.validation_refusals if names_field(self.path, x[0], x[1])]}" if self.validation_refusals else ""
        return f"{L.get_field(self.base, self.path)!r} -> {self.value!r}: {compress(self.diff)}{r}{v}"


def compress(diff) -> list:
    """The changed leaves with the E2 antenna-factor records collapsed to '<prefix>.* (n leaves)' (display of the evidence only)."""
    out, groups = [], {}
    for d in diff:
        m = re.match(r"^(\.antenna_factors\[\d+\]|\.if_spec\.chain\.(lpf|hpf|post)|\.mixer\.stage4_noise|\.adc\.impairments_i|\.mixer\.noise|\.mixer\.leakage|\.if_spec|\.dsp\[\d+\]\.params\[plan\])[.\[]", d)
        if m and d != m.group(1):
            groups.setdefault(m.group(1), []).append(d)
        else:
            out.append(d)
    return out + [f"{k}.* ({len(v)} leaves)" for k, v in sorted(groups.items())]


@functools.lru_cache(maxsize=None)
def _base_config(scale: str, base_json: str):
    return engine_config(L.LabState.from_json(base_json))


def make_case(scale: str, scope: str, spec) -> Case:
    return _make_case(scale, scope, spec.path, spec.slider if spec.widget in ("slider",) else None, spec.scale)


@functools.lru_cache(maxsize=None)
def _make_case(scale: str, scope: str, path: str, rail, rail_scale) -> Case:
    st0 = L.default_state(scale)
    spec = dataclasses.replace(U.control_spec(path, st0), scale=rail_scale)
    case = Case(scale, scope, path, spec)
    base = context_state(st0, path)
    case.base = base
    cur = L.get_field(base, path)
    base_cfg, base_ref = engine_config(base)
    assert base_ref is None, f"{path}: the CONTEXT state itself is refused {base_ref}"
    tried, fallback = [], None
    for v in candidates(spec, cur, rail):
        if v == cur:
            continue
        try:
            new = L.set_field(base, path, v)
        except LabRefusal as exc:
            tried.append((v, "set_field: " + str(exc)[:60]))
            continue
        cfg, ref = engine_config(new)
        vref = refused_findings(new)
        named = [x for x in vref if names_field(path, x[0], x[1])]
        if ref is None and not named:
            case.value, case.new, case.diff, case.validation_refusals = v, new, leaf_diff(base_cfg, cfg), vref
            return case
        tried.append((v, f"build {ref} / validation {named}"))
        if fallback is None:
            fallback = (v, new, ref, vref, cfg)
    case.tried = tuple(tried)
    if fallback is not None:
        v, new, ref, vref, cfg = fallback
        case.value, case.new, case.build_refusal, case.validation_refusals = v, new, ref, vref
        case.diff = leaf_diff(base_cfg, cfg) if cfg is not None else ()
    return case


# ====================================================================================================== check functions (shared with build_lab/AUDIT/make_matrix.py)
def _meta(path):
    kind, _b, attr, fname, _t = L._parse_path(path)
    cls = L.TargetSpec if kind == "targets" else L.RecordParams if attr == "record" else L.BLOCK_CLASSES[attr]
    return cls.specs()[fname]


def scale_states(scale: str) -> tuple:
    """The default scene of the scale and every preset of that scale."""
    return (L.default_state(scale),) + tuple(L.preset_state(n) for n in L.preset_names() if L.preset_state(n).scale == scale)


SPEC_KIND = {"float": "float", "int": "int", "bool": "toggle"}


@functools.lru_cache(maxsize=None)
def _presented_by_state(name_json: str, scope: str):
    st = L.LabState.from_json(name_json)
    return {s.path: s for s in presented_controls(scope, st)}, st


def check_spec(scale: str, scope: str, spec, off_rail_inactive=None) -> list:
    """(a) problems of one presented ControlSpec (empty: none). An INACTIVE preset value outside a slider rail is not a problem here: it is collected in `off_rail_inactive` and pinned
    by test_inactive_preset_values_off_the_rail_are_the_documented_ones."""
    st = L.default_state(scale)
    probs = []
    reg = L.field_registry(st)
    info = reg.get(spec.path)
    if info is None:
        return [f"{spec.path}: not a lab_core.field_registry field"]
    m = _meta(spec.path)
    want_kind = "choice" if info.choices else SPEC_KIND.get(info.kind, "text")
    if spec.kind != want_kind:
        probs.append(f"kind {spec.kind} != registry {want_kind}")
    if spec.unit != info.unit:
        probs.append(f"unit {spec.unit!r} != registry {info.unit!r}")
    if (spec.lo, spec.hi, bool(spec.lo_open), bool(spec.hi_open)) != (info.lo, info.hi, bool(m["lo_open"]), bool(m["hi_open"])):
        probs.append(f"bounds {(spec.lo, spec.hi, spec.lo_open, spec.hi_open)} != registry {(info.lo, info.hi, m['lo_open'], m['hi_open'])}")
    if tuple(spec.choices or ()) != tuple(info.choices or ()):
        probs.append(f"choices {spec.choices} != registry {info.choices}")
    if spec.default != L.get_field(st, spec.path) and not (spec.default is None and L.get_field(st, spec.path) is None):
        probs.append(f"default {spec.default!r} != state {L.get_field(st, spec.path)!r}")
    if spec.fmcw != info.fmcw or not spec.fmcw:
        probs.append("fmcw metadata missing or different from the registry")
    if (spec.invalidates_integrated, spec.invalidates_isolated) != (L.invalidated_blocks(spec.path, "integrated"), L.invalidated_blocks(spec.path, "isolated")):
        probs.append("ControlSpec.invalidates_* != lab_core.invalidated_blocks")
    # every preset of the scale: legal value and, for a slider, inside the UNWIDENED rail of the presented widget of THAT state
    for pst in scale_states(scale):
        if fkey(spec.path).startswith("target.") and not any(spec.path == f"targets[{t.id}].{spec.path.rsplit('.', 1)[1]}" for t in pst.targets.targets):
            paths = [f"targets[{t.id}].{spec.path.rsplit('.', 1)[1]}" for t in pst.targets.targets]
        elif fkey(spec.path).startswith("target."):
            paths = [f"targets[{t.id}].{spec.path.rsplit('.', 1)[1]}" for t in pst.targets.targets]
        else:
            paths = [spec.path]
        pres, _ = _presented_by_state(pst.to_json(), scope)
        for p in paths:
            v = L.get_field(pst, p)
            if v is None or isinstance(v, (bool, str)):
                continue
            if info.lo is not None and (v <= info.lo if m["lo_open"] else v < info.lo):
                probs.append(f"{pst.name}: {p} = {v} below the legal range")
            if info.hi is not None and (v >= info.hi if m["hi_open"] else v > info.hi):
                probs.append(f"{pst.name}: {p} = {v} above the legal range")
            ps = pres.get(p)
            if ps is None:
                continue
            if ps.widget in ("slider", "logslider") and ps.slider is not None:
                lo, hi = ps.slider[0], ps.slider[1]
                vd = float(v) / ps.scale
                tol = 4.0 * np.finfo(float).eps * max(abs(vd), abs(lo), abs(hi), 1.0)       # DERIVED: one division by the display scale (<= 1 ulp) and the rail ends' own rounding
                if not (lo - tol <= vd <= hi + tol):
                    msg = f"{pst.name}: {p} = {vd:g} {ps.display_unit} outside the slider rail [{lo:g}, {hi:g}] (the widget widens: the preset is not on the rail)"
                    if U._is_active(pst, p)[0]:
                        probs.append(msg)
                    elif off_rail_inactive is not None:
                        off_rail_inactive.append((pst.name, p))
    return probs


def off_rail_inactive_values(scale: str, scope: str, spec) -> tuple:
    """(preset, path) of the INACTIVE preset values outside the slider rail (they do not reach the engine; the slider widens to show them)."""
    out = []
    check_spec(scale, scope, spec, out)
    return tuple(out)


def check_engine(case: Case) -> list:
    """(b) problems of the engine mapping of one control."""
    k = fkey(case.path)
    if case.new is None:
        return [f"no legal non-default value found (tried {case.tried})"]
    if k in EXPECT_REFUSED:
        named_v = [x for x in case.validation_refusals if names_field(case.path, x[0], x[1])]
        named_b = case.build_refusal is not None and names_field(case.path, case.build_refusal[0])
        return [] if (named_v or named_b) else [f"expected a refusal by name ({EXPECT_REFUSED[k]}); build {case.build_refusal}, validation {case.validation_refusals}"]
    if case.build_refusal is not None:
        return [f"configuration refused {case.build_refusal}"]
    prim, allowed, _note = ORACLE[k]
    probs = []
    if prim and not any(re.search(r, d) for r in prim for d in case.diff):
        probs.append(f"the named engine parameter did not change ({prim}); changed: {list(case.diff)}")
    if not prim and case.diff:
        probs.append(f"a display-only field moved the engine: {list(case.diff)}")
    extra = [d for d in case.diff if not any(re.search(r, d) for r in prim + allowed)]
    if extra:
        probs.append(f"undeclared engine leaves changed: {extra}")
    # I1: a declared aperture-size leaf is not merely ALLOWED to move: before and after the edit it must hold the G1 closed-form value of its state (APERTURE_LEAF_RULES)
    rules = [r for r, fields in APERTURE_FIELDS.items() if case.path in fields]
    if rules:
        cfg_b, cfg_n = engine_config(case.base)[0], engine_config(case.new)[0]
        for r in rules:
            for tag, cfg, st in (("before", cfg_b, case.base), ("after", cfg_n, case.new)):
                leaves = [k for k in cfg if re.search(r, k)]
                want = leaf_text(APERTURE_LEAF_RULES[r](st))
                if len(leaves) != 1 or cfg[leaves[0]] != want:
                    probs.append(f"aperture leaf {r} {tag} the edit: {[(k, cfg[k]) for k in leaves]} != G1 rule {want}")
    return probs


# The DOCUMENTED conservative supersets of lab_core.invalidated_blocks (its docstring: 'a CONSERVATIVE superset of what changed_blocks finds on a concrete pair of states'). Each entry:
# field keys -> (reason, predicate(case, mode, extra) that must hold for the extra blocks to be the documented superset in THIS case). Any other extra block is a problem.
_TIMEBASE_BLOCKS = ("B3", "B4", "B5", "B6", "B7")


def _timebase_unchanged(case, mode, extra):
    a, b = case.base.with_mode(mode), case.new.with_mode(mode)
    return set(extra) <= set(_TIMEBASE_BLOCKS) and L._timebase_payload(a) == L._timebase_payload(b)


def _angles_unseen_by_b4(case, mode, extra):
    if mode != "isolated" or not set(extra) <= {"B4", "B5"}:
        return False
    return all(not L._pattern_in_use(L.canonical_state(s.with_mode("isolated"), blk)) for s in (case.base, case.new) for blk in extra)


SUPERSET = {
    "adc.enabled": ("lab_core.TIMEBASE_ADC_FIELDS: B3 ... B7 follow the dense analog grid (dense factor = record.oversample with an ADC, guard samples of jitter / aperture); "
                    "when neither changes, their hashes do not move", _timebase_unchanged),
    "adc.jitter_sigma_s": ("lab_core.TIMEBASE_ADC_FIELDS (as adc.enabled): only the guard-sample count reaches B3 ... B7", _timebase_unchanged),
    "adc.aperture_t_a_s": ("lab_core.TIMEBASE_ADC_FIELDS (as adc.enabled): only the guard-sample count reaches B3 ... B7", _timebase_unchanged),
    "target.azimuth_deg": ("lab_core.invalidated_blocks (isolated): B4 / B5 see the angles only when a pattern is in use in THEIR view (canonical upstream: tx pattern 'none')",
                           _angles_unseen_by_b4),
    "target.elevation_deg": ("as target.azimuth_deg", _angles_unseen_by_b4),
}


def check_invalidation(case: Case, mode: str) -> tuple:
    """(c) (problems, invalidated, changed, extra) in `mode`: no changed block outside the declared set, and every declared block that did not change is a DOCUMENTED superset."""
    if case.new is None:
        return ["no case"], (), (), ()
    a, b = case.base.with_mode(mode), case.new.with_mode(mode)
    inv = L.invalidated_blocks(case.path, mode)
    chg = L.changed_blocks(a, b)
    probs = []
    missing = [x for x in chg if x not in inv]
    if missing:
        probs.append(f"blocks whose hash changed but are NOT invalidated: {missing}")
    extra = tuple(x for x in inv if x not in chg)
    if extra:
        sup = SUPERSET.get(fkey(case.path))
        if sup is None or not sup[1](case, mode, extra):
            probs.append(f"invalidated but unchanged (not a documented superset): {extra}")
    return probs, inv, chg, extra


def cost_rule(block: str, st: L.LabState) -> str:
    """The DECLARED rule restated (lab_core docstring): 'run' for an RF-rate noise realization from B6 on, else 'run' iff the EMPIRICAL estimate exceeds AUTO_BUDGET_S."""
    cs = L.canonical_state(st, block)
    if block in ("B6", "B7", "B8", "B9") and cs.mixer.noise_mode == "rf":
        return "run"
    return "run" if L.cost_estimate_s(block, st) > L.AUTO_BUDGET_S else "auto"


def check_cost(case: Case) -> tuple:
    """(d) (problems, {block: class}) of the blocks the change invalidates (integrated mode), on the NEW state."""
    if case.new is None:
        return ["no case"], {}
    out, probs = {}, []
    for b in L.invalidated_blocks(case.path, "integrated"):
        cc = L.cost_class(b, case.new)
        out[b] = cc
        if cc not in L.COST_CLASSES or cc != cost_rule(b, case.new):
            probs.append(f"{b}: cost class {cc} != rule {cost_rule(b, case.new)}")
    return probs, out


# ====================================================================================================== parametrization
def _ids():
    out = []
    for scale in SCALES:
        for scope, s in all_controls(scale):
            out.append(pytest.param(scale, scope, s, id=f"{scale}-{scope}-{s.path}"))
    return out


CONTROL_PARAMS = _ids()


def test_every_control_is_audited_and_every_field_key_has_an_oracle():
    keys = {fkey(p.values[2].path) for p in CONTROL_PARAMS}
    assert keys <= set(ORACLE), f"controls without an oracle entry: {sorted(keys - set(ORACLE))}"
    # the same control list for both presets except the per-state scope-3 target angles (pattern-dependent) and the targets of the state
    per = {sc: sorted({(s, fkey(x.path)) for (scl, s, x) in (p.values for p in CONTROL_PARAMS) if scl == sc}) for sc in SCALES}
    assert per[SCALES[0]] == per[SCALES[1]]
    assert len(CONTROL_PARAMS) >= 2 * 160


@pytest.mark.parametrize("scale,scope,spec", CONTROL_PARAMS)
def test_spec_matches_registry(scale, scope, spec):
    probs = check_spec(scale, scope, spec)
    cls, rail, v0 = widget_class(spec, L.get_field(L.default_state(scale), spec.path))
    expected = {"toggle": "Checkbox", "int": "IntText", "text": "Text"}.get(spec.kind)
    if spec.kind == "choice":
        expected = "ToggleButtons" if spec.widget == "toggle_buttons" else "Dropdown"
    if spec.kind == "float":
        expected = {"slider": "FloatSlider", "logslider": "FloatLogSlider"}.get(spec.widget, "FloatText")
    assert cls == expected, f"widget {cls} != the lab_ui rule's {expected}"
    assert not probs, probs


def _aperture_leaves(st) -> dict:
    cfg, ref = engine_config(st)
    assert ref is None, ref
    out = {}
    for r in APERTURE_FIELDS:
        leaves = [k for k in cfg if re.search(r, k)]
        assert len(leaves) == 1, (r, leaves)
        out[r] = cfg[leaves[0]]
    return out


@pytest.mark.parametrize("scale", SCALES)
def test_i1_aperture_leaves_follow_the_g1_rule_under_perturbation(scale):
    """I1 PERTURBATION ORACLE of the two declared aperture leaves (independent of lab_chain: the expected value is written here as literal arithmetic of the edited values, d = 3
    wavelengths). For a sequence of single edits the engine leaves must equal: TX = the TX pattern's largest dimension (None with 'none'); RX = max(rx.aperture_size_m, the RX pattern's
    largest dimension). Non-vacuous both ways: an edit that changes the rule's value MOVES the leaf, an edit that does not (a non-largest dimension, an inactive dimension, a boresight,
    a pattern smaller than the declared RX size) leaves it EXACTLY unchanged - so the declaration in ORACLE is not a blanket allowance."""
    st0 = L.set_fields(L.default_state(scale), _pattern_dims(L.default_state(scale)))
    d = L.get_field(st0, "tx.pattern_width_m")
    assert d == round(3.0 * float(L.pattern_wavelength_m(st0)), 3) and all(L.get_field(st0, f"{s}.pattern") == "none" for s in ("tx", "rx"))
    rx0 = round(0.5 * d, 3)                                                            # a declared RX size SMALLER than the 3-wavelength pattern (the scaled default declares none)
    st0 = L.set_fields(st0, {"rx.aperture_size_m": rx0})
    X = leaf_text
    # (edits applied cumulatively, expected TX leaf, expected RX leaf, does the TX / RX leaf move against the previous step)
    steps = [
        ({}, X(None), X(rx0), None),
        ({"tx.pattern": "rectangular_aperture"}, X(d), X(rx0), (True, False)),
        ({"tx.pattern_width_m": 1.25 * d}, X(1.25 * d), X(rx0), (True, False)),             # the width becomes the largest dimension
        ({"tx.pattern_width_m": 0.8 * d}, X(d), X(rx0), (True, False)),                     # now the height (d) is the largest
        ({"tx.pattern_width_m": 0.9 * d}, X(d), X(rx0), (False, False)),                    # a NON-largest dimension: no move
        ({"tx.boresight_azimuth_deg": 10.0}, X(d), X(rx0), (False, False)),                 # orientation never moves a size
        ({"tx.pattern_height_m": 1.5 * d}, X(1.5 * d), X(rx0), (True, False)),
        ({"tx.pattern": "circular_aperture"}, X(d), X(rx0), (True, False)),                 # circular: the diameter (d)
        ({"tx.pattern_width_m": 1.75 * d}, X(d), X(rx0), (False, False)),                   # inactive for a circular aperture: no move
        ({"tx.pattern_diameter_m": 1.25 * d}, X(1.25 * d), X(rx0), (True, False)),
        ({"rx.pattern": "rectangular_aperture"}, X(1.25 * d), X(d), (False, True)),         # max(0.22 m, d) = d
        ({"rx.pattern_height_m": 1.5 * d}, X(1.25 * d), X(1.5 * d), (False, True)),
        ({"rx.pattern_width_m": 0.8 * d}, X(1.25 * d), X(1.5 * d), (False, False)),        # non-largest
        ({"rx.boresight_elevation_deg": 5.0}, X(1.25 * d), X(1.5 * d), (False, False)),
        ({"rx.aperture_size_m": 2.0 * d}, X(1.25 * d), X(2.0 * d), (False, True)),          # the declared size now dominates the pattern
        ({"rx.pattern_height_m": 1.75 * d}, X(1.25 * d), X(2.0 * d), (False, False)),       # a pattern edit below the declared size: no move
        ({"rx.pattern": "circular_aperture"}, X(1.25 * d), X(2.0 * d), (False, False)),
        ({"rx.aperture_size_m": None}, X(1.25 * d), X(d), (False, True)),                   # no declared size: the pattern's diameter alone
        ({"rx.pattern_diameter_m": 1.5 * d}, X(1.25 * d), X(1.5 * d), (False, True)),
        ({"rx.pattern": "none"}, X(1.25 * d), X(None), (False, True)),                     # nothing declared: not evaluated by the engine
        ({"tx.pattern": "none"}, X(None), X(None), (True, False)),
    ]
    st, prev = st0, None
    for edits, want_tx, want_rx, moves in steps:
        st = L.set_fields(st, edits) if edits else st
        got = _aperture_leaves(st)
        assert (got[TX_SIZE], got[RX_SIZE]) == (want_tx, want_rx), (scale, edits, got)
        assert (got[TX_SIZE], got[RX_SIZE]) == (X(APERTURE_LEAF_RULES[TX_SIZE](st)), X(APERTURE_LEAF_RULES[RX_SIZE](st))), (scale, edits)   # the rule check_engine applies
        if moves is not None:
            assert (got[TX_SIZE] != prev[TX_SIZE], got[RX_SIZE] != prev[RX_SIZE]) == moves, (scale, edits, prev, got)
        prev = got


def test_i1_only_the_pattern_fields_declare_the_aperture_leaves():
    """Strictness kept: the two aperture leaves are declared (primary or allowed) ONLY by the eight pattern fields that drive them and by rx.aperture_size_m (its own primary leaf);
    for every other control a change of these leaves is still an 'undeclared engine leaf' (check_engine)."""
    for r, fields in APERTURE_FIELDS.items():
        owners = {k for k, (prim, allowed, _n) in ORACLE.items() if r in prim + allowed}
        assert owners == set(fields) | ({"rx.aperture_size_m"} if r == RX_SIZE else set()), (r, owners)
    for k in ("tx.boresight_azimuth_deg", "tx.boresight_elevation_deg", "rx.boresight_azimuth_deg", "rx.boresight_elevation_deg", "target.azimuth_deg", "target.elevation_deg"):
        assert not any(re.search(p, leaf) for p in ORACLE[k][0] + ORACLE[k][1] for leaf in (".mixer.tx_aperture_size_m", ".mixer.antenna.aperture_size_m")), k


@pytest.mark.parametrize("scale,scope,spec", CONTROL_PARAMS)
def test_engine_mapping(scale, scope, spec):
    case = make_case(scale, scope, spec)
    assert not check_engine(case), (case.summary(), check_engine(case))


@pytest.mark.parametrize("mode", L.MODES)
@pytest.mark.parametrize("scale,scope,spec", CONTROL_PARAMS)
def test_invalidation_matches_hash_brute_force(scale, scope, spec, mode):
    case = make_case(scale, scope, spec)
    probs, inv, chg, extra = check_invalidation(case, mode)
    assert not probs, (case.summary(), probs)


@pytest.mark.parametrize("path,value", [("adc.enabled", False), ("adc.jitter_sigma_s", 0.0)])
@pytest.mark.parametrize("scale", SCALES)
def test_the_timebase_superset_is_not_vacuous(scale, path, value):
    """The documented superset of the ADC time-base fields is conservative, not a missing dependency: with a dense grid (oversample 4) the same edit DOES move B3 ... B9."""
    st = L.set_fields(L.default_state(scale), _jitter(L.default_state(scale)))
    new = L.set_field(st, path, value)
    assert L._timebase_payload(st) != L._timebase_payload(new)
    assert set(L.changed_blocks(st, new)) == set(L.invalidated_blocks(path, "integrated"))


@pytest.mark.parametrize("scale", SCALES)
def test_the_isolated_angle_superset_is_not_vacuous(scale):
    """With a RECEIVE pattern (B5 is the user's block in its own isolated view) the target angle edit moves B4 / B5 in isolated mode: the superset entry is a real dependency."""
    st = L.set_fields(L.default_state(scale), dict(_pattern_dims(L.default_state(scale)), **{"rx.pattern": "rectangular_aperture"})).with_mode("isolated")
    new = L.set_field(st, f"targets[{st.targets.targets[0].id}].azimuth_deg", -20.0)
    assert {"B4", "B5"} <= set(L.changed_blocks(st, new)) <= set(L.invalidated_blocks("targets[t1].azimuth_deg", "isolated"))


SHARED_PATHS = sorted({p for scale in SCALES for p in {s.path for _sc, s in all_controls(scale)} if sum(1 for _x, t in all_controls(scale) if t.path == p) > 1})
# AUD-03 (MINOR) CLOSED by B1b (2026-11-30): rx.polarization_model, rx.pol_tx_state, rx.pol_tx_angle_deg had two presentations (scope 2: toggle buttons / a -180 ... 180 deg slider,
# lab_compute_a.SHARED_STYLE; scope 5: a dropdown / a FloatText). B1b builds scope 5's style FROM lab_compute_a.SHARED_STYLE (lab_compute_b._POL_STYLE), so the two scopes present ONE
# ControlSpec and share ONE widget row. The strict-xfail marker of these three ids was removed by B2t (build_lab/B2t/IMPLEMENTATION_NOTES.md section 1).
AUD_03_PATHS = ("rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg")


def _presentation(s):
    return (s.kind, s.unit, s.display_unit, s.scale, s.lo, s.hi, s.lo_open, s.hi_open, s.choices, s.widget, s.slider)


@pytest.mark.parametrize("path", SHARED_PATHS)
def test_a_field_shown_by_two_scopes_has_one_presentation(path):
    """ONE authoritative value per physical parameter: a field shown by several scopes is presented identically (unit, scale, legal range, widget, rail), so the views share ONE widget."""
    for scale in SCALES:
        pres = {scope: _presentation(s) for scope, s in all_controls(scale) if s.path == path}
        assert len(set(pres.values())) == 1, pres


@pytest.mark.parametrize("scale", SCALES)
def test_aud03_closed_the_polarization_fields_are_shown_by_scopes_2_and_5_with_the_scope_2_presentation(scale):
    """AUD-03 closed (B1b): the three fields are still shown by BOTH scopes (so the one-presentation test above covers them: not vacuous), and the common presentation is scope 2's
    (lab_compute_a.SHARED_STYLE): toggle buttons for the two choices, the -180 ... 180 deg slider (step 0.5 deg) for the angle - the registry's whole legal range, in degrees."""
    assert set(AUD_03_PATHS) <= set(SHARED_PATHS)
    for p in AUD_03_PATHS:
        by_scope = {scope: s for scope, s in all_controls(scale) if s.path == p}
        assert set(by_scope) == {A.SCOPES[1], "B5"}, sorted(by_scope)
        s5 = by_scope["B5"]
        reg = L.field_registry(L.default_state(scale))[p]
        if reg.choices:
            assert (s5.kind, s5.widget, tuple(s5.choices)) == ("choice", "toggle_buttons", tuple(reg.choices)), p
        else:
            assert (s5.kind, s5.widget, s5.unit, s5.display_unit, s5.scale) == ("float", "slider", "deg", "deg", 1.0), p
            assert s5.slider == (reg.lo, reg.hi, 0.5) == (-180.0, 180.0, 0.5), s5.slider


@pytest.mark.parametrize("scale,scope,spec", CONTROL_PARAMS)
def test_cost_class_and_update_rule(scale, scope, spec):
    probs, _ = check_cost(make_case(scale, scope, spec))
    assert not probs, probs


# ====================================================================================================== required parameters (researcher brief, audit baseline) -> exposed controls
# The controls that implement the researcher's required parameters of each scope (the FULLY / PARTIALLY_COVERED rows of the coverage table of CONTROL_MATRIX.md). Sources: the audit
# baseline of the campaign-C task and build_lab/C1 IMPLEMENTATION_NOTES section 1. A required control that disappears from its scope is a regression of the coverage.
REQUIRED_CONTROLS = {
    A.SCOPES[0]: ("generator.kind", "generator.f0_hz", "generator.bandwidth_hz", "generator.chirp_s", "generator.idle_s", "generator.k_v_hz_per_v", "generator.v0_v", "generator.phase_model",
                  "generator.phi0_rad", "generator.sfcw_step_hz", "generator.sfcw_n_steps", "generator.sfcw_t_step_s"),
    A.SCOPES[1]: ("tx.a_in_v", "tx.gain_db", "tx.line_loss_db", "tx.antenna_directivity_dbi", "tx.antenna_efficiency", "tx.pattern", "tx.boresight_azimuth_deg", "tx.boresight_elevation_deg",
                  "rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg"),
    A.SCOPES[2]: ("propagation.c_mps", "propagation.delay_model", "targets[t1].range_m"),
    "B4": ("targets[t1].range_m", "targets[t1].motion", "targets[t1].velocity_mps", "targets[t1].osc_amplitude_m", "targets[t1].osc_frequency_hz", "targets[t1].osc_phase_rad",
           "targets[t1].reflection_mag", "targets[t1].rcs_m2", "targets[t1].azimuth_deg", "targets[t1].elevation_deg", "targets[t1].enabled"),
    "B5": ("rx.gain_dbi", "rx.lna_gain_db", "rx.cable_loss_db", "rx.noise_enabled", "rx.lna_noise_figure_db", "rx.pattern", "rx.boresight_azimuth_deg", "rx.boresight_elevation_deg",
           "rx.polarization_model", "rx.pol_tx_state", "rx.pol_rx_state", "rx.pol_factor"),
    "B6": ("mixer.architecture", "mixer.model", "mixer.lo_amplitude_v", "mixer.iq_gain_error", "mixer.iq_phase_error_rad", "mixer.leakage_enabled", "mixer.leak_mechanism",
           "mixer.leak_amplitude_v", "mixer.leak_phase_rad", "mixer.leak_delay_s", "mixer.feedthrough_enabled", "mixer.feed_voltage_ratio"),
    "S7": ("if_chain.enabled", "if_chain.lpf_family", "if_chain.lpf_order", "if_chain.lpf_fc_hz", "if_chain.hpf_enabled", "if_chain.hpf_fc_hz", "if_chain.gain_v", "if_chain.post_sections"),
    "S8": ("adc.enabled", "adc.n_bits", "adc.v_ref_v", "adc.input_range", "record.fs_hz", "adc.jitter_sigma_s", "adc.dither_amplitude_lsb"),
    "S9": ("dsp.route", "dsp.window", "dsp.n_fft", "dsp.keep_start_s", "dsp.keep_stop_s", "record.fs_hz", "record.n_samples"),
}


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("scope", SCOPES)
def test_required_controls_are_exposed_in_their_scope(scope, scale):
    have = {s.path for sc, s in all_controls(scale) if sc == scope}
    missing = [p for p in REQUIRED_CONTROLS[scope] if p not in have]
    assert not missing, missing


def test_the_required_convenience_controls_exist():
    """Scope 8: the one-click 10-bit 5 V / 1.1 V examples and the I / Q channel option; scope 9: the three acquisition editors."""
    assert {(v["n_bits"], v["v_ref_v"]) for v in K.ADC_EXAMPLES.values()} == {(10, 5.0), (10, 1.1)}
    assert set(K.ACQUISITION_EDITORS) == {"samples_per_chirp", "n_chirps", "duration_s"}
    ch = [s for s in K.view_controls("S8") if s.path == "view.s8_channel"]
    assert ch and set(ch[0].choices) >= {"both", "I", "Q"}


# ====================================================================================================== view-only controls (scopes 7-9)
VIEW_PARAMS = [pytest.param(sc, s, id=f"{sc}-{s.path}") for sc in ("S7", "S8", "S9") for s in K.view_controls(sc)]


@pytest.mark.parametrize("scope,spec", VIEW_PARAMS)
def test_view_control_is_display_only(scope, spec):
    name = spec.path.split(".", 1)[1]
    d0 = K.ViewOptions()
    assert spec.path.startswith("view.") and hasattr(d0, name)
    assert spec.display_only and spec.local and spec.meta
    assert spec.invalidates_integrated == () and spec.invalidates_isolated == ()
    assert spec.default == getattr(d0, name)
    assert spec.path not in L.field_registry(L.default_state())                       # never a LabState field: it cannot enter a block hash


# ====================================================================================================== (e) convenience editors
def _flat_state_diff(a, b) -> set:
    fa, fb = L.to_flat(a), L.to_flat(b)
    return {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}


def _dec(x) -> Fraction:
    return Fraction(repr(float(x)))          # the DECIMAL the user typed (float repr round-trips): an exact rational oracle, independent of the lab's float arithmetic


@pytest.mark.parametrize("scale", SCALES)
def test_acquisition_editor_samples_per_chirp_writes_fs_only(scale):
    st = L.default_state(scale)
    tc = _dec(st.generator.chirp_s)
    m = int(round(float(_dec(st.record.fs_hz) * tc))) + 10                             # a whole N_c away from the current one
    new = K.apply_acquisition(st, "samples_per_chirp", float(m))                       # a numeric text box returns a float with an integral value
    assert _flat_state_diff(st, new) == {"record.fs_hz"}
    assert Fraction(new.record.fs_hz) == pytest.approx(Fraction(m) / tc, rel=2.0 ** -52)   # one division (DERIVED: <= 1/2 ulp)
    assert new.record.n_samples == st.record.n_samples
    # the engine sees exactly the written field
    assert leaf_diff(engine_config(st)[0], engine_config(new)[0]) == (".fs_hz",)


@pytest.mark.parametrize("scale", SCALES)
def test_acquisition_editor_n_chirps_writes_n_samples_only(scale):
    st = L.default_state(scale)
    g = st.generator
    t_cp = _dec(g.chirp_s) + (_dec(g.idle_s) if g.kind == "sawtooth" else 0)            # chirp period of a sawtooth: Tc + idle
    k = 10
    n = Fraction(k) * _dec(st.record.fs_hz) * t_cp
    assert n.denominator == 1, "the oracle case must be a whole number of samples"
    new = K.apply_acquisition(st, "n_chirps", float(k))
    assert _flat_state_diff(st, new) == {"record.n_samples"}
    assert new.record.n_samples == int(n)
    assert leaf_diff(engine_config(st)[0], engine_config(new)[0]) == (".n_samples",)


@pytest.mark.parametrize("scale", SCALES)
def test_acquisition_editor_duration_writes_n_samples_only(scale):
    st = L.default_state(scale)
    d = 0.5
    n = _dec(d) * _dec(st.record.fs_hz)
    assert n.denominator == 1
    new = K.apply_acquisition(st, "duration_s", d)
    assert _flat_state_diff(st, new) == {"record.n_samples"} and new.record.n_samples == int(n)


@pytest.mark.parametrize("scale", SCALES)
def test_acquisition_editor_refusals_are_named_and_write_nothing(scale):
    st = L.default_state(scale)
    with pytest.raises(LabRefusal) as e:
        K.apply_acquisition(st, "samples_per_chirp", 40.5)
    assert e.value.parameter == "samples_per_chirp"
    with pytest.raises(LabRefusal) as e:
        K.apply_acquisition(st, "duration_s", 1.0 / 3.0 / st.record.fs_hz * 1.5)         # 0.5 sample: not whole
    assert e.value.parameter == "duration_s"
    cw = L.set_field(st, "generator.kind", "cw")
    for ed in ("samples_per_chirp", "n_chirps"):
        with pytest.raises(LabRefusal) as e:
            K.apply_acquisition(cw, ed, 10.0)
        assert e.value.parameter == "generator.kind"
    v = K.acquisition_editor_values(st)                                                 # values DERIVED from the authoritative fields (display)
    assert v["duration_s"][0] == st.record.n_samples / st.record.fs_hz


ADC_ORACLE = {"10 bit, 5 V reference, unipolar": (10, 5.0, "unipolar", 2.5), "10 bit, 1.1 V reference, unipolar": (10, 1.1, "unipolar", 0.55)}


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("name", sorted(ADC_ORACLE))
@pytest.mark.parametrize("scale", SCALES)
def test_adc_example_writes_the_authoritative_adc_fields_only(scale, name, bias):
    assert set(K.ADC_EXAMPLES) == set(ADC_ORACLE)
    st = L.set_field(L.default_state(scale), "adc.enabled", False)                       # the example also re-enables the converter
    new = K.apply_adc_example(st, name, bias=bias)
    nb, vref, rng, off = ADC_ORACLE[name]
    assert _flat_state_diff(st, new) <= {"adc.enabled", "adc.n_bits", "adc.v_ref_v", "adc.input_range", "adc.offset_v"}
    assert (new.adc.enabled, new.adc.n_bits, new.adc.v_ref_v, new.adc.input_range) == (True, nb, vref, rng)
    assert new.adc.offset_v == (off if bias else 0.0)
    spec = C.build_adc_spec(new)                                                          # the engine object the fields reach
    assert (spec.config.n_bits, spec.config.v_ref_v, spec.config.input_range) == (nb, vref, rng)
    if bias:
        assert spec.impairments_i.gain_offset.offset_v == off


@pytest.mark.parametrize("path", ["generator.k_v_hz_per_v", "generator.v0_v"])
@pytest.mark.parametrize("scale", SCALES)
def test_vco_law_moves_the_carrier_only_by_rounding(scale, path):
    """The ORACLE allows K_v / V0 to move the declared kept-window carrier of the DSP step: the engine evaluates f(t) = f0 + K_v (V(t) - V0) with V(t) - V0 = (B / K_v) t / Tc,
    which is mathematically independent of K_v and V0. The allowance is legitimate only if the change is rounding: |delta f| <= 8 eps f (DERIVED: a product, a quotient, two sums,
    each <= u = eps / 2, doubled)."""
    st = L.default_state(scale)
    new = L.set_field(st, path, st.generator.k_v_hz_per_v * 1.25 if path.endswith("k_v_hz_per_v") else 0.5)
    f_a = C.build_dsp_steps(st)[0].params["carrier_hz_at_window_centre"]
    f_b = C.build_dsp_steps(new)[0].params["carrier_hz_at_window_centre"]
    assert abs(f_b - f_a) <= 8.0 * np.finfo(float).eps * abs(f_a)


@pytest.mark.parametrize("scale", SCALES)
def test_the_initial_state_edit_moves_the_period_only_by_activating_it(scale):
    """The ORACLE allows if_chain.initial_state to move `.if_spec.period_s` (B1a closed RV-AUD-01: lab_chain hands the engine the period only when initial_state == 'periodic', the lab_core
    'when' of the field). The allowance is legitimate only as that ACTIVATION: in the audit case ('rest' -> 'periodic', CONTEXT period = T_rep) exactly the two leaves move, from (rest,
    None) to (periodic, the state's period, exact), and going back to 'rest' hands the engine None again while the period stays in the state, INACTIVE."""
    spec = next(s for sc, s in all_controls(scale) if sc == "S7" and s.path == "if_chain.initial_state")
    case = make_case(scale, "S7", spec)
    period = case.base.if_chain.period_s
    assert case.base.if_chain.initial_state == "rest" and case.value == "periodic" and period == float(case.base.generator.t_rep_s)
    assert case.diff == (".if_spec.initial_state", ".if_spec.period_s")
    before, after = engine_config(case.base)[0], engine_config(case.new)[0]
    assert (before[".if_spec.period_s"], after[".if_spec.period_s"]) == (repr(None), float(period).hex())
    back = L.set_field(case.new, "if_chain.initial_state", "rest")
    assert back.if_chain.period_s == period and not U._is_active(back, "if_chain.period_s")[0]
    assert engine_config(back) == engine_config(case.base)


# AUD-02 (MINOR) CLOSED by B1b: the scope-8 V_ref twin rail was 0.1 ... 10 V and did not hold the 12.5 mV / 25 mV V_ref of the eight CW lab-class reference presets; B1b set it to
# 0.01 ... 10 V (the decade below the smallest preset value, the decade above the 5 V example; derivation pinned by tests/test_lab_b1b_rails.py).
# AUD-01 (MINOR) CLOSED by B1a + B2p: the scaled scene's TX aperture rail is 1 ... 12 wavelengths (1 m) and the inactive TX aperture was 0.22 m (< 1 wavelength); B1a gave the scaled
# DEFAULT scene and B2p every scaled PRESET the scaled rule lab_core.scaled_aperture_defaults_m('tx') = 2 m (2 wavelengths, an inactive field: no hash, no engine object).
# The two strict-xfail markers were removed by B2t (build_lab/B2t/IMPLEMENTATION_NOTES.md section 1).
# K1 (researcher decision G-02, 2026-12-01): the rule is withdrawn (0.22 m again); AUD-01 is RE-OPENED as a documented, exactly pinned consequence (K1_OFF_RAIL_INACTIVE below).


@pytest.mark.parametrize("path", ["adc.n_bits", "adc.v_ref_v"])
def test_scope8_slider_twins_hold_every_preset_value_on_their_rail(path):
    """The C2c SliderTwin rails (lab_view_c.S8_SLIDERS): n_bits 1 ... 16, V_ref 0.01 ... 10 V (B1b), f_s two decades around the value at construction (always holds it)."""
    assert VC.S8_SLIDERS["record.fs_hz"] == ("log", None)
    lo, hi = VC.S8_SLIDERS[path][1]
    off = [(st.name, L.get_field(st, path)) for scale in SCALES for st in scale_states(scale) if not lo <= L.get_field(st, path) <= hi]
    assert not off, off


# K1 (researcher decision G-02, 2026-12-01): AUD-01 is RE-OPENED as a documented consequence of the decision. The scaled TX default is the historical 0.22 m again
# (lab_core.SCALED_APERTURE_SIDES == ()), below one scaled wavelength and therefore below the scope-2 aperture rail (1 ... 12 wavelengths, the legal apertures); the field is
# INACTIVE (pattern 'none'), choosing a pattern is REFUSED by name (L-PATTERN-APERTURE) and the lab_ui slider widens its minimum to show the value (never clamps it). EXACTLY these
# three scope-2 fields of the scaled scale are off the rail; any other off-rail inactive value still fails.
K1_OFF_RAIL_INACTIVE = {SCALES[0]: [], SCALES[1]: sorted((A.SCOPES[1], fkey(p)) for p in A.TX_APERTURE_PATHS)}


@pytest.mark.parametrize("scale", SCALES)
def test_inactive_preset_values_lie_on_the_slider_rails(scale):
    """(a) for INACTIVE fields: a slider still shows the preset value. Collected by check_spec (the active values are asserted in test_spec_matches_registry). K1: except the three
    documented scaled TX aperture fields (K1_OFF_RAIL_INACTIVE, exact set; their values are pinned by test_aud01_reopened_by_k1_...)."""
    off = sorted({(scope, fkey(p)) for scope, s in all_controls(scale) for _n, p in off_rail_inactive_values(scale, scope, s)})
    assert off == K1_OFF_RAIL_INACTIVE[scale], off


def test_aud01_reopened_by_k1_every_scaled_state_holds_the_historical_tx_aperture_inactive_below_the_rail():
    """AUD-01 (closed by B2p, RE-OPENED by K1 / G-02): the INACTIVE TX aperture of the scaled default scene and of every scaled preset is the historical 0.22 m (the field
    default, the pre-B2p value), below one scene wavelength (antenna_pattern.MIN_APERTURE_WAVELENGTHS, so a pattern chosen there is REFUSED by name) and below the presented scope-2
    rail, whose ends stay 1 ... 12 wavelengths; the real widget shows 0.22 m by widening its minimum (lab_ui: 'the rail widens, never clamps'). Non-vacuous: 28 states x 3 fields,
    each INACTIVE (the cases the inactive-value test above collects through check_spec)."""
    from fmcwsim import antenna_pattern as AP
    states = scale_states(SCALES[1])
    assert len(states) == 28 and all(st.tx.pattern == "none" for st in states) and L.SCALED_APERTURE_SIDES == ()
    n = 0
    for st in states:
        lam = float(C.pattern_wavelength_m(st))
        pres = {s.path: s for s in presented_controls(A.SCOPES[1], st)}
        for p in A.TX_APERTURE_PATHS:
            v = L.get_field(st, p)
            assert v == 0.22 < AP.MIN_APERTURE_WAVELENGTHS * lam == 1.0, (st.name, p, v, lam)
            assert not U._is_active(st, p)[0]
            s = pres[p]
            assert s.widget == "slider" and v < s.slider[0] * s.scale and s.slider[1] * s.scale == pytest.approx(12.0 * lam, rel=1e-12), (st.name, p, v, s.slider, s.scale)
            w = U._make_widget(s, v)[0]
            try:
                assert w.min == pytest.approx(v / s.scale, rel=1e-12) and w.value == pytest.approx(v / s.scale, rel=1e-12) and w.max == pytest.approx(s.slider[1], rel=1e-12)
            finally:
                w.close()
            n += 1
    assert n == 84



# ====================================================================================================== AUD-04 pinned (fix pass 1, RV-AUD-04)
@pytest.mark.parametrize("scale", SCALES)
def test_aud04_a_chirp_route_on_a_cw_generator_is_refused_by_name_before_the_engine(scale):
    """AUD-04 (NOTE, owner lab_chain / C1): lab_chain.build_scenario raises an unnamed AttributeError for a chirp DSP route on a CW waveform; the product never reaches it because
    lab_core.validate refuses the combination BY NAME first (L-ROUTE-WAVEFORM, block B9, parameter dsp.route), and lab_chain.run_chain reports B9 REFUSED with parameter dsp.route while
    B1 ... B8 are not refused (run on the scaled scene, whose B3 ... B8 cost class is 'auto'; on the lab-class scene B3 needs the Run button, so only the validation is asserted)."""
    st = L.set_field(L.default_state(scale), "generator.kind", "cw")
    assert st.dsp.route == "fmcw_displacement"
    refused = [(f.id, str(f.parameter), f.block) for f in L.validate(st).findings if f.status == "REFUSED"]
    assert ("L-ROUTE-WAVEFORM", "dsp.route", "B9") in refused, refused
    if scale == "scaled_educational":
        run = C.run_chain(st, "B9")
        assert run.blocks["B9"].status == "REFUSED" and [r.parameter for r in run.blocks["B9"].reasons] == ["dsp.route"]
        assert all(run.blocks[b].status != "REFUSED" for b in L.BLOCKS[:-1])
