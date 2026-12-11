"""PB3 -- result-object pattern, public API stability, applicability routing, the estimator rule at the source level. SYNTHETIC."""
import ast
import dataclasses
import inspect
import math
import pathlib

import numpy as np
import pytest

import test_ext_b3_common as K
import test_ext_b3_scaled as S
from fmcwsim import dsp_motion as M
from fmcwsim import dsp_sfcw_motion as SM

KIND_VOCABULARY = {"deterministic_value", "bound", "estimate", "indicator", "parameter", "coordinate", "representation", "realization", "model_prediction"}


@pytest.fixture(scope="module")
def result():
    return S.scaled_result()[1]


def test_public_api_signatures_are_stable():
    sig = lambda f: list(inspect.signature(getattr(SM, f)).parameters)                  # noqa: E731
    assert sig("displacement_from_sfcw") == ["record", "plan", "window", "n_fft", "bin_index", "range_m", "search_range_m", "idle_s", "centroid", "time_correction", "dc", "dc_method",
                                              "min_arc_rad", "min_radius_over_noise", "strict_dc", "on_ambiguous", "min_margin_fraction", "declared_max_speed_mps", "noise_variance_v2"]
    assert sig("analyze_sfcw_oscillation") == ["result", "f_bracket_hz", "n_params", "noise_std_m", "window", "n_fft", "t_ref_s"]
    assert sig("effective_wavelength_sfcw") == ["plan", "window", "weight_centroid"]
    assert sig("weight_centroid_step") == ["window", "n_steps", "step_amplitudes"]
    assert sig("bin_phase_law_rad") == ["plan", "range_m", "bin_index", "n_fft", "window"]
    assert set(SM.__all__) == {"SfcwMotionRefusal", "SfcwDisplacementResult", "SfcwOscillation", "displacement_from_sfcw", "analyze_sfcw_oscillation", "effective_wavelength_sfcw",
                               "weight_centroid_step", "bin_phase_law_rad"}
    assert issubclass(SM.SfcwMotionRefusal, ValueError) and SM.SfcwMotionRefusal("p", "m").parameter == "p"
    # dsp_motion: backward compatible (the pinned prefix of E8c, taper_correction the LAST keyword, the new indicator fields trailing and defaulted)
    p = list(inspect.signature(M.displacement_from_fmcw).parameters)
    assert p[:9] == ["source", "t_rep_s", "t_keep_start_s", "t_keep_stop_s", "slope_hz_per_s", "wavelength_m", "carrier_hz_at_window_centre", "ramp", "bin_index"] and p[-1] == "taper_correction"
    assert inspect.signature(M.displacement_from_fmcw).parameters["taper_correction"].default is False
    fi = {f.name: f for f in dataclasses.fields(M.FmcwIndicators)}
    for name in ("taper_applied", "taper_centroid_shift_s", "taper_carrier_shift_rel", "taper_amplitude_ratio"):
        assert name in fi and fi[name].default is not dataclasses.MISSING
    assert list(fi)[-5:-4] == ["time_correction_offbin_loss_max"]


def test_result_objects_follow_the_project_pattern(result):
    r = result
    assert dataclasses.is_dataclass(r) and r.label == "SYNTHETIC" and r.scope and r.validity_note
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.bin_index = 0
    for name in ("t_s", "z_bin_v", "mean_magnitude_profile_v", "sweep_numbers"):
        arr = getattr(r, name)
        assert isinstance(arr, np.ndarray) and not arr.flags.writeable, name
        with pytest.raises(ValueError):
            arr[0] = arr[0]
    assert set(r.kinds.values()) <= KIND_VOCABULARY and set(SM.KINDS.values()) <= KIND_VOCABULARY
    for key in ("z_bin_v", "t_s", "wavelength_m", "bin_range_m"):
        assert key in r.units and key in r.kinds
    for key in ("sign", "wavelength", "time", "reference", "echo", "sweeps"):
        assert key in r.conventions
    for key in ("unwrap", "single_bin_target", "stationary_sweep", "quasi_static", "taper", "noise"):
        assert key in r.hypotheses
    assert isinstance(r.conditions, tuple) and len(r.conditions) >= 6 and isinstance(r.warnings, tuple)
    assert r.input_certified is False and r.input_status.reasons_not_certified          # carried from the SOURCE record, never promoted
    osc = SM.analyze_sfcw_oscillation(r, f_bracket_hz=(1.0, 3.0))
    assert osc.label == "SYNTHETIC" and osc.scope and osc.fit.label == "SYNTHETIC" and osc.spectrum.label == "SYNTHETIC" and osc.uncertainty.label == "SYNTHETIC"
    with pytest.raises(dataclasses.FrozenInstanceError):
        osc.fit = None
    # the reused dsp_motion objects are the ones of E8c (nothing re-implemented): same classes
    assert isinstance(osc.fit, M.OscillationFit) and isinstance(osc.spectrum, M.MotionSpectrum) and isinstance(osc.uncertainty, M.MotionUncertainty)
    assert isinstance(osc.conditions, M.ObservationConditions) and isinstance(r.displacement, M.DisplacementResult)


def test_module_docstring_and_function_docstrings_distinguish_the_statements():
    doc = SM.__doc__
    for key in ("exact relation", "model approximation", "numerical discretization", "educational simplification", "CRITICAL ESTIMATOR RULE", "INFERENCE CONDITIONS", "CONFIRMED", "DERIVED",
                "NOT FOUND", "0.2 Hz", "SYNTHETIC", "PEAK-TRACKING", "AMPLITUDE TAPER", "INTRA-SWEEP", "REAL record is REFUSED", "idle", "mu3"):
        assert key in doc, key
    for fn in (SM.displacement_from_sfcw, SM.analyze_sfcw_oscillation, SM.effective_wavelength_sfcw):
        assert fn.__doc__ and len(fn.__doc__) > 250
    assert "AMPLITUDE TAPER" in M.displacement_from_fmcw.__doc__ and "DEMONSTRATED DEFECT" in M.displacement_from_fmcw.__doc__


def test_applicability_routing():
    a = M.applicability("sfcw")                                  # the generic dsp_motion route is unchanged (E8c test pins it), with a pointer to the verified route
    assert a.displacement == "NOT_EVALUATED" and "dsp_sfcw" in a.reason and "sfcw_iq" in a.reason
    b = M.applicability("sfcw_iq")
    assert b.displacement == "SUPPORTED" and any("dsp_sfcw_motion.displacement_from_sfcw" in f for f in b.functions) and "dc='fit' is REFUSED" in b.reason
    c = M.applicability("sfcw_real")
    assert c.displacement == "REFUSED" and "record" in c.reason
    for name in ("cw_iq", "cw_real", "fmcw_sawtooth", "fmcw_triangle"):
        M.applicability(name)
    with pytest.raises(M.MotionRefusal):
        M.applicability("lidar")


def test_the_estimator_module_imports_no_ground_truth_and_no_simulation_module():
    """Source-level estimator rule: dsp_sfcw_motion imports only DSP modules of the package (relative imports), no motion_target / motion_scene / ext_* / stage* / waveform / mixer module,
    never reads an `x_ref_v` attribute and its public estimator takes no argument that could carry the truth."""
    src = pathlib.Path(SM.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    rel = set()
    absolute = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            rel.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            absolute.add(node.module)
        elif isinstance(node, ast.Import):
            absolute.update(a.name for a in node.names)
    assert rel == {"dsp_motion", "dsp_phase", "dsp_record", "dsp_sfcw", "dsp_slowtime", "dsp_tone", "dsp_window"}, rel
    assert absolute <= {"__future__", "dataclasses", "math", "types", "numpy"}, absolute
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "x_ref_v" not in attrs                                  # the ADC reference is never read (it is only dropped, as a keyword, from the per-sweep records)
    params = inspect.signature(SM.displacement_from_sfcw).parameters
    for p in params:
        assert not any(w in p.lower() for w in ("truth", "true", "trajectory", "scene", "velocity", "displacement")), p

def test_effective_wavelength_helper_matches_the_result_wavelength(result):
    p = S.plan()
    assert SM.effective_wavelength_sfcw(p, "hann") == pytest.approx(p.c_mps / (p.f0_hz + 4.0 * p.df_hz), rel=1e-14)
    assert math.isclose(SM.effective_wavelength_sfcw(p, "hann", weight_centroid=result.weight_centroid_step), result.wavelength_m, rel_tol=1e-14)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.effective_wavelength_sfcw("plan")
    assert e.value.parameter == "plan"
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.bin_phase_law_rad("plan", 1.0, 1, 8)
    assert e.value.parameter == "plan"


