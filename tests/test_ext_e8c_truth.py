"""Extension E8c: fmcwsim/dsp_motion.py - the CRITICAL ESTIMATOR RULE (digitalized signals only), result-object conventions and API stability. SYNTHETIC.

The estimate must be BIT-IDENTICAL when the ground-truth object is altered, deleted or never created, and when the pre-quantization reference carried by a record (x_ref_v) is
altered; the module must not import a ground-truth module; ground-truth objects are refused by name; the results hold no simulation-side object.
"""
import dataclasses
import inspect
import re
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

import test_ext_e8c_common as C
from fmcwsim import adc
from fmcwsim import dsp_motion as M
from fmcwsim import dsp_record as R
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt

ROOT = Path(__file__).resolve().parents[1]
LAM = C.LAM_LAB
FS = 10.0
N = 300


def snap(o):
    """A comparable, BYTE-exact snapshot of a (nested) result object."""
    if isinstance(o, np.ndarray):
        return ("nd", o.dtype.str, o.shape, o.tobytes())
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return (type(o).__name__, tuple((f.name, snap(getattr(o, f.name))) for f in dataclasses.fields(o)))
    if isinstance(o, (dict, MappingProxyType)):
        return tuple((k, snap(v)) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return tuple(snap(v) for v in o)
    if isinstance(o, (float, complex, np.floating)):
        return ("num", repr(float(o) if not isinstance(o, complex) else o))
    return o


def pipeline(rec):
    res = M.displacement_from_cw_iq(rec, wavelength_m=LAM, dc="none", noise_variance_v2=1e-8)
    fit = M.fit_oscillation(res, f_bracket_hz=(0.15, 0.28))
    sp = M.motion_spectrum(res)
    sb = M.sideband_fit(rec, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28), noise_variance_v2=1e-8)
    return res, fit, sp, sb


def lab_scene():
    case = mt.laboratory_oscillation_case(amplitude_m=0.02, phase_rad=0.7)
    cfg = ms.laboratory_scene_config(case)
    t = np.arange(N) / FS
    z = np.asarray(ms.simulate(cfg, t).stage3.phasor)
    return R.from_arrays(z, FS, 0.0), cfg, t, case


def test_estimates_are_bit_identical_when_the_ground_truth_is_created_altered_or_deleted():
    rec, cfg, t, case = lab_scene()
    est1 = pipeline(rec)                                                  # BEFORE any truth object exists
    gt = ms.ground_truth(cfg, t)                                          # evaluation side, created after the estimate
    cmp1 = M.compare_displacement(est1[0], np.asarray(gt.displacement_m)[0])
    assert cmp1.max_abs_m < 5e-4                                          # the evaluation works (the quasi-static delay is the small remainder), and is a separate object
    snap1 = snap(est1)
    altered = dataclasses.replace(gt, displacement_m=np.zeros_like(gt.displacement_m), position_m=np.full_like(gt.position_m, 99.0),
                                  radial_velocity_mps=np.full_like(gt.radial_velocity_mps, -7.0))
    est2 = pipeline(rec)                                                  # with the (altered) truth alive in the same process
    assert snap(est2) == snap1 and altered.displacement_m.max() == 0.0
    del gt, altered, cmp1
    est3 = pipeline(rec)                                                  # truth deleted
    assert snap(est3) == snap1
    # the evaluation helper does not modify the estimate it receives
    gt2 = ms.ground_truth(cfg, t)
    before = snap(est3[0])
    M.compare_displacement(est3[0], np.asarray(gt2.displacement_m)[0])
    assert snap(est3[0]) == before


def test_estimates_do_not_depend_on_the_pre_quantization_reference_carried_by_the_record():
    cfgq = adc.ADCConfig(10, 1.0)
    tt = np.arange(N) / FS
    z = C.iq_from_displacement(C.osc(tt, 20.0e-3, 0.2, 0.7), LAM, amp=0.7, psi0=0.3)
    rec = R.from_adc_output((adc.quantize(z.real, cfgq), adc.quantize(z.imag, cfgq)), FS, 0.0, analog_noise_sigma_v=1e-3)
    assert set(rec.x_ref_v) == {"i", "q"} and np.max(np.abs(rec.x_ref_v["i"] - rec.samples.real)) > 0.0      # the reference exists and differs from the levels
    base = pipeline(rec)
    for variant in (MappingProxyType({}), MappingProxyType({k: np.zeros_like(v) for k, v in rec.x_ref_v.items()}),
                    MappingProxyType({k: np.asarray(v) + 1.0 for k, v in rec.x_ref_v.items()})):
        rec2 = dataclasses.replace(rec, x_ref_v=variant)
        assert snap(pipeline(rec2)) == snap(base)
    rec3 = dataclasses.replace(rec, provenance=MappingProxyType({"source": "altered"}))                       # provenance text is not an estimator input either
    assert snap(pipeline(rec3)[1:3]) == snap(base[1:3])


def test_the_module_imports_no_ground_truth_module_and_only_the_allowed_dsp_modules():
    src = (ROOT / "fmcwsim" / "dsp_motion.py").read_text(encoding="utf-8")
    imports = set(re.findall(r"^from \. import (\w+) as", src, flags=re.M)) | set(re.findall(r"^from \.(\w+) import", src, flags=re.M))
    assert imports == {"dsp_phase", "dsp_radar", "dsp_range", "dsp_record", "dsp_slowtime", "dsp_spectrum", "dsp_tf", "dsp_tone", "dsp_window"}
    code = ("import sys; sys.path.insert(0, %r); from fmcwsim import dsp_motion; "
            "bad = [m for m in sys.modules if m in ('fmcwsim.motion_target', 'fmcwsim.motion_scene', 'fmcwsim.edusim')]; "
            "print('LOADED', bad)") % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120).stdout
    assert "LOADED []" in out, out
    assert "ground truth" in src.lower() and "FORMALLY" + " ACCEPTED" not in src


def test_ground_truth_objects_are_refused_by_name_by_every_public_estimator():
    rec, cfg, t, case = lab_scene()
    gt = ms.ground_truth(cfg, t)
    objs = (gt, cfg, case, case.spec, case.spec.trajectory, ms.simulate(cfg, t[:5]))
    for obj in objs:
        with pytest.raises(M.MotionRefusal):
            M.displacement_from_cw_iq(obj, wavelength_m=LAM, dc="none")
        with pytest.raises(M.MotionRefusal):
            M.fit_oscillation(obj)
        with pytest.raises(M.MotionRefusal):
            M.motion_spectrum(obj)
        with pytest.raises(M.MotionRefusal):
            M.sideband_fit(obj, wavelength_m=LAM, f_bracket_hz=(0.15, 0.28))
        with pytest.raises(M.MotionRefusal):
            M.displacement_from_slow_time(obj, wavelength_m=LAM)
        with pytest.raises(M.MotionRefusal):
            M.displacement_from_fmcw(obj, t_rep_s=0.01, t_keep_start_s=0.0, t_keep_stop_s=0.005, slope_hz_per_s=1e5, wavelength_m=LAM)
    for obj in (gt, case.spec.trajectory):
        with pytest.raises(M.MotionRefusal) as ei:
            M.fit_oscillation(obj)
        assert ei.value.parameter == "displacement" and "ground-truth" in str(ei.value)
    # a numeric parameter that is a truth object is refused by the numeric check (never read)
    with pytest.raises(M.MotionRefusal) as e2:
        M.displacement_from_cw_iq(rec, wavelength_m=gt, dc="none")
    assert e2.value.parameter == "wavelength_m"


def test_results_contain_no_simulation_side_object_checked_with_the_e3b_guard():
    rec, cfg, t, case = lab_scene()
    res, fit, sp, sb = pipeline(rec)
    ms.reject_ground_truth(res, fit, sp, sb, depth=6)                     # the E3b guard: raises if any result embeds a trajectory / scene / GroundTruth
    with pytest.raises(ms.MotionSceneRefusal):
        ms.reject_ground_truth(res, case.spec.trajectory)                 # the guard itself is live


def test_result_objects_follow_the_project_pattern():
    rec, cfg, t, case = lab_scene()
    res, fit, sp, sb = pipeline(rec)
    u = fit.uncertainty
    allowed_kinds = {"deterministic_value", "bound", "estimate", "indicator", "parameter", "coordinate", "representation", "realization", "model_prediction"}
    for o in (res, fit, sp, sb, u):
        assert o.label == "SYNTHETIC" and dataclasses.is_dataclass(o)
        with pytest.raises(dataclasses.FrozenInstanceError):
            o.label = "x"
        assert set(o.kinds.values()) <= allowed_kinds and isinstance(o.units, MappingProxyType)
    for o in (res, fit, sp, sb):
        assert o.validity_note and o.scope and set(o.conventions) >= {"sign", "reference", "oscillation", "jacobi_anger", "time", "fmcw_wavelength", "spectrum"}
        for f in dataclasses.fields(o):
            v = getattr(o, f.name)
            if isinstance(v, np.ndarray):
                assert not v.flags.writeable, f.name
    for o in (res, fit, sb):
        assert set(o.hypotheses) >= {"unwrap", "static_component", "quasi_static", "noise", "crb", "fmcw"}
    assert "no hardware claim" in res.scope and "displacement" in res.scope
    assert res.units["displacement_m"].startswith("m") and res.kinds["displacement_m"] == "estimate" and res.kinds["magnitude_v"] == "deterministic_value"
    with pytest.raises(ValueError):
        res.displacement_m[0] = 1.0
    with pytest.raises(ValueError):
        fit.residual_m[0] = 1.0
    with pytest.raises(ValueError):
        sp.amplitude_m[0] = 1.0
    with pytest.raises(ValueError):
        sb.line_complex[0] = 1.0
    assert res.input_certified is False and res.input_status is rec.input_status          # carried, never promoted
    r = res.displacement_record()
    assert isinstance(r, R.SampledRecord) and not r.is_iq and r.fs == FS and r.N == N and r.t0 == 0.0 and not r.input_certified


def test_public_api_signatures_are_stable():
    sig = lambda f: str(inspect.signature(getattr(M, f)))                  # noqa: E731
    assert sig("displacement_from_cw_iq").startswith("(record, *, wavelength_m, dc='fit', dc_method='circle_geometric'")
    assert list(inspect.signature(M.displacement_from_cw_iq).parameters) == ["record", "wavelength_m", "dc", "dc_method", "min_arc_rad", "min_radius_over_noise", "strict_dc",
                                                                           "on_ambiguous", "min_margin_fraction", "declared_max_speed_mps", "noise_variance_v2"]
    assert list(inspect.signature(M.displacement_from_slow_time).parameters) == ["series", "wavelength_m", "time_s", "dc", "dc_method", "min_arc_rad", "min_radius_over_noise",
                                                                               "strict_dc", "on_ambiguous", "min_margin_fraction", "declared_max_speed_mps", "noise_variance_v2"]
    assert list(inspect.signature(M.displacement_from_fmcw).parameters)[:9] == ["source", "t_rep_s", "t_keep_start_s", "t_keep_stop_s", "slope_hz_per_s", "wavelength_m",
                                                                              "carrier_hz_at_window_centre", "ramp", "bin_index"]
    assert list(inspect.signature(M.fit_oscillation).parameters) == ["displacement", "n_params", "f_bracket_hz", "t_ref_s", "noise_std_m"]
    assert list(inspect.signature(M.motion_spectrum).parameters) == ["displacement", "window", "n_fft", "interpolation", "n_harmonics"]
    assert list(inspect.signature(M.sideband_fit).parameters) == ["record", "wavelength_m", "f_bracket_hz", "max_order", "noise_variance_v2", "use_carrier", "t_ref_s"]
    assert list(inspect.signature(M.motion_uncertainty).parameters) == ["fit", "spectrum"]
    assert list(inspect.signature(M.observation_conditions).parameters) == ["t_obs_s", "dt_s", "f_hz", "wavelength_m", "amplitude_m"]
    assert list(inspect.signature(M.effective_wavelength_fmcw).parameters) == ["carrier_hz_at_window_centre", "slope_hz_per_s", "range_m", "c_mps"]
    assert list(inspect.signature(M.compare_displacement).parameters) == ["result", "truth_displacement_m"]
    assert set(M.__all__) >= {"MotionRefusal", "displacement_from_cw_iq", "displacement_from_fmcw", "displacement_from_slow_time", "fit_oscillation", "motion_spectrum",
                              "sideband_fit", "motion_uncertainty", "observation_conditions", "applicability", "compare_displacement", "effective_wavelength_fmcw"}
    assert issubclass(M.MotionRefusal, ValueError) and M.MotionRefusal("p", "m").parameter == "p"


def test_the_module_docstring_distinguishes_exact_model_numerical_and_educational_statements():
    doc = M.__doc__
    for key in ("exact relation", "model approximation", "numerical discretization", "educational simplification", "CRITICAL ESTIMATOR RULE", "INFERENCE CONDITIONS",
                "CONFIRMED", "DERIVED", "0.2 Hz", "Jacobi-Anger", "SFCW", "NOT_EVALUATED"):
        assert key in doc, key
    for fn in (M.displacement_from_cw_iq, M.displacement_from_fmcw, M.fit_oscillation, M.motion_spectrum, M.sideband_fit, M.motion_uncertainty, M.compare_displacement):
        assert fn.__doc__ and len(fn.__doc__) > 200

