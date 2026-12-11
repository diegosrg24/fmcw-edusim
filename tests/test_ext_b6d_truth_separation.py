"""PB6d (3) -- GROUND-TRUTH SEPARATION (PB2-D8). `ext_mixer.MixerTrajectory` (and `ExtendedMixerResult`, `GroundTruth`, `RunTruth`, the scene configuration) carry simulation-side truth: per-target beat and
Doppler arrays (hence v(t) of every target), per-target complex rows, trajectories. `motion_scene.reject_ground_truth` is SHALLOW (arrays are not inspected, `MixerTrajectory` is not even in its list).
This file PROVES that no ADC stage or estimator of the SUPPORTED chain can receive them, by two independent kinds of evidence:

  (A) DATA-FLOW AUDIT. (A1) signatures: no public estimator / ADC function has a truth-named parameter (the evaluation-only functions are listed and are reachable from no estimator);
      (A2) imports: the estimator / ADC modules import no scene, trajectory, mixer-extension or orchestrator module; (A3) names: none of them references a truth class or a truth field name;
      (A4) the orchestrator: in `ext_chain.run` the estimator path (ADC -> record -> DSP steps) is built from the analog branches, the ADCSpec and the declared grid only; the ground truth is built AFTER
      the last DSP call and is never an argument of one; (A5) a deep object scan of every digitalized object (ADC outputs, record, every DSP result) finds no truth object, no array sharing memory with
      a truth array and no array equal to one (the scan is shown to be non-vacuous by a positive control).
  (B) EXPERIMENT. (B1) type gate: every estimator / ADC entry point is called with the truth objects (MixerTrajectory, ExtendedMixerResult, ExtendedMixerConfig, GroundTruth, RunTruth, MotionSceneResult,
      Scenario, ExtendedRun, objects wrapping them) in EVERY parameter slot: none accepts one (named refusal at the data slot); (B2) the estimates are bit-identical with the truth present and deleted (B2a,
      reproducibility only), with 9 named top-level truth fields of the E5 result replaced at the source before the IF chain / ADC (B2b), with EVERY per-target array at ANY depth of the E5 result
      overwritten IN PLACE there (B2f, > 50 arrays, 4 reference runs), and with `with_truth=False`.
  (PB6d-R1) The audit covers also the estimators behind the routes `range_doppler` (stage8 + the Stage 8 modules), `sfcw_profile` and `iq_identifiability`; the two estimator-side callers of an evaluation
      function are proven by AST to scan hypotheses derived from the estimate / the declared grid only (A1b2, A1b3). (PB6d-R3) The provenance label of a record is descriptive, not enforced (A4c3).

What is NOT claimed (stated). Arrays are values, not types: a user can hand a plain array (e.g. `trajectory.doppler_frequency_hz[0]` or `GroundTruth.displacement_m[0]`) to the PLAIN-ARRAY entry points
(`dsp_record.from_arrays`, `adc_nonideal.convert(array)`, `dsp_motion.fit_oscillation(SampledRecord of displacements)`), exactly as one hands them a measurement of another instrument: no type check can
tell them apart; the record built that way is labelled `source = 'arrays'` (never certified) and is NOT the record of the supported chain, whose provenance is `source = 'adc_output'` (tested). The DECLARED
parameters of a DSP step (range_m, f_bracket_hz, t_ref_s, wavelength_m, plan, ...) are scalars / tuples chosen by the caller (the reference scenarios derive them from the scene configuration: PRIOR
information, not time-resolved truth; tested to contain no array).
"""
import ast
import dataclasses
import gc
import inspect
import math
import re
import types
import weakref
from contextlib import contextmanager
from unittest import mock

import numpy as np
import pytest

from fmcwsim import adc as _adc
from fmcwsim import adc_nonideal as _an
from fmcwsim import dsp_cfar as _cfar
from fmcwsim import dsp_detect as _det
from fmcwsim import dsp_iqcorr as _iqc
from fmcwsim import dsp_motion as _mo
from fmcwsim import dsp_phase as _ph
from fmcwsim import dsp_range as _rg
from fmcwsim import dsp_rdmap as _rdm
from fmcwsim import dsp_record as _rec
from fmcwsim import dsp_sfcw as _sf
from fmcwsim import dsp_sfcw_motion as _sm
from fmcwsim import dsp_slowtime as _st
from fmcwsim import dsp_spectrum as _spec
from fmcwsim import dsp_tone as _tone
from fmcwsim import dsp_tf as _tf
from fmcwsim import ext_chain as _ec
from fmcwsim import ext_mixer as _em
from fmcwsim import ext_reference as _xr
from fmcwsim import motion_scene as _ms
from fmcwsim import motion_target as _mt
from fmcwsim import stage8 as _s8

# PB6d-R1: the estimator modules behind the orchestrator routes `sfcw_profile` (dsp_sfcw), `iq_identifiability` (dsp_iqcorr) and `range_doppler` (stage8 and the Stage 8 modules it uses) are audited too.
ESTIMATOR_MODULES = (_mo, _sm, _tf, _rec, _sf, _iqc, _s8, _st, _rdm, _rg, _ph, _tone, _spec, _cfar, _det)
ADC_MODULES = (_adc, _an)
TRUTH_NAME_RE = re.compile(r"truth|true_|_true|ground|oracle|theor|trajectory|scene|mixer_result", re.I)
# EVALUATION-ONLY functions: take a truth / theory array as a SEPARATE argument AFTER the estimate (docstrings: 'EVALUATION ONLY').
EVALUATION_ONLY = {("dsp_motion", "compare_displacement"): {"truth_displacement_m"}, ("dsp_tf", "compare_beat"): {"theoretical_beat", "theory_time_s"},
                   ("dsp_iqcorr", "residual_image_ratio"): {"true_gain_error", "true_phase_error_rad"}, ("dsp_range", "parabolic_bias_bins"): {"true_offset_bins"},
                   ("dsp_range", "parabolic_estimate_offset_bins"): {"true_offset_bins"}, ("dsp_tone", "mc_efficiency"): {"true_f_hz"}}
FORBIDDEN_IMPORTS = {"ext_mixer", "ext_chain", "ext_reference", "ext_if", "ext_if_swept", "motion_scene", "motion_target", "ext_lab", "if_motion"}
FORBIDDEN_NAMES = {"MixerTrajectory", "ExtendedMixerResult", "ExtendedMixerConfig", "GroundTruth", "RunTruth", "ground_truth", "SinusoidalTrajectory", "StaticTrajectory",
                   "ConstantVelocityTrajectory", "MotionSceneConfig", "MotionSceneResult", "MotionTargetSpec", "beat_frequency_hz", "doppler_frequency_hz",
                   "target_complex_difference_v", "target_difference_v", "radial_velocity_mps", "position_m", "trajectory"}


# ------------------------------------------------------------------------------------------------------------ baselines
@pytest.fixture(scope="module")
def runs():
    out = {}
    for key, kw in (("cw", dict(waveform="cw", architecture="iq", scene="multi", scale="lab")),
                    ("saw", dict(waveform="sawtooth", architecture="iq", scene="multi", scale="scaled")),
                    ("sfcw", dict(waveform="sfcw", architecture="iq", scene="multi", scale="scaled"))):
        rs = _xr.reference_scenario(**kw)
        out[key] = (rs, rs.run())
    return out


def public_functions(mod):
    return [f for n, f in inspect.getmembers(mod, inspect.isfunction) if not n.startswith("_") and f.__module__ == mod.__name__]


def deep_equal(a, b, path="", seen=None):
    """Bitwise deep equality of result objects (arrays incl. NaN positions, floats, dicts, dataclasses, tuples); `provenance` / configs skipped."""
    seen = set() if seen is None else seen
    if (id(a), id(b)) in seen:
        return
    seen.add((id(a), id(b)))
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True), path
    elif isinstance(a, float):
        assert (math.isnan(a) and math.isnan(b)) or a == b, path
    elif isinstance(a, (dict, types.MappingProxyType)):
        assert a.keys() == b.keys(), path
        for k in a:
            deep_equal(a[k], b[k], f"{path}.{k}", seen)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            deep_equal(x, y, f"{path}[{i}]", seen)
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        for f in dataclasses.fields(a):
            if f.name in ("provenance", "config", "scene", "adc", "stage3"):
                continue
            deep_equal(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}", seen)
    elif callable(a) or isinstance(a, (str, int, bool, type(None), complex)):
        assert a == b or callable(a), path
    else:
        assert a == b or repr(a) == repr(b), path


# ------------------------------------------------------------------------------------------------------------ (A1) signatures
def test_A1_no_public_estimator_or_adc_function_has_a_truth_named_parameter():
    seen_eval = {}
    for mod in ESTIMATOR_MODULES + ADC_MODULES:
        for f in public_functions(mod):
            names = [p for p in inspect.signature(f).parameters]
            hits = {n for n in names if TRUTH_NAME_RE.search(n)}
            allowed = EVALUATION_ONLY.get((mod.__name__.split(".")[-1], f.__name__), set())
            assert hits <= allowed, (mod.__name__, f.__name__, sorted(hits - allowed))
            if hits:
                seen_eval[(mod.__name__.split(".")[-1], f.__name__)] = sorted(hits)
            for p in inspect.signature(f).parameters.values():            # annotations: no truth class either
                assert not any(k in str(p.annotation) for k in ("MixerTrajectory", "GroundTruth", "ExtendedMixerResult")), (f.__name__, p.name)
    assert seen_eval == {k: sorted(v) for k, v in EVALUATION_ONLY.items()}        # exactly the declared evaluation-only functions carry a truth / theory parameter


def _calls_in(mod, fname):
    tree = ast.parse(inspect.getsource(mod))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == fname:
            for c in ast.walk(n):
                if isinstance(c, ast.Call):
                    f = c.func
                    out.add(f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else ""))
    return out


# The one estimator-side caller of an evaluation function: `dsp_iqcorr.correct_imbalance` evaluates `residual_image_ratio` on a 3 x 3 grid of HYPOTHESES (te, tp) = (eps + de, phi + dp) built from the
# ESTIMATE's own value and uncertainty bounds (not from a simulation truth). test_A1b2 proves by AST that the 'true' arguments are derived from the estimate object only.
# Likewise `dsp_range.parabolic_bias_bound_bins` scans `parabolic_bias_bins` over the HYPOTHETICAL offsets d in [-h/2, h/2] of the declared grid (a method bound; no measurement and no truth is involved).
HYPOTHESIS_GRID_CALLERS = {("fmcwsim.dsp_iqcorr", "correct_imbalance"): {"residual_image_ratio"}, ("fmcwsim.dsp_range", "parabolic_bias_bound_bins"): {"parabolic_bias_bins"}}


def test_A1b3_the_parabolic_bias_bound_scans_declared_grid_offsets_only():
    fn = ast.parse(inspect.getsource(_rg.parabolic_bias_bound_bins)).body[0]
    assert [a.arg for a in fn.args.args] == ["window"] and not any(TRUTH_NAME_RE.search(a.arg) for a in fn.args.args + fn.args.kwonlyargs)
    call = next(c for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "parabolic_bias_bins")
    assert [getattr(a, "id", None) for a in call.args] == ["window", "d"]
    d_val = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "d")
    assert getattr(d_val.func, "attr", "") == "linspace" and {m.id for m in ast.walk(d_val) if isinstance(m, ast.Name)} <= {"np", "h", "ns"}      # offsets are the declared-grid scan, nothing else


def test_A1b2_the_residual_image_grid_of_correct_imbalance_uses_only_the_estimate():
    tree = ast.parse(inspect.getsource(_iqc.correct_imbalance))
    fn = tree.body[0]
    assert [a.arg for a in fn.args.args][:2] and not any(TRUTH_NAME_RE.search(a.arg) for a in fn.args.args + fn.args.kwonlyargs)
    assigns = {}
    for n in ast.walk(fn):
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            tgt = n.targets[0]
            names = [t.id for t in tgt.elts] if isinstance(tgt, ast.Tuple) else ([tgt.id] if isinstance(tgt, ast.Name) else [])
            for i, nm in enumerate(names):
                val = n.value.elts[i] if isinstance(tgt, ast.Tuple) and isinstance(n.value, ast.Tuple) else n.value
                assigns.setdefault(nm, []).append(val)
    calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "residual_image_ratio"]
    assert len(calls) == 1 and [getattr(a, "id", None) for a in calls[0].args] == ["te", "tp", "e_est", "p_est"]

    def roots(name, seen=()):
        """Leaf names (attributes of `estimate`, loop variables, constants) a local variable is computed from."""
        out = set()
        for val in assigns.get(name, []):
            for m in ast.walk(val):
                if isinstance(m, ast.Attribute) and isinstance(m.value, ast.Name):
                    out.add(f"{m.value.id}.{m.attr}")
                elif isinstance(m, ast.Name) and m.id in assigns and m.id not in seen:
                    out |= roots(m.id, seen + (name,))
                elif isinstance(m, ast.Name) and m.id not in assigns and m.id != name:
                    out.add(m.id)
        return out
    leaves = roots("te") | roots("tp")
    # `de` / `dp` are `for` loop variables over the estimate's bounds; every attribute leaf must be an attribute of `estimate` or of the record `rec` (never a scene / truth object)
    assert {x for x in leaves if "." in x} <= {"estimate.gain_error", "estimate.phase_error_rad"}, leaves
    loops = [n for n in ast.walk(fn) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id in ("de", "dp")]
    for lp in loops:
        names = {f"{m.value.id}.{m.attr}" for m in ast.walk(lp.iter) if isinstance(m, ast.Attribute) and isinstance(m.value, ast.Name)}
        assert names <= {"estimate.gain_error_bound", "estimate.phase_error_bound_rad"}, names
    assert len(loops) == 2


def test_A1b_the_evaluation_only_functions_are_called_by_no_estimator():
    eval_names = {"compare_displacement", "compare_beat", "evaluate", "_truth_displacement", "ground_truth", "residual_image_ratio", "parabolic_bias_bins", "parabolic_estimate_offset_bins",
                  "mc_efficiency"}
    for mod in ESTIMATOR_MODULES + ADC_MODULES:
        tree = ast.parse(inspect.getsource(mod))
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            if fn.name in eval_names:
                continue
            called = {c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "") for c in ast.walk(fn) if isinstance(c, ast.Call)}
            if (mod.__name__, fn.name) in HYPOTHESIS_GRID_CALLERS:
                called -= HYPOTHESIS_GRID_CALLERS[(mod.__name__, fn.name)]
            assert not (called & eval_names), (mod.__name__, fn.name, sorted(called & eval_names))
    # the orchestrator: no route function, no ADC / record helper and not apply_dsp calls an evaluation function either
    for fname in ("apply_dsp", "_adc_stage", "_record_of", "_analog_branches", "_window_record", *[f.__name__ for f in _ec._ROUTE_FUNCTIONS.values()]):
        assert not (_calls_in(_ec, fname) & eval_names), fname


# ------------------------------------------------------------------------------------------------------------ (A2) imports, (A3) names
def _imported(mod):
    tree = ast.parse(inspect.getsource(mod))
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name.split(".")[-1] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            names |= {a.name for a in n.names} | ({n.module.split(".")[-1]} if n.module else set())
    return names


def test_A2_estimator_and_adc_modules_import_no_scene_trajectory_mixer_extension_or_orchestrator():
    for mod in ESTIMATOR_MODULES + ADC_MODULES:
        assert not (_imported(mod) & FORBIDDEN_IMPORTS), (mod.__name__, sorted(_imported(mod) & FORBIDDEN_IMPORTS))


def test_A3_estimator_and_adc_modules_reference_no_truth_class_and_no_truth_field_name():
    for mod in ESTIMATOR_MODULES + ADC_MODULES:
        tree = ast.parse(inspect.getsource(mod))
        used = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Name):
                used.add(n.id)
            elif isinstance(n, ast.Attribute):
                used.add(n.attr)
            elif isinstance(n, ast.arg):
                used.add(n.arg)
            elif isinstance(n, ast.keyword) and n.arg:
                used.add(n.arg)
        hit = used & FORBIDDEN_NAMES
        assert not hit, (mod.__name__, sorted(hit))


# ------------------------------------------------------------------------------------------------------------ (A4) the orchestrator
def _arg_names(call):
    out = set()
    for a in list(call.args) + [k.value for k in call.keywords]:
        for n in ast.walk(a):
            if isinstance(n, ast.Name):
                out.add(n.id)
    return out


def test_A4_in_run_the_estimator_path_never_receives_the_scene_the_echoes_the_mixer_result_or_the_truth():
    src = inspect.getsource(_ec.run)
    tree = ast.parse(src)
    fn = tree.body[0]
    est_calls, truth_lines, dsp_lines = [], [], []
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
            if name in ("apply_dsp", "_adc_stage", "_record_of"):
                est_calls.append((name, n))
                dsp_lines.append(n.lineno)
            if name == "ground_truth":
                truth_lines.append(n.lineno)
    assert {n for n, _ in est_calls} == {"apply_dsp", "_adc_stage", "_record_of"} and truth_lines
    allowed = {"apply_dsp": {"rec", "s"}, "_adc_stage": {"sc", "branches", "t_dense", "guard", "t_nom"}, "_record_of": {"sc", "adc_out", "t_nom"}}
    for name, call in est_calls:
        args = _arg_names(call)
        assert args <= allowed[name], (name, sorted(args - allowed[name]))
        assert not (args & {"echoes", "r5", "truth", "gd", "gn", "scene", "gen", "p", "est", "mixer"}), (name, sorted(args))
    assert min(truth_lines) > max(dsp_lines), "the ground truth must be built AFTER the last ADC / record / DSP call"
    # inside the ADC / record helpers the scenario object is read only for the declared ADC, the architecture flag and the declared grid
    for helper in ("_adc_stage", "_record_of"):
        h = next(n for n in ast.walk(ast.parse(inspect.getsource(getattr(_ec, helper)))) if isinstance(n, ast.FunctionDef))
        attrs = {n.attr for n in ast.walk(h) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "sc"}
        assert attrs <= {"adc", "architecture", "fs_hz", "t0_s"}, (helper, sorted(attrs))
    # `architecture` is the only property of the scenario that touches the scene: it is the bool 'iq' / 'real' of the declared mixer
    assert inspect.getsource(_ec.Scenario.architecture.fget).count("return") == 1 and "self.mixer.architecture" in inspect.getsource(_ec.Scenario.architecture.fget)


def test_A4b_the_dsp_routes_read_only_the_record_and_the_declared_parameters():
    for name, fn in _ec._ROUTE_FUNCTIONS.items():
        tree = ast.parse(inspect.getsource(fn))
        f = tree.body[0]
        params = [a.arg for a in f.args.args]
        assert params == ["rec", "p"], (name, params)
        used = {n.id for n in ast.walk(f) if isinstance(n, ast.Name)}
        assert not (used & {"scene", "echoes", "mixer", "truth", "run", "sc", "scenario"}), (name, sorted(used & {"scene", "echoes", "mixer", "truth", "run", "sc", "scenario"}))
    assert set(_ec.ROUTE_PARAMETERS) == set(_ec._ROUTE_FUNCTIONS)


def test_A4c_the_record_of_the_supported_chain_is_an_adc_record_not_a_plain_array_record(runs):
    for key, (rs, run) in runs.items():
        rec = run.record
        assert rec.input_status.source == "adc_output" and rec.provenance["source"] == "adc.ADCOutput" and not rec.input_certified
        assert set(rec.channels) <= {"real", "i", "q"} and rec.codes and all(c.dtype.kind in "iu" for c in rec.codes.values())
    plain = _rec.from_arrays(np.ones(32), 8.0)
    assert plain.input_status.source == "arrays" and plain.provenance["source"] == "plain arrays" and not plain.input_certified      # the array channel is labelled


def _samples_are_codes_times_delta(rec):
    x = np.asarray(rec.samples)
    return all(np.array_equal(x if not rec.is_iq else (x.real if ch == "i" else x.imag), np.asarray(rec.codes[ch]).astype(float) * float(rec.delta_v[ch])) for ch in rec.channels)


def test_A4c3_the_provenance_label_of_a_record_is_DESCRIPTIVE_not_enforced_a_forged_record_is_detectable_by_the_codes_check(runs):
    """PB6d-R3 CHARACTERISATION (known limit, `dsp_record` is not owned here): `SampledRecord` validates no invariant between its labels and its content, so a record whose samples were replaced by a truth row
    keeps `input_status.source == 'adc_output'` and is ACCEPTED by `apply_dsp`. This is deliberate forging (not a path of the chain; N2 / D9 scope the claim to the supported chain). What the audit CAN do
    is the content check `samples == codes x Delta` of A4c2: the genuine record passes it, the forged one fails it. If `dsp_record` later enforces the invariant this test must be updated (the acceptance arm)."""
    rs, run = runs["cw"]
    rec = run.record
    assert _samples_are_codes_times_delta(rec)
    row = np.asarray(run.mixer.trajectory().target_complex_difference_v[0])
    assert row.shape[0] >= rec.N
    forged = dataclasses.replace(rec, samples=np.array(row[: rec.N], dtype=complex))
    assert forged.input_status.source == "adc_output" and forged.provenance["source"] == "adc.ADCOutput"      # the label is carried over unchanged
    out = _ec.apply_dsp(forged, rs.scenario.dsp[0])                                                           # accepted: the label is not enforced
    assert out is not None
    assert not _samples_are_codes_times_delta(forged)                                                          # but the content check exposes it


def test_A4c2_the_record_samples_are_the_quantized_levels_of_the_ADC_codes_only(runs):
    """The estimator input is DIGITAL: samples = codes x Delta bit for bit on every channel, with at most 2^bits distinct levels (no analog value, no truth value can be in it)."""
    for key, (rs, run) in runs.items():
        rec = run.record
        for ch in rec.channels:
            codes, step = np.asarray(rec.codes[ch]), float(rec.delta_v[ch])
            x = np.asarray(rec.samples)
            x = x if not rec.is_iq else (x.real if ch == "i" else x.imag)
            assert np.array_equal(x, codes.astype(float) * step), (key, ch)
            assert np.unique(x).size <= 2 ** int(rec.adc[ch].n_bits)
            assert not np.array_equal(x, np.asarray(rec.x_ref_v[ch]))                      # the pre-quantization reference differs from the samples


def test_B2e_the_estimates_do_not_read_the_pre_quantization_reference_of_the_record(runs):
    """`SampledRecord.x_ref_v` (the analog values before quantization) is documented as never an estimator input: replacing it by garbage leaves every estimate bit-identical."""
    for key, (rs, run) in runs.items():
        rec = run.record
        junk = types.MappingProxyType({k: np.full_like(np.asarray(v), 5.0e9) for k, v in rec.x_ref_v.items()})
        rec2 = dataclasses.replace(rec, x_ref_v=junk)
        for s in rs.scenario.dsp:
            deep_equal(_ec.apply_dsp(rec2, s).results, run.dsp[s.name].results, f"{key}.{s.name}")


def test_A4d_declared_dsp_parameters_of_the_reference_scenarios_contain_no_array():
    """The DECLARED parameters are PRIOR information (scalars, tuples, names, the SfcwPlan): never a time-resolved array (no displacement / velocity / beat series)."""
    for wv in ("cw", "sawtooth", "triangle", "sfcw"):
        for arch in ("iq", "real"):
            for sc in (("lab",) if wv == "cw" else ("lab", "scaled")):
                for scene in ("single", "multi"):
                    rs = _xr.reference_scenario(wv, architecture=arch, scene=scene, scale=sc)
                    for step in rs.scenario.dsp:
                        for k, v in step.params.items():
                            leaves = list(v) if isinstance(v, (tuple, list)) else [v]
                            assert not any(isinstance(x, np.ndarray) for x in leaves), (rs.name, step.name, k)
                            assert not any(isinstance(x, (_em.MixerTrajectory, _em.ExtendedMixerResult, _ms.GroundTruth, _ec.RunTruth)) for x in leaves)


def test_A4e_from_stage7_is_not_used_by_the_orchestrator_and_has_no_adc_output_provenance_issue():
    """NOTE (pre-existing accepted design, not in the supported chain): `dsp_record.from_stage7` consumes a Stage7Result, which references its upstream configuration; `declared_fb_max_check`
    reads the configured stationary targets only to flag `input_certified` (never an estimate). The orchestrator never calls it."""
    assert "from_stage7" not in inspect.getsource(_ec) and "declared_fb_max_check" not in inspect.getsource(_ec)


# ------------------------------------------------------------------------------------------------------------ (A5) deep scan
TRUTH_TYPES = (_em.MixerTrajectory, _em.ExtendedMixerResult, _em.ExtendedMixerConfig, _ms.GroundTruth, _ms.MotionSceneResult, _ms.MotionSceneConfig, _ms.ReceivedScene,
               _ec.RunTruth, _ec.Scenario, _ec.ExtendedRun, _mt.MotionTargetSpec, _mt.StaticTrajectory, _mt.ConstantVelocityTrajectory, _mt.SinusoidalTrajectory)


def walk(obj, limit=400000):
    """Every object reachable from `obj` through dataclass fields, __dict__, __slots__, mappings, sequences (cycle-safe); arrays and scalars are leaves; classes / functions / modules skipped."""
    seen, out, stack = set(), [], [obj]
    while stack and len(seen) < limit:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        out.append(o)
        if isinstance(o, (str, bytes, int, float, complex, bool, type(None), np.generic, type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType)):
            continue
        if isinstance(o, np.ndarray):
            if o.dtype == object:
                stack.extend(o.ravel().tolist())
            continue
        if isinstance(o, (dict, types.MappingProxyType)):
            stack.extend(o.values())
            stack.extend(k for k in o.keys() if not isinstance(k, str))
        elif isinstance(o, (list, tuple, set, frozenset)):
            stack.extend(o)
        else:
            if dataclasses.is_dataclass(o):
                stack.extend(getattr(o, f.name, None) for f in dataclasses.fields(o))
            if hasattr(o, "__dict__"):
                stack.extend(vars(o).values())
            for cls in type(o).__mro__:
                for s in getattr(cls, "__slots__", ()) or ():
                    if hasattr(o, s):
                        stack.append(getattr(o, s))
    assert len(seen) < limit, "object graph too large for the scan"
    return out


def truth_arrays(run):
    """Truth-bearing arrays of a run: the MixerTrajectory / ExtendedMixerResult per-target arrays and the GroundTruth arrays (whole arrays and every row)."""
    traj, m, gt = run.mixer.trajectory(), run.mixer, run.truth.nominal
    gtd = run.truth.dense
    arrs = {}
    for label, src, names in (("traj", traj, ("beat_frequency_hz", "doppler_frequency_hz", "target_complex_difference_v", "target_difference_v")),
                              ("mixer", m, ("beat_frequency_hz", "doppler_frequency_hz", "target_complex_difference_v", "target_difference_v", "target_rf_phasor_v", "echo_frequency_hz",
                                            "differential_delay_s", "target_i_difference_v", "target_q_difference_v")),
                              ("truth", gt, ("position_m", "displacement_m", "radial_velocity_mps", "doppler_hz", "delay_s")),
                              ("truth_dense", gtd, ("position_m", "displacement_m", "radial_velocity_mps", "doppler_hz", "delay_s"))):
        for nm in names:
            a = getattr(src, nm, None)
            if a is None:
                continue
            a = np.asarray(a)
            arrs[f"{label}.{nm}"] = a
            if a.ndim >= 2:
                for i in range(a.shape[0]):
                    arrs[f"{label}.{nm}[{i}]"] = a[i]
    return arrs


def scan(obj, run):
    """Findings of the deep scan of `obj`: truth-typed objects and arrays that share memory with, or are bit-equal to, a truth array."""
    tarr = truth_arrays(run)
    found = []
    for o in walk(obj):
        if isinstance(o, TRUTH_TYPES):
            found.append(("TYPE", type(o).__name__))
        elif isinstance(o, np.ndarray) and o.size >= 8:
            for nm, t in tarr.items():
                if t.size >= 8 and np.may_share_memory(o, t):
                    found.append(("MEMORY", nm))
                elif t.shape == o.shape and np.ptp(np.abs(t)) > 0 and np.array_equal(o, t, equal_nan=True):
                    found.append(("VALUE", nm))
    return found


def test_A5_the_digitalized_objects_of_every_run_contain_no_truth_object_and_no_truth_array(runs):
    for key, (rs, run) in runs.items():
        objs = {"record": run.record, "adc": run.adc, "dsp": run.dsp}
        for nm, o in objs.items():
            assert scan(o, run) == [], (key, nm, scan(o, run)[:5])
        assert len(walk(run.record)) > 30 and len(walk(run.dsp)) > 30                           # the scan really traversed something


def test_A5b_the_scan_is_not_vacuous_it_flags_a_wrapped_trajectory_a_shared_array_and_an_equal_copy(runs):
    rs, run = runs["cw"]
    traj = run.mixer.trajectory()
    wrapped = types.SimpleNamespace(record=run.record, extra={"x": [traj]})
    assert ("TYPE", "MixerTrajectory") in scan(wrapped, run)
    assert any(k == "MEMORY" for k, _ in scan(types.SimpleNamespace(a=traj.doppler_frequency_hz[0]), run))
    assert any(k == "VALUE" for k, _ in scan(types.SimpleNamespace(a=np.array(traj.doppler_frequency_hz[0], copy=True)), run))
    assert ("TYPE", "GroundTruth") in scan([run.truth.nominal], run)
    assert any(k == "VALUE" for k, _ in scan(types.SimpleNamespace(a=np.array(run.truth.nominal.displacement_m[0], copy=True)), run))


def test_A5c_the_unfiltered_analog_signal_is_not_a_per_target_truth_array(runs):
    """x_ref_v (the pre-quantization IF signal of the record) is the SIGNAL (sum of the targets), not a per-target row: with several targets it equals no per-target array."""
    for key, (rs, run) in runs.items():
        for ch, x in run.record.x_ref_v.items():
            for nm, t in truth_arrays(run).items():
                if "[" in nm and t.shape == x.shape and nm.split(".")[-1].startswith("target"):
                    assert not np.array_equal(np.asarray(x), t), (key, ch, nm)


# ------------------------------------------------------------------------------------------------------------ (B1) type gate
def poisons(run):
    traj = run.mixer.trajectory()

    @dataclasses.dataclass
    class Holder:
        payload: object

    return {"MixerTrajectory": traj, "ExtendedMixerResult": run.mixer, "ExtendedMixerConfig": run.scenario.mixer, "GroundTruth": run.truth.nominal, "RunTruth": run.truth,
            "MotionSceneResult": run.echoes, "Scenario": run.scenario, "ExtendedRun": run, "Trajectory": run.scenario.mixer.scene.targets[0].trajectory,
            "holder(traj)": Holder(traj), "namespace(traj)": types.SimpleNamespace(record=traj), "dict(traj)": {"record": traj}, "list(traj)": [traj, traj],
            "object-array(traj)": np.array([traj], dtype=object)}


ACCEPT, NAMED, OTHER = "ACCEPTED", "REFUSED_NAMED", "REFUSED_OTHER"


def classify(fn, kwargs):
    try:
        fn(**kwargs)
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, AssertionError) as exc:
        return (NAMED if getattr(exc, "parameter", None) else OTHER), exc
    return ACCEPT, None


LIGHT = ("MixerTrajectory", "Trajectory", "GroundTruth", "dict(traj)", "list(traj)", "object-array(traj)")       # the exception message of a refusal repr()s the offending object: the heavy
                                                                                                          # scene / run objects are tried in the DATA slots (all 14 poisons), the light ones in every slot


def fuzz(fn, kwargs, data_slots, poison):
    """Replace each slot in turn by the poisons (all of them in a data slot, the light ones in the other slots); return {(slot, poison): class}. The unpoisoned call must succeed."""
    fn(**kwargs)
    res = {}
    for slot in kwargs:
        for pn, po in poison.items():
            if slot not in data_slots and pn not in LIGHT:
                continue
            kw = dict(kwargs)
            kw[slot] = po
            res[(slot, pn)] = classify(fn, kw)[0]
    return res

@pytest.fixture(scope="module")
def entry_points(runs):
    rs_cw, run_cw = runs["cw"]
    rs_sa, run_sa = runs["saw"]
    rs_sf, run_sf = runs["sfcw"]
    eps = {}
    steps_cw = {s.name: s for s in rs_cw.scenario.dsp}
    p = dict(steps_cw["side"].params)
    p.pop("record_window_s", None)
    eps["dsp_motion.sideband_fit"] = (_mo.sideband_fit, dict(record=run_cw.record, **p), {"record"})
    # displacement (CW I/Q route) with the declared wavelength of the cw sideband step
    eps["dsp_motion.displacement_from_cw_iq"] = (_mo.displacement_from_cw_iq, dict(record=run_cw.record, wavelength_m=p["wavelength_m"], dc="none"), {"record"})
    step = next(s for s in rs_sa.scenario.dsp if s.route == "fmcw_displacement")
    pf_full = step.params
    pf = {k: v for k, v in step.params.items() if k in ("t_rep_s", "t_keep_start_s", "t_keep_stop_s", "slope_hz_per_s", "carrier_hz_at_window_centre", "ramp", "range_m", "dc", "n_fft",
                                                        "c_mps", "taper_correction")}
    eps["dsp_motion.displacement_from_fmcw"] = (_mo.displacement_from_fmcw, dict(source=run_sa.record, **pf), {"source"})
    eps["dsp_tf.range_time_map"] = (_tf.range_time_map, dict(source=run_sa.record, t_rep_s=pf["t_rep_s"], t_keep_start_s=pf["t_keep_start_s"], t_keep_stop_s=pf["t_keep_stop_s"],
                                                           slope_hz_per_s=pf["slope_hz_per_s"]), {"source"})
    rt = _tf.range_time_map(run_sa.record, t_rep_s=pf["t_rep_s"], t_keep_start_s=pf["t_keep_start_s"], t_keep_stop_s=pf["t_keep_stop_s"], slope_hz_per_s=pf["slope_hz_per_s"])
    eps["dsp_tf.range_peak_track"] = (_tf.range_peak_track, dict(rtmap=rt), {"rtmap"})
    eps["dsp_tf.range_bin_phase_series"] = (_tf.range_bin_phase_series, dict(rtmap=rt, range_m=pf["range_m"]), {"rtmap"})
    eps["dsp_tf.stft"] = (_tf.stft, dict(record=run_cw.record, segment_length=64, hop=32), {"record"})
    eps["dsp_tf.track_ridge"] = (_tf.track_ridge, dict(record=run_cw.record, segment_length=64, hop=32), {"record"})
    disp = _mo.displacement_from_fmcw(run_sa.record, **pf)
    eps["dsp_motion.motion_spectrum"] = (_mo.motion_spectrum, dict(displacement=disp), {"displacement"})
    eps["dsp_motion.fit_oscillation"] = (_mo.fit_oscillation, dict(displacement=disp, f_bracket_hz=tuple(step.params["fit_bracket_hz"]), t_ref_s=step.params["t_ref_s"]), {"displacement"})
    fit = _mo.fit_oscillation(disp, f_bracket_hz=tuple(step.params["fit_bracket_hz"]), t_ref_s=step.params["t_ref_s"])
    eps["dsp_motion.motion_uncertainty"] = (_mo.motion_uncertainty, dict(fit=fit), {"fit"})
    sstep = next(s for s in rs_sf.scenario.dsp if s.route == "sfcw_displacement")
    ps = {k: v for k, v in sstep.params.items() if k in ("plan", "window", "n_fft", "range_m", "centroid", "dc")}
    eps["dsp_sfcw_motion.displacement_from_sfcw"] = (_sm.displacement_from_sfcw, dict(record=run_sf.record, **ps), {"record"})
    sres = _sm.displacement_from_sfcw(run_sf.record, **ps)
    eps["dsp_sfcw_motion.analyze_sfcw_oscillation"] = (_sm.analyze_sfcw_oscillation, dict(result=sres, f_bracket_hz=tuple(sstep.params["f_bracket_hz"]), t_ref_s=sstep.params["t_ref_s"]),
                                                       {"result"})
    # PB6d-R1: the entry points the orchestrator routes `range_doppler` (stage8.process), `sfcw_profile` (dsp_sfcw) and `iq_identifiability` (dsp_iqcorr) reach
    wl = 299792458.0 / float(pf_full["carrier_hz_at_window_centre"])
    eps["stage8.process"] = (_s8.process, dict(source=run_sa.record, slope_hz_per_s=pf_full["slope_hz_per_s"], wavelength_m=wl, t_rep_s=pf["t_rep_s"], t_keep_start_s=pf["t_keep_start_s"],
                                              t_keep_stop_s=pf["t_keep_stop_s"]), {"source"})
    eps["dsp_sfcw.range_profile"] = (_sf.range_profile, dict(record=run_sf.record, plan=ps["plan"]), {"record"})
    eps["dsp_sfcw.profile_peaks"] = (_sf.profile_peaks, dict(profile=_sf.range_profile(run_sf.record, ps["plan"])), {"profile"})
    eps["dsp_iqcorr.assess_identifiability"] = (_iqc.assess_identifiability, dict(record=run_sf.record), {"record"})
    # record builders and the ADC
    iq = run_cw.adc
    eps["dsp_record.from_adc_output"] = (_rec.from_adc_output, dict(adc_out=iq.adc_pair, fs=run_cw.scenario.fs_hz, t0=run_cw.scenario.t0_s), {"adc_out"})
    eps["dsp_record.from_arrays"] = (_rec.from_arrays, dict(x=np.asarray(run_cw.record.samples), fs=run_cw.scenario.fs_hz), {"x"})
    a_i, a_q = (np.asarray(run_cw.record.x_ref_v["i"]), np.asarray(run_cw.record.x_ref_v["q"]))
    cfg = run_cw.scenario.adc.config
    eps["adc_nonideal.convert"] = (_an.convert, dict(analog=a_i, t_s=np.asarray(run_cw.t_s), config=cfg), {"analog"})
    eps["adc_nonideal.convert_iq"] = (_an.convert_iq, dict(analog_i=a_i, analog_q=a_q, t_s=np.asarray(run_cw.t_s), config_i=cfg), {"analog_i", "analog_q"})
    eps["adc.quantize"] = (_adc.quantize, dict(x_v=a_i, config=cfg), {"x_v"})
    return eps


def test_B1_every_estimator_and_adc_entry_point_refuses_every_truth_object_in_every_parameter_slot(runs, entry_points):
    rs, run = runs["cw"]
    po = poisons(run)
    table, accepted = {}, []
    for name, (fn, kwargs, data_slots) in entry_points.items():
        try:
            res = fuzz(fn, kwargs, data_slots, po)
        except TypeError as exc:                                          # a baseline that does not fit the (possibly changed) signature: reported
            pytest.fail(f"baseline of {name} is not a valid call: {exc}")
        for (slot, pn), c in res.items():
            table[(name, slot, pn)] = c
            if c == ACCEPT:
                accepted.append((name, slot, pn))
        for slot in data_slots:                                            # at the DATA slot the refusal must be NAMED (a ValueError with `.parameter`), for every poison
            if name.startswith("adc."):                                    # the accepted Stage 7 quantizer refuses by ValueError without a `.parameter` attribute
                assert all(res[(slot, pn)] == OTHER for pn in po), (name, slot)
            else:
                assert all(res[(slot, pn)] == NAMED for pn in po), (name, slot, {pn: res[(slot, pn)] for pn in po})
    assert accepted == [], f"MAJOR: entry points that ACCEPT a truth-bearing object: {accepted}"
    assert {"stage8.process", "dsp_sfcw.range_profile", "dsp_sfcw.profile_peaks", "dsp_iqcorr.assess_identifiability"} <= set(entry_points)      # PB6d-R1: the routed Stage 8 / SFCW / IQ entry points
    assert len(table) > 500                                             # the audit is wide: > 500 (entry point, slot, truth object) combinations


def test_B1b_the_orchestrator_refuses_truth_in_the_source_and_in_every_declared_parameter_of_a_dsp_step(runs):
    rs, run = runs["saw"]
    po = poisons(run)
    step = next(s for s in rs.scenario.dsp if s.route == "fmcw_displacement")
    _ec.apply_dsp(run.record, step)                                       # valid baseline
    for pn, p in po.items():
        with pytest.raises(_ec.ExtChainRefusal) as ei:
            _ec.apply_dsp(p, step)
        assert ei.value.parameter == "source", pn
        # two layers: (1) the shallow `reject_ground_truth` names the scene / truth objects it knows; (2) the type gate names everything else (MixerTrajectory included)
        if pn in ("GroundTruth", "MotionSceneResult", "Trajectory", "ExtendedMixerConfig", "Scenario", "RunTruth"):
            assert "simulation-side" in str(ei.value), pn
        else:
            assert "must be a dsp_record.SampledRecord" in str(ei.value) or "simulation-side" in str(ei.value), pn
        if pn == "MixerTrajectory":
            assert "must be a dsp_record.SampledRecord" in str(ei.value) and "simulation-side" not in str(ei.value)       # the gap of the shallow guard, caught by the type gate
    bad = {}
    for key in step.params:
        for pn, p in po.items():
            params = dict(step.params)
            params[key] = p
            try:
                st = _ec.DSPStep(step.name, step.route, params)
                _ec.apply_dsp(run.record, st)
            except (ValueError, TypeError, AttributeError, KeyError, IndexError, AssertionError):
                continue
            bad[(key, pn)] = "ACCEPTED"
    assert bad == {}, f"MAJOR: a DSP step accepted a truth-bearing object in a declared parameter: {bad}"


def test_B1c_reject_ground_truth_is_shallow_the_type_gates_are_what_protect(runs):
    """CHARACTERISATION of `motion_scene.reject_ground_truth` (PB2-D8): it flags the scene objects but NOT `MixerTrajectory` / `ExtendedMixerResult` / their arrays (docstring: 'a SHALLOW guard').
    The estimator entry points do not rely on it alone: B1 shows the refusal by type for every one of them, including the objects the guard misses."""
    rs, run = runs["cw"]
    traj = run.mixer.trajectory()
    _ms.reject_ground_truth(traj)                                         # does not raise: the gap exists
    _ms.reject_ground_truth(run.mixer.trajectory().doppler_frequency_hz)  # arrays are never inspected
    with pytest.raises(_ms.MotionSceneRefusal):
        _ms.reject_ground_truth(run.truth.nominal)
    with pytest.raises(_ms.MotionSceneRefusal):
        _ms.reject_ground_truth(run.scenario.mixer.scene)
    step = rs.scenario.dsp[0]
    with pytest.raises(_ec.ExtChainRefusal):
        _ec.apply_dsp(traj, step)


# ------------------------------------------------------------------------------------------------------------ (B2) experiments
def estimates(run):
    return {k: v for k, v in run.dsp.items()}


def test_B2a_the_estimates_are_reproducible_from_the_record_alone_with_the_trajectory_alive_and_after_its_deletion(runs):
    """REPRODUCIBILITY only (PB6d-R2: the former in-place 'altered' arm was vacuous -- `apply_dsp(record, step)` receives nothing else, so altering other arrays could not reach it; the real poison experiments are B2b, B2f).
    The stored estimates are recomputed from the record alone, with a MixerTrajectory alive in scope and after its deletion (weakref dead after gc): bit-identical."""
    for key, (rs, run) in runs.items():
        base = {s.name: _ec.apply_dsp(run.record, s) for s in rs.scenario.dsp}
        for name, out in base.items():
            deep_equal(out.results, run.dsp[name].results, f"{key}.{name}")                      # the stored estimates are reproducible from the record alone
        # (present) a trajectory alive in scope
        traj = run.mixer.trajectory()
        again = {s.name: _ec.apply_dsp(run.record, s) for s in rs.scenario.dsp}
        # (deleted) drop every reference to the trajectory and the truth objects
        ref = weakref.ref(traj)
        del traj
        gc.collect()
        assert ref() is None
        deleted = {s.name: _ec.apply_dsp(run.record, s) for s in rs.scenario.dsp}
        for name in base:
            deep_equal(again[name].results, base[name].results, f"{key}.{name}.present")
            deep_equal(deleted[name].results, base[name].results, f"{key}.{name}.deleted")


@contextmanager
def poisoned_e5(fields):
    """Replace, at the SOURCE (right after `ext_mixer.simulate` returns, before the IF chain, the ADC and the DSP), the truth-bearing fields of the E5 result by garbage."""
    orig = _em.simulate

    def wrapper(config, t, **kw):
        r = orig(config, t, **kw)
        rep = {}
        for nm in fields:
            a = getattr(r, nm, None)
            if a is not None:
                rep[nm] = np.full_like(np.asarray(a), 4.0e9)
        return dataclasses.replace(r, **rep)

    with mock.patch.object(_em, "simulate", wrapper):
        yield


TRUTH_FIELDS_OF_E5 = ("beat_frequency_hz", "doppler_frequency_hz", "target_complex_difference_v", "target_difference_v", "target_i_difference_v", "target_q_difference_v", "target_rf_phasor_v",
                      "echo_frequency_hz", "differential_delay_s")


def test_B2b_the_digital_record_and_every_estimate_are_unchanged_when_the_truth_fields_of_the_E5_result_are_poisoned_before_the_ADC(runs):
    """The record is built from the analog CHANNELS (i_v / q_v / if_v); the per-target beat / Doppler / row arrays of the E5 result (the content of MixerTrajectory) are replaced by garbage at the source."""
    for key, (rs, run) in runs.items():
        with poisoned_e5(TRUTH_FIELDS_OF_E5):
            pr = _ec.run(rs.scenario)
        assert not np.array_equal(pr.mixer.beat_frequency_hz, run.mixer.beat_frequency_hz)          # the poison really is in the result
        assert np.array_equal(np.asarray(pr.record.samples), np.asarray(run.record.samples))
        for ch in run.record.codes:
            assert np.array_equal(pr.record.codes[ch], run.record.codes[ch])
        for name in run.dsp:
            deep_equal(pr.dsp[name].results, run.dsp[name].results, f"{key}.{name}")


def _per_target_arrays(obj, n_targets, out, seen, name=""):
    """(PB6d-R2) Every array reachable from the E5 result, at ANY nesting depth, that is per-target: leading dimension == n_targets with ndim >= 2, or an attribute / key name containing 'target'.
    1-D analog channels (i_v, q_v, if_v ...) are never selected. Configuration objects (`config`, `scene`) hold no per-sample arrays and are skipped."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        if obj.dtype != object and obj.size > 1 and ((obj.ndim >= 2 and obj.shape[0] == n_targets) or "target" in name.split(".")[-1]):
            out.append((name, obj))
        return
    if isinstance(obj, (str, bytes, int, float, complex, bool, type(None), type, types.FunctionType, types.ModuleType)):
        return
    if isinstance(obj, (dict, types.MappingProxyType)):
        for k, v in obj.items():
            _per_target_arrays(v, n_targets, out, seen, f"{name}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _per_target_arrays(v, n_targets, out, seen, f"{name}[{i}]")
    else:
        d = {}
        if dataclasses.is_dataclass(obj):
            d.update({f.name: getattr(obj, f.name, None) for f in dataclasses.fields(obj)})
        if hasattr(obj, "__dict__"):
            d.update(vars(obj))
        for k, v in d.items():
            if k not in ("config", "scene"):
                _per_target_arrays(v, n_targets, out, seen, f"{name}.{k}")


DEEP_POISONED = {}


@contextmanager
def deep_poisoned_e5(key):
    """Right after `ext_mixer.simulate` (before the IF chain, the ADC and the DSP) overwrite IN PLACE every per-target array of the E5 result at any depth by garbage (recorded in DEEP_POISONED[key])."""
    orig = _em.simulate

    def wrapper(config, t, **kw):
        r = orig(config, t, **kw)
        arrs = []
        _per_target_arrays(r, len(config.scene.targets), arrs, set())
        for nm, a in arrs:
            a.flags.writeable = True
            a[...] = (5.0e9 + 5.0e9j) if np.iscomplexobj(a) else ((~a) if a.dtype == bool else 5.0e9)
        DEEP_POISONED[key] = [nm for nm, _ in arrs]
        return r

    with mock.patch.object(_em, "simulate", wrapper):
        yield


def _leaves(obj, out, seen, path=""):
    """Flat {path: leaf} of the digitalized objects (arrays, scalars, strings); configuration / provenance objects are skipped as in `deep_equal`."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, (np.ndarray, str, bytes, int, float, complex, bool, type(None))):
        out[path] = obj
    elif isinstance(obj, (dict, types.MappingProxyType)):
        for k, v in obj.items():
            _leaves(v, out, seen, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _leaves(v, out, seen, f"{path}[{i}]")
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            if f.name not in ("provenance", "config", "scene", "adc", "stage3"):
                _leaves(getattr(obj, f.name), out, seen, f"{path}.{f.name}")


def test_B2f_deep_in_place_poison_of_every_per_target_array_of_the_E5_result_leaves_the_record_and_every_estimate_bit_identical(runs):
    """PB6d-R2 (replaces the vacuous in-place arm of B2a): EVERY per-target array at ANY depth of the E5 result (signal.targets.*, zero-delay references, Stage 4 chain rows, ... , > 100 arrays) is overwritten
    IN PLACE by garbage before the IF chain / ADC / DSP. The record samples, codes, x_ref_v and every leaf of every DSP result are bit-identical to the unpoisoned run, for CW (I/Q and real), sawtooth and SFCW."""
    cases = [(k, runs[k][0], runs[k][1]) for k in ("cw", "saw", "sfcw")]
    rs_real = _xr.reference_scenario(waveform="cw", architecture="real", scene="multi", scale="lab")
    cases.append(("cw_real", rs_real, rs_real.run()))
    for key, rs, run in cases:
        with deep_poisoned_e5(key):
            pr = _ec.run(rs.scenario)
        names = DEEP_POISONED[key]
        assert len(names) > 50, (key, len(names))                                         # the poison is deep and wide (not 9 top-level fields)
        assert any(n.count(".") >= 3 for n in names), key                                  # nested arrays are reached
        assert np.all(np.asarray(pr.mixer.beat_frequency_hz) == 5.0e9)                     # the poison really is in the result that the chain consumed
        a, b = {}, {}
        _leaves(run.record, a, set(), "rec")
        _leaves(pr.record, b, set(), "rec")
        _leaves(run.dsp, a, set(), "dsp")
        _leaves(pr.dsp, b, set(), "dsp")
        assert len(a) > 100 and a.keys() == b.keys(), (key, len(a))
        for k, x in a.items():
            y = b[k]
            if isinstance(x, np.ndarray):
                assert isinstance(y, np.ndarray) and x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True), (key, k)
            elif isinstance(x, float):
                assert (math.isnan(x) and math.isnan(y)) or x == y, (key, k)
            else:
                assert x == y, (key, k)


def test_B2c_with_truth_False_gives_the_same_record_and_estimates_and_no_truth_object(runs):
    for key, (rs, run) in runs.items():
        nr = _ec.run(rs.scenario, with_truth=False)
        assert nr.truth is None
        assert np.array_equal(np.asarray(nr.record.samples), np.asarray(run.record.samples))
        for name in run.dsp:
            deep_equal(nr.dsp[name].results, run.dsp[name].results, f"{key}.{name}")
        for nm, o in (("record", nr.record), ("adc", nr.adc), ("dsp", nr.dsp)):
            assert [f for f in scan_without_truth(o, nr)] == [], (key, nm)


def scan_without_truth(obj, run):
    """type-only scan (a run without truth has no truth arrays): any truth-typed object reachable from the digitalized objects."""
    return [type(o).__name__ for o in walk(obj) if isinstance(o, TRUTH_TYPES)]


@contextmanager
def scaled_e5(field, factor):
    orig = _em.simulate

    def wrapper(config, t, **kw):
        r = orig(config, t, **kw)
        return dataclasses.replace(r, **{field: np.asarray(getattr(r, field)) * factor})

    with mock.patch.object(_em, "simulate", wrapper):
        yield


def test_B2d_the_IF_chain_reads_one_simulation_side_field_for_its_bound_only_the_record_values_never_depend_on_it():
    """FINDING (documented, not an estimator / ADC path): the E6 IF chain with the PB1 oscillating swept opt-in is a SIMULATION stage that consumes the whole E5 result; of the truth-bearing per-target
    fields of `MixerTrajectory` / `ExtendedMixerResult` it READS exactly one: `target_rf_phasor_v` (|V_i|, to read the amplitude constant of the verified model a = C f_e^-p R_r^-2, `ext_if_swept.
    oscillating_swept_rows`), for its derived declared inputs, i.e. for the numerical BOUND and for the refusal decisions. Measured on the sawtooth reference scenario: poisoning every other field
    (beat, Doppler, per-target rows, echo frequency, differential delay) leaves the analog record, the codes, the record and every estimate bit-identical; a model-consistent rescaling of
    `target_rf_phasor_v` by 3 leaves the analog record, the codes and the estimates bit-identical and changes only the bound; an inconsistent value is REFUSED by name."""
    rs = _xr.reference_scenario("sawtooth", architecture="iq", scene="multi", scale="scaled", with_if=True)
    run = rs.run()
    others = tuple(f for f in TRUTH_FIELDS_OF_E5 if f != "target_rf_phasor_v")
    with poisoned_e5(others):
        pr = _ec.run(rs.scenario)
    assert np.array_equal(np.asarray(pr.record.samples), np.asarray(run.record.samples))
    for ch in run.record.codes:
        assert np.array_equal(pr.record.codes[ch], run.record.codes[ch])
    for name in run.dsp:
        deep_equal(pr.dsp[name].results, run.dsp[name].results, f"if.{name}")
    for bk, y in run.analog.items():
        assert np.array_equal(np.asarray(pr.analog[bk]), np.asarray(y))
    for bk, o in run.if_.outputs.items():
        assert np.array_equal(np.asarray(pr.if_.outputs[bk].output_error_bound_v), np.asarray(o.output_error_bound_v), equal_nan=True)
    with scaled_e5("target_rf_phasor_v", 3.0):
        sr = _ec.run(rs.scenario)
    assert np.array_equal(np.asarray(sr.record.samples), np.asarray(run.record.samples))
    for bk, y in run.analog.items():
        assert np.array_equal(np.asarray(sr.analog[bk]), np.asarray(y))
    for name in run.dsp:
        deep_equal(sr.dsp[name].results, run.dsp[name].results, f"if.scaled.{name}")
    assert any(not np.array_equal(np.asarray(sr.if_.outputs[bk].output_error_bound_v), np.asarray(o.output_error_bound_v), equal_nan=True) for bk, o in run.if_.outputs.items())
    with poisoned_e5(("target_rf_phasor_v",)):
        with pytest.raises(ValueError) as ei:
            _ec.run(rs.scenario)
    assert getattr(ei.value, "parameter", None) == "amplitude_model"

