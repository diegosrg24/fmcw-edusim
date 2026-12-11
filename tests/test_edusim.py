"""Tests of fmcwsim.edusim (Stage 6 workstream nb_sim, waves 1 and 2 (steps 1 and 2)). SYNTHETIC.

Two kinds of oracle, both outside the adapter:
  (a) EQUALITY with the direct engine call the adapter claims to compose (if_chain.propagate, if_cascade.chain_response,
      if_filter.step_response / settling / noise_bandwidth, waveform.inst_frequency, stage5.simulate);
  (b) INDEPENDENT physics: closed-form beat frequency S (2R/c + tau_rx - tau_lo), least-squares tone fits of the
      Stage 5 IF voltage, scipy.signal Butterworth designs (freqs_zpk, zpk2ss) for |H|, the exact response from rest
      of a fitted tone by modal decomposition, the Butterworth noise-bandwidth closed form f_c (pi/2n)/sin(pi/2n),
      the RC closed form (pi/2) f_c, and a bin-centred tone for the display DFT.
Every tolerance is computed here from float64 machine epsilon, a fit residual or a modal bound; no module value is used
as its own tolerance. One Stage 5 record is alive at a time (memory guard, size-1 cache).
"""
import ast
import dataclasses
import gc
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import signal as ss
from scipy import special as SPEC

from fmcwsim import edusim as E
from fmcwsim import if_cascade as CA
from fmcwsim import if_chain as IC
from fmcwsim import if_filter as F
from fmcwsim import target as TG
from fmcwsim import if_aaf as AA
from fmcwsim import if_iq as IQF
from fmcwsim import if_motion as MO
from fmcwsim import if_noise as NZ
from fmcwsim import if_noise_paths as NZP
from fmcwsim import iq as IQM
from fmcwsim import stage6 as S6
from scipy import integrate as SI

ROOT = Path(__file__).resolve().parents[1]
EPS = np.finfo(float).eps
NOTICE = ("© 2026 Diego Sebastian Rojas Godoy.\n"
          "For inquiries, please contact me at: [diego.rojasg@pucp.edu.pe](mailto:diego.rojasg@pucp.edu.pe)")

_CACHE = {}


def run_of(name):
    """Stage 5 run of a preset scene; size-1 cache (one record alive at a time)."""
    if name not in _CACHE:
        _CACHE.clear()
        gc.collect()
        _CACHE[name] = E.simulate(E.preset(name).scene)
    return _CACHE[name]


def butter_zpk(order, fc_hz):
    """Independent analog Butterworth low-pass (scipy), -3 dB at fc_hz."""
    return ss.butter(order, 2.0 * math.pi * fc_hz, btype="low", analog=True, output="zpk")


def h_scipy(zpk, f_hz):
    _w, h = ss.freqs_zpk(*zpk, worN=2.0 * math.pi * np.atleast_1d(np.asarray(f_hz, float)))
    return h


def residues(zpk):
    """Poles p_i and residues r_i of an all-pole H(s) = k / prod(s - p_i) with distinct poles (partial fractions
    H = sum r_i / (s - p_i)), from the independent scipy design."""
    z, p, k = zpk
    assert len(z) == 0
    r = np.array([k / np.prod(p[i] - np.delete(p, i)) for i in range(len(p))])
    return np.asarray(p, complex), r


def beat_closed_form(scene, range_m):
    """S (2R/c + tau_rx - tau_lo) for a stationary target inside a ramp."""
    s = scene.bandwidth_hz / scene.chirp_s
    return abs(s * (2.0 * range_m / scene.c_m_per_s + scene.rx_delay_s - scene.lo_delay_s))


def tone_fit(t, u, freqs):
    """Least-squares fit u ~ sum_k a_k cos(w_k t) + b_k sin(w_k t) (+ constant) over the finite samples. Returns
    (complex c_k with u ~ Re(sum c_k e^{j w_k t}), max |residual|, constant)."""
    ok = np.isfinite(u)
    t, u = t[ok], u[ok]
    cols = []
    for f in freqs:
        cols += [np.cos(2 * math.pi * f * t), np.sin(2 * math.pi * f * t)]
    cols.append(np.ones_like(t))
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, u, rcond=None)
    resid = float(np.max(np.abs(u - X @ coef)))
    c = [coef[2 * k] - 1j * coef[2 * k + 1] for k in range(len(freqs))]
    return c, resid, float(coef[-1])


# ------------------------------------------------------------------------------------------------ notice, labels
def test_copyright_notice_exact():
    assert E.COPYRIGHT_NOTICE == NOTICE
    assert E.credits() == NOTICE
    assert E.COPYRIGHT_NOTICE.split("\n") == ["© 2026 Diego Sebastian Rojas Godoy.",
                                              "For inquiries, please contact me at: "
                                              "[diego.rojasg@pucp.edu.pe](mailto:diego.rojasg@pucp.edu.pe)"]


def test_display_label_and_wave2_note_exact():
    assert E.DISPLAY_FFT_LABEL == ("display only, resolution 1/T_obs, zero padding adds no resolution, not an "
                                   "estimator (Stage 8)")
    assert E.WAVE2_NOTE == "available after integration (wave 2)"
    assert E.LABEL == "SYNTHETIC"


def test_no_ui_library_imported_at_module_level():
    tree = ast.parse((ROOT / "fmcwsim" / "edusim.py").read_text(encoding="utf-8"))
    top = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            top.append(node.module or "")
    assert not any(m.split(".")[0] in ("matplotlib", "ipywidgets", "IPython", "tkinter") for m in top), top
    # the source is ASCII only (the notice uses a named escape)
    assert all(ord(ch) < 128 for ch in (ROOT / "fmcwsim" / "edusim.py").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ scene refusals
def _scene(**kw):
    base = dict(name="x", waveform="sawtooth", f0_hz=1e3, bandwidth_hz=4e3, chirp_s=10e-3, idle_s=2.25e-3,
                k_v_hz_per_v=1e3, c_m_per_s=1000.0, targets=((0.8, 1.0),), t_step_s=1e-6, n_samples=100)
    base.update(kw)
    return E.Scene(**base)


@pytest.mark.parametrize("kw, words", [
    (dict(waveform="triangle"), "wave 2"),
    (dict(f0_hz=0.0), "f0_hz"),
    (dict(bandwidth_hz=-1.0), "bandwidth_hz"),
    (dict(chirp_s=math.nan), "finite"),
    (dict(idle_s=-1e-3), "idle_s"),
    (dict(c_m_per_s=0.0), "c_m_per_s"),
    (dict(targets=()), "targets"),
    (dict(targets=((0.8, 1.0),) * 5), "targets"),
    (dict(targets=((-1.0, 1.0),)), "range_m"),
    (dict(targets=((1.0, 1.5),)), "Gamma"),
    (dict(targets=((1.0, 1.0, 0.3),)), "moving"),
    (dict(targets=[(1.0, 1.0)]), "tuple"),
    (dict(rx_delay_s=-1e-6), "rx_delay_s"),
    (dict(t_step_s=0.0), "t_step_s"),
    (dict(n_samples=E.MAX_SAMPLES + 1), "memory guard"),
    (dict(n_samples=10), "n_samples"),
    (dict(n_samples=100.0), "integer"),
    (dict(antenna_law="isotropic"), "antenna_law"),
    (dict(output_tolerance_v=0.0), "output_tolerance_v"),
    (dict(waveform="cw", bandwidth_hz=4e3, chirp_s=0.0, idle_s=0.0), "CW"),
    (dict(name=""), "name"),
])
def test_scene_refusals(kw, words):
    with pytest.raises(ValueError, match=words):
        _scene(**kw)


def test_scene_valid_and_time_axis():
    sc = _scene(t_start_s=1e-3, t_step_s=2e-6, n_samples=51)
    t = E.time_axis(sc)
    assert not t.flags.writeable
    assert t.size == 51 and t[0] == 1e-3
    np.testing.assert_allclose(t, 1e-3 + 2e-6 * np.arange(51), rtol=0, atol=64 * EPS * 1e-3)
    assert sc.t_stop_s == pytest.approx(1e-3 + 100e-6, rel=64 * EPS)


def test_unknown_preset_and_instrument():
    with pytest.raises(ValueError, match="unknown preset"):
        E.preset("lab_values")
    with pytest.raises(ValueError, match="unknown instrument"):
        E.run_instrument("snr", E.PRESET_NAMES[0])
    with pytest.raises(ValueError, match="SceneRun"):
        E.if_oscilloscope("not a run", F.design("butterworth", 4, 1e3))


def test_wave2_hooks_retired():
    """Wave 2 step 2: the last hook (stage6_simulate) is an instrument; no hook is left, the hook API stays (empty
    mappings, NotIntegratedError still a NotImplementedError for the desktop GUI) and the hook text is unchanged."""
    assert dict(E.WAVE2_HOOKS) == {} and dict(E.HOOK_FUNCTIONS) == {}
    assert issubclass(E.NotIntegratedError, NotImplementedError)
    assert E.INTEGRATED_HOOKS["stage6_simulate"][:2] == ("fmcwsim.stage6", "6.6")
    assert "stage6_simulate" in E.ALL_INSTRUMENTS and callable(E.stage6_simulate)


def test_status_convention_names_every_status():
    """Front-end review RFE-04: the `conventions` mapping attached to every InstrumentResult must define EVERY evidence
    status the adapter can emit (STATUSES), and the module docstring list must name each one; BOUND is defined in the
    validity note as NOT certified. Oracle: the STATUSES tuple itself, matched as whole words (so that CERTIFIED is
    not counted inside NOT_CERTIFIED)."""
    import re as _re
    conv = E.CONVENTIONS["status"]
    doc = E.__doc__
    for st in E.STATUSES:
        pat = r"(?<![A-Z_])" + _re.escape(st) + r"(?![A-Z_])"
        assert _re.search(pat, conv), st
        assert _re.search(r"^\s+" + _re.escape(st) + r"\s", doc, _re.M), st       # one docstring list entry each
    assert len(E.STATUSES) == 10
    assert "BOUND" in E.VALIDITY_NOTE and "not label certified" in E.VALIDITY_NOTE
    assert "HISTORICAL" in doc                                     # the wave-1 hook sentence is marked historical


# ------------------------------------------------------------------------------------------------- VCO view
def test_vco_view_closed_form():
    p = E.preset("scaled_sawtooth_single_target")
    r = E.vco_view(p.scene, n_points=5001)
    sc = p.scene
    t = np.asarray(r.series[0].x)
    f = np.asarray(r.series[0].y)
    trep = sc.chirp_s + sc.idle_s
    tau = np.mod(t, trep)
    f_ref = np.where(tau < sc.chirp_s, sc.f0_hz + sc.bandwidth_hz / sc.chirp_s * tau, sc.f0_hz)
    near = (np.abs(tau - sc.chirp_s) < 1e-9) | (tau < 1e-9) | (trep - tau < 1e-9)
    # both sides evaluate the local time with an error of a few eps |t|: tolerance S * 64 eps max|t| + 64 eps f_max
    tol = 64 * EPS * (sc.bandwidth_hz / sc.chirp_s * float(np.max(np.abs(t))) + sc.f0_hz + sc.bandwidth_hz)
    assert np.max(np.abs(f[~near] - f_ref[~near])) <= tol
    v = np.asarray(r.series[2].y)
    np.testing.assert_allclose(v[~near], (f_ref[~near] - sc.f0_hz) / sc.k_v_hz_per_v, rtol=0,
                               atol=tol / sc.k_v_hz_per_v)
    rec = np.asarray(r.series[1].y)
    assert rec.dtype == bool and np.array_equal(rec, (t >= sc.t_start_s) & (t <= sc.t_stop_s))
    assert r.values["slope_hz_per_s"] == pytest.approx(sc.bandwidth_hz / sc.chirp_s, rel=4 * EPS)
    assert r.values["V_pp_v"] == pytest.approx(sc.bandwidth_hz / sc.k_v_hz_per_v, rel=4 * EPS)
    assert r.series[0].status == E.STATUS_DETERMINISTIC and r.series[1].status == E.STATUS_INDICATOR
    assert r.label == "SYNTHETIC" and all(s.label == "SYNTHETIC" for s in r.series)


def test_vco_view_cw():
    p = E.preset("cw_stationary_target")
    r = E.vco_view(p.scene, n_points=101)
    assert np.all(np.asarray(r.series[0].y) == p.scene.f0_hz)
    assert len(r.panels) == 1 and "slope_hz_per_s" not in r.values


# ------------------------------------------------------------------------- single target: oscilloscope (total)
SINGLE = "scaled_sawtooth_single_target"


def test_oscilloscope_equals_engine_total():
    p = E.preset(SINGLE)
    run = run_of(SINGLE)
    filt = p.chain().lpf
    osc = E.if_oscilloscope(run, p.chain())
    y = IC.propagate(filt, run.stage5, field="total", initial_state="rest",
                     output_tolerance_v=p.scene.output_tolerance_v)
    assert osc.values["field"] == "total"
    out = osc.series[1]
    assert np.array_equal(np.asarray(out.y), np.asarray(y.output_v), equal_nan=True)
    band = [s for s in osc.series if s.style == "band"][0]
    assert np.array_equal(np.asarray(band.y_lower), np.asarray(y.output_v) - np.asarray(y.output_error_bound_v),
                          equal_nan=True)
    assert np.array_equal(np.asarray(band.y_upper), np.asarray(y.output_v) + np.asarray(y.output_error_bound_v),
                          equal_nan=True)
    expected = (E.STATUS_CERTIFIED if y.enclosure_basis["output_error_bound_v"] == IC.ENCLOSURE_BASIS_CERTIFIED
                else E.STATUS_NOT_CERTIFIED)
    assert band.status == expected and osc.value_status["max_output_error_bound_v"] == expected
    # documented status mapping (module docstring): certified basis -> CERTIFIED; the closed-form memory horizon
    # (basis 'no enclosure') -> DETERMINISTIC; any other basis -> NOT_CERTIFIED
    assert y.enclosure_basis["memory_horizon_s"] == IC.ENCLOSURE_BASIS_NONE
    assert osc.value_status["memory_horizon_s"] == E.STATUS_DETERMINISTIC
    tdb_basis = y.enclosure_basis["total_deviation_bound_v"]
    assert osc.value_status["max_total_deviation_bound_v"] == (
        E.STATUS_CERTIFIED if tdb_basis == IC.ENCLOSURE_BASIS_CERTIFIED else E.STATUS_NOT_CERTIFIED)
    assert y.enclosure_basis["output_error_bound_v"] == IC.ENCLOSURE_BASIS_CERTIFIED   # this preset: certified
    masks = {s.name.split(" ")[0]: np.asarray(s.y) for s in osc.series if s.style == "mask"}
    assert np.array_equal(masks["warm_up"], np.asarray(y.warm_up))
    assert np.array_equal(masks["reset_memory"], np.asarray(y.reset_memory))
    assert np.array_equal(masks["masked"], np.asarray(y.masked))
    inp = osc.series[0]
    assert np.array_equal(np.asarray(inp.y), np.asarray(run.stage5.total_v), equal_nan=True)
    assert inp.plane == E.PLANE_MIXER and out.plane == E.PLANE_FILTER_OUT
    est = {s.name: s for s in osc.series if s.kind == "estimate"}
    assert set(est) == {"output_error_estimate_v", "roundoff_estimate_v"}
    assert all(s.status == E.STATUS_ESTIMATED for s in est.values())
    assert np.array_equal(np.asarray(est["roundoff_estimate_v"].y), np.asarray(y.roundoff_estimate_v))
    assert osc.values["max_output_error_bound_v"] == float(np.max(y.output_error_bound_v))
    assert osc.values["memory_horizon_s"] == y.memory_horizon_s
    # Rnb_sim-03: the residual status is the engine's own statement for residual_bound_v (never borrowed from
    # total_deviation_bound_v); field 'total' has no residual constituent, so the value says "not applicable"
    rb = y.enclosure_basis["residual_bound_v"]
    assert osc.value_status["residual_bound_max_v"] == (
        E.STATUS_CERTIFIED if rb == IC.ENCLOSURE_BASIS_CERTIFIED else E.STATUS_NOT_CERTIFIED)
    assert len(y.residual_bound_v) == 0 and rb != IC.ENCLOSURE_BASIS_CERTIFIED
    assert isinstance(osc.values["residual_bound_max_v"], str) and "not applicable" in osc.values["residual_bound_max_v"]
    for s in osc.series:
        for a in (s.x, s.y, s.y_lower, s.y_upper):
            if isinstance(a, np.ndarray):
                assert not a.flags.writeable
    with pytest.raises(TypeError):
        osc.values["field"] = "x"
    assert osc.engine_result is not None and "fmcwsim.if_chain.propagate" in osc.engine_calls


def test_oscilloscope_difference_vs_exact_response_from_rest():
    """Independent oracle: the exact response from rest of the fitted Stage 5 tone through an independent scipy
    Butterworth realization; the propagated output must lie within its CERTIFIED bound plus the oracle error."""
    p = E.preset(SINGLE)
    sc = p.scene
    run = run_of(SINGLE)
    osc = E.if_oscilloscope(run, p.chain(), field="difference")
    y = osc.engine_result
    assert y.field == "difference" and y.residual_refusal_disabled
    ref = IC.propagate(p.chain().lpf, run.stage5, field="difference", output_tolerance_v=sc.output_tolerance_v,
                       residual_tolerance_v=math.inf)
    assert np.array_equal(np.asarray(y.output_v), np.asarray(ref.output_v), equal_nan=True)
    tdb = [s for s in osc.series if s.style == "band"][1]
    assert np.array_equal(np.asarray(tdb.y_upper), np.asarray(ref.output_v) + np.asarray(ref.total_deviation_bound_v),
                          equal_nan=True)
    t = np.asarray(run.t_s)
    u = np.asarray(run.stage5.difference_v)
    fb = beat_closed_form(sc, sc.targets[0][0])
    (c,), resid, dc = tone_fit(t, u, [fb])
    assert resid <= 1e-9 * abs(c)                    # the difference region is one tone (stationary, inside a ramp)
    pol, res = residues(butter_zpk(4, p.lpf.fc_hz))
    w = 2 * math.pi * fb
    t0 = t[0]
    hb = complex(np.sum(res / (1j * w - pol)))
    # each mode y_i' = p_i y_i + r_i u from rest at t0 with u = c e^{jwt}: y_i = r_i c (e^{jwt} - e^{jwt0} e^{p_i (t-t0)})
    # / (jw - p_i); the real input is Re(c e^{jwt}) and the system is real, so y = Re(sum_i y_i)
    tr = np.exp(np.outer(t - t0, pol)) @ (res * c * np.exp(1j * w * t0) / (1j * w - pol))
    y_exact = np.real(hb * c * np.exp(1j * w * t) - tr)
    # oracle error: response from rest to the fit residual and to the fitted constant <= ||h||_1 (resid + |dc|),
    # ||h||_1 <= sum |r_i| / |Re p_i| (modal bound), plus float64 evaluation of both sides
    l1 = float(np.sum(np.abs(res) / np.abs(pol.real)))
    tol_oracle = l1 * (resid + abs(dc)) + 1e4 * EPS * abs(c) * (1.0 + l1)
    ok = ~np.asarray(y.masked)
    err = np.abs(np.asarray(y.output_v)[ok] - y_exact[ok])
    assert np.all(err <= np.asarray(y.output_error_bound_v)[ok] + tol_oracle), float(np.max(err))
    # outside warm_up the start-up memory is below eps_y: |y - y_ss| <= eps_y + bound + oracle error
    yss = np.real(hb * c * np.exp(1j * w * t))
    out = ok & ~np.asarray(y.warm_up)
    assert np.count_nonzero(out) > 100
    dev = np.abs(np.asarray(y.output_v)[out] - yss[out])
    assert np.all(dev <= sc.output_tolerance_v + np.asarray(y.output_error_bound_v)[out] + tol_oracle)


def test_line_spectrum_single_target():
    p = E.preset(SINGLE)
    sc = p.scene
    run = run_of(SINGLE)
    ls = E.line_spectrum(run, p.chain())
    lines = ls.values["lines"]
    assert len(lines) == 1
    ln = lines[0]
    fb = beat_closed_form(sc, sc.targets[0][0])
    assert not ln.is_dc and ln.target == 1
    assert abs(ln.frequency_hz - fb) <= 64 * EPS * sc.f0_hz * 8
    (c,), resid, _dc = tone_fit(np.asarray(run.t_s), np.asarray(run.stage5.difference_v), [fb])
    tol_a = 4 * resid + 64 * EPS * abs(c)
    assert abs(ln.input_max_v - abs(c)) <= tol_a and abs(ln.input_min_v - abs(c)) <= tol_a
    hs = abs(h_scipy(butter_zpk(4, p.lpf.fc_hz), fb)[0])
    assert abs(ln.h_abs - hs) <= 1e3 * 4 * EPS
    assert abs(ln.output_max_v - hs * abs(c)) <= hs * tol_a + 1e3 * 4 * EPS * abs(c)
    cr = CA.chain_response(p.chain(), np.array([ln.frequency_hz]), "mixer")
    assert ln.h_abs == abs(cr.h[0]) and ln.phase_rad == cr.phase_rad[0] and ln.group_delay_s == cr.group_delay_s[0]
    assert ln.dwell_fraction == 1.0 and ln.status == E.STATUS_DETERMINISTIC and ln.kind == "deterministic_value"
    (band,) = ls.values["sum_bands"]
    sf = np.asarray(run.stage5.signal.targets.target_sum_frequency_hz)[0]
    assert band.f_low_hz == float(np.nanmin(sf)) and band.f_high_hz == float(np.nanmax(sf))
    stems = [s for s in ls.series if s.style == "stem"]
    assert stems[0].plane == E.PLANE_MIXER and stems[1].plane == E.PLANE_FILTER_OUT
    assert np.asarray(stems[1].y)[0] == ln.output_max_v


def test_bode_equals_chain_response_and_scipy():
    p = E.preset(SINGLE)
    ch = p.chain()
    f = np.geomspace(10.0, 1e5, 301)
    b = E.bode(ch, f_hz=f, run=run_of(SINGLE))
    cr = CA.chain_response(ch, f, "mixer")
    assert np.array_equal(np.asarray(b.series[0].y), cr.mag_db)
    assert np.array_equal(np.asarray(b.series[1].y), cr.phase_rad)
    assert np.array_equal(np.asarray(b.series[2].y), cr.group_delay_s)
    hs = h_scipy(butter_zpk(4, p.lpf.fc_hz), f)
    # two independent float64 evaluations of an order-4 product, plus the dB round trip: a few ulps per factor;
    # 1e3 x 4 EPS is a generous relative margin (still 1e-12, far below any displayed digit)
    np.testing.assert_allclose(10 ** (np.asarray(b.series[0].y) / 20), np.abs(hs), rtol=1e3 * 4 * EPS, atol=0)
    n, fc = 4, p.lpf.fc_hz
    bn = fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))
    assert abs(b.values["lpf.B_n_one_sided_hz"] - bn) <= 1e3 * EPS * bn
    assert b.values["lpf.beta_n_two_sided_hz"] == 2.0 * b.values["lpf.B_n_one_sided_hz"]
    assert b.values["chain.B_n_one_sided_hz"] == b.values["lpf.B_n_one_sided_hz"]
    marks = [s for s in b.series if s.name == "beat lines of the run"]
    assert len(marks) == 3 and abs(float(marks[0].x[0]) - beat_closed_form(p.scene, 0.8)) <= 1e-9


def test_bode_rc_highpass_and_cascade_noise_bandwidth():
    rc = F.design("rc", 1, 200.0)
    b = E.bode(rc)
    assert abs(b.values["lpf.B_n_one_sided_hz"] - math.pi / 2 * 200.0) <= 1e3 * EPS * 200.0
    hp = F.design("butterworth", 2, 50.0, kind="highpass")
    b2 = E.bode(E.make_chain(lpf=F.design("butterworth", 4, 1e3), hpf=hp, gain_v=-10.0))
    assert b2.values["chain.B_n_one_sided_hz"] is None and "6.4a" in b2.values["chain.B_n_note"]
    assert math.isinf(b2.values["hpf.B_n_one_sided_hz"]) and "high-pass" in b2.values["hpf.B_n_reason"]
    f = np.geomspace(1.0, 1e5, 64)
    cr = CA.chain_response(E.make_chain(lpf=F.design("butterworth", 4, 1e3), hpf=hp, gain_v=-10.0), f, "mixer")
    assert np.array_equal(np.asarray(E.bode(E.make_chain(lpf=F.design("butterworth", 4, 1e3), hpf=hp,
                                                          gain_v=-10.0), f_hz=f).series[1].y), cr.phase_rad)
    with pytest.raises(ValueError):
        E.bode(rc, f_min_hz=1e3, f_max_hz=10.0)


def test_bode_plane_labels_follow_the_plane():
    """Rnb_sim-02: every series, the contract axes and reference_planes name the requested plane; the data equal
    chain_response at that plane (the amplifier-input plane excludes the HPF)."""
    ch = E.make_chain(hpf=F.design("rc", 1, 20.0, kind="highpass"), gain_v=10.0, lpf=F.design("butterworth", 4, 1e3))
    f = np.geomspace(1.0, 1e5, 64)
    for plane, other in (("mixer", "amplifier_input"), ("amplifier_input", "mixer")):
        b = E.bode(ch, f_hz=f, plane=plane, run=run_of(SINGLE))
        want = E.TRANSFER_PLANES[plane]
        assert f"plane '{plane}'" in want and f"plane '{other}'" not in want
        assert all(s.plane == want for s in b.series)
        assert b.reference_planes["transfer"] == want and want in b.contract["axes"]
        assert E.TRANSFER_PLANES[other] not in b.contract["axes"]
        assert np.array_equal(np.asarray(b.series[0].y), CA.chain_response(ch, f, plane).mag_db)
        marks = [s for s in b.series if s.name == "beat lines of the run"]
        assert marks and all(s.kind == "deterministic_value" for s in marks)     # Rnb_sim-08
    with pytest.raises(ValueError, match="plane"):
        E.bode(ch, plane="output")


def test_step_response_equals_engine_and_scipy():
    filt = F.design("butterworth", 4, 1500.0)
    r = E.step_response(filt, n_points=4001)
    t = np.asarray(r.series[0].x)
    s = np.asarray(r.series[0].y)
    assert np.array_equal(s, F.step_response(filt, t))
    pol, res = residues(butter_zpk(4, 1500.0))
    # step of sum r_i/(s - p_i) from rest: sum r_i (e^{p_i t} - 1) / p_i
    s_ref = np.real(np.exp(np.outer(t, pol)) @ (res / pol) - np.sum(res / pol))
    assert np.max(np.abs(s - s_ref)) <= 1e3 * EPS * 4 * float(np.sum(np.abs(res / pol)))
    m = F.settling(filt)
    assert r.values["t_s_2pct_s"] == m.t_s_2pct_s and r.values["overshoot"] == m.overshoot
    # the 2 % settling instant is consistent with the plotted curve: inside the band after it, a violation before
    fin = r.values["final_value"]
    after = t >= m.t_s_2pct_s
    assert np.all(np.abs(s_ref[after] - fin) <= 0.02 * abs(fin) + 1e-9)
    before = (t < m.t_s_2pct_s) & (t > m.t_s_2pct_s - 0.2 * m.t_s_2pct_s)
    assert np.max(np.abs(s_ref[before] - fin)) > 0.02 * abs(fin) - 1e-3
    assert r.values["settling_note"] == m.note and "never a validity" in m.note


def test_step_response_section_selection_and_refusal():
    ch = E.make_chain(lpf=F.design("bessel", 3, 1e3), hpf=F.design("rc", 1, 10.0, kind="highpass"), gain_v=5.0)
    with pytest.raises(ValueError, match="wave 2"):
        E.step_response(ch)
    r = E.step_response(ch, section="hpf", t_max_s=0.05, n_points=501)
    s = np.asarray(r.series[0].y)
    tau = 1.0 / (2 * math.pi * 10.0)
    np.testing.assert_allclose(s, np.exp(-np.asarray(r.series[0].x) / tau), rtol=0, atol=1e3 * EPS)
    assert "cascade" in r.values["cascade_note"]
    with pytest.raises(ValueError, match="no section"):
        E.step_response(ch, section="post0")


def test_step_prediction_states_the_engine_final_and_reference_values():
    """Rnb_sim-04: an even-order Chebyshev-I has H(0) = D(HP) = 1/sqrt(1 + eps^2) = 10^(-ripple/20), not 1. Oracle:
    scipy cheby1 (analog zpk): low-pass H(0) = k prod(-z)/prod(-p); high-pass D = H(inf) = k (as many zeros as
    poles). The prediction must print these values, never the literal 1."""
    for kind in ("lowpass", "highpass"):
        filt = F.design("chebyshev1", 2, 1e3, kind=kind, ripple_db=1.0)
        r = E.step_response(filt, n_points=201)
        z, p, k = ss.cheby1(2, 1.0, 2 * math.pi * 1e3, btype="low" if kind == "lowpass" else "high", analog=True,
                            output="zpk")
        if kind == "lowpass":
            ref = float(np.real(k * np.prod(-z) / np.prod(-p)))
            val = r.values["final_value"]
        else:
            ref = float(np.real(k))
            val = r.values["reference_value"]
        # both sides are float64 evaluations of a 2-pole design: 1e3 x 4 EPS relative is a generous margin
        assert abs(ref - 10 ** (-1.0 / 20)) <= 1e3 * 4 * EPS and abs(val - ref) <= 1e3 * 4 * EPS
        pred = r.contract["prediction"]
        assert format(val, ".6g") in pred and "= 1;" not in pred and "= 1 at" not in pred
        if kind == "highpass":
            assert f"s(inf) = {r.values['final_value']:.6g}" in pred


def test_oscilloscope_refuses_multisection_and_gain():
    run = run_of(SINGLE)
    lp = F.design("butterworth", 4, 1500.0)
    for ch in (E.make_chain(lpf=lp, gain_v=2.0), E.make_chain(lpf=lp, hpf=F.design("rc", 1, 10.0, kind="highpass"))):
        # wave 2 step 1: still refused (one 6.1 filter, unit gain); the message now names the integrated 6.3 routes
        with pytest.raises(ValueError, match=r"cascade_propagation.*iq_view.*dc_block_view"):
            E.if_oscilloscope(run, ch)
    with pytest.raises(ValueError, match="field"):
        E.if_oscilloscope(run, lp, field="sum")


def test_display_spectrum_of_oscilloscope_is_display_only():
    p = E.preset(SINGLE)
    osc = E.if_oscilloscope(run_of(SINGLE), p.chain())
    d = E.oscilloscope_display_spectrum(osc, n_fft=None)
    y = osc.engine_result
    ok = ~np.asarray(y.masked) & ~np.asarray(y.warm_up)
    n = int(np.count_nonzero(ok))                     # one contiguous run after warm_up in this preset
    assert d.values["resolution_hz"] == pytest.approx(1.0 / (n * p.scene.t_step_s), rel=1e-9)
    assert d.series[0].status == E.STATUS_DISPLAY_ONLY and E.DISPLAY_FFT_LABEL in d.series[0].name
    assert E.DISPLAY_FFT_LABEL in d.title
    di = E.oscilloscope_display_spectrum(osc, which="input", n_fft=4 * p.scene.n_samples, f_max_hz=2e3)
    n_in = int(np.count_nonzero(np.isfinite(np.asarray(run_of(SINGLE).stage5.total_v))))
    assert n_in == p.scene.n_samples
    assert di.values["resolution_hz"] == pytest.approx(1.0 / (n_in * p.scene.t_step_s), rel=1e-9)
    assert float(np.max(np.asarray(di.series[0].x))) <= 2e3 and di.series[0].plane == E.PLANE_MIXER
    with pytest.raises(ValueError, match="which"):
        E.oscilloscope_display_spectrum(osc, which="both")


# ---------------------------------------------------------------------------------------------- display DFT
def test_display_spectrum_bin_centred_tone():
    n, dt, a = 1000, 1e-4, 2.5
    t = np.arange(n) * dt
    f0 = 50.0 / (n * dt)                              # bin 50
    v = a * np.cos(2 * math.pi * f0 * t + 0.3)
    for win in ("rect", "hann"):
        d = E.display_spectrum(t, v, window=win)
        f, amp = np.asarray(d.series[0].x), np.asarray(d.series[0].y)
        k = int(np.argmax(amp))
        assert abs(f[k] - f0) <= 64 * EPS * f0
        assert abs(amp[k] - a) <= 1e3 * EPS * a * math.log2(n)
    d2 = E.display_spectrum(t, v, n_fft=4 * n)
    assert d2.values["resolution_hz"] == pytest.approx(1.0 / (n * dt), rel=1e-12)
    assert d2.values["bin_spacing_hz"] == pytest.approx(1.0 / (4 * n * dt), rel=1e-12)
    assert d2.values["zero_padding_factor"] == 4.0
    assert d2.values["display_label"] == E.DISPLAY_FFT_LABEL


def test_display_spectrum_refusals():
    t = np.arange(64) * 1e-3
    v = np.cos(t)
    with pytest.raises(ValueError, match="uniformly"):
        E.display_spectrum(np.r_[t[:-1], t[-1] + 1e-4], v)
    with pytest.raises(ValueError, match="masked"):
        E.display_spectrum(t, np.r_[v[:-1], np.nan])
    with pytest.raises(ValueError, match="n_fft"):
        E.display_spectrum(t, v, n_fft=32)
    with pytest.raises(ValueError, match="window"):
        E.display_spectrum(t, v, window="kaiser")
    for bad in (100.7, 128.0, True):                   # Rnb_sim-09: never silently truncated or coerced
        with pytest.raises(ValueError, match="n_fft"):
            E.display_spectrum(t, v, n_fft=bad)
    assert E.display_spectrum(t, v, n_fft=np.int64(128)).values["zero_padding_factor"] == 2.0


# -------------------------------------------------------------------------------- presets: every one runs
def test_every_preset_runs_and_matches_engine():
    budget = 0.0
    for name in E.PRESET_NAMES:
        t0 = time.perf_counter()
        p = E.preset(name)
        assert p.label == "SYNTHETIC" and p.scene.label == "SYNTHETIC"
        ch = p.chain()
        run = run_of(name)
        osc = E.if_oscilloscope(run, ch)
        fld = "total" if run.stage5.total_output_evaluated else "difference"
        kw = {} if fld == "total" else {"residual_tolerance_v": math.inf}
        y = IC.propagate(ch.lpf, run.stage5, field=fld, output_tolerance_v=p.scene.output_tolerance_v, **kw)
        assert osc.values["field"] == fld
        assert np.array_equal(np.asarray(osc.series[1].y), np.asarray(y.output_v), equal_nan=True)
        assert np.array_equal(np.asarray(osc.series[0].y),
                              np.asarray(run.stage5.total_v if fld == "total" else run.stage5.difference_v),
                              equal_nan=True)
        ls = E.line_spectrum(run, ch)
        for ln in ls.values["lines"]:
            if not ln.is_dc:
                rng = p.scene.targets[ln.target - 1][0]
                fb = beat_closed_form(p.scene, rng)
                # Stage 5 forms the beat from instantaneous frequencies near f0 (cancellation: absolute error ~ ulps
                # of f0, 1e-12 f0 is ~5000 ulps) and from delays computed in float64 (relative 1e-9 of f_b, generous)
                assert abs(ln.frequency_hz - fb) <= 1e-12 * p.scene.f0_hz + 1e-9 * fb, (name, ln)
        for inst in (E.vco_view(p.scene), E.bode(ch), E.step_response(ch), osc, ls):
            txt = E.describe(inst)
            assert all(ord(ch_) < 128 for ch_ in txt)
            for key in ("Question", "Prediction", "Axes", "Physical meaning", "Prediction vs result",
                        "Interpretation", "limitations", "NOT justified", "Conceptual question"):
                assert key in txt, (name, inst.instrument, key)
            assert inst.label == "SYNTHETIC"
            assert set(inst.values) == set(inst.value_units) == set(inst.value_kinds) == set(inst.value_status)
            assert all(st in E.STATUSES for st in inst.value_status.values())
            assert all(s.status in E.STATUSES for s in inst.series)
        if name == "lab_like_sawtooth_EXAMPLE":
            assert fld == "difference"
            with pytest.raises(ValueError, match="difference"):
                E.if_oscilloscope(run, ch, field="total")
            assert "UNKNOWN" in p.scene.note and "UNKNOWN" in p.description
            tdb = [s for s in osc.series if s.style == "band"][1]
            assert np.array_equal(np.asarray(tdb.y_lower),
                                  np.asarray(y.output_v) - np.asarray(y.total_deviation_bound_v), equal_nan=True)
        budget = max(budget, time.perf_counter() - t0)
    assert budget < 30.0                              # each preset (Stage 5 + every instrument) stays interactive


# ------------------------------------------------------------------------------------- CW: DC lines and gain
CW = "cw_stationary_target"


def test_cw_dc_line_and_negative_gain_chain():
    p = E.preset(CW)
    run = run_of(CW)
    tg = run.stage5.signal.targets
    valid = (np.isfinite(np.asarray(tg.target_difference_v)[0]) & ~np.asarray(tg.in_transition)[0]
             & ~np.asarray(run.stage5.uncertain))
    assert np.all(np.asarray(tg.difference_is_dc)[0][valid]) and np.count_nonzero(valid) == run.t_s.size
    u = np.asarray(run.stage5.difference_v)          # one target: difference_v is the target's DC value
    ls = E.line_spectrum(run, p.chain())
    (ln,) = ls.values["lines"]
    assert ln.is_dc and ln.frequency_hz == 0.0
    tdv = np.asarray(tg.target_difference_v)[0]
    assert ln.input_min_v == float(np.min(tdv)) and ln.input_max_v == float(np.max(tdv))
    val = ln.input_max_v
    assert np.max(np.abs(u - val)) <= 64 * EPS * abs(val)   # one target: the summed IF equals it up to roundoff
    h0 = h_scipy(butter_zpk(4, p.lpf.fc_hz), 0.0)[0].real
    assert abs(ln.output_max_v - h0 * val) <= 1e3 * EPS * abs(val)
    neg = E.make_chain(lpf=p.chain().lpf, gain_v=-2.0)
    (ln2,) = E.line_spectrum(run, neg).values["lines"]
    assert abs(ln2.output_min_v - (-2.0 * h0 * val)) <= 1e3 * EPS * abs(val)
    assert ln2.output_max_v <= ln2.output_min_v + 1e3 * EPS * abs(val)
    hp = E.make_chain(hpf=F.design("rc", 1, 20.0, kind="highpass"))
    (ln3,) = E.line_spectrum(run, hp).values["lines"]
    assert ln3.output_min_v == 0.0 and ln3.output_max_v == 0.0 and ln3.h_abs == 0.0
    (band,) = ls.values["sum_bands"]
    assert band.f_low_hz == pytest.approx(2 * p.scene.f0_hz, rel=1e-12)


def test_cw_highpass_total_predicts_the_sum_line():
    """Rnb_sim-01: CW preset + Butterworth-4 high-pass, field 'total'. The DC line is blocked; the sum region is ONE
    line at 2 f0 whose exact LTI steady state |H(2 f0)| A_sum must be in the prediction. Oracle: the Stage 5 sum
    amplitude times an independent scipy |H(2 f0)|; the observed peak outside warm_up must agree with it."""
    p = E.preset(CW)
    sc = p.scene
    run = run_of(CW)
    fc = E.preset_controls(CW)["fc_hz"]
    hp = F.design("butterworth", 4, fc, kind="highpass")
    osc = E.if_oscilloscope(run, hp, field="total")
    assert osc.values["field"] == "total"
    sa = np.asarray(run.stage5.signal.targets.target_sum_amplitude_v)[0]
    sf = np.asarray(run.stage5.signal.targets.target_sum_frequency_hz)[0]
    a_sum = float(np.nanmax(sa))
    f_sum = 2.0 * sc.f0_hz
    assert float(np.nanmax(sf)) == float(np.nanmin(sf)) == pytest.approx(f_sum, rel=1e-12)
    zpk = ss.butter(4, 2 * math.pi * fc, btype="high", analog=True, output="zpk")
    hs = abs(h_scipy(zpk, f_sum)[0])
    assert hs > E.PASS_LEVEL                          # 2 kHz = 8 f_c: the high-pass passes the sum line
    (band,) = osc.values["sum_bands"]
    assert band.is_line and band.f_low_hz == band.f_high_hz
    (ln,) = osc.values["lines"]
    assert ln.is_dc and ln.output_max_v == 0.0 and ln.output_min_v == 0.0   # H(0) = 0 exactly (zeros at s = 0)
    # |H| from two independent float64 evaluations of an order-4 zpk product: a few ulps per factor; 1e3 x 4 EPS is a
    # generous relative margin for the product of 4 factors and the magnitude
    pred = osc.values["predicted_steady_state_peak_v"]
    assert abs(pred - hs * a_sum) <= 1e3 * 4 * EPS * a_sum
    assert osc.values["predicted_sum_lines_peak_v"] == pred and osc.values["predicted_difference_lines_peak_v"] == 0.0
    assert osc.values["sum_chirp_edge_factor_v"] == ()
    # observed peak outside warm_up: |y - y_ss| <= eps_y (warm_up definition: start-up memory below eps_y) + the
    # numerical bound; the sampled maximum of a sinusoid lies within half a sample of a crest, so it is
    # >= A cos(pi f dt) when the run spans at least one period
    y = osc.engine_result
    ok = ~np.asarray(y.masked) & ~np.asarray(y.warm_up)
    assert np.count_nonzero(ok) * sc.t_step_s > 1.0 / f_sum
    obs = osc.values["observed_peak_outside_warm_up_v"]
    e = sc.output_tolerance_v + float(np.max(np.asarray(y.output_error_bound_v)[ok]))
    assert hs * a_sum * math.cos(math.pi * f_sum * sc.t_step_s) - e <= obs <= hs * a_sum + e
    txt = osc.contract["prediction"] + osc.contract["comparison"]
    assert "sum LINE" in txt and "passed" in txt and "attenuated" not in txt and "chirp" not in txt
    # the same region in the line spectrum is named a line, not a chirp
    ls = E.line_spectrum(run, hp)
    spans = [s for s in ls.series if s.style == "span"]
    assert len(spans) == 1 and "a line" in spans[0].name and "chirp" not in spans[0].name
    # field 'difference': the sum region is bounded, not propagated, so it is not in the prediction
    osd = E.if_oscilloscope(run, hp, field="difference")
    assert osd.values["predicted_steady_state_peak_v"] == 0.0 and osd.values["predicted_sum_lines_peak_v"] == 0.0
    yd = osd.engine_result
    assert osd.value_status["residual_bound_max_v"] == (
        E.STATUS_CERTIFIED if yd.enclosure_basis["residual_bound_v"] == IC.ENCLOSURE_BASIS_CERTIFIED
        else E.STATUS_NOT_CERTIFIED)
    assert dict(osd.values["residual_bound_max_v"]) == {k: float(np.max(v)) for k, v in yd.residual_bound_v.items()}


def test_sawtooth_highpass_chirp_and_whole_record_warm_up():
    """Rnb_sim-01 (b, d): single-target sawtooth + Butterworth-4 high-pass 500 Hz, field 'total'. The sum region is
    a chirp: its edge factor is reported separately (not a bound, not added to the prediction) and worded from the
    computed |H| (here it passes); the REST start-up memory covers the whole record, which the comparison says."""
    run = run_of(SINGLE)
    hp = F.design("butterworth", 4, 500.0, kind="highpass")
    osc = E.if_oscilloscope(run, hp)
    assert osc.values["field"] == "total"
    (band,) = osc.values["sum_bands"]
    assert not band.is_line and band.f_high_hz > band.f_low_hz
    zpk = ss.butter(4, 2 * math.pi * 500.0, btype="high", analog=True, output="zpk")
    he = np.abs(h_scipy(zpk, [band.f_low_hz, band.f_high_hz]))
    assert np.all(he > E.PASS_LEVEL)
    ((tgt, fac),) = osc.values["sum_chirp_edge_factor_v"]
    assert tgt == 1 and abs(fac - float(np.max(he)) * band.amplitude_max_v) <= 1e3 * 4 * EPS * band.amplitude_max_v
    assert osc.value_status["sum_chirp_edge_factor_v"] == E.STATUS_INDICATOR
    assert osc.values["predicted_steady_state_peak_v"] == osc.values["predicted_difference_lines_peak_v"]
    assert osc.values["predicted_sum_lines_peak_v"] == 0.0
    assert "sum CHIRP" in osc.contract["prediction"] and "passed" in osc.contract["prediction"]
    assert "attenuated" not in osc.contract["prediction"] and "NOT included" in osc.contract["prediction"]
    y = osc.engine_result
    assert np.all(np.asarray(y.warm_up) | np.asarray(y.masked)) and osc.values["observed_peak_outside_warm_up_v"] is None
    assert "warm_up covers every unmasked instant" in osc.contract["comparison"]
    # a low-pass at 1.5 kHz attenuates the same chirp: the wording follows the computed factor
    lp = E.if_oscilloscope(run, E.preset(SINGLE).chain())
    (b2,) = lp.values["sum_bands"]
    assert max(b2.h_abs_low, b2.h_abs_high) < E.PASS_LEVEL and "attenuated (|H| < -3 dB)" in lp.contract["prediction"]


def test_oscilloscope_engine_options_and_run_reuse():
    """Rnb_sim-13: engine_options are passed unchanged to if_chain.propagate (keys set by the adapter refused);
    run_instrument accepts a precomputed run of the same preset scene and refuses one of another scene."""
    p = E.preset(CW)
    run = run_of(CW)
    a = E.if_oscilloscope(run, p.chain(), engine_options={"transition_policy": "filter"})
    y = IC.propagate(p.chain().lpf, run.stage5, field="total", output_tolerance_v=p.scene.output_tolerance_v,
                     transition_policy="filter")
    assert np.array_equal(np.asarray(a.series[1].y), np.asarray(y.output_v), equal_nan=True)
    with pytest.raises(ValueError, match="engine_options"):
        E.if_oscilloscope(run, p.chain(), engine_options={"output_tolerance_v": 1.0})
    with pytest.raises(ValueError):                   # engine refusal propagates unchanged
        E.if_oscilloscope(run, p.chain(), engine_options={"transition_policy": "no such policy"})
    b = E.run_instrument("if_oscilloscope", CW, run=run)
    assert np.array_equal(np.asarray(b.series[1].y), np.asarray(y.output_v), equal_nan=True)
    with pytest.raises(ValueError, match="not a run of this preset"):
        E.run_instrument("line_spectrum", SINGLE, run=run)


def test_run_instrument_controls():
    p = E.preset(CW)
    osc = E.run_instrument("if_oscilloscope", CW, fc_hz=300.0)
    y = IC.propagate(F.design("butterworth", 4, 300.0), run_of(CW).stage5, field="total",
                     output_tolerance_v=p.scene.output_tolerance_v)
    assert np.array_equal(np.asarray(osc.series[1].y), np.asarray(y.output_v), equal_nan=True)
    b = E.run_instrument("bode", CW, family="rc", fc_hz=100.0)
    assert "rc-1" in b.values["chain"]
    b2 = E.run_instrument("bode", CW, family="chebyshev1", ripple_db=0.5)
    assert "ripple 0.5 dB" in b2.values["chain"]
    st = E.run_instrument("step_response", CW, kind="highpass", order=2)
    assert st.values["section"].startswith("hpf")
    with pytest.raises(ValueError):
        E.run_instrument("bode", CW, order=F.MAX_ORDER + 1)
    d = E.preset_controls(CW)
    assert d["family"] == "butterworth" and d["fc_hz"] == 250.0
    names = {c.name for c in E.CONTROLS["common"]}
    assert {"preset", "family", "order", "fc_hz", "kind", "ripple_db"} <= names


# ------------------------------------------------------------------------------- near / far: two lines
NEARFAR = "two_targets_near_far_vs_cutoff"


def test_line_spectrum_near_far_vs_cutoff():
    p = E.preset(NEARFAR)
    sc = p.scene
    run = run_of(NEARFAR)
    ls = E.line_spectrum(run, p.chain())
    lines = sorted(ls.values["lines"], key=lambda x: x.target)
    assert [ln.target for ln in lines] == [1, 2]
    assert all(ln.dwell_fraction == 1.0 for ln in lines)   # the record lies inside the steady part of one ramp
    fbs =[beat_closed_form(sc, r) for r, _g in sc.targets]
    cs, resid, _dc = tone_fit(np.asarray(run.t_s), np.asarray(run.stage5.difference_v), fbs)
    zpk = butter_zpk(4, p.lpf.fc_hz)
    for ln, fb, c in zip(lines, fbs, cs):
        assert abs(ln.frequency_hz - fb) <= 1e-12 * fb
        tol_a = 4 * resid + 64 * EPS * abs(c)
        assert abs(ln.input_max_v - abs(c)) <= tol_a
        hs = abs(h_scipy(zpk, fb)[0])
        assert abs(ln.output_max_v - hs * abs(c)) <= hs * tol_a + 1e3 * 4 * EPS * abs(c)
    assert fbs[0] < p.lpf.fc_hz < fbs[1]
    assert lines[0].h_abs > 0.99 and lines[1].h_abs < 0.2   # Butterworth-4: 1/sqrt(1 + (f/fc)^8) at 0.46 and 1.66 fc
    assert lines[0].h_abs == pytest.approx(1 / math.sqrt(1 + (fbs[0] / p.lpf.fc_hz) ** 8), rel=1e3 * EPS)
    assert lines[1].h_abs == pytest.approx(1 / math.sqrt(1 + (fbs[1] / p.lpf.fc_hz) ** 8), rel=1e3 * EPS)
    osc = E.if_oscilloscope(run, p.chain())
    pred = sum(ln.output_max_v for ln in lines)
    assert osc.values["predicted_steady_state_peak_v"] == pytest.approx(pred, rel=4 * EPS)


def test_oscilloscope_two_tones_vs_exact_modal_response_from_rest():
    """Rnb_sim-12 (b): independent physics oracle for the two-tone near/far preset (field 'difference'): the exact
    response from rest of the two fitted Stage 5 tones through the modal form of an independent scipy Butterworth
    (same derivation as the single-target oracle, summed over the tones by linearity)."""
    p = E.preset(NEARFAR)
    sc = p.scene
    run = run_of(NEARFAR)
    osc = E.if_oscilloscope(run, p.chain(), field="difference")
    y = osc.engine_result
    t = np.asarray(run.t_s)
    fbs = [beat_closed_form(sc, r) for r, _g in sc.targets]
    cs, resid, dc = tone_fit(t, np.asarray(run.stage5.difference_v), fbs)
    amp = float(sum(abs(c) for c in cs))
    assert resid <= 1e-9 * amp                        # the difference region is exactly two tones inside one ramp
    pol, res = residues(butter_zpk(4, p.lpf.fc_hz))
    t0 = t[0]
    y_exact = np.zeros_like(t)
    for fb, c in zip(fbs, cs):
        w = 2 * math.pi * fb
        hb = complex(np.sum(res / (1j * w - pol)))
        tr = np.exp(np.outer(t - t0, pol)) @ (res * c * np.exp(1j * w * t0) / (1j * w - pol))
        y_exact += np.real(hb * c * np.exp(1j * w * t) - tr)
    # oracle error: ||h||_1 (resid + |dc|) with the modal bound ||h||_1 <= sum |r_i|/|Re p_i|, plus float64 evaluation
    # of both sides (1e4 EPS per unit amplitude, as in the single-tone oracle)
    l1 = float(np.sum(np.abs(res) / np.abs(pol.real)))
    tol_oracle = l1 * (resid + abs(dc)) + 1e4 * EPS * amp * (1.0 + l1)
    ok = ~np.asarray(y.masked)
    err = np.abs(np.asarray(y.output_v)[ok] - y_exact[ok])
    assert np.all(err <= np.asarray(y.output_error_bound_v)[ok] + tol_oracle), float(np.max(err))


def test_line_spectrum_multi_ramp_record_and_line_limit(monkeypatch):
    """A record over several repetitions: beat lines at S D_i (closed form), the idle DC line of the near target,
    transitions excluded and reported; with the line limit lowered below the count the spectrum is refused."""
    base = E.preset(SINGLE).scene
    sc = E.Scene("several ramps", "sawtooth", base.f0_hz, base.bandwidth_hz, base.chirp_s, base.idle_s,
                 base.k_v_hz_per_v, base.c_m_per_s, ((0.8, 1.0), (1.3, 0.5)), base.rx_delay_s, base.lo_delay_s,
                 0.0, 2e-5, 4001)
    _CACHE.clear()
    gc.collect()
    run = E.simulate(sc)
    ch = E.preset(SINGLE).chain()
    ls = E.line_spectrum(run, ch)
    lines = ls.values["lines"]
    for tgt in (1, 2):
        mine = [ln for ln in lines if ln.target == tgt]
        tones = [ln for ln in mine if not ln.is_dc]
        assert len(tones) == 1
        fb = beat_closed_form(sc, sc.targets[tgt - 1][0])
        assert abs(tones[0].frequency_hz - fb) <= 1e-12 * fb
        assert sum(ln.dwell_fraction for ln in mine) < 1.0
    # target 1: D = 1.75 ms < T_idle = 2.25 ms, so both instants lie in the idle for 0.5 ms per repetition (DC line)
    assert any(ln.is_dc for ln in lines if ln.target == 1)
    trans = dict(ls.values["transition_fraction_per_target"])
    assert trans[1] > 0.0 and trans[2] > 0.0
    monkeypatch.setattr(E, "MAX_LINES_PER_TARGET", 1)
    with pytest.raises(ValueError, match="not piecewise constant"):
        E.line_spectrum(run, ch)
    del run
    gc.collect()


def test_line_grouping_helper():
    """The grouping bookkeeping behind the lines (wave-1 stationary scenes give one value per region, so cluster
    boundaries are exercised here directly): runs of sorted values with gaps <= tol form one group."""
    vals = np.array([2.0, 1.0, 5.0, 2.0 + 1e-13, 1.0, 2.0])
    groups = [sorted(vals[g].tolist()) for g in E._group(vals, 1e-12)]
    assert groups == [[1.0, 1.0], [2.0, 2.0, 2.0 + 1e-13], [5.0]]
    idx = E._group(vals, 1e-12)
    assert sorted(np.concatenate(idx).tolist()) == list(range(vals.size))      # a partition of the indices
    assert E._group(np.array([]), 1.0) == []
    assert [len(g) for g in E._group(np.array([0.0, 0.5, 1.0]), 0.6)] == [3]   # chained gaps below tol: one group


def test_line_spectrum_refuses_a_chained_sweep():
    """Rnb_sim-10: a beat that sweeps in steps smaller than the grouping tolerance chains into one group; its total
    spread exceeds the tolerance, so it is a chirp and the analytic line spectrum is refused (never shown as one line
    at its mean frequency). Stage 5 descriptors are replaced by a minimal stand-in (wave 1 has no such scene)."""
    from types import SimpleNamespace as NS
    sc = E.preset(SINGLE).scene
    n = 64
    tol = E.LINE_REL_TOL * float(E.make_waveform(sc).f_max)
    def fake(freqs):
        one = lambda a: np.asarray(a, float)[None, :]     # noqa: E731
        tg = NS(observed_frequency_hz=one(freqs), target_difference_envelope_v=one(np.ones(n)),
                target_difference_v=one(np.ones(n)), in_transition=np.zeros((1, n), bool),
                difference_is_dc=np.zeros((1, n), bool), target_sum_frequency_hz=one(np.full(n, 3e3)),
                target_sum_amplitude_v=one(np.ones(n)))
        return E.SceneRun(scene=sc, t_s=E.time_axis(sc)[:n], stage5=NS(signal=NS(targets=tg),
                                                                     uncertain=np.zeros(n, bool)))
    ch = E.preset(SINGLE).chain()
    sweep = 700.0 + 0.5 * tol * np.arange(n)          # consecutive steps tol/2, total spread 31.5 tol
    with pytest.raises(ValueError, match="sweeps"):
        E.line_spectrum(fake(sweep), ch)
    flat = np.full(n, 700.0) + 0.5 * tol * (np.arange(n) % 2)   # spread tol/2 <= tol: one line
    (ln,) = E.line_spectrum(fake(flat), ch).values["lines"]
    assert ln.n_instants == n and abs(ln.frequency_hz - 700.0) <= tol


# ====================================================================================== wave 2 step 1 instruments
# Two oracles per instrument: (a) CONSISTENCY - the adapter output equals the direct engine call on the same inputs
# (bitwise for arrays the adapter only forwards); (b) INDEPENDENT physics written here (scipy designs, closed forms,
# scipy.special.jv, scipy.signal.lsim, scipy.integrate.quad). Every tolerance is justified where it is set.
WAVE2_FORMER_HOOKS = ("iq_view", "noise_psd", "snr_meter", "aaf_table", "cascade_propagation", "moving_target_view")


def _check_result(r, instrument):
    """Common contract of every wave-2 result: instrument name, SYNTHETIC label, the ten contract items non-empty,
    every value has a unit / kind / status entry with a valid status, every series status valid, describe() is ASCII
    and plot() draws on a caller Figure (Agg) with the SYNTHETIC suptitle."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    assert r.instrument == instrument and r.label == "SYNTHETIC"
    assert set(r.contract) == {"question", "prediction", "axes", "meaning", "comparison", "interpretation",
                               "limitations", "justified", "not_justified", "conceptual_question"}
    assert all(isinstance(v, str) and v.strip() for v in r.contract.values())
    assert set(r.values) == set(r.value_units) == set(r.value_kinds) == set(r.value_status)
    assert all(s in E.STATUSES for s in r.value_status.values())
    assert all(s.status in E.STATUSES for s in r.series)
    txt = E.describe(r)
    txt.encode("ascii")
    fig = Figure()
    assert E.plot(r, fig=fig) is fig and "SYNTHETIC" in fig._suptitle.get_text()
    assert len(fig.axes) == max(1, len(r.panels))


def test_wave2_api_hooks_presets_and_controls():
    assert tuple(E.HOOK_FUNCTIONS) == () and tuple(E.WAVE2_HOOKS) == ()          # wave 2 step 2: no hook left
    assert set(E.INTEGRATED_HOOKS) == set(WAVE2_FORMER_HOOKS) | {"stage6_simulate"}
    for name in WAVE2_FORMER_HOOKS:                       # former hooks are now real functions (no NotImplemented)
        assert callable(getattr(E, name)) and name not in E.HOOK_FUNCTIONS
    assert E.ALL_INSTRUMENTS == E.INSTRUMENTS + E.WAVE2_INSTRUMENTS and len(set(E.ALL_INSTRUMENTS)) == 18
    assert not set(E.PRESET_NAMES) & set(E.WAVE2_PRESET_NAMES)
    for ins in E.WAVE2_INSTRUMENTS:
        assert ins in E.CONTROLS and E.instrument_presets(ins), ins
    for p in E.wave2_presets():
        assert p.label == "SYNTHETIC" and p.instruments and set(p.instruments) <= set(E.WAVE2_INSTRUMENTS)
        assert "EXAMPLE" in p.description
    for name in E.PRESET_NAMES:                           # wave-1 presets keep serving exactly the wave-1 instruments
        assert E.preset(name).applicable() == E.INSTRUMENTS
    with pytest.raises(ValueError, match="does not serve"):
        E.run_instrument("snr_meter", E.PRESET_NAMES[0])
    with pytest.raises(ValueError, match="does not serve"):
        E.run_instrument("if_oscilloscope", "noisy_cw_target")
    with pytest.raises(ValueError, match="unknown instrument"):
        E.instrument_presets("radar")
    assert E.SCOPE.count("stage6.simulate") == 1 and "wave 2 steps 1 and 2" in E.SCOPE


@pytest.mark.parametrize("kw,words", [
    (dict(waveform="square"), "waveform"),
    (dict(waveform="triangle", bandwidth_hz=4e3, chirp_s=1e-2, idle_s=1e-3), "idle_s"),
    (dict(waveform="cw", bandwidth_hz=1e3), "bandwidth_hz"),
    (dict(waveform="sfcw", step_hz=500.0, n_steps=0, dwell_s=1e-3), "n_steps"),
    (dict(waveform="sawtooth", bandwidth_hz=4e3, chirp_s=1e-2, n_steps=3), "n_steps"),
    (dict(targets=((1.0, 1.0),)), "triple"),
    (dict(targets=((1.0, 1.0, 1000.0),), c_m_per_s=1000.0), "velocity_mps"),
    (dict(targets=((1.0, 1.5, 0.0),)), "reflection"),
    (dict(delay_model="relativistic"), "delay_model"),
    (dict(iq=(0.0, 0.0, 0.0)), "iq"),
    (dict(iq=(0.0, 2.0, 0.0, 0.0)), "phase_error"),
    (dict(noise=(1e-6, 1e3, 0.0, 0.0)), "noise"),
    (dict(n_samples=5), "n_samples"),
])
def test_extended_scene_refusals(kw, words):
    base = dict(name="x", waveform="cw", f0_hz=1e3)
    base.update(kw)
    with pytest.raises(ValueError, match=words):
        E.ExtendedScene(**base)


# ----------------------------------------------------------------------------- W1 moving targets / triangle / SFCW
@pytest.mark.parametrize("name", ["moving_target_sawtooth", "triangle_moving_target", "sfcw_stationary_target"])
def test_moving_target_view_equals_propagate_extended(name):
    """(a) adapter == if_motion.propagate_extended on the same run and filter (bitwise arrays, same predictions);
    status CERTIFIED iff the engine basis is certified and the bound is unconditional. (b) independent: |H(f_b)| of
    every segment from an independent scipy Butterworth (rtol 4e3 EPS: two float64 evaluations of the same rational
    function, condition ~ order); Doppler of a receding constant-velocity target inside the exact bracket
    [2 v f_min / (c + v), 2 v f_max / (c - v)] with sign < 0 (f_D > 0 approaching); SFCW dwell prediction = H(0) x
    level with H(0) = 1 for a Butterworth low-pass (exact up to 4 EPS of the level)."""
    p = E.preset(name)
    run = run_of(name)
    r = E.moving_target_view(run, p.chain())
    _check_result(r, "moving_target_view")
    filt = F.design(p.lpf.family, p.lpf.order, p.lpf.fc_hz)
    ext = MO.propagate_extended(filt, run.stage5, field="difference", output_tolerance_v=p.scene.output_tolerance_v,
                                settling_policy="flag")
    y = r.engine_result.filtered
    for k in ("output_v", "output_error_bound_v", "warm_up", "masked"):
        assert np.array_equal(np.asarray(getattr(y, k)), np.asarray(getattr(ext.filtered, k)), equal_nan=True), k
    assert np.array_equal(np.asarray(r.engine_result.total_deviation_bound_v), np.asarray(ext.total_deviation_bound_v))
    assert len(r.values["segment_predictions"]) == len(ext.predictions)
    assert len(r.values["sfcw_dwells"]) == len(ext.dwells)
    cert = y.enclosure_basis["output_error_bound_v"] == IC.ENCLOSURE_BASIS_CERTIFIED
    expect = "CERTIFIED" if (cert and not ext.output_bound_conditional) else "NOT_CERTIFIED"
    assert r.value_status["max_output_error_bound_v"] == expect
    assert r.values["output_bound_conditional"] == bool(ext.output_bound_conditional)
    band = [s for s in r.series if s.style == "band" and "output_error_bound_v" in s.name][0]
    assert band.status == expect
    # RFE-05: the settling instant is the engine's kind-'bound' value inf{tau : 2 U_in Theta_bar(tau) <= tol} built on
    # the DERIVED Theta_bar tails -> status BOUND (never DETERMINISTIC, never CERTIFIED); kind from the engine result
    assert repr(r.values["settling_time_s"]) == repr(ext.settling_time_s)
    assert ext.kinds["settling_time_s"] == "bound" == r.value_kinds["settling_time_s"]
    assert r.value_status["settling_time_s"] == E.STATUS_BOUND
    zpk = butter_zpk(p.lpf.order, p.lpf.fc_hz)
    sc = p.scene
    w = E.make_waveform(sc)
    for sp_ in ext.predictions:
        if math.isfinite(sp_.beat_frequency_hz):
            hs = abs(h_scipy(zpk, abs(sp_.beat_frequency_hz))[0])
            assert abs(sp_.amplitude_factor - hs) <= 4e3 * EPS * max(hs, 1e-300)
        v = sc.targets[sp_.target - 1][2]
        if v > 0.0:
            c = sc.c_m_per_s
            lo, hi = 2 * v * float(w.f_min) / (c + v), 2 * v * float(w.f_max) / (c - v)
            assert sp_.doppler_frequency_hz < 0.0 and lo * (1 - 1e-12) <= -sp_.doppler_frequency_hz <= hi * (1 + 1e-12)
    if name == "triangle_moving_target":
        assert {sp_.segment_label for sp_ in ext.predictions} >= {"up", "down"} or len(ext.predictions) >= 2
    for d in ext.dwells:
        if d.settled and d.dc_level:
            assert abs(d.predicted_output_v - d.level_v) <= 4 * EPS * abs(d.level_v)
    if name == "sfcw_stationary_target":
        assert ext.dwells and r.values["settling_short"] is not None


def test_moving_target_view_conditional_bound_is_not_certified():
    """Field 'total': 6.2b declares the Stage 5 total_error_bound_v as an ESTIMATED term (D-J), so the output bound is
    CONDITIONAL even though its enclosure basis is the certified 5.1 basis. The adapter must then label the bound
    NOT_CERTIFIED (value status and the band series), never CERTIFIED. The scene is the moving_target_sawtooth preset
    with output_tolerance_v raised to 1 V only so that the engine accepts the field-total FOH term (0.35 V at
    dt = 7.6 us, refused at the preset's 0.05 V); the tolerance is a caller statement that does not enter the bound or
    the status. Oracle: the direct if_motion.propagate_extended call on the same run (same conditional flag, same
    arrays) and the basis string of its own FilteredIF."""
    p = E.preset("moving_target_sawtooth")
    sc = dataclasses.replace(p.scene, output_tolerance_v=1.0)
    run = E.simulate(sc)
    r = E.moving_target_view(run, p.chain(), field="total")
    filt = F.design(p.lpf.family, p.lpf.order, p.lpf.fc_hz)
    ext = MO.propagate_extended(filt, run.stage5, field="total", output_tolerance_v=1.0, settling_policy="flag")
    assert ext.output_bound_conditional is True
    assert ext.filtered.enclosure_basis["output_error_bound_v"] == IC.ENCLOSURE_BASIS_CERTIFIED
    assert np.array_equal(np.asarray(r.engine_result.filtered.output_error_bound_v),
                          np.asarray(ext.filtered.output_error_bound_v), equal_nan=True)
    assert r.values["output_bound_conditional"] is True
    assert r.value_status["max_output_error_bound_v"] == "NOT_CERTIFIED"
    bands = [s for s in r.series if s.style == "band" and "output_error_bound_v" in s.name]
    assert bands and all(s.status == "NOT_CERTIFIED" for s in bands)


def test_moving_target_view_refusals():
    run = run_of("moving_target_sawtooth")
    lp = F.design("butterworth", 4, 1500.0)
    with pytest.raises(ValueError, match="ONE 6.1 filter"):
        E.moving_target_view(run, E.make_chain(lpf=lp, gain_v=2.0))
    with pytest.raises(ValueError, match="engine_options"):
        E.moving_target_view(run, lp, engine_options={"field": "total"})
    with pytest.raises(ValueError, match="ExtendedScene"):
        E.moving_target_view(run_of(SINGLE), lp)
    with pytest.raises(ValueError, match="wave-2 instruments"):
        E.if_oscilloscope(run_of("moving_target_sawtooth"), lp)


# ----------------------------------------------------------------------- W2 respiration equivalent input (6.2b)
RESP = "respiration_cw_equivalent_input"


def _ja_coefficients(spec, n):
    """Independent Jacobi-Anger coefficients of u = dc + A cos(phi0 + beta sin(w t)) = Re a_0 + sum_{n>=1} 2 Re(a_n
    e^{j n w t}): a_n = (A/2)(e^{j phi0} J_n(beta) + e^{-j phi0} J_{-n}(beta)), a_0 = dc + A cos(phi0) J_0(beta)
    (derived here from e^{j beta sin x} = sum J_n(beta) e^{j n x}); beta = 4 pi x_r / lambda."""
    beta = 4 * math.pi * spec.displacement_m / spec.wavelength_m
    k = np.arange(n + 1)
    A, ph = spec.amplitude_v, spec.phase0_rad
    a = 0.5 * A * (np.exp(1j * ph) * SPEC.jv(k, beta) + np.exp(-1j * ph) * SPEC.jv(-k, beta))
    a[0] = spec.dc_v + A * math.cos(ph) * SPEC.jv(0, beta)
    return a, beta


def test_respiration_view_equals_engine_and_jacobi_anger():
    """(a) adapter == if_motion.filter_equivalent_input (bitwise output, bound and steady state). (b) independent:
    the input samples equal dc + A cos(phi0 + beta sin(w t)) (numpy, atol 64 EPS (|dc| + |A| (1 + beta)): rounding
    of two cos / sin evaluations); the input coefficients equal the scipy.special.jv closed form (atol 1e-12 |A|:
    the engine's DFT Bessel values are exact to ~1e-15, alias bound reported far below); the output coefficients equal
    H(j 2 pi n f_r) a_n with H from an independent scipy Butterworth (rtol 1e-9)."""
    p = E.preset(RESP)
    spec = p.respiration
    r = E.respiration_view(spec, p.chain_lpf_only())
    _check_result(r, "respiration_view")
    inp = MO.respiration_if_input(np.array(spec.time_axis()), amplitude_v=spec.amplitude_v,
                                  wavelength_m=spec.wavelength_m, displacement_m=spec.displacement_m,
                                  rate_hz=spec.rate_hz, phase0_rad=spec.phase0_rad, dc_v=spec.dc_v)
    eq = MO.filter_equivalent_input(F.design("butterworth", 4, 1.0), inp, output_tolerance_v=spec.output_tolerance_v)
    for k in ("output_v", "output_error_bound_v", "warm_up"):
        assert np.array_equal(np.asarray(getattr(r.engine_result.filtered, k)), np.asarray(getattr(eq.filtered, k)))
    assert np.array_equal(np.asarray(r.engine_result.steady_state_v), np.asarray(eq.steady_state_v))
    t = np.asarray(spec.time_axis())
    beta = 4 * math.pi * spec.displacement_m / spec.wavelength_m
    u = spec.dc_v + spec.amplitude_v * np.cos(spec.phase0_rad + beta * np.sin(2 * math.pi * spec.rate_hz * t))
    assert np.max(np.abs(np.asarray(r.series[0].y) - u)) <= 64 * EPS * (abs(spec.dc_v) + abs(spec.amplitude_v)
                                                                      * (1 + beta)) * (1 + np.max(t))
    pred = r.engine_result.prediction
    a, beta2 = _ja_coefficients(spec, int(pred.n_max))
    assert abs(r.values["beta_rad"] - beta2) <= 8 * EPS * beta2
    assert np.max(np.abs(np.asarray(pred.input_coefficients_v) - a)) <= 1e-12 * abs(spec.amplitude_v)
    h = h_scipy(butter_zpk(4, 1.0), np.arange(pred.n_max + 1) * spec.rate_hz)
    np.testing.assert_allclose(np.asarray(pred.output_coefficients_v), h * a, rtol=1e-9,
                               atol=1e-12 * abs(spec.amplitude_v))
    assert "not an end-to-end respiratory target simulation" in r.values["model"]
    with pytest.raises(ValueError, match="ONE 6.1 filter"):
        E.respiration_view(spec, p.chain())


def _scipy_chain_ss(order_lp, fc_lp, order_hp, fc_hp):
    """Independent state space of HPF (Butterworth) x LPF (Butterworth) from scipy designs (zpk concatenation)."""
    z1, p1, k1 = ss.butter(order_hp, 2 * math.pi * fc_hp, btype="high", analog=True, output="zpk")
    z2, p2, k2 = ss.butter(order_lp, 2 * math.pi * fc_lp, btype="low", analog=True, output="zpk")
    return ss.zpk2ss(np.r_[z1, z2], np.r_[p1, p2], k1 * k2), (np.r_[z1, z2], np.r_[p1, p2], k1 * k2)


def test_cascade_propagation_equals_propagate_chain_and_lsim():
    """(a) adapter == if_iq.propagate_chain with the DERIVED declarations of if_motion.respiration_if_input (bitwise),
    and its steady state == if_motion.cw_harmonic_prediction(chain).evaluate. (b) independent: scipy.signal.lsim of an
    independent scipy realization (HPF x LPF zpk -> ss) from rest with LINEAR input interpolation, which is the exact
    response to the same first-order-hold input as method P; atol 1e-8 max|u| covers float64 accumulation over 4000
    steps of two different realizations (state-transition rounding ~ 1e-15 per step, condition of the slow 0.1 Hz
    HPF modes ~ 1e2). Bound status BOUND (DERIVED declarations; 6.3 does not label it certified)."""
    p = E.preset(RESP)
    spec = p.respiration
    ch = p.chain()
    r = E.cascade_propagation(spec, ch)
    _check_result(r, "cascade_propagation")
    inp = spec.engine_input()
    res = IQF.propagate_chain(ch, np.array(inp.t_s), np.array(inp.u_v), input_sup_v=inp.sup_bound_v,
                              input_lipschitz_v_per_s=inp.lipschitz_bound_v_per_s,
                              curvature_v_per_s2=inp.curvature_bound_v_per_s2, input_error_bound_v=0.0,
                              output_tolerance_v=spec.output_tolerance_v)
    for k in ("output_v", "output_error_bound_v", "warm_up", "masked"):
        assert np.array_equal(np.asarray(getattr(r.engine_result, k)), np.asarray(getattr(res, k)))
    yss = MO.cw_harmonic_prediction(ch, inp).evaluate(np.array(inp.t_s))
    ser = [s for s in r.series if s.name.startswith("Jacobi-Anger")][0]
    assert np.array_equal(np.asarray(ser.y), yss)
    assert r.value_status["max_output_error_bound_v"] == "BOUND"
    (A, B, C, D), _zpk = _scipy_chain_ss(4, 1.0, 2, 0.1)
    t = np.asarray(inp.t_s)
    _t, y_l, _x = ss.lsim((A, B, C, D), np.asarray(inp.u_v), t - t[0], interp=True)
    umax = float(np.max(np.abs(inp.u_v)))
    assert np.max(np.abs(np.asarray(res.output_v) - y_l)) <= 1e-8 * umax


def test_respiration_distortion_equals_engine_and_scipy():
    """(a) adapter == if_iq.cw_respiration_prediction for both chains (arrays equal). (b) independent: |H(n f_r)| of
    both chains from scipy designs (rtol 1e-9); the HPF removes the DC term (|H(0)| = 0 exactly: zeros at s = 0);
    the unfiltered I(t) equals A cos(phi0 + beta sin(w t)) (no dc term in the 6.3 model) within the module's PROVEN
    truncation bound plus 1e-12 |A| (Bessel evaluation) - the truncation bound is the claim under test, not a
    tolerance of the module's own arithmetic."""
    p = E.preset(RESP)
    spec = p.respiration
    r = E.respiration_distortion(spec, p.chain_lpf_only(), p.chain(), n_points=401)
    _check_result(r, "respiration_distortion")
    p1, p2 = r.engine_result
    beta = 4 * math.pi * spec.displacement_m / spec.wavelength_m
    Ac = spec.amplitude_v * complex(math.cos(spec.phase0_rad), math.sin(spec.phase0_rad))
    d1 = IQF.cw_respiration_prediction(p.chain_lpf_only(), beta_rad=beta, amplitude_v=Ac, f_r_hz=spec.rate_hz)
    for k in ("h", "c_i", "c_i_filtered", "amplitude_ratio"):
        np.testing.assert_allclose(np.asarray(getattr(p1, k)), np.asarray(getattr(d1, k)), rtol=16 * EPS, atol=0)
    f = np.asarray(p1.frequency_hz)
    np.testing.assert_allclose(np.asarray(p1.amplitude_ratio), np.abs(h_scipy(butter_zpk(4, 1.0), f)), rtol=1e-9)
    _ss2, zpk2 = _scipy_chain_ss(4, 1.0, 2, 0.1)
    np.testing.assert_allclose(np.asarray(p2.amplitude_ratio)[1:], np.abs(h_scipy(zpk2, f[1:])), rtol=1e-9)
    assert p2.amplitude_ratio[0] == 0.0 and r.values["dc_output_lpf_hpf_v"] == 0.0
    t = np.asarray(r.series[0].x)
    i0 = spec.amplitude_v * np.cos(spec.phase0_rad + beta * np.sin(2 * math.pi * spec.rate_hz * t))
    assert np.max(np.abs(np.asarray(r.series[0].y) - i0)) <= p1.truncation_bound_v + 1e-12 * abs(spec.amplitude_v)


# --------------------------------------------------------------------------------------- W4 I/Q and image (6.3)
def _irr_closed_form(eps_g, phi):
    """Image-to-desired power ratio of a quadrature mixer with gain ratio g = 1 + eps and phase error phi:
    (1 - 2 g cos phi + g^2) / (1 + 2 g cos phi + g^2) (standard result; symmetric in g <-> 1/g and phi <-> -phi, so
    it does not depend on which branch carries the error)."""
    g = 1.0 + eps_g
    return (1 - 2 * g * math.cos(phi) + g * g) / (1 + 2 * g * math.cos(phi) + g * g)


def test_iq_view_equals_filter_iq_and_mixer_image_closed_form():
    """(a) adapter == if_iq.filter_iq(chain_i, chain_q, stage5) (bitwise branch outputs, bounds, predictions).
    (b) independent: image_ratio_mixer equals the closed-form IRR of the configured imbalance (rtol 1e-12: a few
    float64 operations on numbers of order 1); each target line frequency equals the closed-form beat S (2R/c +
    tau_rx - tau_lo) (rtol 1e-9, the engine's per-target descriptor grid rounding)."""
    name = "iq_imbalanced_sawtooth"
    p = E.preset(name)
    run = run_of(name)
    r = E.iq_view(run, p.chain(), p.chain_q())
    _check_result(r, "iq_view")
    d = IQF.filter_iq(p.chain(), p.chain_q(), run.stage5, output_tolerance_v=p.scene.output_tolerance_v)
    for br in ("i", "q"):
        for k in ("input_v", "output_v", "output_error_bound_v", "warm_up", "masked"):
            assert np.array_equal(np.asarray(getattr(getattr(r.engine_result, br), k)),
                                  np.asarray(getattr(getattr(d, br), k)), equal_nan=True), (br, k)
    assert np.array_equal(np.asarray(r.engine_result.predicted_complex_steady_v), np.asarray(d.predicted_complex_steady_v))
    eg, ph = p.scene.iq[0], p.scene.iq[1]
    assert r.values["image_ratio_mixer"] == pytest.approx(_irr_closed_form(eg, ph), rel=1e-12)
    sc = p.scene
    s_ = sc.bandwidth_hz / sc.chirp_s
    for pr, tgt in zip(d.predictions, sc.targets):
        fb = s_ * (2 * tgt[0] / sc.c_m_per_s + sc.rx_delay_s - sc.lo_delay_s)
        assert abs(abs(pr.frequency_hz) - fb) <= 1e-9 * fb
    assert r.value_status["max_output_error_bound_i_v"] == "BOUND"
    with pytest.raises(ValueError, match="I/Q"):
        E.iq_view(run_of("moving_target_sawtooth"), p.chain())


def test_image_ratio_view_branch_mismatch_closed_form():
    """(a) adapter == if_iq.iq_line_response with iq.iq_coefficients. (b) independent: with an ideal quadrature mixer
    and branch transfers H_I, H_Q the complex output of z = e^{jwt} is ((H_I + H_Q)/2) e^{jwt} + ((H_I* - H_Q*)/2)
    e^{-jwt} (derived here from I' = Re(H_I e^{jwt}), Q' = Re(-j H_Q e^{jwt})), so the image ratio is
    |H_I - H_Q|^2 / |H_I + H_Q|^2 (scipy designs, rtol 1e-8: cancellation in H_I - H_Q where the chains agree to
    ~1e-4 costs ~4 digits); with identical chains the ratio is the mixer IRR closed form at every f (rtol 1e-9)."""
    lp1, lp2 = F.design("butterworth", 4, 1500.0), F.design("butterworth", 4, 1600.0)
    r = E.image_ratio_view(lp1, lp2, f_min_hz=10.0, f_max_hz=2e4, n_points=301)
    _check_result(r, "image_ratio_view")
    f = np.asarray(r.series[0].x)
    a, b, _c = IQM.iq_coefficients(0.0, 0.0)
    d = IQF.iq_line_response(E.make_chain(lpf=lp1), E.make_chain(lpf=lp2), f, a, b)
    assert np.array_equal(np.asarray(r.series[0].y), np.asarray(d.image_ratio_db))
    hi, hq = h_scipy(butter_zpk(4, 1500.0), f), h_scipy(butter_zpk(4, 1600.0), f)
    ratio = np.abs(hi - hq) ** 2 / np.abs(hi + hq) ** 2
    np.testing.assert_allclose(10 ** (np.asarray(r.series[0].y) / 10), ratio, rtol=1e-8)
    r2 = E.image_ratio_view(lp1, None, gain_error=0.04, phase_error_rad=0.07, f_min_hz=10.0, f_max_hz=2e4,
                            n_points=31)
    np.testing.assert_allclose(10 ** (np.asarray(r2.series[0].y) / 10), _irr_closed_form(0.04, 0.07), rtol=1e-9)
    assert r2.values["image_ratio_mixer"] == pytest.approx(_irr_closed_form(0.04, 0.07), rel=1e-12)


# --------------------------------------------------------------------------------------------- W5 DC block (6.3)
def test_dc_block_view_rc_closed_form_and_engine():
    """(a) adapter == if_iq.chain_step_response / step_settling / dc_residual. (b) independent: an RC DC block
    (first-order high-pass, tau = 1/(2 pi f_c)) has s(t) = exp(-t/tau) (atol 1e3 EPS: expm of a 1x1 system), H(0) = 0,
    and its last 10 % / 1 % crossings are tau ln 10 and tau ln 100 (rtol 1e-9: 60 bisection steps of the engine's
    grid estimate converge to the exact crossing of a monotone exponential)."""
    rc = F.design("rc", 1, 10.0, kind="highpass")
    r = E.dc_block_view(rc, n_points=401)
    _check_result(r, "dc_block_view")
    tau = 1.0 / (2 * math.pi * 10.0)
    t = np.asarray(r.series[0].x)
    np.testing.assert_allclose(np.asarray(r.series[0].y), np.exp(-t / tau), rtol=0, atol=1e3 * EPS)
    assert r.values["dc_transfer"] == 0.0
    assert r.values["t_settle_0.1_s"] == pytest.approx(tau * math.log(10.0), rel=1e-9)
    assert r.values["t_settle_0.01_s"] == pytest.approx(tau * math.log(100.0), rel=1e-9)
    assert r.values["rc_tau_s"] == pytest.approx(tau, rel=4 * EPS)
    assert r.value_status["t_settle_0.1_s"] == "ESTIMATED"
    p = E.preset(RESP)
    r2 = E.dc_block_view(p.chain(), n_points=201)
    s2 = IQF.chain_step_response(p.chain(), np.asarray(r2.series[0].x))
    assert np.array_equal(np.asarray(r2.series[0].y), s2)
    st = IQF.step_settling(p.chain(), levels=(0.10, 0.01))
    assert r2.values["t_settle_0.1_s"] == st["t_0.1"] and r2.values["dc_transfer"] == IQF.dc_residual(p.chain())


# ------------------------------------------------------------------------------------------ W7 noise PSD (6.4a)
def _bn_butter(order, fc):
    """Butterworth one-sided noise bandwidth f_c (pi/2n) / sin(pi/2n) (PROVEN standard integral)."""
    x = math.pi / (2 * order)
    return fc * x / math.sin(x)


NOISY_CW = "noisy_cw_target"


def test_noise_psd_equals_engine_and_white_closed_form():
    """(a) adapter == if_noise.stage5_noise_source / amplifier_source / output_psd / output_variance /
    chain_noise_bandwidth on the same run and chain. (b) independent: the amplifier e_n (one-sided e^2 white,
    plane amplifier_input) through a unit-gain Butterworth-4 low-pass gives variance e^2 B_n with B_n in closed form
    (rtol 1e-8: the engine's Lyapunov / residue integral at its rtol 1e-9); its output PSD is e^2 |H|^2 with |H| from
    scipy (rtol 1e-9); B_n and beta_n = 2 B_n (rtol 1e-9)."""
    p = E.preset(NOISY_CW)
    run = run_of(NOISY_CW)
    ch = p.chain()
    r = E.noise_psd(run, ch, n_points=101)
    _check_result(r, "noise_psd")
    srcs, psds, var, bn = r.engine_result
    d_src = (NZ.stage5_noise_source(run.stage5), NZ.amplifier_source(ch))
    d_var = NZ.output_variance(ch, d_src, truncation="label")
    assert np.array_equal(np.asarray(var.variance_v2), np.asarray(d_var.variance_v2))
    assert var.names == d_var.names and r.values["total_variance_v2"] == float(d_var.total_variance_v2)
    f = np.asarray(r.series[0].x)
    for s, ps in zip(d_src, psds):
        d_ps = NZ.output_psd(ch, s, f)
        assert np.array_equal(np.asarray(ps.output_psd_v2_hz), np.asarray(d_ps.output_psd_v2_hz), equal_nan=True)
    e2 = p.e_n_v_per_sqrt_hz ** 2
    bnc = _bn_butter(4, 250.0)
    k = [i for i, n in enumerate(var.names) if n.startswith("amplifier")]
    assert len(k) == 1 and var.variance_v2[k[0]] == pytest.approx(e2 * bnc, rel=1e-8)
    amp_out = [s for s in r.series if s.name.startswith("amplifier") and "output" in s.name][0]
    np.testing.assert_allclose(np.asarray(amp_out.y), e2 * np.abs(h_scipy(butter_zpk(4, 250.0), f)) ** 2, rtol=1e-9)
    assert r.values["B_n_one_sided_hz"] == pytest.approx(bnc, rel=1e-9)
    assert r.values["beta_n_two_sided_hz"] == pytest.approx(2 * bnc, rel=1e-9)
    assert r.values["amplifier_e_n_two_sided_s0_v2_hz"] == e2 / 2
    assert "one-sided" in r.values["sides_psd"]
    with pytest.raises(ValueError, match="no noise source"):
        E.noise_psd(run_of("aaf_beyond_range_echo"), F.design("butterworth", 4, 1e3))


# ------------------------------------------------------------------------- W8 observable realization (6.4b)
def test_observable_view_equals_engine_seed_and_variance_closed_form():
    """(a) adapter == if_noise_paths.observable_if with the same sources, seed and deterministic part (bitwise); the
    deterministic part == if_chain.propagate of the same filter; another seed gives another realization. (b)
    independent: every source sees the same unit-gain Butterworth-4 path (no HPF), so the steady-state variance is
    B_n x sum of the one-sided densities squared: e_add^2 + e_n^2 + the converted level (the converted RF density of a
    CW LO: the RF power density N0 x R_RF times the mixer voltage conversion squared folded from both sidebands, read
    here from the 6.4a source), rtol 1e-8 (Lyapunov solution)."""
    p = E.preset(NOISY_CW)
    run = run_of(NOISY_CW)
    ch = p.chain()
    r = E.observable_view(run, ch, seed=7)
    _check_result(r, "observable_view")
    srcs, notes = E.white_sources(run, ch)
    assert [s.category for s in srcs] == ["additive_if", "amplifier", "converted_rf"] and notes == ()
    det = IC.propagate(F.design("butterworth", 4, 250.0), run.stage5, field="total",
                       output_tolerance_v=p.scene.output_tolerance_v)
    ob = NZP.observable_if(ch, np.array(run.t_s), det, sources=srcs, seed=7,
                           deterministic_provenance="test")
    assert np.array_equal(np.asarray(r.engine_result.observable_v), np.asarray(ob.observable_v), equal_nan=True)
    assert np.array_equal(np.asarray(r.engine_result.deterministic_v), np.asarray(det.output_v), equal_nan=True)
    r8 = E.observable_view(run, ch, seed=8)
    assert not np.array_equal(np.asarray(r8.engine_result.noise_v), np.asarray(ob.noise_v))
    conv = NZ.stage5_noise_source(run.stage5)
    lv = float(np.asarray(conv.levels_v2_hz["converted_difference"])[0])
    tot = p.scene.noise[0] + p.e_n_v_per_sqrt_hz ** 2 + lv
    assert r.values["noise_variance_v2"] == pytest.approx(tot * _bn_butter(4, 250.0), rel=1e-8)
    assert r.series[0].kind == "realization" and r.series[0].status == "REALIZATION" and r.values["seed"] == 7


# ------------------------------------------------------------------------------------------- W9 SNR meter (6.4b)
def test_snr_meter_cases_and_closed_form():
    """(a) adapter == if_noise_paths.filtered_snr on the same inputs. (b) independent: CW stationary target: S =
    (H(0) d)^2 / R_IF with H(0) = 1 (Butterworth low-pass) and d the Stage 5 DC value of the target; N = B_n sum(e^2)
    / R_IF (closed-form B_n), rtol 1e-8. Swept LO with converted RF noise included: NOT EVALUATED (OQ-5.5-1);
    excluded: EVALUATED tone SNR with S = |H(f_b)|^2 A^2 / (2 R_IF) (f_b closed form, |H| scipy, A = Stage 5 peak
    amplitude of the line), N from the additive + amplifier densities, and the swept converted noise listed as
    excluded. Respiration: NOT EVALUATED (Stage 8 reason). The D-2 statement is always present."""
    p = E.preset(NOISY_CW)
    run = run_of(NOISY_CW)
    ch = p.chain()
    r = E.snr_meter(run, ch)
    _check_result(r, "snr_meter")
    srcs, _n = E.white_sources(run, ch)
    d_dc = float(np.asarray(run.stage5.signal.targets.target_difference_v)[0][run.t_s.shape[0] // 2])
    d = NZP.filtered_snr(ch, case="dc", lo="cw", r_if_ohm=run.stage5.if_impedance_ohm, noise=srcs,
                         dc_v=r.engine_result.per_branch["real"]["noise_variance_v2"] * 0 + d_dc)
    assert r.values["snr"] == pytest.approx(d.snr, rel=1e-12)
    R = float(run.stage5.if_impedance_ohm)
    conv = float(np.asarray(NZ.stage5_noise_source(run.stage5).levels_v2_hz["converted_difference"])[0])
    N = _bn_butter(4, 250.0) * (p.scene.noise[0] + p.e_n_v_per_sqrt_hz ** 2 + conv) / R
    assert r.values["signal_power_w"] == pytest.approx(d_dc ** 2 / R, rel=1e-9)
    assert r.values["noise_power_w"] == pytest.approx(N, rel=1e-8)
    assert r.values["status"] == "EVALUATED" and "NOT the total receiver SNR" in r.values["not_total_receiver_snr"]
    rr = E.snr_meter(run, ch, respiration=True)
    assert rr.values["status"] == "NOT EVALUATED" and "Stage 8" in rr.values["reason"]
    assert rr.value_status["snr"] == "NOT_EVALUATED" and rr.values["snr"] is None
    _check_result(rr, "snr_meter")
    ps = E.preset("noisy_sawtooth_swept_lo")
    runs = run_of("noisy_sawtooth_swept_lo")
    r_ne = E.snr_meter(runs, ps.chain())
    assert r_ne.values["status"] == "NOT EVALUATED" and "OQ-5.5-1" in r_ne.values["reason"]
    r_ev = E.snr_meter(runs, ps.chain(), include_converted=False)
    assert r_ev.values["status"] == "EVALUATED" and r_ev.values["case"] == "tone"
    assert any("swept LO" in x for x in r_ev.values["excluded_noise"])
    sc = ps.scene
    fb = sc.bandwidth_hz / sc.chirp_s * (2 * sc.targets[0][0] / sc.c_m_per_s + sc.rx_delay_s - sc.lo_delay_s)
    lines, _b, _nn = E._lines(runs, ps.chain())
    A = max(ln.input_max_v for ln in lines if ln.target == 1 and not ln.is_dc)
    H = abs(h_scipy(butter_zpk(4, 1500.0), fb)[0])
    R2 = float(runs.stage5.if_impedance_ohm)
    assert r_ev.values["signal_power_w"] == pytest.approx((H * A) ** 2 / (2 * R2), rel=1e-9)
    N2 = _bn_butter(4, 1500.0) * (sc.noise[0] + ps.e_n_v_per_sqrt_hz ** 2) / R2
    assert r_ev.values["noise_power_w"] == pytest.approx(N2, rel=1e-8)
    with pytest.raises(ValueError, match="CW scene"):
        E.snr_meter(runs, ps.chain(), respiration=True)


# --------------------------------------------------------------------------------------- W10 anti-alias (6.5)
AAF = "aaf_beyond_range_echo"


def test_aaf_table_equals_engine_and_closed_forms():
    """(a) adapter == if_aaf.fb_max / alias_table / noise_fold_fraction with components rebuilt HERE by the 6.5
    constructors from closed-form delays tau = 2R/c (stationary targets) and the Stage 5 amplitudes. (b) independent:
    f_b,max = S (2 R_max / c + tau_rx - tau_lo) (rtol 1e-12); the 3 m echo beats at S (2R/c + tau_rx - tau_lo) and
    folds to |f - f_s| inside the band; the fold fraction of a unit-gain Butterworth-6 equals
    int_{fs/2}^inf |H|^2 / int_0^inf |H|^2 with |H|^2 = 1/(1 + (f/f_c)^12) by scipy.integrate.quad (rtol 1e-7)."""
    from scipy import integrate
    p = E.preset(AAF)
    run = run_of(AAF)
    ch = p.chain()
    fs, rmax = p.options["fs_hz"], p.options["r_max_m"]
    r = E.aaf_table(run, ch, fs_hz=fs, r_max_m=rmax)
    _check_result(r, "aaf_table")
    sc = p.scene
    S = sc.bandwidth_hz / sc.chirp_s
    fbm = S * (2 * rmax / sc.c_m_per_s + sc.rx_delay_s - sc.lo_delay_s)
    assert r.values["fb_max_hz"] == pytest.approx(fbm, rel=1e-12)
    tg = run.stage5.signal.targets
    env = np.abs(np.asarray(tg.target_difference_envelope_v))
    sam = np.asarray(tg.target_sum_amplitude_v, dtype=float)
    comps = []
    for i, (R, _g, _v) in enumerate(sc.targets):
        tau = 2 * R / sc.c_m_per_s
        A = float(np.nanmax(env[i]))
        if tau > 2 * rmax / sc.c_m_per_s:
            comps.append(AA.beyond_range_echo(f"target {i + 1} beyond-range echo", S, tau, A,
                                              tau_max_s=2 * rmax / sc.c_m_per_s, tau_rx_s=sc.rx_delay_s,
                                              tau_lo_s=sc.lo_delay_s))
        comps.append(AA.transition_beat(f"target {i + 1} transition beat", sc.bandwidth_hz, sc.chirp_s, tau, A,
                                        tau_rx_s=sc.rx_delay_s, tau_lo_s=sc.lo_delay_s, waveform="sawtooth",
                                        t_idle_s=sc.idle_s))
        comps.append(AA.sum_component(f"target {i + 1} sum region", sc.f0_hz, sc.bandwidth_hz,
                                      float(np.nanmax(sam[i]))))
    tab = AA.alias_table(ch, fs, tuple(comps), (0.0, fbm))
    _bud, a_comps, a_tab, a_fold = r.engine_result
    assert len(a_tab.rows) == len(tab.rows)
    for x, y in zip(a_tab.rows, tab.rows):
        assert x.name == y.name and x.f_lo_hz == pytest.approx(y.f_lo_hz, rel=1e-12)
        assert x.aliased_into_band == y.aliased_into_band
    echo = [x for x in a_tab.rows if "beyond-range" in x.name]
    assert len(echo) == 1
    fe = S * (2 * 3.0 / sc.c_m_per_s + sc.rx_delay_s - sc.lo_delay_s)
    assert echo[0].f_lo_hz == pytest.approx(fe, rel=1e-12)
    assert echo[0].alias_frequency_hz == pytest.approx(abs(fe - fs), rel=1e-12) and echo[0].aliased_into_band
    assert echo[0].name in r.values["aliased_into_band"]
    fc = 1400.0
    h2 = lambda f: 1.0 / (1.0 + (f / fc) ** 12)       # noqa: E731
    tot = integrate.quad(h2, 0.0, np.inf, epsabs=0, epsrel=1e-12, limit=400)[0]
    tail = integrate.quad(h2, fs / 2, np.inf, epsabs=0, epsrel=1e-12, limit=400)[0]
    assert r.values["noise_fold_fraction"] == pytest.approx(tail / tot, rel=1e-7)
    assert "NOT equivalent" in r.values["not_equivalent_note"]
    with pytest.raises(ValueError, match="SFCW|sawtooth, triangle and CW"):
        E.aaf_table(run_of("sfcw_stationary_target"), ch, fs_hz=fs, r_max_m=1.0)


def test_aliasing_demo_view_equals_engine_and_closed_form():
    """(a) adapter == if_aaf.aliasing_demo. (b) independent: alias of 2460 Hz at f_s = 3200 Hz is |2460 - 3200| =
    740 Hz (zone 2, inverted); the part (a) samples equal A cos(2 pi f t_k) and A cos(2 pi f_alias t_k) up to the
    phase reversal of an inverted zone (atol 1e-9 A: cos of arguments ~ 1e3 rad loses ~1e-13 x 1e3)."""
    p = E.preset(AAF)
    o = p.options
    r = E.aliasing_demo_view(p.chain(), f_tone_hz=o["f_tone_hz"], amplitude_v=o["amplitude_v"], fs_hz=o["fs_hz"],
                             n=o["n"])
    _check_result(r, "aliasing_demo_view")
    d = AA.aliasing_demo(p.chain(), o["f_tone_hz"], o["amplitude_v"], o["fs_hz"], o["n"])
    assert np.array_equal(np.asarray(r.engine_result.digital_output_alias_v), np.asarray(d.digital_output_alias_v))
    assert r.values["alias_hz"] == pytest.approx(740.0, rel=1e-12) and r.values["zone"] == 2
    t = np.asarray(d.t_s)
    np.testing.assert_allclose(np.asarray(r.series[0].y), np.cos(2 * math.pi * 2460.0 * t), rtol=0, atol=1e-9)
    # inverted zone: with t_k = t_0 + k / f_s, cos(2 pi 2460 t_k) = cos(2 pi 740 k / f_s - 2 pi 2460 t_0) since
    # 2460 = f_s - 740 (phase reversal; the sample values coincide with a 740 Hz tone of reversed phase)
    k = np.arange(t.size)
    assert np.max(np.abs(t - (t[0] + k / o["fs_hz"]))) <= 64 * EPS * max(1.0, abs(t[-1]))
    np.testing.assert_allclose(np.asarray(r.series[0].y),
                               np.cos(2 * math.pi * 740.0 * k / o["fs_hz"] - 2 * math.pi * 2460.0 * t[0]),
                               rtol=0, atol=1e-9)
    assert "NOT equivalent" in r.values["not_equivalent_note"]


# ----------------------------------------------------------------------------------------- wave-2 dispatch
def test_run_instrument_wave2_controls_and_defaults():
    """run_instrument for wave-2 presets: default == direct call with the preset chain; a filter control replaces the
    section of its kind (lowpass -> lpf, highpass -> hpf) and keeps the others; options default to the preset's."""
    run = run_of("moving_target_sawtooth")
    r = E.run_instrument("moving_target_view", "moving_target_sawtooth", fc_hz=1200.0, run=run)
    d = MO.propagate_extended(F.design("butterworth", 4, 1200.0), run.stage5, output_tolerance_v=0.05,
                              settling_policy="flag")
    assert np.array_equal(np.asarray(r.engine_result.filtered.output_v), np.asarray(d.filtered.output_v),
                          equal_nan=True)
    p = E.preset(RESP)
    r2 = E.run_instrument("dc_block_view", RESP, family="rc", fc_hz=0.05, kind="highpass", n_points=101)
    assert "rc-1 highpass f_c = 0.05 Hz" in r2.values["chain"] and "butterworth-4 lowpass f_c = 1 Hz" in r2.values["chain"]
    r3 = E.run_instrument("cascade_propagation", RESP)
    assert r3.values["chain"] == E.chain_label(p.chain())
    r4 = E.run_instrument("aliasing_demo_view", AAF)
    assert r4.values["fs_hz"] == E.preset(AAF).options["fs_hz"]
    with pytest.raises(ValueError, match="does not serve"):
        E.run_instrument("iq_view", "moving_target_sawtooth")


# --------------------------------------------------------------------------------------------- plotting
def test_plot_uses_given_figure_and_labels():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    r = E.bode(F.design("chebyshev1", 3, 1e3, ripple_db=1.0))
    fig = Figure()
    out = E.plot(r, fig=fig)
    assert out is fig and len(fig.axes) == 3
    assert "SYNTHETIC" in fig._suptitle.get_text()
    labels = [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]
    assert any("[DETERMINISTIC]" in x for x in labels)
    assert fig.axes[0].get_xscale() == "log"


# --------------------------------------------------------------------------------------------- notebook
def _load_generator():
    path = ROOT / "notebooks" / "build" / "build_nb_sim.py"
    spec = importlib.util.spec_from_file_location("build_nb_sim_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _src(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


# Display form of the notice (Rnb_sim-06), written here independently of the generator: each of the two exact lines
# is its own bold Markdown paragraph (a single newline inside a paragraph is a soft break rendered as a space).
NOTICE_DISPLAY = "**" + NOTICE.split("\n")[0] + "**\n\n**" + NOTICE.split("\n")[1] + "**"


def _displayed_paragraphs(md_source):
    """Paragraphs of a Markdown cell as displayed text: split at blank lines, bold markers removed; a paragraph that
    still holds a newline would render as ONE line (soft break), so it is returned as is and fails the comparison."""
    return [p.strip().removeprefix("**").removesuffix("**") for p in md_source.split("\n\n")]


def test_generator_cells_notice_first_and_last():
    gen = _load_generator()
    cells = gen.build_cells(import_source="# import cell placeholder")
    for cell in (cells[0], cells[-1]):
        assert cell["cell_type"] == "markdown" and _src(cell) == NOTICE_DISPLAY
        # displayed on two lines, each line byte-exact with COPYRIGHT_NOTICE
        assert _displayed_paragraphs(_src(cell)) == NOTICE.split("\n") == E.COPYRIGHT_NOTICE.split("\n")
    code = [_src(c) for c in cells if c["cell_type"] == "code"]
    assert code[0] == "# import cell placeholder"
    joined = "\n".join(code[1:])
    for banned in ("scipy", "np.fft", "numpy.fft", "if_chain.propagate", "stage5.simulate("):
        assert banned not in joined, banned
    assert "enable_custom_widget_manager" in joined
    for inst in ("vco_view", "if_oscilloscope", "line_spectrum", "bode", "step_response"):
        assert f"E.{inst}(" in joined, inst
    assert "ipywidgets" in joined


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_notebook_widget_panels_run(capsys):
    """The setup cell's control panels (built from E.CONTROLS) run each wave-1 instrument when Run is clicked:
    executed here outside a kernel (Agg backend; prints are not redirected by the Output widget)."""
    widgets = pytest.importorskip("ipywidgets")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gen = _load_generator()
    code = [_src(c) for c in gen.build_cells(import_source="pass") if c["cell_type"] == "code"]
    setup = "\n".join(ln for ln in code[1].splitlines() if not ln.lstrip().startswith("%"))
    ns = {}
    exec(compile(setup, "setup_cell", "exec"), ns)
    capsys.readouterr()
    for inst in ("vco_view", "bode", "step_response", "if_oscilloscope"):
        panel = ns["make_ui"](inst)
        assert isinstance(panel, widgets.VBox)
        button = panel.children[-2]
        assert isinstance(button, widgets.Button) and button.description == "Run"
        button.click()
        plt.close("all")
    out = capsys.readouterr().out
    assert "REFUSED" not in out
    assert out.count("9. Conceptual question") == 4
    panel = ns["make_ui"]("bode")
    fam = [w for w in panel.children if getattr(w, "description", "") == "family"][0]
    order = [w for w in panel.children if getattr(w, "description", "") == "order"][0]
    fam.value = "rc"
    assert order.value == 1
    gc.collect()


def test_generator_wave2_sections_and_statements():
    """Wave 2 step 1: every wave-2 instrument has a static call in a code cell and a control panel; the remaining hook
    is the only one shown as not integrated; the two binding statements (filtered SNR is not the total receiver SNR;
    digital filtering after sampling is not an analog anti-alias filter) and the respiration disclaimer are present."""
    gen = _load_generator()
    cells = gen.build_cells(import_source="pass")
    code = "\n".join(_src(c) for c in cells if c["cell_type"] == "code")
    md = "\n".join(_src(c) for c in cells if c["cell_type"] == "markdown")
    for inst in E.WAVE2_INSTRUMENTS:
        assert f"E.{inst}(" in code, inst
    for inst in ("moving_target_view", "respiration_distortion", "image_ratio_view", "snr_meter",
                 "aliasing_demo_view"):
        assert f"make_ui('{inst}')" in code, inst
    for name in E.WAVE2_PRESET_NAMES:
        assert f"E.preset('{name}')" in code, name
    assert "E.INTEGRATED_HOOKS" in code and "E.HOOK_FUNCTIONS" in code and "E.stage6_route_table()" in code
    assert "never the total receiver SNR" in md
    assert "NOT\nequivalent to an analog anti-alias filter" in md or "NOT equivalent to an analog anti-alias" in md
    assert "not an end-to-end respiratory target simulation" in md
    assert "stage6.simulate" in md and "wave 2 step 2" in md and "route table" in md
    assert "available after integration (wave 2)" not in md      # no hook left (wave 2 step 2)
    assert "make_ui('stage6_simulate')" in code and "REFUSED:" in code and "Stage6Refusal" in md
    for words in ("moving target through HPF + LPF", "realization='yes'", "snr='yes'", "E.stage6_config(P)"):
        assert words in code, words
    for st in ("BOUND", "REALIZATION", "NOT_EVALUATED"):
        assert f"| {st} |" in md, st
    # RFE-03: the section 11 text must describe what aaf_table really lists. Oracle: the row names of the table built
    # for the section's preset (only beyond-range echoes, transition beats and sum regions; no in-range beat row).
    assert "beat lines up to" not in md and "the in-range beat lines are not rows" in md
    p = E.preset(AAF)
    rows = E.aaf_table(run_of(AAF), p.chain(), fs_hz=p.options["fs_hz"], r_max_m=p.options["r_max_m"]
                       ).engine_result[2].rows
    assert rows and all(any(w in x.name for w in ("beyond-range echo", "transition beat", "sum region"))
                        for x in rows)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_notebook_wave2_widget_panels_run(capsys):
    """The setup cell's make_ui lists only the presets that serve a wave-2 instrument, takes its defaults from the
    first of them (options included) and runs it when Run is clicked (cheap instruments; Agg, outside a kernel)."""
    widgets = pytest.importorskip("ipywidgets")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gen = _load_generator()
    code = [_src(c) for c in gen.build_cells(import_source="pass") if c["cell_type"] == "code"]
    setup = "\n".join(ln for ln in code[1].splitlines() if not ln.lstrip().startswith("%"))
    ns = {}
    exec(compile(setup, "setup_cell", "exec"), ns)
    capsys.readouterr()
    for inst in ("image_ratio_view", "aliasing_demo_view", "respiration_distortion"):
        panel = ns["make_ui"](inst)
        pre = [w for w in panel.children if getattr(w, "description", "") == "preset"][0]
        assert tuple(pre.options) == E.instrument_presets(inst)
        button = panel.children[-2]
        assert isinstance(button, widgets.Button) and button.description == "Run"
        button.click()
        plt.close("all")
    out = capsys.readouterr().out
    assert "REFUSED" not in out and out.count("9. Conceptual question") == 3
    panel = ns["make_ui"]("aliasing_demo_view")
    fs = [w for w in panel.children if getattr(w, "description", "").startswith("fs_hz")][0]
    assert fs.value == E.preset("aaf_beyond_range_echo").options["fs_hz"]
    panel = ns["make_ui"]("observable_view")
    seed = [w for w in panel.children if getattr(w, "description", "") == "seed"][0]
    assert seed.value == E.preset(E.instrument_presets("observable_view")[0]).options["seed"]
    gc.collect()


def test_generated_notebook_on_disk():
    path = ROOT / "notebooks" / "NB-SIM_fmcw_edusim.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    # The on-disk notebook is regenerated and re-executed by the coordinator's final regression (NOTEBOOK EXECUTION
    # RULE: this workstream commits the generator, not the .ipynb). Until then it may still hold the pre-Rnb_sim-06
    # form (the exact two-line text in one paragraph). Both accepted forms are byte-exact; the display form itself
    # is enforced on the generator by test_generator_cells_notice_first_and_last.
    assert _src(cells[0]) in (NOTICE_DISPLAY, NOTICE) and _src(cells[-1]) in (NOTICE_DISPLAY, NOTICE)
    assert cells[0]["cell_type"] == "markdown" and cells[-1]["cell_type"] == "markdown"
    code = [c for c in cells if c["cell_type"] == "code"]
    assert "provenance.check" in _src(code[0])
    errors = [o for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, errors[:1]
    images = sum(1 for c in code for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    assert images >= 6, images                        # executed headless: every instrument produced a figure


# ====================================================================================== wave 2 step 2: full Stage 6
# Oracles: (a) CONSISTENCY - the adapter's engine_result equals stage6.simulate called here on the same config and
# instants (bitwise), and every displayed value / series equals the Stage6Result field it claims to show; (b) the
# 6.6 ROUTE TABLE re-derived here from the preset structure (sections, gain, motion, waveform, I/Q, respiration);
# (c) INDEPENDENT physics: the Butterworth one-sided noise integral e^2 f_c (pi/2n)/sin(pi/2n), the DC SNR d^2 /
# sigma^2, the beat S (2R/c + tau_rx - tau_lo), ideal-sampler folding, scipy |H| and scipy quad of the fold fraction.
S6_CW = "stage6_cw_amplifier_noise"
_S6CACHE = {}


def s6_of(name, **kw):
    """stage6_simulate instrument result of a preset; size-1 cache (memory guard)."""
    key = (name, tuple(sorted(kw.items())))
    if key not in _S6CACHE:
        _S6CACHE.clear()
        _CACHE.clear()
        gc.collect()
        _S6CACHE[key] = E.run_instrument("stage6_simulate", name, **kw)
    return _S6CACHE[key]


def _expected_route(p):
    """The 6.6 route table (docs/reviews/6.6_integration_record.md section 2) from the preset structure alone."""
    n_sec = sum(x is not None for x in (p.lpf, p.hpf)) + len(p.post)
    single = n_sec == 1 and float(p.gain_v) == 1.0 and not p.post
    if p.respiration is not None:
        return S6.ROUTE_62B_RESP if single else S6.ROUTE_63_RESP
    sc = p.scene
    if sc.iq is not None:
        return S6.ROUTE_63_IQ
    moving = any(v != 0.0 for _r, _g, v in sc.targets)
    if single:
        return S6.ROUTE_62B if (moving or sc.waveform in ("triangle", "sfcw")) else S6.ROUTE_62A
    return S6.ROUTE_63_REAL


def _t_of(p):
    """Instants of a preset computed here (not by the adapter): t_start + k dt."""
    src = p.respiration if p.respiration is not None else p.scene
    return float(src.t_start_s) + float(src.t_step_s) * np.arange(int(src.n_samples), dtype=np.float64)


def _arr_eq(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def test_stage6_api_presets_and_controls():
    assert E.instrument_presets("stage6_simulate") == E.WAVE2_PRESET_NAMES       # every wave-2 preset serves it
    names = {c.name for c in E.CONTROLS["stage6_simulate"]}
    assert names == {"field", "settling_policy", "noise_truncation", "snr", "snr_target", "realization", "seed",
                     "aaf", "fs_hz", "r_max_m"}
    for c in E.CONTROLS["stage6_simulate"]:
        if c.widget == "choice":
            assert c.default in c.options, c.name
    rows = E.stage6_route_table()
    blocks = {r[3] for r in rows}
    for k in ("ROUTE_62A", "ROUTE_62B", "ROUTE_62B_RESP", "ROUTE_63_RESP", "ROUTE_63_IQ", "ROUTE_63_REAL",
              "ROUTE_NOISE", "ROUTE_XCHECK", "ROUTE_SNR", "ROUTE_REAL", "ROUTE_AAF"):
        assert getattr(S6, k) in blocks, k
    assert sum(r[3].startswith("REFUSED") for r in rows) == 2 and all(len(r) == 4 for r in rows)


@pytest.mark.parametrize("name", E.WAVE2_PRESET_NAMES)
def test_stage6_config_follows_the_route_table(name):
    """The configuration of every preset (analyses off: no Stage 5 run) routes as the 6.6 table says, with the
    scene tolerance, the Q chain of an I/Q preset, settling 'flag' exactly on the 6.2b route and the preset's own
    instants."""
    p = E.preset(name)
    cfg, t = E.stage6_config(p, snr="no", realization="no", aaf="no")
    route = S6.plan_route(cfg)
    exp = _expected_route(p)
    assert route["deterministic"] == exp
    assert np.array_equal(np.asarray(t), _t_of(p))
    src = p.respiration if p.respiration is not None else p.scene
    assert cfg.output_tolerance_v == float(src.output_tolerance_v)
    assert (cfg.chain_q is not None) == (p.lpf_q is not None and p.scene is not None and p.scene.iq is not None)
    assert cfg.settling_policy == ("flag" if exp == S6.ROUTE_62B else "refuse")
    assert cfg.snr is None and cfg.realization is None and cfg.aaf is None
    assert (cfg.respiration is None) == (p.respiration is None)
    assert (cfg.stage5 is None) == (p.respiration is not None)


def test_stage6_auto_requests():
    """'auto' requests: SNR iff a Stage 5 scene has a noise source; realization iff chain e_n and no 5.5 noise block
    (6.6 refuses the 5.5 PSD); AAF iff the preset declares f_s. Re-derived here from the preset fields; presets
    whose SNR needs a Stage 5 run are checked on stage6_cw_amplifier_noise only (memory / time)."""
    for name in E.WAVE2_PRESET_NAMES:
        p = E.preset(name)
        s5n = p.respiration is None and p.scene.noise is not None
        noise = s5n or p.e_n_v_per_sqrt_hz > 0.0
        if noise and p.respiration is None:
            continue
        cfg, _t = E.stage6_config(p)
        assert cfg.snr is None, name
        assert (cfg.realization is not None) == (p.e_n_v_per_sqrt_hz > 0.0 and not s5n), name
        assert (cfg.aaf is not None) == ("fs_hz" in p.options), name
    cfg, _t = E.stage6_config(S6_CW)
    assert cfg.snr is not None and cfg.snr.case == "dc" and cfg.realization.seed == E.preset(S6_CW).options["seed"]
    assert cfg.aaf is None
    cfg, _t = E.stage6_config(S6_CW, seed=7, snr="no")
    assert cfg.realization.seed == 7 and cfg.snr is None
    cfg, _t = E.stage6_config("noisy_cw_target", snr="no")
    assert cfg.realization is None                        # a 5.5 noise block: no automatic realization


@pytest.mark.parametrize("name", [S6_CW, "aaf_beyond_range_echo", "iq_imbalanced_sawtooth",
                                  "respiration_cw_equivalent_input"])
def test_stage6_adapter_equals_engine(name):
    """Consistency: adapter engine_result == stage6.simulate(config, t) called here (bitwise), and the displayed
    values / series are the Stage6Result fields they name."""
    r = s6_of(name)
    _check_result(r, "stage6_simulate")
    a = r.engine_result
    assert isinstance(a, S6.Stage6Result)
    b = S6.simulate(a.config, _t_of(E.preset(name)))
    assert dict(a.route) == dict(b.route) and _arr_eq(a.t_s, b.t_s) and a.route_note == b.route_note
    for k, v in a.route.items():
        assert r.values[f"route:{k}"] == v and r.value_kinds[f"route:{k}"] == S6.KINDS["route"]
    if a.output_v is None:
        assert b.output_v is None
        for br in ("i", "q"):
            oa, ob = getattr(a.deterministic, br), getattr(b.deterministic, br)
            assert _arr_eq(oa.output_v, ob.output_v) and _arr_eq(oa.output_error_bound_v, ob.output_error_bound_v)
            s = [x for x in r.series if x.name == f"{br.upper()} output_v"][0]
            assert _arr_eq(s.y, ob.output_v)
    else:
        assert _arr_eq(a.output_v, b.output_v)
        s = [x for x in r.series if x.name == "output_v"][0]
        assert _arr_eq(s.y, b.output_v)
    if b.noise is not None:
        assert _arr_eq(a.noise.variance_v2, b.noise.variance_v2)
        assert _arr_eq([r.values["noise_total_variance_v2"]], [b.noise.total_variance_v2])
    if b.snr is not None:
        assert a.snr.snr == b.snr.snr and r.values["snr_db"] == b.snr.snr_db
    if b.realization is not None:
        assert _arr_eq(a.realization.observable_v, b.realization.observable_v)
        assert r.values["seed"] == b.realization.seed
    if b.alias_table is not None:
        assert [x.alias_frequency_hz for x in a.alias_table.rows] == [x.alias_frequency_hz for x in b.alias_table.rows]
        assert r.values["fold_fraction_white_mixer_plane"] == float(b.fold.fold_fraction)
    lines = r.values["outputs_and_kinds"]
    for k, kind in S6.KINDS.items():                     # every Stage6Result output listed with its stage6 kind
        assert any(ln.startswith(f"{k}: kind {kind};") for ln in lines), k
    assert r.values["route_table"] == E.stage6_route_table()


def test_stage6_noise_and_snr_independent():
    """stage6_cw_amplifier_noise: amplifier e_n through Butterworth-4 250 Hz, gain 1. One-sided variance
    sigma^2 = e^2 f_c (pi/2n) / sin(pi/2n) (closed form of int_0^inf df / (1 + (f/f_c)^2n)); tolerance 1e-8 relative
    (6.4a quadrature rtol 1e-9 plus rounding, the 6.6 record's basis). The stationary CW target gives a constant DC
    difference d (checked constant here to 1e-12 relative); DC SNR = (H(0) d)^2 / sigma^2 with H(0) = 1 (Butterworth
    low-pass); tolerance 2e-8 relative (sigma^2 tolerance plus rounding)."""
    r = s6_of(S6_CW)
    res = r.engine_result
    e_n, fc, n = 1.0e-3, 250.0, 4
    sig2 = e_n ** 2 * fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))
    assert abs(r.values["noise_total_variance_v2"] - sig2) <= 1e-8 * sig2
    assert r.value_status["noise_total_variance_v2"] == E.STATUS_DETERMINISTIC
    assert r.value_kinds["noise_total_variance_v2"] == S6.KINDS["noise"]
    assert abs(r.values["realization_noise_variance_v2"] - sig2) <= 1e-8 * sig2
    d_all = np.asarray(res.stage5.difference_v, dtype=float)
    d_all = d_all[np.isfinite(d_all)]
    d = float(np.median(d_all))
    assert np.max(np.abs(d_all - d)) <= 1e-12 * abs(d)
    snr = d * d / sig2
    assert abs(r.values["snr"] - snr) <= 2e-8 * snr
    assert abs(r.values["snr_db"] - 10.0 * math.log10(snr)) <= 1e-7
    assert "NEVER the total receiver SNR" in r.values["not_total_receiver_snr"]
    assert r.values["xcheck_relative_difference_independent"] <= 1e-8
    assert r.value_status["xcheck_relative_difference_independent"] == E.STATUS_ESTIMATED
    assert r.values["seed"] == 20261128 and r.value_kinds["seed"] == "parameter"
    ob = res.realization
    assert _arr_eq(ob.deterministic_v, res.output_v)          # the realization rides on the routed output
    real = [s for s in r.series if s.status == E.STATUS_REALIZATION]
    assert real and all(s.kind == "realization" for s in real)
    assert r.values["not_requested"] == ("aaf not requested",)


def test_stage6_aaf_independent():
    """aaf_beyond_range_echo: S = B / T_c = 4e5 Hz/s, c = 1000 m/s, tau_rx - tau_lo = 0.15 ms, R_max = 1.5 m,
    f_s = 3.2 kHz. f_b,max = S (2 R_max / c + 0.15 ms) = 1260 Hz; the 3 m echo beats at S (6 ms + 0.15 ms) = 2460 Hz
    and folds to f_s - 2460 = 740 Hz, inside [0, f_b,max]; its attenuation is -20 log10 |H(2460 Hz)| of the scipy
    Butterworth-6 1.4 kHz (1e-9 dB: two float64 evaluations of the same rational function); fold fraction =
    int_{f_s/2}^inf |H|^2 / int_0^inf |H|^2 by scipy quad and the closed form (tolerance 1e-7, quadrature)."""
    r = s6_of("aaf_beyond_range_echo")
    res = r.engine_result
    S, dtau, c, fs = 4.0e3 / 10e-3, 0.25e-3 - 0.1e-3, 1000.0, 3200.0
    fbm = S * (2 * 1.5 / c + dtau)
    assert abs(r.values["fb_max_hz"] - fbm) <= 1e-9 * fbm
    assert r.values["band_of_interest_hz"] == (0.0, r.values["fb_max_hz"])
    fe = S * (2 * 3.0 / c + dtau)
    rows = [x for x in res.alias_table.rows if x.is_tone and abs(x.f_lo_hz - fe) <= 1e-9 * fe]
    assert len(rows) == 1
    row = rows[0]
    assert abs(row.alias_frequency_hz - (fs - fe)) <= 1e-9 * fe and row.lands_in_band
    z, p_, k = butter_zpk(6, 1400.0)
    _w, h = ss.freqs_zpk(z, p_, k, worN=[2.0 * math.pi * fe])
    assert abs(row.attenuation_db - (-20.0 * math.log10(abs(h[0])))) <= 1e-9
    g = lambda f: 1.0 / (1.0 + (f / 1400.0) ** 12)                     # noqa: E731  |H|^2 of Butterworth-6
    num = SI.quad(g, fs / 2.0, np.inf, epsabs=0.0, epsrel=1e-12)[0]
    den = 1400.0 * (math.pi / 12) / math.sin(math.pi / 12)
    assert abs(r.values["fold_fraction_white_mixer_plane"] - num / den) <= 1e-7 * (num / den)
    assert any("LANDS IN BAND" in x and "740" in x for x in r.values["alias_rows"])


def test_stage6_statuses_routes_and_unused_controls():
    """6.2b route: the band status is CERTIFIED iff the engine basis is certified AND the declared bounds are
    unconditional (read here from the engine result); 6.3 routes: BOUND; a swept-LO scene with RF noise: 6.4a total
    NaN -> NOT_EVALUATED and the SNR NOT COMPUTED (D-2). Controls the configuration does not use are stated."""
    r = E.run_instrument("stage6_simulate", "moving_target_sawtooth", seed=5, fs_hz=1.0e3)
    _check_result(r, "stage6_simulate")
    det = r.engine_result.deterministic
    cert = (det.filtered.enclosure_basis["output_error_bound_v"] == IC.ENCLOSURE_BASIS_CERTIFIED
            and not bool(det.output_bound_conditional))
    band = [s for s in r.series if s.name == "output_v +- output_error_bound_v"][0]
    assert band.status == (E.STATUS_CERTIFIED if cert else E.STATUS_NOT_CERTIFIED)
    assert r.values["route:deterministic"] == S6.ROUTE_62B and "DISABLED" in r.values["route_note"]
    un = r.values["controls_not_used"]
    assert any(x.startswith("seed = 5") for x in un) and any(x.startswith("fs_hz = 1000.0") for x in un)
    del r, det
    for name in ("iq_imbalanced_sawtooth", "respiration_cw_equivalent_input"):
        rr = s6_of(name)
        bands = [s for s in rr.series if s.style == "band"]
        assert bands and all(s.status == E.STATUS_BOUND for s in bands), name
    rs = s6_of("noisy_sawtooth_swept_lo")
    _check_result(rs, "stage6_simulate")
    assert math.isnan(rs.values["noise_total_variance_v2"])
    assert rs.value_status["noise_total_variance_v2"] == E.STATUS_NOT_EVALUATED
    assert rs.values["snr"] is None and rs.value_status["snr"] == E.STATUS_NOT_EVALUATED
    assert rs.values["snr_note"].startswith("NOT COMPUTED")
    assert rs.values["noise_truncation"] == "label"                    # the preset option (as noise_psd)


@pytest.mark.parametrize("call,exc,words", [
    (lambda: E.run_instrument("stage6_simulate", "moving_target_sawtooth", family="butterworth", order=1,
                              fc_hz=50.0, kind="highpass"), S6.Stage6Refusal, "multi-section"),
    (lambda: E.run_instrument("stage6_simulate", "noisy_cw_target", realization="yes"), S6.Stage6Refusal, "5.5"),
    (lambda: E.run_instrument("stage6_simulate", "triangle_moving_target", snr="yes"), S6.Stage6Refusal,
     "noise source"),
    (lambda: E.run_instrument("stage6_simulate", "iq_imbalanced_sawtooth", aaf="yes", fs_hz=1.0e4),
     S6.Stage6Refusal, "I/Q"),
    (lambda: E.run_instrument("stage6_simulate", "respiration_cw_equivalent_input", field="total"),
     S6.Stage6Refusal, "field"),
    (lambda: E.run_instrument("stage6_simulate", "moving_target_sawtooth", aaf="yes"), ValueError,
     "no sampling rate"),
    (lambda: E.run_instrument("stage6_simulate", "moving_target_sawtooth", snr="maybe"), ValueError, "snr must be"),
    (lambda: E.run_instrument("stage6_simulate", "moving_target_sawtooth", noise_truncation="label"),
     S6.Stage6Refusal, "noise_truncation"),
    (lambda: E.stage6_simulate("not a config", [0.0]), ValueError, "Stage6Config"),
    (lambda: E.run_instrument("stage6_simulate", E.PRESET_NAMES[0]), ValueError, "does not serve"),
])
def test_stage6_refusals_shown_as_refusals(call, exc, words):
    """Unsupported combinations are refused by stage6 (Stage6Refusal, a ValueError: the GUI shows it as REFUSED and
    the notebook prints 'REFUSED:'), never turned into a number."""
    assert issubclass(S6.Stage6Refusal, ValueError)
    with pytest.raises(exc, match=words):
        call()


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_notebook_stage6_panel_runs(capsys):
    """The setup cell's make_ui('stage6_simulate') lists every preset that serves the instrument and runs the first
    one when Run is pressed (Agg, outside a kernel): no refusal, the contract is printed, the route is shown."""
    widgets = pytest.importorskip("ipywidgets")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gen = _load_generator()
    code = [_src(c) for c in gen.build_cells(import_source="pass") if c["cell_type"] == "code"]
    setup = "\n".join(ln for ln in code[1].splitlines() if not ln.lstrip().startswith("%"))
    ns = {}
    exec(compile(setup, "setup_cell", "exec"), ns)
    capsys.readouterr()
    panel = ns["make_ui"]("stage6_simulate")
    pre = [w for w in panel.children if getattr(w, "description", "") == "preset"][0]
    assert tuple(pre.options) == E.instrument_presets("stage6_simulate")
    button = panel.children[-2]
    assert isinstance(button, widgets.Button) and button.description == "Run"
    button.click()
    plt.close("all")
    out = capsys.readouterr().out
    assert "REFUSED:" not in out and out.count("9. Conceptual question") == 1
    assert S6.ROUTE_62B in out
    _S6CACHE.clear()
    gc.collect()


def test_stage6_conditional_62b_bound_is_not_certified():
    """Field 'total' on the 6.2b route: the declared Stage 5 total_error_bound_v is an ESTIMATED term (D-J), so the
    output bound is CONDITIONAL although its enclosure basis is certified; the adapter must label it NOT_CERTIFIED.
    Same scene as test_moving_target_view_conditional_bound_is_not_certified (output_tolerance_v raised to 1 V only so
    that the engine accepts the field-total FOH term; a caller statement that enters neither the bound nor the
    status). Oracle: the conditional flag and the basis string of the engine result itself."""
    cfg, t = E.stage6_config("moving_target_sawtooth", field="total")
    cfg = dataclasses.replace(cfg, output_tolerance_v=1.0)
    r = E.stage6_simulate(cfg, t)
    det = r.engine_result.deterministic
    assert det.output_bound_conditional is True
    assert det.filtered.enclosure_basis["output_error_bound_v"] == IC.ENCLOSURE_BASIS_CERTIFIED
    assert r.value_status["max_output_error_bound_v"] == E.STATUS_NOT_CERTIFIED
    bands = [s for s in r.series if s.style == "band" and "output_error_bound_v" in s.name]
    assert bands and all(s.status == E.STATUS_NOT_CERTIFIED for s in bands)
    assert r.values["field"] == "total"
    del r, det
    gc.collect()


def test_stage6_real_multisection_route_from_the_controls():
    """kind = highpass on a stationary single-LPF preset adds an HPF: the chain is multi-section and stage6 takes the
    6.3-real route (route table), with BOUND status and the excluded u / s regions stated. Independent oracle: scipy
    lsim of the product of scipy's own Butterworth-4 low-pass (250 Hz) and Butterworth-1 high-pass (20 Hz) zpk designs
    (rest start) driven by the same Stage 5 difference samples (a constant DC level here, so the linear interpolation
    of lsim is exact). Tolerance: the engine's own output_error_bound_v (the claim under test) plus lsim's rounding,
    at most one float64 rounding per step of a state of norm <= 10 max|u|: N eps 10 max|u| (2.4e-10 V here)."""
    r = E.run_instrument("stage6_simulate", S6_CW, family="butterworth", order=1, fc_hz=20.0, kind="highpass",
                         snr="no", realization="no")
    res = r.engine_result
    assert r.values["route:deterministic"] == S6.ROUTE_63_REAL
    assert r.value_status["max_output_error_bound_v"] == E.STATUS_BOUND
    assert "not filtered and not bounded" in r.values["route_note"]
    assert "highpass" in r.values["chain"] and "lowpass" in r.values["chain"]
    u = np.asarray(res.stage5.difference_v, dtype=float)
    t = np.asarray(res.t_s, dtype=float)
    assert np.all(np.isfinite(u)) and np.ptp(u) == 0.0       # a constant DC input: lsim interpolation is exact
    z1, p1, k1 = butter_zpk(4, 250.0)
    z2, p2, k2 = ss.butter(1, 2.0 * math.pi * 20.0, btype="high", analog=True, output="zpk")
    _tt, yl, _x = ss.lsim(ss.ZerosPolesGain(np.r_[z1, z2], np.r_[p1, p2], k1 * k2), u, t - t[0])
    y = np.asarray(res.output_v, dtype=float)
    ok = np.isfinite(y)
    tol = np.asarray(res.deterministic.output_error_bound_v)[ok] + u.size * EPS * 10.0 * float(np.max(np.abs(u)))
    assert ok.all() and np.all(np.abs(y[ok] - yl[ok]) <= tol)
    assert abs(y[-1]) < 0.05 * abs(u[0])                     # the DC block removes the DC level (H(0) = 0)


# ============================================================ nb_int: interactive scenarios (SCENE_CONTROLS, custom)
# Added by the notebook-first step (adapter, 2026-11-26). Every test name carries "nbint" (focused mutation selector).
# Oracles here are independent closed forms or engine objects read directly; tolerances are justified per test.
MT = "moving_target_sawtooth"
SFCW = "sfcw_stationary_target"
IQP = "iq_imbalanced_sawtooth"
NZS = "noisy_sawtooth_swept_lo"
TRI_NB = "triangle_moving_target"
_WF_CLASS = {"SawtoothFMCW": "sawtooth", "TriangleFMCW": "triangle", "CWWaveform": "cw",
             "SteppedFrequencyWaveform": "sfcw"}


def _deep_eq(a, b, path="r"):
    """Bitwise structural equality of two adapter outputs (arrays with NaN in the same places, floats by ==,
    mappings / sequences / dataclasses recursively). Returns the first differing path or None."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        aa, bb = np.asarray(a), np.asarray(b)
        if aa.shape != bb.shape or aa.dtype != bb.dtype:
            return path
        if aa.dtype.kind in "fc":
            return None if np.array_equal(aa, bb, equal_nan=True) else path
        return None if np.array_equal(aa, bb) else path
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        if type(a) is not type(b):
            return path
        for f in dataclasses.fields(a):
            d = _deep_eq(getattr(a, f.name), getattr(b, f.name), path + "." + f.name)
            if d:
                return d
        return None
    if isinstance(a, (dict, type(E.CONVENTIONS))):
        if not isinstance(b, (dict, type(E.CONVENTIONS))) or list(a) != list(b):
            return path
        for k in a:
            d = _deep_eq(a[k], b[k], f"{path}[{k!r}]")
            if d:
                return d
        return None
    if isinstance(a, (tuple, list)):
        if type(a) is not type(b) or len(a) != len(b):
            return path
        for k, (x, y) in enumerate(zip(a, b)):
            d = _deep_eq(x, y, f"{path}[{k}]")
            if d:
                return d
        return None
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return None
    if type(a) is not type(b):
        return path
    try:
        return None if a == b else path
    except Exception:                                   # objects without a value equality: compare by type only
        return None


def _result_diff(r1, r2):
    for f in ("instrument", "title", "panels", "series", "values", "value_units", "value_kinds", "value_status",
              "reference_planes", "contract", "assumptions", "engine_calls", "validity_note", "label"):
        d = _deep_eq(getattr(r1, f), getattr(r2, f), f)
        if d:
            return d
    return None if E.describe(r1) == E.describe(r2) else "describe"


def _check_encoding_nbint(r):
    """(e) the appended describe() block: the old part is unchanged and ends with the Label line; Method, Encoding
    (one line per series with its name and [status], every panel with axes and units), the colour rule, the status
    and kind keys of what is used, and the validity note."""
    txt = E.describe(r)
    txt.encode("ascii")
    head, sep, tail = txt.partition("\nMethod: ")
    assert sep and head.endswith("Label: " + r.label)
    assert tail.split("\n", 1)[0] == E.INSTRUMENT_METHOD[r.instrument]
    assert "\nEncoding (what each drawn element means):\n" in txt
    for k, p in enumerate(r.panels):
        assert f"  Panel {k + 1} '{p.title}': x = {p.x_label} [{p.x_unit}]" in txt
        assert f"y = {p.y_label} [{p.y_unit}]" in txt
    enc = [ln for ln in txt.split("\n") if ln.startswith("    - ")]
    in_panel_order = [s for k in range(len(r.panels)) for s in r.series if s.panel == k]
    assert len(enc) == len(r.series) == len(in_panel_order)
    for ln, s in zip(enc, in_panel_order):
        assert f": {s.name} [{s.status}: " in ln and f"; kind {s.kind}; plane " in ln
        if s.note:
            assert ln.endswith("; note: " + s.note)
        col = s.color or {"CERTIFIED": "tab:green", "ESTIMATED": "tab:orange", "DISPLAY_ONLY": "tab:purple",
                          "INDICATOR": "tab:gray", "NOT_CERTIFIED": "tab:red", "BOUND": "tab:olive",
                          "REALIZATION": "tab:cyan", "NOT_EVALUATED": "k"}.get(s.status)   # plot() rule, restated
        word = ("default colour cycle" if not col else {"k": "black", "tab:gray": "grey"}.get(col, col[4:] if
                col.startswith("tab:") else None) or f"grey level {float(col):g}")
        assert f", {word}: {s.name} [" in ln, (word, ln)
    assert "  " + E.ENCODING_COLOUR_RULE in txt
    used = {s.status for s in r.series} | set(r.value_status.values())
    key = next(ln for ln in txt.split("\n") if ln.startswith("Status key (statuses used here): "))
    for st in used:
        assert f"{st} = {E.STATUS_MEANING[st]}" in key
    assert any(ln.startswith("Kind key (kinds used here): ") for ln in txt.split("\n"))
    assert txt.endswith("Validity: " + r.validity_note.encode("ascii", "backslashreplace").decode("ascii"))


def test_nbint_scene_controls_structure():
    """SCENE_CONTROLS: the nine groups in order; every control has a group, a unit-or-dimensionless widget, an engine
    field named in its help, bounds stated in its help, a valid part; the flat name space is unique; the defaults
    come from scene_controls (ControlSpec.default is None); the method / status / kind keys cover what they key."""
    assert tuple(E.SCENE_CONTROLS) == E.SCENE_CONTROL_GROUPS == (
        "TX waveform", "Targets", "Propagation and RX delays", "Mixer / I/Q", "Noise", "IF chain", "Record",
        "Sampling / AAF", "Respiration")
    names = [c.name for g in E.SCENE_CONTROLS.values() for c in g]
    assert len(names) == len(set(names)) == len(E.SCENE_CONTROL_SPECS)
    for g, cs in E.SCENE_CONTROLS.items():
        for c in cs:
            assert isinstance(c, E.ControlSpec) and c.group == g and c.default is None
            assert c.part in ("scene", "chain", "respiration", "option")
            assert c.widget in ("choice", "int", "float", "float_log", "bool")
            assert c.engine_field and c.engine_field in c.help
            if c.widget in ("float", "float_log", "int"):
                assert "bounds " in c.help
            if c.widget == "choice":
                assert c.options and all(o in c.help for o in c.options)
            if c.widget == "float_log":
                assert c.ui_minimum is not None and c.ui_maximum is not None and 0 < c.ui_minimum < c.ui_maximum
            if c.minimum is not None and c.maximum is not None:
                assert c.minimum < c.maximum
    for k in range(1, E.MAX_TARGETS + 1):
        assert {f"target{k}_range_m", f"target{k}_reflection", f"target{k}_velocity_mps"} <= set(names)
    assert set(E.INSTRUMENT_METHOD) == set(E.ALL_INSTRUMENTS) | {"display_spectrum"}
    assert set(E.STATUS_MEANING) == set(E.STATUSES)
    assert set(E.KIND_MEANING) >= set(S6.KINDS.values())
    for n in E.ALL_PRESET_NAMES:
        d = E.scene_controls(n)
        assert set(d) == set(names)


def _engine_value(p, name):
    """What the ENGINE receives for control `name` in scenario p, read from engine objects (Stage5Config built by the
    adapter's constructor composition, the designed IFChain, stage6_config, if_motion.respiration_if_input)."""
    c = E.SCENE_CONTROL_SPECS[name]
    if c.part == "chain":
        ch = p.chain()
        if name == "gain_v":
            return ch.gain_v
        if name == "e_n_v_per_sqrt_hz":
            return ch.e_n_v_per_sqrt_hz
        slot = next(s for s in ("lpf_q", "post0", "lpf", "hpf") if name.startswith(s + "_"))
        fld = name[len(slot) + 1:]
        sec = {"lpf": ch.lpf, "hpf": ch.hpf, "post0": ch.post[0] if ch.post else None,
               "lpf_q": p.chain_q().lpf}[slot]
        if fld == "enabled":
            return sec is not None if slot != "lpf_q" else _deep_eq(p.chain_q(), ch) is not None
        return getattr(sec, fld)
    if c.part == "respiration":
        x = p.respiration.engine_input()
        f = name[len("resp_"):]
        if f in ("t_start_s", "t_step_s", "n_samples", "output_tolerance_v"):
            cfg, t = E.stage6_config(p)
            return {"t_start_s": float(t[0]), "t_step_s": float(t[1] - t[0]), "n_samples": int(t.size),
                    "output_tolerance_v": cfg.output_tolerance_v}[f]
        return getattr(x, f)
    if c.part == "option":
        if name == "f_tone_hz":
            return E.run_scenario("aliasing_demo_view", p).values["f_tone_hz"]
        cfg, _t = E.stage6_config(p)
        return cfg.aaf.fs_hz if name == "fs_hz" else cfg.aaf.range_of_interest_m
    sc = p.scene
    cfg = E.stage5_config_x(sc) if isinstance(sc, E.ExtendedScene) else E.stage5_config(sc)
    s3 = cfg.stage4.stage3
    w = s3.waveform
    if name == "waveform":
        return _WF_CLASS[type(w).__name__]
    if name in ("f0_hz", "bandwidth_hz", "chirp_s", "idle_s", "k_v_hz_per_v"):
        if hasattr(w, "cfg"):
            return getattr(w.cfg, {"f0_hz": "f0", "bandwidth_hz": "B", "chirp_s": "Tc", "idle_s": "T_idle",
                                   "k_v_hz_per_v": "K_v"}[name])
        return w.f0
    if name in ("step_hz", "n_steps", "dwell_s"):
        return getattr(w, {"step_hz": "df", "n_steps": "N", "dwell_s": "T_step"}[name])
    if name == "n_targets":
        return len(s3.targets)
    if name.startswith("target"):
        k, f = name[len("target"):].split("_", 1)
        return getattr(s3.targets[int(k) - 1], f)
    if name == "c_m_per_s":
        return s3.c
    if name == "delay_model":
        return s3.delay_model
    if name in ("rx_delay_s", "lo_delay_s"):
        return getattr(cfg.delays, name)
    if name == "antenna_law":
        return cfg.stage4.antenna.law
    if name == "iq_enabled":
        return cfg.iq is not None
    if name.startswith("iq_"):
        return getattr(cfg.iq, name[3:])
    if name == "noise_enabled":
        return cfg.noise is not None
    if name in ("noise_additive_density_v2_hz", "noise_additive_band_hz"):
        return getattr(cfg.noise, name[len("noise_"):])
    if name.startswith("noise_rf_"):
        return getattr(cfg.noise.rf_noise, {"noise_rf_density_w_hz": "density_w_hz", "noise_rf_f_low_hz": "f_low_hz",
                                            "noise_rf_f_high_hz": "f_high_hz"}[name])
    cfg6, t = E.stage6_config(p)
    return {"t_start_s": float(t[0]), "t_step_s": float(t[1] - t[0]), "n_samples": int(t.size),
            "output_tolerance_v": cfg6.output_tolerance_v}[name]


_T4 = {"n_targets": 4, "target4_range_m": 2.0, "target4_reflection": 0.5, "target4_velocity_mps": 0.0}
_NBINT_CASES = [
    # (control, base preset, other overrides, value)
    ("waveform", MT, {}, "triangle"), ("f0_hz", MT, {}, 1200.0), ("bandwidth_hz", MT, {}, 3000.0),
    ("chirp_s", MT, {}, 0.012), ("idle_s", MT, {}, 0.003), ("k_v_hz_per_v", MT, {}, 2000.0),
    ("step_hz", SFCW, {}, 400.0), ("n_steps", SFCW, {}, 6), ("dwell_s", SFCW, {}, 0.02),
    ("n_targets", AAF, {}, 2), ("c_m_per_s", MT, {}, 1100.0), ("delay_model", MT, {}, "first_order"),
    ("rx_delay_s", MT, {}, 3.0e-4), ("lo_delay_s", MT, {}, 5.0e-5), ("antenna_law", MT, {}, "constant_gain"),
    ("iq_enabled", AAF, {}, True), ("iq_gain_error", IQP, {}, 0.1), ("iq_phase_error_rad", IQP, {}, 0.2),
    ("iq_dc_offset_i_v", IQP, {}, 0.03), ("iq_dc_offset_q_v", IQP, {}, -0.04),
    ("noise_enabled", AAF, {}, True), ("noise_additive_density_v2_hz", NZS, {}, 2.0e-5),
    ("noise_additive_band_hz", NZS, {}, 2000.0), ("noise_rf_density_w_hz", NZS, {}, 2.0e-9),
    ("noise_rf_f_low_hz", NZS, {}, 700.0), ("noise_rf_f_high_hz", NZS, {}, 1300.0),
    ("e_n_v_per_sqrt_hz", S6_CW, {}, 2.0e-3),
    ("lpf_enabled", RESP, {}, False), ("lpf_family", S6_CW, {}, "bessel"), ("lpf_order", S6_CW, {}, 3),
    ("lpf_fc_hz", S6_CW, {}, 300.0), ("lpf_ripple_db", S6_CW, {"lpf_family": "chebyshev1"}, 0.5),
    ("lpf_bessel_norm", S6_CW, {"lpf_family": "bessel"}, "delay"),
    ("hpf_enabled", S6_CW, {"hpf_family": "rc", "hpf_fc_hz": 1.0}, True), ("hpf_family", RESP, {}, "rc"),
    ("hpf_order", RESP, {}, 3), ("hpf_fc_hz", RESP, {}, 0.05),
    ("hpf_ripple_db", RESP, {"hpf_family": "chebyshev1"}, 1.5),
    ("hpf_bessel_norm", RESP, {"hpf_family": "bessel"}, "delay"),
    ("post0_enabled", S6_CW, {"post0_family": "butterworth", "post0_order": 2, "post0_fc_hz": 2000.0}, True),
    ("post0_family", S6_CW, {"post0_enabled": True, "post0_order": 2, "post0_fc_hz": 2000.0}, "bessel"),
    ("post0_order", S6_CW, {"post0_enabled": True, "post0_family": "butterworth", "post0_fc_hz": 2000.0}, 3),
    ("post0_fc_hz", S6_CW, {"post0_enabled": True, "post0_family": "butterworth", "post0_order": 2}, 2500.0),
    ("post0_ripple_db", S6_CW, {"post0_enabled": True, "post0_family": "chebyshev1", "post0_order": 2,
                                "post0_fc_hz": 2000.0}, 0.25),
    ("post0_bessel_norm", S6_CW, {"post0_enabled": True, "post0_family": "bessel", "post0_order": 2,
                                  "post0_fc_hz": 2000.0}, "delay"),
    ("lpf_q_enabled", IQP, {}, False), ("lpf_q_family", IQP, {}, "bessel"), ("lpf_q_order", IQP, {}, 3),
    ("lpf_q_fc_hz", IQP, {}, 1700.0), ("lpf_q_ripple_db", IQP, {"lpf_q_family": "chebyshev1"}, 0.75),
    ("lpf_q_bessel_norm", IQP, {"lpf_q_family": "bessel"}, "delay"), ("gain_v", S6_CW, {}, 2.0),
    ("t_start_s", MT, {}, 1.0e-3), ("t_step_s", MT, {}, 5.0e-6), ("n_samples", MT, {}, 2000),
    ("output_tolerance_v", MT, {}, 0.02),
    ("fs_hz", AAF, {}, 3000.0), ("r_max_m", AAF, {}, 1.2), ("f_tone_hz", AAF, {}, 2000.0),
    ("resp_amplitude_v", RESP, {}, 0.7), ("resp_wavelength_m", RESP, {}, 0.02),
    ("resp_displacement_m", RESP, {}, 0.002), ("resp_rate_hz", RESP, {}, 0.3), ("resp_phase0_rad", RESP, {}, 0.4),
    ("resp_dc_v", RESP, {}, 0.15), ("resp_t_start_s", RESP, {}, 0.5), ("resp_t_step_s", RESP, {}, 2.0 ** -8),
    ("resp_n_samples", RESP, {}, 3000), ("resp_output_tolerance_v", RESP, {}, 2.0e-3),
]
for _k in range(1, E.MAX_TARGETS + 1):
    _NBINT_CASES += [(f"target{_k}_range_m", AAF, dict(_T4), 0.65 + 0.3 * _k),
                     (f"target{_k}_reflection", AAF, dict(_T4), -0.5 if _k != 2 else 0.3 + 0.4j),
                     (f"target{_k}_velocity_mps", AAF, dict(_T4), 0.05)]


def test_nbint_every_control_has_a_case():
    assert sorted(c[0] for c in _NBINT_CASES) == sorted(E.SCENE_CONTROL_SPECS)


@pytest.mark.parametrize("name,base,extra,value", _NBINT_CASES, ids=[c[0] for c in _NBINT_CASES])
def test_nbint_every_control_reaches_the_engine(name, base, extra, value):
    """(b) structural: the override value is what the engine object receives (exact: the value is passed through,
    no arithmetic; record step t[1] - t[0] of t_start + k dt carries one rounding, rel 4 eps). The scenario differs
    from the preset, is named +custom, lists the override and serves only what scenario_applicability serves."""
    ov = dict(extra)
    ov[name] = value
    p = E.custom_preset(base, **ov)
    got = _engine_value(p, name)
    if name in ("t_step_s", "resp_t_step_s"):
        assert abs(got - value) <= 4 * EPS * (abs(value) + abs(_engine_value(p, name.replace("step", "start"))))
    else:
        assert got == value and type(got) in (type(value), float, int, complex, np.float64, bool, str), (got, value)
    assert p.name == base + E.CUSTOM_SUFFIX and E.CUSTOM_MARK in p.description and f"{name} = {value!r}" in \
        p.description
    app = E.scenario_applicability(p)
    assert set(p.instruments) == {i for i in E.ALL_INSTRUMENTS if not app[i]} and p.instruments
    assert E.scene_controls(p)[name] == value if E.SCENE_CONTROL_SPECS[name].widget != "bool" else True


# bound edges that a CROSS-FIELD rule (stated in the control's constraint text) makes unreachable alone: the
# per-field bound is still the validator's, but the other field must move first
_BOUND_SKIP = {("noise_rf_f_low_hz", "max"): "f_high > f_low with f_high <= F_MAX_HZ: f_low = F_MAX_HZ is refused "
                                              "by the cross-field rule",
               ("noise_rf_f_high_hz", "min"): "f_high > f_low > 0: an f_high next to 0 is refused by the cross-field "
                                              "rule"}
# bases where the cross-field rules of the default case would hide the per-field edge
_BOUND_BASE = {"c_m_per_s": (AAF, {}), "n_targets": (AAF, {})}


def _bound_cases():
    out = []
    case = {c[0]: c for c in _NBINT_CASES}
    for name, c in E.SCENE_CONTROL_SPECS.items():
        if c.widget not in ("float", "float_log", "int"):
            continue
        for side, b, opn in (("min", c.minimum, c.minimum_open), ("max", c.maximum, c.maximum_open)):
            if b is not None and (name, side) not in _BOUND_SKIP:
                base, extra = _BOUND_BASE.get(name, (case[name][1], case[name][2]))
                out.append((name, side, b, opn, base, extra))
    return out


@pytest.mark.parametrize("name,side,b,opn,base,extra", _bound_cases(),
                         ids=[f"{c[0]}-{c[1]}" for c in _bound_cases()])
def test_nbint_control_bounds_equal_the_engine_validators(name, side, b, opn, base, extra):
    """Every finite bound of a control is the validator's: the bound itself is accepted iff the bound is closed, the
    next representable value outward is refused, the next inward is accepted (integers: +-1). Refusals are
    ValueError naming the control."""
    c = E.SCENE_CONTROL_SPECS[name]
    out_dir = -math.inf if side == "min" else math.inf
    if c.widget == "int":
        outward, inward = (b - 1, b + 1) if side == "min" else (b + 1, b - 1)
    else:
        outward, inward = float(np.nextafter(b, out_dir)), float(np.nextafter(b, -out_dir))
    if side == "min" and name in ("noise_additive_density_v2_hz", "noise_rf_density_w_hz"):
        inward = float(np.finfo(float).tiny)    # constraint text: a positive density must be a NORMAL float64
        with pytest.raises(ValueError, match=name):              # (R5.5C-02): the subnormal neighbour is refused
            E.custom_preset(base, **dict(extra, **{name: float(np.nextafter(b, -out_dir))}))
    if side == "min" and name.endswith("_ripple_db"):
        # if_filter numerical edge (IMPLEMENTATION_NOTES, unresolved): below about 1e-15 dB, 10^(r/10) - 1 rounds to 0
        # and if_filter.design raises ZeroDivisionError; the adapter turns it into a ValueError naming the section
        with pytest.raises(ValueError, match=name[:-len("_ripple_db")] + " section"):
            E.custom_preset(base, **dict(extra, **{name: float(np.nextafter(b, -out_dir))}))
        inward = 1.0e-9
    if side == "min" and name == "resp_wavelength_m":
        # adapter guard: the engine accepts a subnormal wavelength, beta = 4 pi x_r / lambda overflows and the input
        # is non-finite; the adapter refuses a non-finite input (IMPLEMENTATION_NOTES); 1e-300 keeps beta finite
        with pytest.raises(ValueError, match="resp_wavelength_m.*not finite"):
            E.custom_preset(base, **dict(extra, **{name: float(np.nextafter(b, -out_dir))}))
        inward = 1.0e-300
    if name.endswith("_order"):
        extra = dict(extra, **{name.replace("_order", "_family"): "butterworth"})
    edge_extra = extra
    if name == "n_targets" and side == "max":                   # 4 targets: the 4th needs all of its fields
        edge_extra = {k: v for k, v in _T4.items() if k != "n_targets"}

    def build(v, ex):
        return E.custom_preset(base, **dict(ex, **{name: v}))
    if opn:
        with pytest.raises(ValueError):
            build(b, edge_extra)
    else:
        build(b, edge_extra)
    with pytest.raises(ValueError, match=name if not name.startswith(("lpf", "hpf", "post0")) else
                       name.split("_")[0]):
        build(outward, edge_extra)
    build(inward, extra)
    for (n2, s2), why in _BOUND_SKIP.items():
        assert why and n2 in E.SCENE_CONTROL_SPECS and "f_high > f_low" in E.SCENE_CONTROL_SPECS[n2].constraint


def test_nbint_no_override_is_the_preset_and_applicability_rule():
    """No override, all-None overrides and the complete scene_controls dict passed back return the preset itself
    (so its results are bitwise the preset's); the structural applicability rule reproduces every registered
    preset's instruments; a non-served instrument carries a reason."""
    for n in E.ALL_PRESET_NAMES:
        p = E.preset(n)
        assert E.custom_preset(p) is p and E.custom_preset(n) == p
        assert E.custom_preset(p, **{k: None for k in E.SCENE_CONTROL_SPECS}) is p
        assert E.custom_preset(p, **E.scene_controls(p)) is p
        app = E.scenario_applicability(p)
        assert set(app) == set(E.ALL_INSTRUMENTS)
        assert {i for i in E.ALL_INSTRUMENTS if not app[i]} == set(p.applicable()), n
        assert all(app[i] for i in E.ALL_INSTRUMENTS if i not in p.applicable())


def _served_pairs():
    return [(n, i) for n in E.ALL_PRESET_NAMES for i in E.preset(n).applicable()]


@pytest.mark.parametrize("name", E.ALL_PRESET_NAMES)
def test_nbint_no_override_scenario_reproduces_the_preset_bitwise(name):
    """(a) for every instrument a preset serves: run_instrument(inst, preset) == run_instrument(..., scene_overrides=
    {}) == run_scenario(inst, custom_preset(preset)) field by field, bitwise (same engine calls on the same objects;
    the run is shared to bound memory). (e) the appended Encoding / Method block of each result."""
    _CACHE.clear()
    _S6CACHE.clear()
    gc.collect()
    p = E.preset(name)
    run = E.simulate(p.scene) if p.scene is not None else None
    for inst in p.applicable():
        kw = {"run": run} if run is not None and inst not in ("vco_view", "bode", "step_response", "dc_block_view",
                                                              "image_ratio_view", "aliasing_demo_view") else {}
        r0 = E.run_instrument(inst, name, **kw)
        r1 = E.run_instrument(inst, name, scene_overrides={}, **kw)
        r2 = E.run_scenario(inst, E.custom_preset(name), **kw)
        assert _result_diff(r0, r1) is None, (inst, _result_diff(r0, r1))
        assert _result_diff(r0, r2) is None, (inst, _result_diff(r0, r2))
        _check_encoding_nbint(r0)
        del r0, r1, r2
        gc.collect()


def test_nbint_sawtooth_beat_oracle():
    """(c) stationary sawtooth: the line of a custom target is at f_b = S (2R/c + tau_rx - tau_lo) with S = B / T_c
    (closed form computed here: 4e5 Hz/s x 2.45 ms = 980 Hz). Tolerance 1e-12 f_0 + 1e-9 f_b: the engine's
    per-target descriptor grid rounding (as the iq_view test) plus a few ulps of f_0 in the beat difference."""
    p = E.custom_preset(SINGLE, target1_range_m=1.1, rx_delay_s=3.0e-4, lo_delay_s=5.0e-5)
    sc = p.scene
    fb = (sc.bandwidth_hz / sc.chirp_s) * (2 * 1.1 / sc.c_m_per_s + 3.0e-4 - 5.0e-5)
    assert fb == pytest.approx(980.0, rel=1e-12)
    r = E.run_scenario("line_spectrum", p)
    (ln,) = r.values["lines"]
    assert abs(ln.frequency_hz - fb) <= 1e-12 * sc.f0_hz + 1e-9 * fb
    assert any("CUSTOM scenario" in a and "target1_range_m = 1.1" in a for a in r.assumptions)
    _check_encoding_nbint(r)
    r2 = E.run_instrument("line_spectrum", SINGLE, scene_overrides={"target1_range_m": 1.1, "rx_delay_s": 3.0e-4,
                                                                     "lo_delay_s": 5.0e-5})
    assert _result_diff(r, r2) is None


@pytest.mark.parametrize("v", [50.0, -20.0])
def test_nbint_cw_doppler_oracle_and_sign(v):
    """(c) CW moving target (exact delay model): the echo frequency is kappa f_0 with kappa = (c - v)/(c + v), so the
    signed beat is f_b = (kappa - 1) f_0 = -2 v f_0 / (c + v) (first order -2 v f_0 / c; v > 0 RECEDING gives
    f_b < 0, the engine convention f_D < 0 for v > 0). Tolerance 1e-12 |f_b|: kappa is a ratio of two float sums
    (a few ulps), times f_0. The first-order form differs by the factor c / (c + v) (5 % at v = 50, c = 1000)."""
    p = E.custom_preset(MT, waveform="cw", target1_velocity_mps=v)
    assert p.scene.bandwidth_hz == 0.0 and "bandwidth_hz cleared" in p.description
    f0, c = p.scene.f0_hz, p.scene.c_m_per_s
    fb = -2.0 * v * f0 / (c + v)
    r = E.run_scenario("moving_target_view", p)
    (pr,) = r.engine_result.predictions
    assert abs(pr.beat_frequency_hz - fb) <= 1e-12 * abs(fb)
    assert abs(pr.doppler_frequency_hz - fb) <= 1e-12 * abs(fb)
    assert abs(pr.stage5_beat_frequency_hz - fb) <= 1e-12 * abs(fb)
    assert (pr.beat_frequency_hz < 0) == (v > 0)
    # rel 1e-9 (V-09 justification): both sides are the same exact identity 2|v|f0/c - |f_b| = 2|v|f0 |v|/(c (c+v))
    # evaluated by two float64 routes; the left side is a difference of two ~100 Hz numbers (a few ulps, ~3e-14 Hz)
    # leaving a ~5 Hz gap, so cancellation amplifies the error ~20x to a relative ~1e-14; 1e-9 is a loose ceiling
    # that a wrong first-order factor (5 % at v = 50 m/s, c = 1000 m/s) cannot meet
    assert abs(abs(fb) - 2 * abs(v) * f0 / c) == pytest.approx(2 * abs(v) * f0 / c * abs(v) / (c + v), rel=1e-9)
    _check_encoding_nbint(r)


def test_nbint_iq_image_ratio_oracle():
    """(c) custom I/Q imbalance: image_ratio_mixer equals the closed-form IRR (1 - 2g cos phi + g^2) / (1 + 2g cos phi
    + g^2), g = 1 + eps (rtol 1e-12: a few float64 operations on order-1 numbers, as the iq_view test); with equal
    I / Q chains (lpf_q disabled) the image ratio is that value at every frequency (rtol 1e-9, as the
    image_ratio_view test)."""
    p = E.custom_preset(IQP, iq_gain_error=0.1, iq_phase_error_rad=0.2)
    r = E.run_scenario("image_ratio_view", p)
    assert r.values["image_ratio_mixer"] == pytest.approx(_irr_closed_form(0.1, 0.2), rel=1e-12)
    p2 = E.custom_preset(IQP, iq_gain_error=0.1, iq_phase_error_rad=0.2, lpf_q_enabled=False)
    assert p2.lpf_q is None and "lpf_q section removed" in p2.description
    r2 = E.run_scenario("image_ratio_view", p2)
    np.testing.assert_allclose(10 ** (np.asarray(r2.series[0].y) / 10), _irr_closed_form(0.1, 0.2), rtol=1e-9)
    _check_encoding_nbint(r2)


def test_nbint_butterworth_noise_integral_oracle():
    """(c) custom amplifier noise e_n = 2 mV/sqrt(Hz) through a custom Butterworth-3 300 Hz: one-sided output variance
    e_n^2 f_c (pi/2n) / sin(pi/2n) (closed form of int_0^inf df / (1 + (f/f_c)^2n), _bn_butter); rtol 1e-8 (6.4a
    quadrature rtol 1e-9 plus rounding, the basis of test_stage6_noise_and_snr_independent)."""
    p = E.custom_preset(S6_CW, e_n_v_per_sqrt_hz=2.0e-3, lpf_fc_hz=300.0, lpf_order=3)
    r = E.run_scenario("stage6_simulate", p, snr="no", realization="no")
    sig2 = (2.0e-3) ** 2 * _bn_butter(3, 300.0)
    assert abs(r.values["noise_total_variance_v2"] - sig2) <= 1e-8 * sig2
    _check_encoding_nbint(r)


def test_nbint_ideal_sampler_alias_oracle():
    """(c) custom sampling rate f_s = 3000 Hz: the 2460 Hz tone aliases to |2460 - 3000| = 540 Hz (zone 2, folded
    about f_s / 2 = 1500 Hz); the 6.5 table reports the new f_s and Nyquist f_s / 2 (exact halving)."""
    p = E.custom_preset(AAF, fs_hz=3000.0)
    r = E.run_scenario("aliasing_demo_view", p)
    # rel 1e-12 (V-09 justification): the alias |f - k f_s| of exactly representable 2460 and 3000 Hz is exact in
    # float64 (integers < 2^53); the engine may form it through round(f / f_s) and a product, which adds at most a few
    # ulps of 3000 Hz (~1e-12 absolute, rel ~2e-15 on 540 Hz): 1e-12 relative covers that with margin
    assert r.values["alias_hz"] == pytest.approx(540.0, rel=1e-12) and r.values["zone"] == 2
    assert r.values["fs_hz"] == 3000.0
    t = E.run_scenario("aaf_table", p)
    assert t.values["fs_hz"] == 3000.0 and t.values["nyquist_hz"] == 1500.0
    _check_encoding_nbint(t)


@pytest.mark.parametrize("base,ov,words", [
    (CW, {"bandwidth_hz": 4000.0}, "bandwidth_hz: not used by a 'cw'"),
    (MT, {"waveform": "cw", "k_v_hz_per_v": 5.0}, "k_v_hz_per_v: not used by a 'cw'"),
    (MT, {"waveform": "cw", "bandwidth_hz": 5.0}, "bandwidth_hz: not used by a 'cw'"),
    (MT, {"step_hz": 10.0}, "step_hz: not used by a 'sawtooth'"),
    (S6_CW, {"lpf_ripple_db": 0.5}, "lpf_ripple_db: ripple applies to a chebyshev1"),
    (S6_CW, {"lpf_bessel_norm": "delay"}, "lpf_bessel_norm: the Bessel normalization"),
    (MT, {"iq_gain_error": 0.1}, "iq_gain_error: the scene has no I/Q"),
    (IQP, {"iq_enabled": False, "iq_phase_error_rad": 0.1}, "iq_phase_error_rad: the scene has no I/Q"),
    (MT, {"noise_additive_density_v2_hz": 1e-6}, "noise_additive_density_v2_hz: the scene has no noise"),
    (NZS, {"noise_additive_density_v2_hz": 0.0, "noise_additive_band_hz": 10.0}, "the additive density is 0"),
    (MT, {"lpf_q_fc_hz": 100.0}, "a Q-branch section is used by an I/Q scene only"),
    (AAF, {"n_targets": 2, "target3_range_m": 1.0}, "target3_range_m: the scenario has n_targets = 2"),
    (SINGLE, {"target2_range_m": 1.0}, "target2_range_m: the scenario has n_targets = 1"),
    (SINGLE, {"n_targets": 2, "target2_range_m": 1.0}, r"give \['target2_reflection'\]"),
    (MT, {"target1_reflection": 1.5}, "target1_reflection"),
    (MT, {"target1_velocity_mps": 1000.0}, "target1_velocity_mps"),
    (MT, {"target1_velocity_mps": -1000.0}, "target1_velocity_mps"),
    (MT, {"n_samples": 60002}, "n_samples"),
    (MT, {"target1_range_m": 0.0}, "target1_range_m"),
    (MT, {"no_such_control": 1.0}, r"unknown override\(s\) \['no_such_control'\]"),
    (MT, {"n_samples": 2000.0}, "n_samples must be an integer"),
    (MT, {"f0_hz": True}, "f0_hz must be a real number"),
    (MT, {"iq_enabled": 1}, "iq_enabled must be a bool"),
    (MT, {"n_targets": True}, "n_targets must be an integer"),
    (MT, {"f0_hz": 1.0 + 1.0j}, "f0_hz must be a real number"),
    (S6_CW, {"lpf_fc_hz": 300.0 + 1.0j}, "lpf_fc_hz must be a real number"),
    (MT, {"waveform": "square"}, "waveform must be one of"),
    (SINGLE, {"waveform": "triangle"}, "waveform"),
    (SINGLE, {"target1_velocity_mps": 1.0}, "target1_velocity_mps: a wave-1 Scene has no such field"),
    (RESP, {"f0_hz": 1.0}, "f0_hz: preset 'respiration_cw_equivalent_input' has no Stage 5 scene"),
    (MT, {"resp_rate_hz": 1.0}, "resp_rate_hz: preset 'moving_target_sawtooth' has no RespirationSpec"),
    (SINGLE, {"fs_hz": 1000.0}, "fs_hz: sampling options are read by the wave-2"),
    (MT, {"r_max_m": 1.0}, "r_max_m: the scenario declares no sampling rate fs_hz"),
    (AAF, {"fs_hz": 0.0}, "fs_hz must be > 0"),
    (RESP, {"resp_rate_hz": 0.0}, "resp_rate_hz"),
    (RESP, {"resp_wavelength_m": 5e-324}, "the equivalent input u_v is not finite"),
    (S6_CW, {"lpf_family": "chebyshev1", "lpf_ripple_db": 5e-324}, "lpf section"),
    (S6_CW, {"gain_v": 0.0}, "gain_v"),
    (S6_CW, {"post0_enabled": True, "post0_fc_hz": 10.0}, r"give \['post0_family', 'post0_order'\]"),
    (S6_CW, {"lpf_family": "chebyshev1"}, "lpf_ripple_db is required"),
    (S6_CW, {"lpf_fc_hz": 1e16}, "lpf section"),
    (NZS, {"noise_rf_f_low_hz": 1300.0}, "noise_rf_f_low_hz"),
    (AAF, {"noise_enabled": True, "noise_rf_density_w_hz": 1e-9}, "a positive RF noise density needs"),
    (MT, {"n_targets": 2, "target2_range_m": 1.0, "target2_reflection": 0.5, "target2_velocity_mps": 0.1,
          "post0_enabled": True, "post0_family": "rc", "post0_fc_hz": 5000.0}, "serves no instrument"),
    (SFCW, {"waveform": "sawtooth"}, "bandwidth_hz|chirp_s|B|Tc|waveform"),
])
def test_nbint_refusals(base, ov, words):
    """(d) refusals are ValueError naming the parameter: unused field (C6), |Gamma| > 1, |v| >= c, n_samples beyond
    the adapter memory guard, unknown name, wrong type, missing fields of a new target / section, a multi-section
    moving scenario (no instrument: the 6.6 route table refuses it). Never converted into a number."""
    with pytest.raises(ValueError, match=words):
        E.custom_preset(base, **ov)


def test_nbint_instrument_not_served_and_not_evaluated_kept():
    """(d) an instrument the custom scenario does not serve is refused with the applicability reason (run_scenario
    and run_instrument(scene_overrides=...)); the swept-LO SNR with converted RF noise stays NOT_EVALUATED in a custom
    scenario (the engine's reason is kept, no number appears)."""
    p = E.custom_preset(MT, target1_velocity_mps=0.0)                 # stationary sawtooth: 6.2a, not 6.2b
    assert "moving_target_view" not in p.instruments
    with pytest.raises(ValueError, match="does not serve 'moving_target_view': the 6.2b scope"):
        E.run_scenario("moving_target_view", p)
    with pytest.raises(ValueError, match="does not serve 'iq_view': needs a quadrature"):
        E.run_instrument("iq_view", MT, scene_overrides={"f0_hz": 1100.0})
    with pytest.raises(ValueError, match="unknown instrument"):
        E.run_scenario("no_such_instrument", p)
    with pytest.raises(ValueError, match="scene_overrides must be a mapping"):
        E.run_instrument("vco_view", SINGLE, scene_overrides=[("f0_hz", 1.0)])
    q = E.custom_preset(NZS, target1_range_m=0.9)
    r = E.run_scenario("snr_meter", q)
    assert r.values["snr"] is None and r.value_status["snr"] == E.STATUS_NOT_EVALUATED
    assert r.values["status"] == "NOT EVALUATED" and "swept-LO converted RF noise" in r.values["reason"]
    _check_encoding_nbint(r)
    r0 = E.run_instrument("snr_meter", NZS)
    assert r0.value_status["snr"] == E.STATUS_NOT_EVALUATED


def test_nbint_structural_switches_report_and_clear():
    """Structural switches are reported in the description and never leave a silently unused value: a waveform
    switch clears the fields of the old waveform; removing a target, the I/Q mixer or the noise block is reported;
    enabling I/Q or noise takes the engine constructor defaults (iq.IQConfig, mixer_noise.MixerNoiseConfig)."""
    p = E.custom_preset(MT, waveform="triangle")
    assert p.scene.idle_s == 0.0 and "idle_s cleared (0.00225 -> 0" in p.description
    q = E.custom_preset(AAF, n_targets=1)
    assert len(q.scene.targets) == 1 and "targets 2..3 removed" in q.description
    i = E.custom_preset(AAF, iq_enabled=True)
    d = IQM.IQConfig()
    assert i.scene.iq == (d.gain_error, d.phase_error_rad, d.dc_offset_i_v, d.dc_offset_q_v)
    assert "iq.IQConfig defaults" in i.description
    assert set(i.instruments) == {"iq_view", "image_ratio_view", "aliasing_demo_view", "stage6_simulate"}
    n = E.custom_preset(AAF, noise_enabled=True, noise_additive_density_v2_hz=1e-6, noise_additive_band_hz=5000.0)
    assert {"noise_psd", "observable_view", "snr_meter"} <= set(n.instruments)
    m = E.custom_preset(NZS, noise_enabled=False)
    assert m.scene.noise is None and "noise block removed" in m.description
    s = E.custom_preset(IQP, iq_enabled=False)
    assert s.lpf_q is None and "lpf_q removed" in s.description and "I/Q mixer removed" in s.description
    r = E.custom_preset(S6_CW, lpf_family="rc")
    assert r.lpf.order == 1                                      # an RC section is first order by definition
    c2 = E.custom_preset(p, f0_hz=1100.0)                        # a custom scenario can be customized again
    assert c2.name == MT + E.CUSTOM_SUFFIX and c2.scene.f0_hz == 1100.0 and c2.scene.waveform == "triangle"


def test_nbint_describe_encoding_for_every_instrument():
    """(e) one result of every instrument (and display_spectrum) carries the Method line, the Encoding block, the
    colour rule, the status / kind keys and the validity note; the VC-08 NOT DRAWN line appears for a stage6 6.2b
    result whose total-deviation bound is a value and not a band; the VC-06 clauses are present."""
    seen = set()
    for n in E.ALL_PRESET_NAMES:
        p = E.preset(n)
        for inst in p.applicable():
            if inst in seen or inst in ("stage6_simulate",):
                continue
            seen.add(inst)
            r = E.run_instrument(inst, n)
            _check_encoding_nbint(r)
            nj = r.contract["not_justified"]
            if inst == "image_ratio_view":
                assert nj.endswith("; anything beyond the steady-state ratio of one line (transients, noise and "
                                   "offsets are not in this figure; see iq_view)")
            if inst == "observable_view":
                assert nj.endswith("; reading this one realization as an expected or typical record; reading the "
                                   "+-1 sigma band as a bound (samples outside it are expected)")
            if inst in ("cascade_propagation", "iq_view"):
                assert nj.endswith("; reading the BOUND band as a CERTIFIED enclosure")
            if inst == "respiration_view":
                assert "CERTIFIED enclosure" not in nj
            if inst == "respiration_distortion":
                assert nj.endswith("; reading the steady-state line sums as the start-up transient (see "
                                   "cascade_propagation) or as an end-to-end radar record (equivalent input)")
            del r
            gc.collect()
    assert seen == set(E.ALL_INSTRUMENTS) - {"stage6_simulate"}
    r = s6_of(MT)
    _check_encoding_nbint(r)
    txt = E.describe(r)
    assert "max_total_deviation_bound_v" in r.values                   # 6.2b route: the bound is a value
    if True:
        assert "  NOT DRAWN: output_v +- total_deviation_bound_v (max " in txt
    run = run_of(SINGLE)
    osc = E.if_oscilloscope(run, E.preset(SINGLE).chain())
    ds = E.oscilloscope_display_spectrum(osc)
    _check_encoding_nbint(ds)
    assert E.describe(ds).count("Method: ") == 1


def test_nbint_applicability_rule_cases():
    """The structural applicability rule on custom scenarios (not only on the registered presets): each clause of
    scenario_applicability is exercised by one scenario that differs from a preset in that clause only."""
    a = E.scenario_applicability(E.custom_preset(IQP, target1_velocity_mps=0.1))      # moving I/Q
    assert a["image_ratio_view"] == "" and "stationary targets" in a["iq_view"]
    assert "I/Q scene with moving targets" in a["stage6_simulate"]
    a = E.scenario_applicability(E.custom_preset(AAF, noise_enabled=True))           # noise block, no white source
    assert a["noise_psd"] == "" and a["snr_meter"] == "" and "no white noise source" in a["observable_view"]
    a = E.scenario_applicability(E.custom_preset(S6_CW, fs_hz=2000.0))               # f_s without R_max / f_tone
    assert "fs_hz and r_max_m" in a["aaf_table"] and "fs_hz and f_tone_hz" in a["aliasing_demo_view"]
    a = E.scenario_applicability(E.custom_preset(S6_CW, fs_hz=2000.0, r_max_m=1.0))
    assert a["aaf_table"] == "" and a["stage6_simulate"] == ""
    a = E.scenario_applicability(E.custom_preset(RESP, post0_enabled=True, post0_family="butterworth",
                                                 post0_order=2, post0_fc_hz=5.0))
    assert "ONE 6.1 section" in a["respiration_view"] and a["cascade_propagation"] == ""
    a = E.scenario_applicability(E.custom_preset(SINGLE, gain_v=2.0))
    assert "if_oscilloscope" in E.ALL_INSTRUMENTS and "gain_v = 2" in a["if_oscilloscope"] and a["bode"] == ""
    a = E.scenario_applicability(E.custom_preset(MT, target1_velocity_mps=0.0, post0_enabled=True,
                                                 post0_family="rc", post0_fc_hz=5000.0))   # stationary multi-section
    assert a["stage6_simulate"] == "" and "the 6.2b scope" in a["moving_target_view"]   # first failing clause
    a = E.scenario_applicability(dataclasses.replace(E.preset(TRI_NB), post=(E.FilterSpec("rc", 1, 5000.0),)))
    assert "ONE 6.1 section" in a["moving_target_view"] and "6.2b takes ONE filter" in a["stage6_simulate"]


def test_nbint_complete_controls_dict_with_a_switch():
    """Notebook usage: the complete scene_controls dict passed back with one structural switch is accepted (values
    equal to the current ones are no-ops, so the old waveform's fields are cleared and reported, not refused), and
    the description lists the effective override only."""
    d = dict(E.scene_controls(MT), waveform="cw")
    p = E.custom_preset(MT, **d)
    assert p.scene.waveform == "cw" and p.scene.bandwidth_hz == 0.0 and p.scene.chirp_s == 0.0
    txt = p.description.split(E.CUSTOM_MARK + ": ", 1)[1]
    assert txt.startswith("waveform = 'cw' | adjusted: bandwidth_hz cleared")
    with pytest.raises(ValueError, match="bandwidth_hz: not used by a 'cw'"):
        E.custom_preset(MT, **dict(d, bandwidth_hz=3000.0))                  # a CHANGED unused value is refused


# ---------------------------------------------------------------------------------------- nb_int fix (V-01..V-10)
# Findings of build_stage6/nb_int/verify/VERIFY.md resolved in build_stage6/nb_int/fix/RESOLUTION.md. Every test
# below failed on the adapter of 9b883c7 (a result instead of a refusal, an unused value accepted silently, or a
# refusal without the parameter named) and passes after the fix. Oracles: the refusal names the parameter; the
# accepted paths are compared BITWISE with the equivalent direct adapter call (same engine calls on equal objects).
def _series_bitwise(r1, r2):
    assert len(r1.series) == len(r2.series)
    for s, t in zip(r1.series, r2.series):
        for f in ("x", "y", "y_lower", "y_upper"):
            u, v = getattr(s, f), getattr(t, f)
            assert (u is None) == (v is None), (s.name, f)
            if u is not None:
                a, b = np.asarray(u), np.asarray(v)
                assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), (s.name, f)


@pytest.mark.parametrize("ov,words", [
    ({"gain_v": 2.0}, r"discard gain_v = 2 "),
    ({"hpf_enabled": True, "hpf_family": "rc", "hpf_fc_hz": 50.0}, r"discard hpf_enabled"),
    ({"post0_enabled": True, "post0_family": "butterworth", "post0_order": 2, "post0_fc_hz": 300.0},
     r"discard post0_enabled"),
])
def test_nbfix_v01_wave1_filter_controls_refused_on_a_chain_that_is_not_one_unit_gain_section(ov, words):
    """V-01: a wave-1 instrument rebuilds the chain from the filter controls as ONE unit-gain section; on a custom
    chain with a gain, an HPF or a post section that would silently discard the override (the assumptions would
    still list it), so run_scenario / run_instrument(scene_overrides=...) refuse, naming what would be lost."""
    p = E.custom_preset(SINGLE, **ov)
    assert "bode" in p.instruments
    for call in (lambda: E.run_instrument("bode", SINGLE, scene_overrides=ov, fc_hz=800.0),
                 lambda: E.run_scenario("bode", p, fc_hz=800.0),
                 lambda: E.run_scenario("step_response", p, family="bessel")):
        with pytest.raises(ValueError, match="rebuild the chain of the wave-1 instrument .*" + words):
            call()
    r = E.run_scenario("bode", p)                       # without filter controls: the custom chain itself
    _series_bitwise(r, E.bode(p.chain()))


def test_nbfix_v01_filter_controls_never_overwrite_a_custom_section_override():
    """V-01: a filter control that would change a section value set by a CUSTOM override is refused with the override
    key named (wave 1 and wave 2, including a kind switch that re-adds a removed HPF); a control on a value the
    custom scenario did not override, or on a registered preset, acts as before (bitwise the run_instrument
    result)."""
    with pytest.raises(ValueError, match=r"overwrite the CUSTOM override\(s\) \['lpf_fc_hz'\]"):
        E.run_instrument("bode", SINGLE, scene_overrides={"lpf_fc_hz": 500.0}, fc_hz=800.0)
    with pytest.raises(ValueError, match=r"overwrite the CUSTOM override\(s\) \['lpf_family'\]"):
        E.run_instrument("step_response", SINGLE, scene_overrides={"lpf_family": "bessel"}, family="chebyshev1")
    with pytest.raises(ValueError, match=r"overwrite the CUSTOM override\(s\) \['lpf_fc_hz'\]"):
        E.run_instrument("moving_target_view", MT, scene_overrides={"lpf_fc_hz": 1000.0}, fc_hz=800.0)
    with pytest.raises(ValueError, match=r"overwrite the CUSTOM override\(s\) \['hpf_enabled'\]"):
        E.run_instrument("dc_block_view", RESP, scene_overrides={"hpf_enabled": False}, kind="highpass", fc_hz=0.2)
    with pytest.raises(ValueError, match=r"address the lpf / hpf section, but scenario .* has neither"):
        E.run_instrument("moving_target_view", MT, scene_overrides={
            "lpf_enabled": False, "post0_enabled": True, "post0_family": "butterworth", "post0_order": 2,
            "post0_fc_hz": 1000.0}, fc_hz=800.0)
    # accepted: a control on a field the custom scenario did not override
    r = E.run_instrument("bode", SINGLE, scene_overrides={"f0_hz": 1100.0}, fc_hz=800.0)
    _series_bitwise(r, E.run_instrument("bode", SINGLE, fc_hz=800.0))
    assert any(a.startswith("CUSTOM scenario") and "f0_hz = 1100.0" in a for a in r.assumptions)
    r = E.run_instrument("dc_block_view", RESP, scene_overrides={"resp_rate_hz": 0.3}, fc_hz=2.0)
    _series_bitwise(r, E.run_instrument("dc_block_view", RESP, fc_hz=2.0))
    q = E.custom_preset(SINGLE, lpf_fc_hz=500.0)          # the custom value given again: no change, accepted
    _series_bitwise(E.run_scenario("bode", q, fc_hz=500.0), E.run_scenario("bode", q))
    for name in E.PRESET_NAMES:                         # registered wave-1 presets: unchanged behaviour
        _series_bitwise(E.run_scenario("bode", name, fc_hz=900.0), E.run_instrument("bode", name, fc_hz=900.0))


@pytest.mark.parametrize("name", E.PRESET_NAMES)
def test_nbfix_v02_amplifier_noise_on_a_wave1_scene_is_refused(name):
    """V-02: a wave-1 Scene is noiseless (no wave-1 instrument models e_n): scene_controls reports the control as
    unused (None) and custom_preset refuses any e_n value there under rule C6, naming the control; the wave-2
    scenarios keep accepting it (the e_n case of test_nbint_every_control_reaches_the_engine)."""
    assert E.scene_controls(name)["e_n_v_per_sqrt_hz"] is None
    for v in (1.0e-3, 0.0):
        with pytest.raises(ValueError, match=r"e_n_v_per_sqrt_hz: a wave-1 Scene is noiseless.*rule C6"):
            E.custom_preset(name, e_n_v_per_sqrt_hz=v)
    with pytest.raises(ValueError, match="e_n_v_per_sqrt_hz"):
        E.run_instrument("line_spectrum", name, scene_overrides={"e_n_v_per_sqrt_hz": 1.0e-3})
    p = E.preset(name)
    assert E.custom_preset(p, e_n_v_per_sqrt_hz=None) is p
    assert "not used by a wave-1 Scene" in E.SCENE_CONTROL_SPECS["e_n_v_per_sqrt_hz"].help
    assert E.scene_controls(S6_CW)["e_n_v_per_sqrt_hz"] == 1.0e-3


def test_nbfix_v03_kv_on_a_wave2_scene_is_reported_as_not_displayed():
    """V-03: K_v reaches the wave-2 waveform object but no wave-2 instrument observes it. Oracle of the claim: the
    Stage 5 IF (difference field) is bitwise independent of K_v (K_v only scales the control voltage
    V = (f - f0) / K_v, which Stage 5 does not use: no arithmetic involves it, hence bitwise). The custom scenario
    says so in its description and in the result's CUSTOM assumption; the control help says so; a wave-1 override
    (shown by vco_view, V_pp = B / K_v) carries no such note."""
    p0 = E.custom_preset(MT, n_samples=801)
    p1 = E.custom_preset(MT, n_samples=801, k_v_hz_per_v=7.0e3)
    assert E.make_waveform_x(p1.scene).cfg.K_v == 7.0e3
    d0 = np.asarray(E.simulate(p0.scene).stage5.difference_v)
    gc.collect()
    d1 = np.asarray(E.simulate(p1.scene).stage5.difference_v)
    assert d0.tobytes() == d1.tobytes()
    note = "k_v_hz_per_v reaches ChirpConfig.K_v but no wave-2 instrument displays it"
    assert note in p1.description and note not in p0.description
    r = E.run_scenario("moving_target_view", p1)
    assert any(note in a for a in r.assumptions)
    assert "displayed only by vco_view" in E.SCENE_CONTROL_SPECS["k_v_hz_per_v"].help
    w1 = E.custom_preset(SINGLE, k_v_hz_per_v=2.0e3)
    assert note not in w1.description
    v = E.run_scenario("vco_view", w1)
    # rel 4 eps: V_pp = B / K_v is one float64 division of the engine's control-voltage extremes (as the vco_view test)
    assert v.values["V_pp_v"] == pytest.approx(w1.scene.bandwidth_hz / 2.0e3, rel=4 * EPS)


def test_nbfix_v04_aaf_table_on_a_cw_scene_names_the_parameters():
    """V-04: a CW scene has no range-to-beat mapping (S = 0, range term 0): with only f_s and R_max the band of
    interest [0, f_b,max] is empty and aaf_table refuses, naming r_max_m and the options that set a band (guard_hz,
    band_of_interest_hz); with guard_hz the table is produced and f_b,max = 0 + 0 + guard EXACTLY (a sum of exact
    zeros and the guard). The structural applicability rule is unchanged and says this in its docstring."""
    q = E.custom_preset(NOISY_CW, fs_hz=4000.0, r_max_m=2.0)
    assert "aaf_table" in q.instruments
    with pytest.raises(ValueError, match=r"aaf_table: r_max_m = 2 m sets no band of interest for a CW scene.*"
                                         r"guard_hz > 0 or band_of_interest_hz"):
        E.run_scenario("aaf_table", q)
    t = E.run_scenario("aaf_table", q, guard_hz=50.0)
    assert t.values["fb_max_hz"] == 50.0 and t.values["band_of_interest_hz"] == (0.0, 50.0)
    t2 = E.run_scenario("aaf_table", q, band_of_interest_hz=(0.0, 120.0))
    assert t2.values["band_of_interest_hz"] == (0.0, 120.0)
    assert "a CW scene has no range-to-beat mapping" in E.SCENE_CONTROL_SPECS["r_max_m"].help
    assert "guard_hz > 0 or band_of_interest_hz" in E.scenario_applicability.__doc__
    a = E.run_scenario("aaf_table", AAF)                 # a linear FMCW scene: unchanged
    assert a.values["fb_max_hz"] > 0.0


def test_nbfix_v06_tiny_chebyshev_ripple_is_accepted_or_a_value_error():
    """V-06 (corrected defect text): if_filter raises ZeroDivisionError only when 10^(r/10) - 1 underflows to 0
    (r <~ 1e-323 dB, subnormal); larger tiny ripples design (low-pass) or are refused as repeated poles (high-pass).
    Through the adapter every case is either accepted or a ValueError naming the section, never another error."""
    for slot, base in (("lpf", S6_CW), ("hpf", RESP)):
        for r in (5e-324, 1e-323, 2e-323, 1e-300, 1e-17, 1e-15):
            try:
                E.custom_preset(base, **{f"{slot}_family": "chebyshev1", f"{slot}_ripple_db": r})
            except ValueError as exc:
                assert f"{slot} section" in str(exc), (slot, r, exc)


def test_nbfix_v10_serves_no_instrument_names_the_structural_overrides():
    """V-10: the 'serves no instrument' refusal names the overrides that set the refused structure (hpf_enabled for
    the moving target through HPF + LPF) before the per-instrument structural reasons."""
    with pytest.raises(ValueError, match=r"serves no instrument \(the structure set by the override\(s\) "
                                         r"hpf_enabled = True; .*6\.6 route table"):
        E.custom_preset(MT, hpf_enabled=True, hpf_family="butterworth", hpf_order=1, hpf_fc_hz=20.0)


def test_coord_new01_aaf_table_doppler_needs_the_vacuum_speed():
    """NEW-01 (coordinator fix, 2026-11-26): if_aaf.doppler_max_hz hard-codes the vacuum c0, so aaf_table refuses
    v_max_mps > 0 on a scene whose c_m_per_s differs from c0 (the EXAMPLE scaled scenes use 1000 m/s), naming both
    parameters; v_max_mps = 0 is unchanged. On the same scene with c_m_per_s = c0 the Doppler term enters f_b,max
    additively: oracle f_b,max(v) - f_b,max(0) = if_aaf.doppler_max_hz(v, f_max) (R6.0-20: the budget is a sum).
    Tolerance: the two budgets are ~60 Hz sums of a few doubles, so their difference carries an absolute rounding
    error of a few ulp(60 Hz) ~ 1e-14 Hz; 64 * eps * f_b,max bounds it with margin (the term itself is ~1e-4 Hz)."""
    from fmcwsim import if_aaf as _A
    with pytest.raises(ValueError, match=r"aaf_table: v_max_mps = 1 m/s needs the vacuum propagation speed.*"
                                         r"c_m_per_s = 1000 m/s"):
        E.run_scenario("aaf_table", E.custom_preset(AAF), v_max_mps=1.0)
    assert E.run_scenario("aaf_table", E.custom_preset(AAF)).values["fb_max_hz"] > 0.0
    q = E.custom_preset(AAF, c_m_per_s=_A.C0)
    t0 = E.run_scenario("aaf_table", q)
    t1 = E.run_scenario("aaf_table", q, v_max_mps=3.0)
    fdm = _A.doppler_max_hz(3.0, float(E.make_waveform_x(q.scene).f_max))
    d = t1.values["fb_max_hz"] - t0.values["fb_max_hz"]
    assert d > 0.0
    assert abs(d - fdm) <= 64.0 * np.finfo(float).eps * t1.values["fb_max_hz"]
