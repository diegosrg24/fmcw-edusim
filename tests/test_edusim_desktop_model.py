"""Tests of the desktop application's non-GUI logic (apps/edusim_desktop/desktop_model.py) - no window is opened.

Oracles are independent of the module under test:
  * the adapter fmcwsim.edusim called DIRECTLY with explicit arguments (the GUI mapping must reproduce it bit for bit);
  * the preset definitions themselves (Preset.applicable) for the preset filter;
  * the adapter's ControlSpec limits for the parameter refusals;
  * hashlib / numpy recomputation of the selftest hashes and samples;
  * fmcwsim.provenance for the --version fingerprint; the literal notice text for About / README.
SYNTHETIC: every number is a synthetic simulator output.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "apps" / "edusim_desktop"
for p in (str(ROOT), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fmcwsim import edusim as E  # noqa: E402
from fmcwsim import provenance  # noqa: E402

M = importlib.import_module("desktop_model")

W1 = "scaled_sawtooth_single_target"
TAB = {t.key: t for t in M.TABS}


def _series_arrays(res):
    return [(s.name, f, np.asarray(getattr(s, f))) for s in res.series for f in ("x", "y", "y_lower", "y_upper")
            if getattr(s, f, None) is not None]


def _assert_same_result(a, b):
    """Bitwise equality of every plotted array and of every value (independent of the selftest code)."""
    assert a.instrument == b.instrument and a.title == b.title
    xa, xb = _series_arrays(a), _series_arrays(b)
    assert [(n, f) for n, f, _ in xa] == [(n, f) for n, f, _ in xb]
    for (_, _, u), (_, _, v) in zip(xa, xb):
        assert u.shape == v.shape and u.dtype == v.dtype
        assert np.array_equal(u, v, equal_nan=True)
    assert set(a.values) == set(b.values)
    for k in a.values:
        assert repr(a.values[k]) == repr(b.values[k]), k


# ------------------------------------------------------------------------------------------------ about / notice
def test_about_text_is_the_exact_notice():
    assert M.about_text() == E.COPYRIGHT_NOTICE
    assert M.about_text() is E.COPYRIGHT_NOTICE or M.about_text() == E.credits()
    expected = ("\N{COPYRIGHT SIGN} 2026 Diego Sebastian Rojas Godoy.\n"
                "For inquiries, please contact me at: [diego.rojasg@pucp.edu.pe](mailto:diego.rojasg@pucp.edu.pe)")
    assert E.COPYRIGHT_NOTICE == expected


def test_mailto_link_parsed_from_the_notice():
    target = E.COPYRIGHT_NOTICE.split("](", 1)[1].rstrip(")")         # independent split of the markdown link
    assert M.mailto_url() == target == "mailto:diego.rojasg@pucp.edu.pe"
    assert M.mail_address() == "diego.rojasg@pucp.edu.pe"
    fake = types.SimpleNamespace(COPYRIGHT_NOTICE="no link here")
    with pytest.raises(ValueError):
        M.mailto_url(fake)


def test_readme_and_gui_carry_the_notice_verbatim():
    # README: the two lines of the notice verbatim, each as its own Markdown paragraph (a blank line between them, so
    # that a renderer does not join them into one line; front-end review RFE-09)
    l1, l2 = E.COPYRIGHT_NOTICE.split("\n")
    readme = (APP / "README.md").read_text(encoding="utf-8")
    assert f"\n{l1}\n\n{l2}\n" in readme or readme.endswith(f"\n{l1}\n\n{l2}")
    assert E.COPYRIGHT_NOTICE not in readme                          # never the joined one-paragraph form
    src = (APP / "edusim_desktop.py").read_text(encoding="utf-8")
    # footer and About box take the text from the adapter (never a copy that could drift)
    assert "self.footer = ttk.Label(bottom, text=M.about_text(self.E)" in src
    assert 'notice = M.about_text(self.E)' in src and 'txt.insert("1.0", notice)' in src
    assert M.STATUS_BAR_TEXT == "SYNTHETIC - educational simulator; not a measurement"


# ------------------------------------------------------------------------------------------------ tab registry
def test_every_dispatched_instrument_has_a_tab_and_stage6_tab_exists():
    tabs = M.tabs_for()
    covered = {v for t in tabs for v in M.tab_views(t)}
    assert set(E.ALL_INSTRUMENTS) <= covered
    assert not [t for t in tabs if t.key.startswith("extra_")]       # every current instrument has a named tab
    keys = [t.key for t in tabs]
    for k in ("waveform", "oscilloscope", "line_spectrum", "display_dft", "bode", "step", "moving",
              "cw_respiration", "iq", "noise_psd", "snr", "aaf", "cascade", "stage6"):
        assert k in keys
    assert len(set(keys)) == len(keys)


def test_stage6_tab_runs_through_the_dispatched_adapter():
    """Wave-2 step 2 dispatches stage6_simulate (front-end review RFE-02): the stage6 tab is runnable, its only view is
    stage6_simulate, it offers exactly the presets that declare the instrument, and a default panel reproduces the
    direct adapter call bit for bit (oracle: E.run_instrument with the preset's own control values, and the 6.6 route
    constant of the engine for this stationary sawtooth scene)."""
    from fmcwsim import stage6 as S6                                 # oracle only (route constant of the engine)
    tab = TAB["stage6"]
    assert "stage6_simulate" in E.ALL_INSTRUMENTS
    assert M.tab_views(tab) == ("stage6_simulate",) and M.tab_instrument(tab) == "stage6_simulate"
    assert M.is_available(tab)
    oracle = tuple(n for n in E.ALL_PRESET_NAMES if "stage6_simulate" in E.preset(n).applicable())
    assert M.presets_for("stage6_simulate") == oracle == tuple(E.WAVE2_PRESET_NAMES) and len(oracle) == 9
    pn = "aaf_beyond_range_echo"
    out = M.compute(tab, M.default_raw_controls(pn, "stage6_simulate"))
    assert out.state == M.OK and out.result.instrument == "stage6_simulate"
    d = E.preset_controls(pn)
    kw = {c.name: d.get(c.name, c.default) for c in E.CONTROLS["stage6_simulate"]
          if d.get(c.name, c.default) is not None}
    _assert_same_result(out.result, E.run_instrument("stage6_simulate", pn, **kw))
    assert out.result.values["route:deterministic"] == S6.ROUTE_62A
    assert M.evidence_label(out.result.value_status["route:deterministic"]) != M.NOT_EVALUATED


def test_stage6_engine_refusal_through_compute_is_a_refusal():
    """A Stage6Refusal (a ValueError) is shown as REFUSED with the engine message unchanged: an SNR requested on a
    scene without any noise source (triangle_moving_target, snr='yes'). Oracle: the direct adapter call raises the
    same message."""
    raw = M.default_raw_controls("triangle_moving_target", "stage6_simulate")
    raw["snr"] = "yes"
    out = M.compute(TAB["stage6"], raw)
    with pytest.raises(ValueError) as exc:
        E.run_instrument("stage6_simulate", "triangle_moving_target", snr="yes")
    assert type(exc.value).__name__ == "Stage6Refusal"
    assert out.state == M.REFUSED and out.result is None and str(exc.value) in out.message
    assert "noise source" in out.message


def _stub_adapter_without(instrument):
    """A stub adapter that does NOT dispatch `instrument` (its ALL_INSTRUMENTS lacks it) and whose hook raises
    NotIntegratedError, as a wave-1 / partial adapter would: keeps the NOT EVALUATED / unavailable path covered."""
    class StubNotIntegrated(NotImplementedError):
        pass

    def hook(*a, **k):
        raise StubNotIntegrated(f"{instrument}: available after integration (stub)")

    return types.SimpleNamespace(
        ALL_INSTRUMENTS=tuple(n for n in E.ALL_INSTRUMENTS if n != instrument), NotIntegratedError=StubNotIntegrated,
        COPYRIGHT_NOTICE=E.COPYRIGHT_NOTICE, PRESET_NAMES=E.PRESET_NAMES, instrument_presets=E.instrument_presets,
        oscilloscope_display_spectrum=E.oscilloscope_display_spectrum, **{instrument: hook})


def test_tab_not_available_with_the_adapter_message_on_a_stub_adapter():
    stub = _stub_adapter_without("stage6_simulate")
    tab = TAB["stage6"]
    assert M.tab_views(tab, stub) == () and M.tab_instrument(tab, stub) is None and not M.is_available(tab, stub)
    with pytest.raises(stub.NotIntegratedError) as exc:
        stub.stage6_simulate()
    msg = M.unavailable_message(tab, stub)
    assert str(exc.value) in msg and M.NOT_EVALUATED in msg and M.NOT_AVAILABLE in msg
    out = M.compute(tab, {"preset": W1}, stub)
    assert out.state == M.UNAVAILABLE and out.result is None and str(exc.value) in out.message
    assert M.NOT_EVALUATED in M.outcome_text(tab, out, stub)
    plan = M.selftest_plan([W1], [tab], stub)
    assert [(t.key, v, pn) for t, v, pn in plan] == [("stage6", None, None)]


def test_tab_becomes_runnable_when_a_later_adapter_dispatches_it():
    fake = types.SimpleNamespace(ALL_INSTRUMENTS=E.ALL_INSTRUMENTS + ("stage6_simulate", "brand_new"),
                                 oscilloscope_display_spectrum=E.oscilloscope_display_spectrum)
    assert M.tab_instrument(TAB["stage6"], fake) == "stage6_simulate"
    extra = [t for t in M.tabs_for(fake) if t.key.startswith("extra_")]
    assert [t.instruments for t in extra] == [("brand_new",)]
    wave1 = types.SimpleNamespace(INSTRUMENTS=E.INSTRUMENTS)        # a wave-1 adapter: no ALL_INSTRUMENTS
    assert M.tab_views(TAB["iq"], wave1) == () and M.tab_instrument(TAB["bode"], wave1) == "bode"


def test_views_of_multi_view_tabs_and_view_validation():
    assert M.tab_views(TAB["iq"]) == ("iq_view", "image_ratio_view")
    assert M.tab_views(TAB["snr"]) == ("observable_view", "snr_meter")
    assert M.tab_views(TAB["aaf"]) == ("aaf_table", "aliasing_demo_view")
    assert M.tab_instrument(TAB["iq"], view="image_ratio_view") == "image_ratio_view"
    assert M.tab_instrument(TAB["iq"]) == "iq_view"
    with pytest.raises(ValueError, match="not one of its runnable views"):
        M.tab_instrument(TAB["iq"], view="bode")


# ------------------------------------------------------------------------------------------------ preset filter
@pytest.mark.parametrize("instrument", E.ALL_INSTRUMENTS)
def test_presets_for_matches_the_preset_definitions(instrument):
    oracle = tuple(n for n in E.ALL_PRESET_NAMES if instrument in E.preset(n).applicable())
    assert M.presets_for(instrument) == oracle and len(oracle) >= 1
    for n in oracle:                                                 # every offered preset declares the instrument
        p = E.preset(n)
        assert instrument in (p.instruments or E.INSTRUMENTS)


def test_preset_not_serving_the_view_is_refused_before_the_adapter():
    raw = M.default_raw_controls(W1, "bode")
    raw["preset"] = "noisy_cw_target"
    with pytest.raises(ValueError, match="does not serve"):
        M.parse_controls(TAB["bode"], raw)
    out = M.compute(TAB["bode"], raw)
    assert out.state == M.REFUSED and "does not serve" in out.message
    with pytest.raises(ValueError):                                  # the adapter refuses it too (consistency)
        E.run_instrument("bode", "noisy_cw_target")


# ------------------------------------------------------------------------------------------------ parameter mapping
def test_default_panel_of_a_preset_maps_to_no_filter_override():
    for inst in ("bode", "aliasing_demo_view", "dc_block_view", "snr_meter"):
        pn = M.presets_for(inst)[0]
        tab = next(t for t in M.TABS if inst in t.instruments)
        req = M.parse_controls(tab, M.default_raw_controls(pn, inst))
        assert req.instrument == inst and req.preset == pn
        assert not set(M.FILTER_NAMES) & set(req.kwargs)              # preset chain unchanged
        d = E.preset_controls(pn)
        for c in E.CONTROLS[inst]:                                   # instrument options = the preset's own values
            if d.get(c.name, c.default) is not None:
                assert req.kwargs[c.name] == d.get(c.name, c.default)


def test_changed_cutoff_passes_all_filter_controls():
    raw = M.default_raw_controls(W1, "bode")
    raw["fc_hz"] = "2500"
    req = M.parse_controls(TAB["bode"], raw)
    d = E.preset_controls(W1)
    assert req.kwargs["fc_hz"] == 2500.0
    for n in ("family", "order", "kind", "ripple_db"):
        assert req.kwargs[n] == d[n]


def test_rc_forces_first_order():
    raw = M.default_raw_controls(W1, "step_response")
    raw["family"], raw["order"] = "rc", "5"
    assert M.parse_controls(TAB["step"], raw).kwargs["order"] == 1


@pytest.mark.parametrize("name, bad, why", [
    ("fc_hz", "1e7", "above the adapter maximum"),
    ("fc_hz", "1e-4", "below the adapter minimum"),
    ("fc_hz", "abc", "not a number"),
    ("fc_hz", "nan", "not finite"),
    ("order", "2.5", "not an integer"),
    ("family", "elliptic", "is not one of"),
])
def test_out_of_spec_values_are_refused_with_the_adapter_limits(name, bad, why):
    spec = next(c for c in E.CONTROLS["common"] if c.name == name)
    raw = M.default_raw_controls(W1, "bode")
    raw[name] = bad
    with pytest.raises(ValueError, match=why):
        M.parse_controls(TAB["bode"], raw)
    if why.startswith("above"):
        assert float(bad) > spec.maximum
    if why.startswith("below"):
        assert float(bad) < spec.minimum
    out = M.compute(TAB["bode"], raw)
    assert out.state == M.REFUSED and out.result is None


def test_limit_values_themselves_are_accepted():
    spec = next(c for c in E.CONTROLS["common"] if c.name == "order")
    raw = M.default_raw_controls(W1, "bode")
    raw["order"] = str(spec.maximum)
    assert M.parse_controls(TAB["bode"], raw).kwargs["order"] == spec.maximum


def test_bool_and_int_option_parsing():
    raw = M.default_raw_controls("noisy_cw_target", "snr_meter")
    raw["include_converted"], raw["target"] = "false", "1"
    req = M.parse_controls(TAB["snr"], raw)
    assert req.kwargs["include_converted"] is False and req.kwargs["target"] == 1
    raw["include_converted"] = "maybe"
    with pytest.raises(ValueError, match="not a boolean"):
        M.parse_controls(TAB["snr"], raw)
    raw = M.default_raw_controls("noisy_cw_target", "snr_meter")
    raw["target"] = str(E.MAX_TARGETS + 1)
    with pytest.raises(ValueError, match="above the adapter maximum"):
        M.parse_controls(TAB["snr"], raw)


def test_empty_option_means_adapter_default():
    raw = M.default_raw_controls("aaf_beyond_range_echo", "aliasing_demo_view")
    raw["fs_hz"] = ""
    req = M.parse_controls(TAB["aaf"], raw)
    assert "fs_hz" not in req.kwargs


# ------------------------------------------------------------------------------------------------ computation = adapter
def test_gui_mapping_reproduces_direct_adapter_calls_wave1():
    out = M.compute(TAB["bode"], M.default_raw_controls(W1, "bode"))
    assert out.state == M.OK
    c = {x.name: x.default for x in E.CONTROLS["bode"]}
    _assert_same_result(out.result, E.bode(E.preset(W1).chain(), f_min_hz=c["f_min_hz"], f_max_hz=c["f_max_hz"]))
    raw = M.default_raw_controls(W1, "step_response")
    raw.update(family="chebyshev1", order="3", fc_hz="800", ripple_db="0.5")
    out = M.compute(TAB["step"], raw)
    assert out.state == M.OK
    direct = E.step_response(E.make_chain(lpf=E.design_filter("chebyshev1", 3, 800.0, "lowpass", 0.5)))
    _assert_same_result(out.result, direct)


def test_gui_mapping_reproduces_direct_adapter_calls_wave2():
    p = E.preset("aaf_beyond_range_echo")
    raw = M.default_raw_controls(p.name, "aliasing_demo_view")
    raw["view"] = "aliasing_demo_view"
    out = M.compute(TAB["aaf"], raw)
    assert out.state == M.OK
    direct = E.aliasing_demo_view(p.chain(), f_tone_hz=p.options["f_tone_hz"], amplitude_v=p.options["amplitude_v"],
                                  fs_hz=p.options["fs_hz"], n=p.options["n"])
    _assert_same_result(out.result, direct)
    q = E.preset("iq_imbalanced_sawtooth")
    raw = M.default_raw_controls(q.name, "image_ratio_view")
    raw["fc_hz"] = "1700"                                            # replaces only the LPF of the I chain
    out = M.compute(TAB["iq"], raw)
    assert out.state == M.OK
    chain_i = E.make_chain(lpf=E.design_filter("butterworth", 4, 1700.0))
    direct = E.image_ratio_view(chain_i, q.chain_q(), gain_error=q.scene.iq[0], phase_error_rad=q.scene.iq[1],
                                f_min_hz=1.0, f_max_hz=q.options["f_max_hz"])
    _assert_same_result(out.result, direct)


def test_engine_refusal_is_a_refusal_with_the_engine_message():
    raw = M.default_raw_controls("aaf_beyond_range_echo", "aliasing_demo_view")
    raw["fs_hz"] = "1e6"                                             # tone no longer out of band
    out = M.compute(TAB["aaf"], raw)
    with pytest.raises(ValueError) as exc:
        E.run_instrument("aliasing_demo_view", "aaf_beyond_range_echo", fs_hz=1.0e6)
    assert out.state == M.REFUSED and str(exc.value) in out.message and out.result is None


def test_display_dft_tab_equals_the_adapter_display_spectrum():
    raw = M.default_raw_controls(W1, "if_oscilloscope")
    raw.update(which="input", window="rect")
    out = M.compute(TAB["display_dft"], raw)
    assert out.state == M.OK and out.request.dft_kwargs == {"which": "input", "window": "rect"}
    direct = E.oscilloscope_display_spectrum(E.if_oscilloscope(E.simulate(E.preset(W1).scene), E.preset(W1).chain(),
                                                                field="auto"), which="input", window="rect")
    _assert_same_result(out.result, direct)
    raw["window"] = "kaiser"
    assert M.compute(TAB["display_dft"], raw).state == M.REFUSED


# ------------------------------------------------------------------------------------------------ evidence labels
def test_every_adapter_status_has_explicit_gui_words():
    for st in E.STATUSES:
        w = M.evidence_label(st)
        assert "as reported by the adapter" not in w, st
    assert M.evidence_label(E.STATUS_CERTIFIED) == "CERTIFIED bound"
    for st in E.STATUSES:                                            # only CERTIFIED is worded as a certified bound
        if st != E.STATUS_CERTIFIED:
            assert not M.evidence_label(st).startswith("CERTIFIED"), st
    assert "NOT CERTIFIED" in M.evidence_label(E.STATUS_BOUND)
    assert "NOT CERTIFIED" in M.evidence_label(E.STATUS_NOT_CERTIFIED)
    assert M.evidence_label(E.STATUS_NOT_EVALUATED) == M.NOT_EVALUATED == "NOT EVALUATED"
    assert M.evidence_label(None) == M.NOT_EVALUATED
    assert M.evidence_label("WHATEVER") == "WHATEVER (as reported by the adapter)"
    assert M.evidence_label(E.STATUS_REALIZATION, "realization", 7) == "realization (seed 7)"
    assert M.evidence_label(E.STATUS_REALIZATION, "realization") == "realization (seed NOT STATED)"
    assert M.evidence_label(E.STATUS_REALIZATION, "", 3) == "realization (seed 3)"       # status alone suffices
    assert M.evidence_label("DETERMINISTIC", "realization", 3) == "realization (seed 3)"   # kind alone suffices


def test_realization_shows_its_seed_and_swept_lo_snr_is_not_evaluated():
    seed = E.preset("noisy_cw_target").options["seed"]
    out = M.compute(TAB["snr"], M.default_raw_controls("noisy_cw_target", "observable_view"))
    assert out.state == M.OK
    assert any(s.kind == "realization" for s in out.result.series)
    assert f"realization (seed {seed})" in M.evidence_summary(out.result)
    raw = M.default_raw_controls("noisy_sawtooth_swept_lo", "snr_meter")
    raw["view"] = "snr_meter"
    out = M.compute(TAB["snr"], raw)
    assert out.state == M.OK
    ne = [k for k, st in out.result.value_status.items() if st == E.STATUS_NOT_EVALUATED]
    assert "snr" in ne and out.result.values["snr"] is None
    assert M.NOT_EVALUATED in M.evidence_summary(out.result)
    text = "\n".join(M.evidence_lines(out.result))
    assert f"Values {M.NOT_EVALUATED}:" in text and "snr = None" in text


# ------------------------------------------------------------------------------------------------ selftest
def _oracle_record(a):
    arr = np.asarray(a)
    if np.iscomplexobj(arr):
        arr = np.stack([arr.real, arr.imag], axis=-1)
    flat = np.ascontiguousarray(arr, dtype="<f8").reshape(-1)
    return hashlib.sha256(flat.tobytes()).hexdigest(), list(np.shape(arr)), flat


def test_array_record_hash_shape_and_samples_independent():
    x = np.linspace(-1.0, 3.0, 11)
    r = M.array_record(x)
    assert r["sha256"] == hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()
    assert r["shape"] == [11] and r["dtype"] == "float64"
    assert r["samples"] == {"0": -1.0, "2": x[2], "5": x[5], "8": x[8], "10": 3.0}  # round(f * 10), f in SAMPLE_FRACTIONS
    z = np.array([1 + 2j, -3.5 + 0.25j])
    rz = M.array_record(z)
    assert rz["shape"] == [2, 2]
    assert rz["sha256"] == hashlib.sha256(np.array([1.0, 2.0, -3.5, 0.25], "<f8").tobytes()).hexdigest()
    b = np.array([True, False, True])
    assert M.array_record(b)["sha256"] == hashlib.sha256(np.array([1.0, 0.0, 1.0], "<f8").tobytes()).hexdigest()
    rn = M.array_record(np.array([np.nan, np.inf, -np.inf]))
    assert rn["samples"] == {"0": "nan", "1": "inf", "2": "-inf"}
    assert M.array_record(np.array([]))["samples"] == {}


def test_selftest_schema_hashes_and_determinism(tmp_path):
    tabs = [TAB["bode"], TAB["step"], TAB["aaf"], TAB["stage6"]]
    presets = [W1, "aaf_beyond_range_echo"]
    plan = M.selftest_plan(presets, tabs)
    assert [(t.key, v, p) for t, v, p in plan] == [
        ("bode", "bode", W1), ("step", "step_response", W1), ("aaf", "aaf_table", "aaf_beyond_range_echo"),
        ("aaf", "aliasing_demo_view", "aaf_beyond_range_echo"), ("stage6", "stage6_simulate", "aaf_beyond_range_echo")]
    rep = M.selftest(presets=presets, tabs=tabs)
    assert rep["schema"] == M.SELFTEST_SCHEMA and rep["label"] == "SYNTHETIC" and rep["notice"] == E.COPYRIGHT_NOTICE
    assert (rep["n_records"], rep["n_ok"], rep["n_not_available"], rep["n_failed"]) == (5, 5, 0, 0)
    assert rep["version_info"]["fingerprint"] == provenance.source_fingerprint()
    path = tmp_path / "st.json"
    M.write_json(rep, path)                                          # strict JSON (allow_nan=False)
    back = json.loads(path.read_text(encoding="utf-8"))
    rec = {(r["tab"], r["view"]): r for r in back["records"]}
    st6 = rec[("stage6", "stage6_simulate")]
    assert st6["state"] == M.OK and "evidence" not in st6
    from fmcwsim import stage6 as S6                                 # oracle only (route constant of the engine)
    assert st6["result"]["values"]["route:deterministic"] == S6.ROUTE_62A
    # every hash of the bode record equals an independent recomputation from a direct adapter call
    direct = E.bode(E.preset(W1).chain(), f_min_hz=1.0, f_max_hz=1.0e6)
    series = rec[("bode", "bode")]["result"]["series"]
    assert [s["name"] for s in series] == [s.name for s in direct.series]
    for s_rec, s in zip(series, direct.series):
        for f, arr_rec in s_rec["arrays"].items():
            sha, shape, flat = _oracle_record(getattr(s, f))
            assert arr_rec["sha256"] == sha and arr_rec["shape"] == shape
            for i, v in arr_rec["samples"].items():
                fv = flat[int(i)]
                assert (v == "nan" and np.isnan(fv)) or v == fv or (isinstance(v, str) and np.isinf(fv))
    # determinism (same Python, same sources) and difference detection
    rep2 = M.selftest(presets=presets, tabs=tabs)
    assert M.compare_selftests(back, json.loads(json.dumps(rep2))) == []
    bad = json.loads(json.dumps(back))
    bad["records"][0]["result"]["series"][0]["arrays"]["y"]["sha256"] = "0" * 64
    assert any("sha256" in d for d in M.compare_selftests(back, bad))
    bad = json.loads(json.dumps(back))
    bad["records"].pop()
    assert any("only one report" in d for d in M.compare_selftests(back, bad))
    bad = json.loads(json.dumps(back))
    bad["records"][1]["state"] = M.REFUSED
    assert any("state" in d for d in M.compare_selftests(back, bad))
    bad = json.loads(json.dumps(back))
    bad["records"].append(dict(bad["records"][0]))
    assert any("duplicate" in d for d in M.compare_selftests(back, bad))


def test_selftest_plan_covers_every_view_and_serving_preset():
    plan = M.selftest_plan()
    got = {(t.key, v, p) for t, v, p in plan}
    oracle = set()
    for t in M.tabs_for():
        vs = [v for v in t.instruments if v in E.ALL_INSTRUMENTS]
        if not vs:
            oracle.add((t.key, None, None))
        for v in vs:
            oracle |= {(t.key, v, n) for n in E.ALL_PRESET_NAMES if v in E.preset(n).applicable()}
    assert got == oracle and len(plan) == len(got)


# ------------------------------------------------------------------------------------------------ command line
def test_version_mode_reports_the_provenance_fingerprint(tmp_path):
    D = importlib.import_module("edusim_desktop")
    out = tmp_path / "v.txt"
    assert D.main(["--version", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert f"source fingerprint: {provenance.source_fingerprint()}" in text
    assert M.APP_VERSION in text and "SYNTHETIC" in text
    info = M.version_info()
    assert info["frozen"] is False and info["fingerprint_matches_build"] in (None, True, False)
    assert info["git_commit"] == provenance.git_revision()["commit"]             # source run: git is asked


def test_frozen_build_info_match_and_mismatch(tmp_path, monkeypatch):
    fp = provenance.source_fingerprint()
    bi = tmp_path / "_build_info.json"
    monkeypatch.setattr(M, "build_info_path", lambda: bi)
    bi.write_text(json.dumps({"fingerprint": fp}), encoding="utf-8")
    assert M.version_info()["fingerprint_matches_build"] is True
    assert "-> MATCH" in M.version_text()
    bi.write_text(json.dumps({"fingerprint": "0" * 64}), encoding="utf-8")
    assert M.version_info()["fingerprint_matches_build"] is False
    assert "-> MISMATCH" in M.version_text()
    # frozen: the checkout around the executable is not asked for a git revision (it would not be the build's)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(provenance, "git_revision", lambda *a, **k: pytest.fail("git asked in a frozen build"))
    info = M.version_info()
    assert info["frozen"] is True and info["git_commit"] is None and info["git_dirty"] is None


def test_compare_mode_exit_codes(tmp_path):
    D = importlib.import_module("edusim_desktop")
    rep = M.selftest(presets=[W1], tabs=[TAB["bode"]])
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    M.write_json(rep, a)
    M.write_json(rep, b)
    assert D.main(["--compare", str(a), str(b), "--out", str(tmp_path / "c.txt")]) == 0
    assert (tmp_path / "c.txt").read_text(encoding="utf-8").strip() == "IDENTICAL"
    rep2 = json.loads(json.dumps(rep))
    rep2["records"][0]["result"]["values"] = {"changed": 1}
    M.write_json(rep2, b)
    assert D.main(["--compare", str(a), str(b), "--out", str(tmp_path / "c.txt")]) == 1


def test_model_imports_no_gui_toolkit():
    src = (APP / "desktop_model.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+(tkinter|matplotlib)", src, re.M)
    # no physics in the application: no engine module is imported, only the adapter (and provenance for --version)
    for f in ("desktop_model.py", "edusim_desktop.py"):
        s = (APP / f).read_text(encoding="utf-8")
        mods = set(re.findall(r"from fmcwsim(?:\.(\w+))? import (\w+)", s))
        assert {m if m else n for m, n in mods} <= {"edusim", "provenance", "__version__"}, (f, mods)
