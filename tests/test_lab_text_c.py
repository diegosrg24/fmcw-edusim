"""A1c_text - structure and completeness of the teaching content of scopes 7-9 (fmcwsim/lab_text_c.py): the seven items of every plot, the contract of every scope, the named
fmcwsim functions, the notebook sections, the references, the machine-checkable validity conditions and the route / waveform support table."""
import re

import pytest

from fmcwsim import ext_chain as EC
from test_lab_text_c_common import C0, L, T, U, all_strings, notebook_headings, resolve, state, quoted_spans, ROOT

SCOPES = ("S7", "S8", "S9")


def _scope(sid):
    return T.scope_text(sid)


# ------------------------------------------------------------------------------------------------ catalogue
def test_the_plot_catalogue_is_the_specified_one():
    assert T.S7_PRIMARY == ("s7_response", "s7_waveform", "s7_spectrum", "s7_beat", "s7_spectrogram", "s7_iq")           # five primary plots + the I/Q trajectories
    assert set(T.S7_PLOTS) - set(T.S7_PRIMARY) == {"s7_phase_delay", "s7_impulse_step"}                                    # the selectable views: phase, group delay, impulse, step
    assert T.S8_PRIMARY == ("s8_sampling", "s8_quantized", "s8_spectra", "s8_error")
    assert len(T.S9_PRIMARY) == 9 and set(T.S9_PLOTS) - set(T.S9_PRIMARY) == {"s9_cfar"}
    for sid, plots in (("S7", T.S7_PLOTS), ("S8", T.S8_PLOTS), ("S9", T.S9_PLOTS)):
        assert tuple(p.plot_id for p in _scope(sid).plots) == plots
        assert T.plot_ids(sid) == plots
    assert T.plot_ids("S9", primary_only=True) == T.S9_PRIMARY
    assert len(T.PLOT_INFO) == 8 + 5 + 10
    assert [T.PLOT_INFO[p]["scope_id"] for p in T.S8_PLOTS] == ["S8"] * 5


def test_every_scope_passes_the_lab_ui_contract():
    for sid in SCOPES:
        sc = _scope(sid)
        assert U.check_scope_text(sc) == [], sid
        assert sc.block == {"S7": "B7", "S8": "B8", "S9": "B9"}[sid]
        assert sc.title and len(sc.derivations) >= 6 and len(sc.equations) >= 10 and len(sc.units) >= 15 and len(sc.references) >= 6
        assert len(sc.interpretation) >= 8 and len(sc.assumptions) >= 4 and len(sc.limitations) >= 5
        assert U.validate_scope_text(sc) is sc


def test_every_plot_has_all_seven_items_and_each_is_substantive():
    n = 0
    for sid in SCOPES:
        for p in _scope(sid).plots:
            assert U.check_plot_text(p) == [], p.plot_id
            for attr, label in U.PLOT_ITEMS:
                text = " ".join(U._text_items(getattr(p, attr)))
                assert len(text.split()) >= 12, (p.plot_id, label, text)             # a placeholder is not an explanation
            assert p.title and p.plot_id.startswith({"S7": "s7_", "S8": "s8_", "S9": "s9_"}[sid])
            n += 1
    assert n == 23


def test_the_seven_items_answer_their_questions_in_the_expected_words():
    for sid in SCOPES:
        for p in _scope(sid).plots:
            assert "?" in " ".join(U._text_items(p.question)), p.plot_id                                   # (1) a question
            assert re.search(r"\bx\b", " ".join(U._text_items(p.axes_units))) and re.search(r"\by\b|[Cc]olour", " ".join(U._text_items(p.axes_units)))   # (2) axes
            assert re.search(r"Valid", " ".join(U._text_items(p.conclusions))) and re.search(r"Unsupported", " ".join(U._text_items(p.conclusions))), p.plot_id   # (7) both kinds


def test_the_text_is_plain_ascii_english_without_placeholders():
    for sid in SCOPES:
        for s in all_strings(_scope(sid)):
            assert s.isascii(), s
            assert not re.search(r"TODO|FIXME|lorem|XXX|\?\?\?", s, re.I), s


def test_the_scientific_labels_are_present():
    s7, s8, s9 = (_scope(s) for s in SCOPES)
    text = {sid: " ".join(all_strings(_scope(sid))) for sid in SCOPES}
    for sid in SCOPES:
        assert "SYNTHETIC" in text[sid] or "EXAMPLE" in text[sid], sid
        assert "UNKNOWN" in text[sid], sid                                                                       # the laboratory values are UNKNOWN
        assert "DEFERRED" in text[sid] and "clutter" in text[sid].lower(), sid                                   # clutter is deferred and refused by name
    assert "10-bit" in text["S8"] and "5 V" in text["S8"] and "1.1 V" in text["S8"] and "synthetic" in text["S8"].lower()
    assert "not laboratory measurements" in text["S8"]
    assert "0.2 Hz" in text["S9"] and "R-GROUND-TRUTH-ESTIMATOR" in text["S9"]
    assert "zero padding" in text["S9"].lower() and "does not improve resolution" in text["S9"]
    assert "never" in text["S9"].lower() and "truth" in text["S9"].lower()
    for sid in ("S7", "S8", "S9"):                                                                                # no certification, no formal-acceptance claim
        assert not re.search(r"formally accepted|is certified|calibrated against", text[sid], re.I), sid
    assert "estimat" in text["S7"].lower() and "theoretical" in text["S7"].lower() and "digital filter" in text["S7"].lower() and "anti-alias" in text["S7"].lower()
    assert S8_EXAMPLE_KEYS == set(T.S8_EXAMPLES)


S8_EXAMPLE_KEYS = {"10 bit, 5 V reference, unipolar", "10 bit, 1.1 V reference, unipolar"}


# ------------------------------------------------------------------------------------------------ markup safety (the view renders the text through HTMLMath)
def test_equation_latex_is_balanced_and_safe_to_insert_raw():
    for sid in SCOPES:
        labels = [e.label for e in _scope(sid).equations]
        assert len(set(labels)) == len(labels), sid
        for e in _scope(sid).equations:
            tex = e.latex
            for ch in "$<>&":                                                      # the renderer inserts the raw body into HTML between $$ ... $$
                assert ch not in tex, (e.label, f"unsafe character {ch!r} in the raw LaTeX")
            assert tex.count("{") == tex.count("}"), e.label
            assert tex.count(r"\left") == tex.count(r"\right"), e.label
            assert tex.count(r"\begin") == tex.count(r"\end"), e.label
            assert e.note and e.latex.strip()


def test_inline_math_delimiters_are_balanced():
    for sid in SCOPES:
        sc = _scope(sid)
        for s in all_strings(sc):
            if "$" in s:
                assert s.count("$") % 2 == 0, s[:100]
        for d in sc.derivations:
            assert d.body.count("$") % 2 == 0 and d.body.count("$$") == 0, d.title
            assert d.body.startswith("Step 1.") and "Step 3." in d.body, d.title
        assert len({d.title for d in sc.derivations}) == len(sc.derivations)


def test_the_lab_ui_renderers_accept_every_scope_and_plot():
    for sid in SCOPES:
        sc = _scope(sid)
        sec = U.scope_section_html(sc)
        assert set(sec) >= {"Equations", "Units and parameters", "Physical assumptions", "Validity conditions", "Limitations"}
        assert sec["Equations"].count("$$") == 2 * len(sc.equations)
        for p in sc.plots:
            h = U.plot_text_html(p)
            for _, label in U.PLOT_ITEMS:
                assert label in h
            assert p.plot_id in h


# ------------------------------------------------------------------------------------------------ references and quotations
def test_no_quoted_passage_longer_than_fifteen_words():
    for sid in SCOPES:
        for s in all_strings(_scope(sid)):
            for span in quoted_spans(s):
                assert len(span.split()) <= 15, span
    assert quoted_spans('he said "a b c" and “d e”') == ["a b c", "d e"]               # the detector itself works
    assert max(len(x.split()) for x in quoted_spans('"' + "w " * 16 + '"')) == 16


def test_references_are_paraphrase_source_and_pages_only():
    seen = set()
    for sid in SCOPES:
        for r in _scope(sid).references:
            assert r.pages.strip() and r.authors.strip() and r.title.strip() and r.source.strip(), r
            assert len(r.paraphrase) <= U.MAX_PARAPHRASE and len(r.paraphrase) >= 40, r
            assert '"' not in r.paraphrase and "“" not in r.paraphrase, r                                   # a paraphrase carries no quotation
            assert re.search(r"\d", r.pages) or "section" in r.pages.lower(), r
            seen.add((r.authors, r.title, r.pages))
    assert len(seen) >= 20                                                                                       # distinct entries, not copies
    authors = " ".join(a for a, _, _ in seen)
    for who in ("Richards", "Jankiraman", "Mahafza", "Charvat", "Waldschmidt", "Wang", "Park", "Boric-Lubecke"):
        assert who in authors, who


# ------------------------------------------------------------------------------------------------ correspondence with the notebooks and fmcwsim
def test_every_named_function_exists_in_fmcwsim():
    names = T.named_functions()
    assert len(names) >= 90
    for dotted in names:
        obj = resolve(dotted)                                                                                    # AttributeError / ImportError = a wrong name
        assert obj is not None, dotted
    # the functions that the equations are checked against are cited by the text
    for must in ("if_filter.response", "if_filter.design", "adc.quantize", "adc.ADCConfig", "dsp_radar.range_resolution", "dsp_cfar.ca_cfar_alpha", "dsp_motion.displacement_from_cw_iq",
                 "dsp_tf.stft", "dsp_sfcw.range_profile", "ext_if.estimate_beat", "ext_if.theoretical_beats", "if_aaf.alias_frequency", "adc_nonideal.convert"):
        assert must in names, must


def test_every_notebook_section_and_record_file_exists():
    checked = 0
    for sid in SCOPES:
        for c in _scope(sid).correspondence:
            if c.notebook.startswith("NB-"):
                heads = notebook_headings(c.notebook)
                assert any(h.startswith(c.section) for h in heads), (c.notebook, c.section)
                checked += 1
            else:
                assert (ROOT / c.notebook).is_file(), c.notebook
                assert c.section.strip() and c.functions
                checked += 1
            assert c.functions, c
    assert checked >= 38


# ------------------------------------------------------------------------------------------------ the validity predicates
def test_validity_text_is_generated_from_the_predicates():
    for sid in SCOPES:
        sc = _scope(sid)
        conds = T.conditions(sid)
        assert tuple(c.text() for c in conds) == sc.validity
        ids = [c.cid for c in conds]
        assert len(set(ids)) == len(ids) and all(i.startswith(sid + "-C") for i in ids)
        for c in conds:
            assert c.severity in T.SEVERITIES and c.basis in T.BASES and c.formula.strip() and c.explanation.strip() and c.reads and callable(c.fn), c.cid
    assert [len(T.conditions(s)) for s in SCOPES] == [9, 8, 11]                 # fix pass: S7-C9 (the folding component is attenuated) and S9-C11 (AC coupling keeps the motion lines) were added


def test_the_state_fields_a_predicate_reads_are_real_fields():
    reg = set(L.field_registry(L.LabState.default()))
    blocks = set(L.BLOCK_ATTR.values()) | {"record"}
    for sid in SCOPES:
        for c in T.conditions(sid):
            for r in c.reads:
                if r.startswith("extra:"):
                    assert r[6:] in {"segment_length", "range_v", "amplitude_v", "offset_v", "noise_sigma_v", "n_train", "n_guard", "pfa"}, r
                elif r == "targets":
                    continue
                elif r.endswith(".*"):
                    assert r[:-2] in blocks, r
                else:
                    assert r in reg, (c.cid, r)


def test_unknown_scope_and_state_are_refused_by_name():
    with pytest.raises(L.LabRefusal) as e:
        T.conditions("S5")
    assert e.value.parameter == "scope_id"
    with pytest.raises(L.LabRefusal) as e:
        T.scope_text("S1")
    assert e.value.parameter == "scope_id"
    with pytest.raises(L.LabRefusal) as e:
        T.plot_text("s1_nothing")
    assert e.value.parameter == "plot_id"
    with pytest.raises(L.LabRefusal) as e:
        T.evaluate_conditions("S7", {"not": "a state"})
    assert e.value.parameter == "state"
    with pytest.raises(L.LabRefusal):
        T.equation_values("S2", L.LabState.default())
    assert T.scope_text("B8") is T.SCOPE_8 and T.scope_text("S9") is T.SCOPE_9
    assert T.plot_text("s8_error") is T.SCOPE_8.plot("s8_error")


# ------------------------------------------------------------------------------------------------ route / waveform support of the digital-processing plots
def test_the_route_table_is_the_one_the_laboratory_validates():
    assert set(T.ROUTES_BY_WAVEFORM) == set(L.WAVEFORM_KINDS)
    for kind, routes in T.ROUTES_BY_WAVEFORM.items():
        assert set(routes) <= set(EC.ROUTES)
        for r in EC.ROUTES:
            st = state({"generator.kind": kind, "dsp.route": r})
            refused = any(f.id == "L-ROUTE-WAVEFORM" for f in L.validate(st).findings)
            assert refused == (r not in routes), (kind, r)
    assert set(T.DISPLACEMENT_ROUTES) | set(T.KEEP_ROUTES) <= set(EC.ROUTES)


def test_the_plot_support_table_is_consistent_with_the_engine_routes():
    for pid, sup in T.S9_PLOT_SUPPORT.items():
        assert pid in T.S9_PLOTS and sup.plot_id == pid
        assert set(sup.routes) <= set(EC.ROUTES) and set(sup.waveforms) <= set(L.WAVEFORM_KINDS)
        for kind in L.WAVEFORM_KINDS:
            usable = set(sup.routes) & set(T.ROUTES_BY_WAVEFORM[kind])
            if kind in sup.waveforms:
                assert usable, (pid, kind)                                                                      # a supported waveform has at least one route
            else:
                assert kind in sup.why and len(sup.why[kind]) > 40, (pid, kind)                                 # an unsupported one carries its reason
    assert set(T.S9_PLOT_SUPPORT) == set(T.S9_PLOTS)
    # the engine parameters behind the claims of the plot texts
    P = EC.ROUTE_PARAMETERS
    assert "detect" in P["range_doppler"] and "window_doppler" in P["range_doppler"] and "n_fft_doppler" in P["range_doppler"]            # CFAR and the 2-D map
    assert "r_band_m" in P["range_time"] and "t_keep_start_s" in P["range_time"]
    assert {"segment_length", "hop"} <= P["stft_ridge"] and {"plan"} <= P["sfcw_profile"] and "f_bracket_hz" in P["cw_sidebands"]
    assert "wavelength_m" in P["cw_displacement"] and "carrier_hz_at_window_centre" in P["fmcw_displacement"]


def test_plot_availability_disables_with_a_reason_instead_of_drawing_nothing():
    base = L.LabState.default()                                                             # sawtooth, route fmcw_displacement, I/Q mixer
    ok, why = T.plot_availability("s9_displacement", base)
    assert ok and why == "available"
    ok, why = T.plot_availability("s9_rd_map", base)
    assert not ok and "range_doppler" in why and "does not produce this plot" in why
    # n_fft = 1024 of the default is below the 1250 complete repetitions of the default record: since the A0a n_fft fix the validation REFUSES that state by name (L-DSP-NFFT-DOPPLER, engine
    # truncation); this test is about plot availability of a RUNNABLE range_doppler state, so the n_fft of the route's default (None) is declared (VAL2 pass: test input, no assertion changed)
    rd = state({"dsp.route": "range_doppler", "dsp.n_fft": None})
    assert T.plot_availability("s9_rd_map", rd)[0] and T.plot_availability("s9_cfar", rd)[0] and T.plot_availability("s9_range_profile", rd)[0]
    assert not T.plot_availability("s9_displacement", rd)[0]
    cw = state({"generator.kind": "cw", "dsp.route": "cw_displacement", "dsp.n_fft": None})          # n_fft None: the default 1024 is below the 50000-sample CW record (L-DSP-NFFT refuses truncation)
    for pid in ("s9_matrix", "s9_range_profile", "s9_rd_map", "s9_range_time", "s9_position", "s9_cfar"):
        ok, why = T.plot_availability(pid, cw)
        assert not ok and "no frequency sweep" in why, pid                                  # CW: no range products
    assert T.plot_availability("s9_displacement", cw)[0] and T.plot_availability("s9_doppler", cw)[0] and T.plot_availability("s9_motion_spectrum", cw)[0]
    sf = state({"generator.kind": "sfcw", "dsp.route": "sfcw_profile", "dsp.sfcw_settle_s": 1e-4, "dsp.sfcw_max_range_m": 10.0})
    ok, why = T.plot_availability("s9_rd_map", sf)
    assert not ok and "IDFT across the steps" in why
    assert T.plot_availability("s9_range_profile", sf)[0] and not T.plot_availability("s9_displacement", sf)[0]
    ok, why = T.plot_availability("s9_range_profile", state({"generator.kind": "sfcw", "dsp.route": "sfcw_profile"}))              # the SFCW plan (settle time, largest range) is a declared hypothesis
    assert not ok and "L-DSP-REQUIRED-plan" in why and "block B9 is REFUSED" in why
    # the real channel follows the laboratory's own refusals: a real chirp record needs a declared beat sign, a real CW record has no unique phase
    real = state({"mixer.architecture": "real"})
    ok, why = T.plot_availability("s9_displacement", real)
    assert not ok and "L-BEAT-SIGN-DECLARE" in why and "beat_sign" in why
    assert T.plot_availability("s9_displacement", state({"mixer.architecture": "real", "dsp.beat_sign": "project_convention"}))[0]
    ok, why = T.plot_availability("s9_displacement", state({"generator.kind": "cw", "dsp.route": "cw_displacement", "mixer.architecture": "real"}))
    assert not ok and "R-REAL-SIGNED" in why
    ok, why = T.plot_availability("s9_range_profile", state({"dsp.keep_start_s": None}))
    assert not ok and "L-DSP-PAIR-keep" in why and "t_keep_start_s" in why
    none = state({"dsp.route": "none"})
    ok, why = T.plot_availability("s9_range_profile", none)
    assert not ok and "select a processing route" in why
    mismatch = state({"generator.kind": "cw", "dsp.route": "range_doppler"})
    assert "not defined for the cw waveform" in T.plot_availability("s9_doppler", mismatch)[1]
    with pytest.raises(L.LabRefusal) as e:
        T.plot_availability("s7_response", base)
    assert e.value.parameter == "plot_id"


def test_the_lab_constants_quoted_in_the_text_match_the_engine():
    import inspect
    from fmcwsim import dsp_motion, dsp_tf, if_filter
    assert T.Q_MAX == inspect.signature(dsp_tf.track_ridge).parameters["max_quasi_stationarity"].default == inspect.signature(dsp_tf.fit_segments).parameters["max_quasi_stationarity"].default
    assert (dsp_motion.PERIODS_MIN, dsp_motion.PERIODS_RECOMMENDED) == (3.0, 5.0)
    assert abs(T.HALF_POWER_DB + 3.0102999566) < 1e-9
    lp = if_filter.design("butterworth", 3, 100.0)
    assert abs(if_filter.response(lp, [100.0]).mag_db[0] - T.HALF_POWER_DB) < 1e-9                              # the corner is the half-power point
    assert C0 == L.C0


# ------------------------------------------------------------------------------------------------ the numbers written in the prose are right
def test_numbers_quoted_in_the_prose_are_right():
    import math
    import numpy as np
    from fmcwsim import adc, dsp_window
    c = adc.ADCConfig
    lam0 = 299792458.0 / 2.1475e9
    cw = L.preset_state("ref_cw_iq_single_lab_if")                                                  # the preset the prose names: the researcher's 0.2 Hz case with the EXAMPLE amplitude 3 mm
    assert cw.generator.f0_hz == 2.4e9 and cw.targets.enabled[0].osc_frequency_hz == 0.2 and cw.targets.enabled[0].osc_amplitude_m == 3e-3
    lam_cw = 299792458.0 / cw.generator.f0_hz
    table = (                                                                                       # (scope, the digits as written, the value they state, independent value, tolerance = rounding of the digits)
        ("S7", "-3.01 dB", -3.01, 10 * math.log10(0.5), 5e-3), ("S7", "0.733/f_c", 0.733, math.log(100) / (2 * math.pi), 5e-4), ("S7", "4.605/", 4.605, math.log(100), 5e-4),
        ("S7", "63.2 %", 63.2, 100 * (1 - math.exp(-1)), 5e-2), ("S7", "57 %", 57.0, 100 * (math.pi / 2 - 1), 0.5), ("S7", "4.3 %", 4.3, 100 * math.exp(-math.pi), 5e-2),
        ("S7", "after 4.6", 4.6, math.log(100), 0.05),
        ("S8", "4.883", 4.883, 1e3 * c(10, 5.0, "unipolar").step_v, 5e-4), ("S8", "1.074", 1.074, 1e3 * c(10, 1.1, "unipolar").step_v, 5e-4), ("S8", "9.766", 9.766, 1e3 * c(10, 5.0, "bipolar").step_v, 5e-4),
        ("S8", "Delta = 4.88 mV", 4.88, 1e3 * c(10, 5.0, "unipolar").step_v, 5e-3), ("S8", "Delta = 1.07 mV", 1.07, 1e3 * c(10, 1.1, "unipolar").step_v, 5e-3), ("S8", "4.55 times", 4.55, 5.0 / 1.1, 5e-3),
        ("S8", "61.97 dB", 61.97, adc.full_scale_sine_sqnr_db(10), 5e-3), ("S8", "0.289", 0.289, math.sqrt(1 / 12), 5e-4), ("S8", "6.0206", 6.0206, 20 * math.log10(2), 5e-5),
        ("S8", "1.7609", 1.7609, 10 * math.log10(1.5), 5e-5), ("S8", "about 200 levels", 200.0, 1.0 / c(10, 5.0, "unipolar").step_v, 10.0), ("S8", "about 12 dB", 12.0, 2 * 20 * math.log10(2), 0.05),
        ("S9", "0.886 bins", 0.886, dsp_window.mainlobe_width_3db_bins(np.ones(256), refine=True), 5e-4), ("S9", "1.44 for Hann", 1.44, dsp_window.mainlobe_width_3db_bins(dsp_window.make_window("hann", 256), refine=True), 5e-3),
        ("S9", "1.76 dB", 1.76, 10 * math.log10(1.5), 5e-3), ("S9", "about 0.06 Hz", 0.06, 2 * 2 * math.pi * 0.2 * 3e-3 / lam_cw, 5e-3), ("S9", "6.2 cm at the laboratory-class 2.4 GHz", 6.2, 100 * 0.5 * lam_cw, 0.1),
        ("S9", "gives 1.5", 1.5, dsp_window.enbw_bins_closed_form("hann"), 1e-12),
    )
    text = {sid: " ".join(all_strings(_scope(sid))) for sid in SCOPES}
    for sid, written, stated, value, tol in table:
        assert written in text[sid], (sid, written)
        assert abs(stated - value) <= tol, (sid, written, stated, value)