"""VAL fix pass, part 2: ui-VAL-F03, ped-VAL-01 (scope 7 first view), -02 (scope 1 view window), -04 / -05 (scale and wavelength wording), -06 (cursor, I/Q plane), -07 (verdict table).
Expected values: direct engine calls, closed forms, scipy, exact fractions (written at each assertion). SYNTHETIC."""
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import scipy.signal as sps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import test_lab_app_common as AH  # noqa: E402
import test_lab_notebook_common as NC  # noqa: E402
import test_lab_view_c_common as VH  # noqa: E402
from fmcwsim import ext_chain as _ec  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_a as CA  # noqa: E402
from fmcwsim import lab_compute_b as KB  # noqa: E402
from fmcwsim import lab_compute_c as K  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_session as S  # noqa: E402
from fmcwsim import lab_text_a as TA  # noqa: E402
from fmcwsim import lab_text_b as TB  # noqa: E402
from fmcwsim import lab_text_c as T  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402

SCALED = L.default_state("scaled_educational")


def run_state(st, upto="B9"):
    return C.ChainRunner().run(st, upto=upto, explicit=True, cache=L.ResultCache())


# ============================================================================================================ ui-VAL-F03
def test_b2_follows_which_targets_are_enabled():
    """B2's per-target readouts have one row per ENABLED target (closed form: shape (N,)); the declared invalidation, the hash and the result agree."""
    two = L.add_target(L.set_field(SCALED, "record.n_samples", 3000), L.TargetSpec(id="t2", range_m=2.0))
    one = L.set_field(two, "targets[t2].enabled", False)
    assert L.invalidated_blocks("targets[t2].enabled", "integrated")[0] == "B2" and "B2" in L.invalidated_blocks("targets[t2].enabled", "isolated")
    assert "B2" not in L.invalidated_blocks("targets[t2].range_m", "integrated")                 # a range does not reach the transmitter readouts
    assert L.changed_blocks(two, one)[0] == "B2"
    n2 = np.asarray(run_state(two, "B2").blocks["B2"].arrays["target_eirp_w"]).shape[0]
    n1 = np.asarray(run_state(one, "B2").blocks["B2"].arrays["target_eirp_w"]).shape[0]
    assert (n2, n1) == (2, 1)


def test_hash_version_travels_with_the_saved_configuration():
    """The B2 hash carries the enabled flags (/3) and, VAL2 fixes sci-VAL2-01 / 02, B3 the TX-pattern target angles and B2 the propagation speed (/4): version lab-hash/4. A document
    written with a previous version is refused, never reinterpreted."""
    assert L.HASH_VERSION == "lab-hash/4"
    doc = S.config_to_dict(SCALED)
    assert doc["hash_version"] == "lab-hash/4"
    for prev in ("lab-hash/3", "lab-hash/2"):
        with pytest.raises(L.LabRefusal) as ej:
            S.config_from_json(json.dumps(dict(doc, hash_version=prev)))
        assert ej.value.parameter == "hash_version"
    old = dict(doc, hash_version="lab-hash/2")
    with pytest.raises(L.LabRefusal) as ei:
        S.config_from_json(json.dumps(old))
    assert ei.value.parameter == "hash_version"


# ============================================================================================================ ped-VAL-01
def test_scaled_default_carries_the_scaled_if_values_and_the_chain_runs_when_enabled():
    """The scaled default keeps its chain DISABLED but holds the scaled IF reference values (3 kHz corner, 5 V tolerance) behind it: ticking 'enabled' gives a run, where the laboratory-class
    800 Hz / 0.5 V is REFUSED by the engine (parameter if_spec.output_tolerance_v: replayed here by a direct engine run)."""
    ref = L.preset_state("ref_sawtooth_iq_single_scaled_if").if_chain
    d = SCALED.if_chain
    assert (d.enabled, d.lpf_fc_hz, d.output_tolerance_v) == (False, ref.lpf_fc_hz, ref.output_tolerance_v) == (False, 3000.0, 5.0)
    assert L.block_hashes(SCALED) == L.block_hashes(L.set_fields(SCALED, [("if_chain.lpf_fc_hz", 800.0), ("if_chain.output_tolerance_v", 0.5)]))      # inactive fields: no hash
    on = L.set_fields(SCALED, [("record.n_samples", 5000), ("if_chain.enabled", True)])
    assert run_state(on, "B7").blocks["B7"].status == "EVALUATED"
    old = L.set_fields(on, [("if_chain.lpf_fc_hz", 800.0), ("if_chain.output_tolerance_v", 0.5)])
    with pytest.raises(ValueError) as ei:
        _ec.run(C.build_scenario(old, "B7"))
    assert getattr(ei.value, "parameter", None) == "if_spec.output_tolerance_v"
    assert run_state(old, "B7").blocks["B7"].status == "REFUSED"


def _butter_db(order, fc, f):
    b, a = sps.butter(order, 2.0 * math.pi * fc, btype="low", analog=True)
    _, h = sps.freqs(b, a, 2.0 * math.pi * f)
    return 20.0 * np.log10(np.abs(h))


@pytest.mark.parametrize("enabled,tol", [(False, 5.0), (True, 0.5)])
def test_if_response_preview_is_drawn_without_a_chain_result(enabled, tol):
    """Disabled chain (NOT_REQUESTED) or a run REFUSED by the tolerance: the analytic response of the designed filters is a function of the IF controls alone, drawn as a labelled preview.
    Oracle: scipy.signal.freqs of the analog Butterworth (order 2, -3.01 dB at f_c), the same transfer function. DERIVED tolerance 1e-8 dB: both evaluate the same rational function in double
    precision (relative error ~1e-15 in |H|), compared where |H| > -200 dB."""
    st = L.set_fields(SCALED, [("record.n_samples", 5000), ("if_chain.enabled", enabled), ("if_chain.output_tolerance_v", tol)])
    run = run_state(st, "B7")
    assert run.blocks["B7"].status == ("REFUSED" if enabled else "NOT_REQUESTED")
    for results in (run, None):                                                                  # with the block result, and with none at all
        pl = K.plot_data("s7_response", st, results)
        assert pl.status == "EVALUATED" and pl.theory_preview is True
        assert any("THEORY PREVIEW" in w for w in pl.warnings)
        s = pl.get("low-pass section")
        ref = _butter_db(2, 3000.0, np.asarray(s.x))
        ok = ref > -200.0
        assert ok.sum() > 10 and np.max(np.abs(np.asarray(s.y)[ok] - ref[ok])) < 1e-8
    for pid in ("s7_phase_delay", "s7_impulse_step"):
        assert K.plot_data(pid, st, run).theory_preview is True
    for pid in ("s7_waveform", "s7_spectrum", "s7_beat", "s7_iq"):                               # everything that needs a chain result stays a status message
        assert K.plot_data(pid, st, run).status in ("NOT_REQUESTED", "REFUSED", "NOT_EVALUATED")


def test_not_requested_message_is_flagged_stale_once_the_chain_is_enabled():
    """NOT_REQUESTED belongs to the configuration whose hash it carries: after 'enabled' is ticked it is STALE (never current)."""
    st0 = L.set_field(SCALED, "record.n_samples", 5000)
    run0 = run_state(st0, "B7")
    st1 = L.set_field(st0, "if_chain.enabled", True)
    pl = K.plot_data("s7_waveform", st1, run0)
    assert pl.status == "STALE" and "obsolete configuration" in pl.reason
    assert K.plot_data("s7_waveform", st0, run0).status == "NOT_REQUESTED" and "tick 'enabled'" in K.plot_data("s7_waveform", st0, run0).reason


PRE_C1_S7_GATED = frozenset("if_chain." + n for n in (                                             # the 18 scope-7 controls gated by 'enabled' before campaign C1 (V6 re-pin)
    "lpf_family", "lpf_order", "lpf_fc_hz", "lpf_ripple_db", "hpf_enabled", "hpf_family", "hpf_order", "hpf_fc_hz", "gain_v", "e_n_v_per_sqrt_hz", "output_tolerance_v",
    "initial_state", "period_s", "noise", "oscillating_swept", "settling_policy", "settling_ratio", "input_error_bound_v"))


def test_scope7_panel_hides_the_dependent_controls_until_enabled_and_flags_the_stale_message():
    lab = VH.make_lab("S7", L.set_field(SCALED, "record.n_samples", 5000))
    p = lab.panel
    gated = [pth for pth in p.control_rows if pth.startswith("if_chain.") and pth != "if_chain.enabled"]
    # V6 re-pin (build_lab/V/fix2/IMPLEMENTATION_NOTES.md): was `len(gated) == 18`. Campaign C1 added the field if_chain.post_sections (lab_core.IFParams, when enabled == True,
    # build_lab/C1/IMPLEMENTATION_NOTES.md) and C2c shows it in scope 7, so the gated set is the 18 pre-C1 controls + 1. Pinned as the EXACT set (stronger than a count), and each
    # gated control is gated BY 'enabled' in the field registry (the first clause of its 'when' condition): the guarded behaviour (hidden until enabled) is unchanged below.
    assert set(gated) == PRE_C1_S7_GATED | {"if_chain.post_sections"} and len(gated) == len(PRE_C1_S7_GATED) + 1 == 19
    reg = L.field_registry(SCALED)
    assert all(tuple(reg[pth].when)[:1] == (("enabled", (True,)),) for pth in gated), [(pth, reg[pth].when) for pth in gated]
    assert all(p.control_rows[pth].box.layout.display == "none" for pth in gated)
    assert p.control_rows["if_chain.enabled"].box.layout.display != "none" and p.control_rows["record.fs_hz"].box.layout.display != "none"
    assert VH.html_text(p.disabled_html.value) == ""                                             # no second list of the same 19 controls
    first = p.slots["s7_response"]
    assert first.plot.theory_preview and "THEORY PREVIEW" in VH.html_text(first.status_html.value)
    assert "tick 'enabled'" in VH.html_text(p.slots["s7_waveform"].status_html.value)
    lab.store.set("if_chain.enabled", True)
    assert p.status() == "STALE"
    inactive = set(K.inactive_controls("S7", p.effective_state()))                                # ticking 'enabled' reveals the controls that are ACTIVE; the ones the other choices make inactive stay hidden (review ped-recheck-F06)
    assert inactive >= {"if_chain.hpf_family", "if_chain.hpf_order", "if_chain.hpf_fc_hz", "if_chain.lpf_ripple_db"} and len(inactive) < len(gated)
    assert all((p.control_rows[pth].box.layout.display == "none") == (pth in inactive) for pth in gated)
    assert p.control_rows["if_chain.lpf_fc_hz"].box.layout.display != "none" and p.control_rows["if_chain.gain_v"].box.layout.display != "none"
    assert "PREVIOUS configuration" in VH.html_text(p.slots["s7_waveform"].status_html.value)
    assert p.slots["s7_response"].plot.theory_preview and "STALE" not in VH.html_text(p.slots["s7_response"].status_html.value)      # the preview belongs to the displayed controls
    lab.settle()
    lab.ctrl.run("B7")
    assert p.status() == "CURRENT" and p.slots["s7_waveform"].plot.status == "EVALUATED" and p.slots["s7_response"].plot.theory_preview is False


# ============================================================================================================ ui-VAL-F01 (the shell)
def test_zero_echo_in_the_running_shell_is_refused_by_name_and_recovers():
    """The real flow of the finding: a state with an echo of exactly zero (typed, loaded, or the left rail of a slider before the rail repair) in the started shell. Nothing raises out of the
    callbacks or of Run all, no block shows ERROR, B4 is REFUSED by name with B5 ... B9 NOT_EVALUATED, and a legal value brings every block back to CURRENT."""
    a = AH.make_app()
    t = a.store.state.targets.targets[0]
    for path in ("targets[t1].reflection_mag", "targets[t1].rcs_m2", "rx.pol_factor"):
        before = L.get_field(a.store.state, path)
        a.store.set(path, 0.0)
        a.settle()
        a.ctrl.run()                                                  # Run all: must not raise
        a.settle()
        st = a.status_summary()
        block = "B5" if path == "rx.pol_factor" else "B4"
        assert st["blocks"][block] == "REFUSED" and path.split(".")[-1] in st["reasons"][block], (path, st["blocks"])
        assert "ERROR" not in st["blocks"].values() and not a.ctrl.errors and a.ctrl.running == set(), (path, st["blocks"])
        assert all(st["blocks"][b] == "NOT_EVALUATED" for b in L.BLOCKS[L.BLOCKS.index(block) + 1:]), path
        a.store.set(path, before)
        a.settle()
        a.ctrl.run()
        a.settle()
        assert set(a.status_summary()["blocks"].values()) == {"CURRENT"}, path
    assert t.reflection_mag == a.store.state.targets.targets[0].reflection_mag


# ============================================================================================================ ped-VAL-02
def test_default_app_opens_on_the_fitted_generator_window():
    """The default scene opens with the view window of lab_compute_a.suggest_view. Closed form for the scaled sawtooth (envelope about the band centre): f_dev = B / 2 = 2 kHz, two whole
    repetitions of M = ceil(4 f_dev T_rep) samples-per-repetition; exact fractions avoid the rounding of 4 * 2000 * 0.01225."""
    app = AH.make_app(start=False)
    g = app.store.state.generator
    T_rep = Fraction(str(g.chirp_s)) + Fraction(str(g.idle_s))
    M = math.ceil(4 * Fraction(str(g.bandwidth_hz)) / 2 * T_rep)
    assert g.spectrum_n_samples == 2 * M and g.spectrum_fs_hz == pytest.approx(float(M / T_rep), rel=1e-12)
    assert g.spectrum_fs_hz >= 4 * g.bandwidth_hz / 2                                            # f_s >= 4 f_dev (equality: 4 f_dev T_rep is an integer here)
    assert float(g.spectrum_fs_hz * g.t_rep_s) == pytest.approx(M, rel=1e-12)                    # a whole number of repetitions: exact line spectrum
    # the unfitted view covered 4096 / 2e9 s = 2.05 us of a 12.25 ms repetition (1.7e-4): a spike; the fitted one covers two whole repetitions
    unfit = L.default_state("scaled_educational").generator
    assert unfit.spectrum_n_samples / unfit.spectrum_fs_hz / g.t_rep_s < 2e-4
    # an explicit state or preset is never refitted
    assert AH.make_app(preset="ref_sawtooth_iq_single_scaled_noif", start=False).store.state.generator.spectrum_fs_hz == L.preset_state("ref_sawtooth_iq_single_scaled_noif").generator.spectrum_fs_hz


# ============================================================================================================ ped-VAL-04 / 05
UNLABELLED = (
    (TA, "for the 3 mm, 0.2 Hz case the delay"), (TA, "A 3 mm oscillation moves the marker"), (TA, "against 252.7 Hz of mean offset. To see it"), (TA, "(0.51 Hz for the default 3 mm)"),
    (TB, '"20 ps for 3 mm: invisible'), (TB, "(millimetres at 1.5 m)"), (TB, "(20 ps for 3 mm): invisible"), (TB, "above 14.3 mm at 2.4 GHz)"),
    (T, "(the 0.2 Hz case)"), (T, "6.2 cm at 2.4 GHz)"))


def test_laboratory_class_numbers_are_named_at_the_source():
    """The sentences that quoted laboratory-class numbers as if they were the default view now name their scale in the SOURCE (not only in the notebook's substitution layer)."""
    for mod, phrase in UNLABELLED:
        text = Path(mod.__file__).read_text(encoding="utf-8")
        assert phrase not in text, phrase
    for mod, phrase in ((TA, "laboratory-class 3 mm, 0.2 Hz case"), (TA, "laboratory-class scale about 0.51 Hz peak"), (TB, "30 mm at 0.9 m in the scaled one"), (TB, "laboratory-class 2.4 GHz"),
                        (T, "laboratory-class 0.2 Hz case; the scaled scene oscillates at 2 Hz"), (T, "6.2 cm at the laboratory-class 2.4 GHz")):
        assert phrase in Path(mod.__file__).read_text(encoding="utf-8"), phrase
    # the scaled numbers named in the sentences are the scene's own: c = 1 km/s, 30 mm at 2 Hz, 0.9 m; delay swing 2 x_r / c = 60 us
    t = SCALED.targets.targets[0]
    assert (SCALED.propagation.c_mps, t.osc_amplitude_m, t.osc_frequency_hz, t.range_m) == (1000.0, 0.03, 2.0, 0.9)
    assert 2.0 * t.osc_amplitude_m / SCALED.propagation.c_mps == pytest.approx(60e-6, rel=1e-12)


def test_wavelength_basis_is_named_with_every_phase_index_and_doppler():
    st = L.set_field(SCALED, "record.n_samples", 5000)
    qs = {q.qid: q for q in T.equation_values("S9", st, {})}
    assert "lambda = c/f_max" in qs["beta_rad"].symbol and qs["beta_rad"].note and "instantaneous carrier" in qs["beta_rad"].note
    assert "lambda = c/f_max" in qs["f_d_max_hz"].symbol
    # closed form of the two bases: beta = 4 pi x_r / lambda with lambda = c / f_max (equation table) -> 3.77 rad x ... for x_r = 30 mm, c = 1000 m/s, f_max = 5 kHz
    t = st.targets.targets[0]
    lam = st.propagation.c_mps / st.generator.f_max_hz
    assert qs["beta_rad"].value == pytest.approx(4.0 * math.pi * t.osc_amplitude_m / lam, rel=1e-9)
    d3 = CA.derived_quantities("scope3_propagation", st, run_state(st, "B3").blocks)["f_d_peak"]
    assert "LOWEST generator frequency" in d3.note and "instantaneous carrier" in d3.note
    # closed form of scope 3's basis: 2 v_pk / lambda with lambda = c / f_min, v_pk = 2 pi f_m x_r  (f_min = 1 kHz: 0.754 Hz)
    assert d3.value == pytest.approx(2.0 * (2.0 * math.pi * t.osc_frequency_hz * t.osc_amplitude_m) / (st.propagation.c_mps / st.generator.f0_hz), rel=1e-9)


# ============================================================================================================ ped-VAL-06
def test_figure_cursor_starts_on_a_valid_sample():
    """A figure whose middle sample is masked (NaN) opens with its cursor on the NEAREST sample where the trace is finite (closed form: the NaN run is samples 45..55 of 101, centre 50 -> 44
    or 56; the cursor starts at 0.5, so the nearest valid x are 0.44 and 0.56: a tie broken by argmin to the first). A cursor already on a value stays at the middle."""
    t = np.linspace(0.0, 1.0, 101)
    y = np.sin(2 * np.pi * 3 * t)
    y[45:56] = np.nan
    fv = U.FigureView(name="snap")
    fv.set_spec(AH.fake_spec("p", "B6", [AH.tr("a", t, y, "s", "V", "B6")]))
    assert fv.cursor_x == pytest.approx(0.44, abs=1e-9) and all(math.isfinite(r.value) for r in fv.readout_rows())
    fv2 = U.FigureView(name="nosnap")
    fv2.set_spec(AH.fake_spec("p", "B6", [AH.tr("a", t, np.sin(2 * np.pi * t), "s", "V", "B6")]))
    assert fv2.cursor_x == pytest.approx(0.5, abs=1e-9)


def test_iq_plane_opens_on_about_five_beat_cycles():
    """The I/Q plane opens on 5 / median|f_b| (the beat of the scaled scene: S tau = (B / Tc) 2 R / c = 720 Hz plus a Doppler of at most 2.3 Hz), not on two repetitions (24.5 ms, about 18
    beat cycles drawn as a ring of chords). DERIVED tolerance 1 %: the median |f_b| differs from the static beat by at most the Doppler term 2.3 Hz = 0.3 %."""
    st = L.set_field(SCALED, "record.n_samples", 5000)
    run = run_state(st, "B6")
    pl = KB.s6_iq_plane(st, run.blocks)
    assert pl.status == "EVALUATED"
    w0, w1 = pl.default_window[0]
    g, t = st.generator, st.targets.targets[0]
    fb = (g.bandwidth_hz / g.chirp_s) * 2.0 * t.range_m / st.propagation.c_mps
    assert w0 == 0.0 and w1 - w0 == pytest.approx(5.0 / fb, rel=0.01)
    assert w1 - w0 < 0.5 * 2.0 * g.t_rep_s


# ============================================================================================================ ped-VAL-07
def test_verdict_vocabulary_is_in_the_interface_and_the_notebook():
    keys = list(U.VERDICT_MEANING)
    for word in ("SATISFIED (= OK)", "MARGINAL", "NOT_SATISFIED (= VIOLATED)", "NOT_APPLICABLE", "NOT_EVALUATED"):
        assert word in keys
    # every verdict string that the three families of condition tables can print is covered by a row
    printed = {"SATISFIED", "NOT_SATISFIED", "NOT_APPLICABLE", "NOT_EVALUATED", "OK", "MARGINAL", "VIOLATED"}
    covered = " ".join(keys)
    assert all(p in covered for p in printed)
    table = NC.GEN.verdict_table()
    assert table.startswith("| verdict | meaning |") and all(k.replace("_", "\\_") in table or k in table for k in keys)
    md = "\n".join(NC.md_sources(NC.cells_placeholder()))
    assert md.count("**Validity-condition verdicts.**") == 2 and "MARGINAL" in md
    # the status table of the notebook is unchanged by it
    assert NC.GEN.status_table().splitlines()[0] == "| status | meaning |"
