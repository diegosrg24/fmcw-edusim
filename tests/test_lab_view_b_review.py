"""A1b_view -- review fix pass of fmcwsim/lab_view_b.py: each test pins ONE reviewer finding on the REAL widgets (kernel side, manual debouncer) against the compute layer called directly.
ui-F01 an obsolete noise draw is never shown as current (the lab seed of a scope-5 realization); ui-F02 one repaint per figure for the data (not three); ui-F03 a target rename reaches
every legend; ui-F04 the change line names a target operation; ui-F05 a refusal names its parameter once and by the lab control; ui-F06 cosmetics (blank dropdowns, truncated or doubled
labels, inert option widgets); sci-F1 (view side) in ISOLATED mode the availability of an option follows the block's upstream; ped-F06 a repeated-ramp figure opens on its declared window.
SYNTHETIC; real Colab / ipywidgets 7.7.1 are NOT TESTED (PENDING)."""
import numpy as np
import pytest

from test_lab_view_b_common import C, CB, L, U, V, World

CW = "ref_cw_iq_single_lab_noif"


def cw_world(*items, mode=None):
    st = L.preset_state(CW)
    st = L.set_fields(st, dict(items))
    return World(state=st, mode=mode)


def noisy(trace):
    return np.array(trace.y)


# ============================================================================== ui-F01: the lab seed of a scope-5 draw
def test_editing_the_lab_seed_redraws_the_scope_5_realization_instead_of_keeping_the_old_draw_as_current():
    w = cw_world(("rx.noise_enabled", True), ("rx.noise_bandwidth_hz", 2000.0))
    p5 = w.panels["B5"]
    p5.select_plot("s5.before_after")
    pp = p5.plots["s5.before_after"]
    p5.set_option("s5.before_after", "noise", "realization")
    w.settle()
    assert pp.pd.status == "EVALUATED" and pp.options["noise"] == "realization"
    seed0 = w.state.mixer.noise_seed
    y0 = noisy(pp.pd.trace("output, noisy (realization)"))
    assert pp.pd.value("noise_seed") == seed0
    h5 = L.block_hash(w.state, "B5")
    w.store.set("mixer.noise_seed", seed0 + 4242)                                                  # the seed is not in the B5 block hash: B5 stays CURRENT, the DRAW must still follow it
    assert L.block_hash(w.state, "B5") == h5
    w.settle()
    assert w.ctrl.block_status("B5") == "CURRENT"
    assert pp.pd.value("noise_seed") == seed0 + 4242                                               # the plot shows the draw of the seed the state says
    y1 = noisy(pp.pd.trace("output, noisy (realization)"))
    fresh = CB.plot_data("s5.before_after", w.state, p5.display_results(), pp.options)            # a fresh compute-layer call on the same state: bit for bit
    assert np.array_equal(y1, noisy(fresh.trace("output, noisy (realization)"))) and not np.array_equal(y0, y1)
    p5.set_option("s5.before_after", "noise_seed", 99)                                             # the option wins over the lab seed
    w.settle()
    assert pp.pd.value("noise_seed") == 99
    n_before = pp.views[2].renders
    w.store.set("mixer.noise_seed", seed0 + 1)                                                     # ... and then the lab seed is NOT read: no redraw
    w.settle()
    assert pp.pd.value("noise_seed") == 99 and pp.views[2].renders == n_before


# ============================================================================== ui-F03: names in the legends
def test_a_target_rename_reaches_the_legends_of_the_drawn_plots_and_of_the_geometry():
    w = World()
    p4 = w.panels["B4"]
    p4.select_plot("s4.position")
    w.settle()
    assert any("oscillating target" in n for n in p4.plots["s4.position"].pd.trace_names())
    h4 = L.block_hash(w.state, "B4")
    w.store.set("targets[t1].name", "RENAMED")
    assert L.block_hash(w.state, "B4") == h4 and w.ctrl.block_status("B4") == "CURRENT"          # the name is not in the hash: nothing is obsolete
    w.settle()
    names = p4.plots["s4.position"].pd.trace_names()                                               # the VISIBLE plot is redrawn with the current name
    assert any("RENAMED" in n for n in names) and not any("oscillating target" in n for n in names), names
    p4.select_plot("s4.geometry")
    w.settle()
    gnames = p4.plots["s4.geometry"].pd.trace_names()
    assert any("RENAMED" in n for n in gnames) and not any("oscillating target" in n for n in gnames), gnames
    w.store.set("targets[t1].name", "again")                                                       # the geometry follows every edit
    gnames = p4.plots["s4.geometry"].pd.trace_names()
    assert any("again" in n for n in gnames)
    for pid in ("s4.signals", "s4.position"):                                                      # a plot drawn (or redrawn after being hidden) after the rename carries the current name
        p4.select_plot(pid)
        w.settle()
        assert any("again" in n for n in p4.plots[pid].pd.trace_names()), pid

# ============================================================================== ui-F04: the change line
def test_the_change_line_names_a_target_operation_and_keeps_the_generic_text_for_a_reset():
    w = World()
    p4, p5 = w.panels["B4"], w.panels["B5"]
    te = p4.targets
    te.add()
    for p in (p4, p5):
        txt = V._plain(p.change_html.value)
        assert "target t2 added" in txt and "configuration replaced" not in txt, txt
    te.remove("t2")
    assert "removed" in V._plain(p4.change_html.value) and "configuration replaced" not in V._plain(p4.change_html.value)
    te.reference()
    assert "reference scene" in V._plain(p4.change_html.value) and "configuration replaced" not in V._plain(p4.change_html.value)
    w.store.reset()
    assert "configuration replaced (reset, preset or scale)" in V._plain(p4.change_html.value)       # a reset is not a target operation
    w.store.set("targets[t1].range_m", 1.1)
    assert "changed: targets[t1].range_m" in V._plain(p4.change_html.value)


# ============================================================================== ui-F05: refusal wording
def test_tidy_reason_names_the_parameter_once_and_by_the_lab_control():
    assert V.tidy_reason("rx.pattern_width_m", "rx.pattern_width_m: below 1.0 wavelength: x") == ("rx.pattern_width_m", "below 1.0 wavelength: x")
    assert V.tidy_reason("n", "n: n: the band holds 3 DFT bins (df = 1 Hz) < MIN_BAND_BINS = 8") == ("mixer.noise_additive_band_hz", "(engine parameter n, the record length) the band holds 3 DFT bins (df = 1 Hz) < MIN_BAND_BINS = 8")
    p, t = V.tidy_reason("width_m", "L-PATTERN-APERTURE: rx rectangular aperture: below 1.0 wavelength")
    assert p == "rx.pattern_width_m" and t.startswith("(engine parameter width_m) ") and t.endswith("below 1.0 wavelength")
    p, t = V.tidy_reason("diameter_m", "upstream B5: L-PATTERN-APERTURE: tx circular aperture: below 1.0 wavelength")
    assert p == "tx.pattern_diameter_m" and "upstream B5:" in t
    assert V.tidy_reason("direction", "direction: direction: outside the validity") == ("direction", "outside the validity")
    assert V.tidy_reason("record.fs_hz", "must be positive") == ("record.fs_hz", "must be positive")               # an unrecognised parameter keeps its own name and text
    assert V.tidy_reason(None, "no parameter") == ("", "no parameter")
    assert V.tidy_reason("p", "other: p: text") == ("p", "other: p: text")                                          # a message that does not start with the parameter (after an id or an upstream prefix) is untouched


def test_a_refused_pattern_is_named_once_in_every_scope_and_the_blocked_scope_names_its_root_cause():
    w = World()
    # B2t: an EXPLICIT aperture below one wavelength of the scaled scene (lambda = c / f_min = 1 m) is the trigger, REFUSED by name (antenna_pattern.MIN_APERTURE_WAVELENGTHS = 1); the
    # test no longer relies on the scaled DEFAULT receive aperture being too small (B1a / B2p scaled aperture rule, lab_core.SCALED_APERTURE_SIDES)
    w.store.set_many({"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 0.5})
    assert w.state.rx.pattern_width_m == 0.5 < float(C.pattern_wavelength_m(w.state)) == 1.0
    w.settle()
    badges = {b: V._plain(w.panels[b].status_html.value) for b in ("B4", "B5", "B6")}
    for b in ("B4", "B5"):
        assert "REFUSED" in badges[b] and "rx.pattern_width_m" in badges[b], badges[b]
        assert "rx.pattern_width_m: rx.pattern_width_m" not in badges[b] and "width_m: width_m" not in badges[b]
        bar = V._plain(w.panels[b].bar.badge.value)                                                  # the block bar of lab_ui
        assert bar.startswith("REFUSED: rx.pattern_width_m: ") and "rx.pattern_width_m: rx.pattern_width_m" not in bar and not bar.startswith("REFUSED: width_m"), bar
    assert "NOT EVALUATED" in badges["B6"] or "NOT_EVALUATED" in badges["B6"]
    p5 = w.panels["B5"]
    p5.select_plot("s5.echoes_sum")
    reasons = V._plain(p5.plots["s5.echoes_sum"].reasons.value)
    assert "rx.pattern_width_m" in reasons and reasons.count("rx.pattern_width_m:") == 1, reasons
    p4 = w.panels["B4"]
    p4.select_plot("s4.position")
    r4 = V._plain(p4.plots["s4.position"].reasons.value)
    assert r4.count("rx.pattern_width_m:") == 1 and "rx.pattern_width_m: rx.pattern_width_m" not in r4, r4


# ============================================================================== sci-F1 (view side): isolated mode
def test_option_availability_follows_the_waveform_the_block_runs_on_in_isolated_mode():
    on = L.set_fields(L.preset_state(CW), {"rx.noise_enabled": True, "rx.noise_bandwidth_hz": 2000.0})
    integ = on
    iso = on.with_mode("isolated")
    ok, par, _ = V.option_availability("s5.before_after", "noise", "realization", integ)
    assert ok and par == ""
    ok, par, why = V.option_availability("s5.before_after", "noise", "realization", iso)
    assert not ok and par == "generator.kind" and "isolated" in why                                # the block runs on the canonical RAMP, whatever the user's CW generator is
    w = World(state=iso)
    p5 = w.panels["B5"]
    p5.select_plot("s5.before_after")
    p5.set_option("s5.before_after", "noise", "realization")
    w.settle()
    pd = p5.plots["s5.before_after"].pd
    assert pd.status == "NOT_EVALUATED" and pd.reasons[0].parameter == "generator.kind"             # the compute layer agrees with the availability rule (no drift between the two)
    assert V.option_availability("s5.spectra", "masked", "refuse", iso)[:2] == (False, "masked_policy")
    assert V.option_availability("s5.spectra", "masked", "refuse", integ)[0] is True              # a CW record has no masked instant; the isolated one (a ramp) has


# ============================================================================== ui-F06: cosmetics
def test_no_dropdown_holds_none_and_the_sentinel_means_automatic():
    w = World()
    p5 = w.panels["B5"]
    row = p5.plots["s5.echoes_sum"].option_rows["target"]
    assert [o[1] for o in row.widget.options][0] == V.AUTO_TARGET == "" and row.widget.value == "" and row.value() is None
    assert row.widget.options[0][0] == "(first enabled)"
    te = w.panels["B4"].targets
    assert te.ref_select.value == "" and te.ref_select.options[0] == ("(select a reference scene)", "")
    for pp in [p for p in w.panels["B4"].plots.values()] + [p for p in p5.plots.values()] + [p for p in w.panels["B6"].plots.values()]:
        for r in pp.option_rows.values():
            if r.spec.kind in ("choice", "target"):
                assert r.widget.value is not None and None not in [o[1] for o in r.widget.options], (pp.pid, r.name)
    p5.plots["s5.echoes_sum"].set_option("mode", "single")
    p5.set_option("s5.echoes_sum", "target", "t1")
    w.settle()
    assert p5.options("s5.echoes_sum")["target"] == "t1"
    p5.set_option("s5.echoes_sum", "target", None)                                                  # back to automatic through the sentinel
    w.settle()
    assert p5.options("s5.echoes_sum")["target"] is None and row.widget.value == V.AUTO_TARGET


def test_labels_show_the_unit_once_and_are_wide_enough():
    w = World()
    seen_long = 0
    for r in w.ctrl.rows.values():
        s = r.spec
        if s.kind in ("float", "int") and s.display_unit and s.path not in ("mode",):
            assert "[" not in s.label or s.path.startswith("targets["), (s.path, s.label)       # (the compute layer's own label of the target rows is replaced by present_spec as well)
    for pth in ("rx.antenna_temperature_k", "rx.reference_impedance_ohm", "mixer.noise_additive_density_v2_hz", "mixer.lo_amplitude_v"):
        row = w.ctrl.rows[pth]
        assert "[" not in row.spec.label, (pth, row.spec.label)
        assert row.spec.label_px >= min(int(V.LABEL_CHAR_PX * len(row.spec.label)) + 11, V.LABEL_PX_MAX), (pth, row.spec.label, row.spec.label_px)
        seen_long += len(row.spec.label) > 20
    assert seen_long >= 2                                                                            # the long names of the finding are among them: no truncation to 'antenna temperature k [...'
    assert V.present_spec(w.ctrl.rows["rx.antenna_temperature_k"].spec).label == w.ctrl.rows["rx.antenna_temperature_k"].spec.label       # idempotent


def test_a_display_option_that_cannot_act_is_disabled_with_its_reason_and_enabled_again_when_it_can():
    w = World()
    p5, p6 = w.panels["B5"], w.panels["B6"]
    for pid, names, parent, on in (("s5.before_after", ("noise_fs_hz", "noise_n_samples", "noise_seed"), "noise", "realization"),
                                   ("s5.spectra", ("noise_fs_hz", "noise_n_samples", "noise_seed"), "noise", "realization")):
        pp = p5.plots[pid]
        for n in names:
            r = pp.option_rows[n]
            assert r.widget.disabled and "inactive" in V._plain(r.chip.value) and "noise = realization" in V._plain(r.chip.value), (pid, n)
        assert not pp.option_rows["noise"].widget.disabled                                          # the parent itself stays enabled
    pp = p6.plots["s6.rf_lo"]
    assert all(pp.option_rows[n].widget.disabled for n in ("window_fs_hz", "window_n_samples", "window_t0_s"))
    pp.set_option("signal_view", "rf_waveform")
    assert not any(pp.option_rows[n].widget.disabled for n in ("window_n_samples",)) and "inactive" not in V._plain(pp.option_rows["window_n_samples"].chip.value)
    assert pp.option_rows["window_fs_hz"].widget.disabled                                           # an optional number: still disabled by its own 'auto' box
    pp.option_rows["window_fs_hz"].auto.value = False
    assert not pp.option_rows["window_fs_hz"].widget.disabled
    sp = p6.plots["s6.spectra"]
    assert not sp.option_rows["window_n_samples"].widget.disabled                                   # inputs defaults to True
    sp.set_option("inputs", False)
    assert sp.option_rows["window_n_samples"].widget.disabled and "tick inputs" in V._plain(sp.option_rows["window_n_samples"].chip.value)


# ============================================================================== ped-F06 / ui-F02: opening window and repaints
def test_a_repeated_ramp_figure_opens_on_its_declared_window_keeps_the_learners_zoom_and_resets_to_the_record():
    w = World()
    p6 = w.panels["B6"]
    p6.select_plot("s6.iq_traces")
    w.settle()
    pp = p6.plots["s6.iq_traces"]
    v = pp.views[0]
    win = pp.pd.default_window[0]
    lo, hi = v.full_extent()
    x0, x1 = v.xlim()
    assert (x0, x1) == pytest.approx(win, rel=1e-9) and (x1 - x0) < 0.1 * (hi - lo)               # two ramp repetitions of a record that is 40 times longer
    assert win[1] - win[0] == pytest.approx(2.0 * w.state.generator.t_rep_s, rel=1e-12)
    v.zoom(2.0)
    zoomed = v.xlim()
    w.store.set("mixer.lo_phase_rad", 0.5)                                                         # new data on the same extent: the learner's zoom stays
    w.settle()
    assert v.xlim() == pytest.approx(zoomed, rel=1e-9) and pp.pd.default_window[0] == win
    v.reset()
    assert v.xlim() == pytest.approx((lo, hi), rel=1e-12)                                          # Reset = the whole record
    w.store.set("mixer.lo_phase_rad", 0.4)
    w.settle()
    assert v.xlim() == pytest.approx((lo, hi), rel=1e-12)                                          # a record the learner reset is not forced back into the window
    w.store.set("generator.chirp_s", 2.0 * w.state.generator.chirp_s)                               # another scene: the declared window moved, the figure follows it
    w.settle()
    win2 = pp.pd.default_window[0]
    assert win2[1] - win2[0] == pytest.approx(2.0 * w.state.generator.t_rep_s, rel=1e-12) and win2 != win
    assert v.xlim() == pytest.approx(win2, rel=1e-9)
    p6.select_plot("s6.iq_plane")                                                                  # the plane uses the same window (its x is the time parameter)
    w.settle()
    vp = p6.plots["s6.iq_plane"].views[0]
    assert vp.xlim() == pytest.approx(p6.plots["s6.iq_plane"].pd.default_window[0], rel=1e-9)
    p6.select_plot("s6.spectra")
    w.settle()
    vs = p6.plots["s6.spectra"].views[0]
    assert vs.xlim() == pytest.approx(vs.full_extent(), rel=1e-12)                                  # a frequency plot has no opening window


def test_the_cw_record_opens_whole_and_one_edit_repaints_a_figure_at_most_twice():
    w = cw_world()
    p6 = w.panels["B6"]
    p6.select_plot("s6.iq_traces")
    w.settle()
    v = p6.plots["s6.iq_traces"].views[0]
    assert v.xlim() == pytest.approx(v.full_extent(), rel=1e-12)                                    # CW: no ramp repetition, the whole record
    w2 = World()
    q6 = w2.panels["B6"]
    q6.select_plot("s6.iq_traces")
    w2.settle()
    vv = q6.plots["s6.iq_traces"].views[0]
    n0 = vv.renders
    w2.store.set("mixer.lo_phase_rad", 0.7)
    w2.settle()
    assert q6.plots["s6.iq_traces"].pd.status == "EVALUATED" and w2.ctrl.block_status("B6") == "CURRENT"
    assert vv.painted_overlay is None and vv.overlay is None
    assert 1 <= vv.renders - n0 <= 2, vv.renders - n0                                                # the STALE watermark while the edit is computed + the new data (it was three repaints)


def test_the_isolated_note_of_the_record_is_not_doubled():
    w = World(mode="isolated")
    p4 = w.panels["B4"]
    p4.select_plot("s4.position")
    w.settle()
    note = V._plain(p4.plots["s4.position"].note.value)
    assert "ISOLATED study" in note and "ISOLATED study: ISOLATED study" not in note


def test_the_engine_name_of_an_aperture_dimension_in_the_block_bar_is_replaced_by_the_lab_control():
    w = World(state=L.preset_state(CW))
    w.store.set("rx.pattern", "rectangular_aperture")
    w.store.set("rx.pattern_width_m", 5.0e-5)                                                        # lab-class scene (lambda 0.125 m): a 0.05 mm aperture is far below one wavelength
    w.ctrl.bars["B5"].run_button.click()                                                               # the lab-class receiver is a cost class `run` block: the engine's refusal answers the Run
    raw = w.ctrl._status_text("B5", w.ctrl.block_status("B5"))                                         # lab_ui's own wording: the ENGINE parameter name
    assert raw.startswith("width_m: "), raw
    bar = V._plain(w.panels["B5"].bar.badge.value)
    assert bar.startswith("REFUSED: rx.pattern_width_m: (engine parameter width_m) rx rectangular aperture"), bar
    assert bar.count("width_m") == 2                                                                   # the control name and the engine name once each (never 'width_m: width_m')
    assert "rx.pattern_width_m" in V._plain(w.panels["B5"].status_html.value)
    w.settle()
    assert V._plain(w.panels["B5"].bar.badge.value) == bar                                              # and it stays after the debounced refresh