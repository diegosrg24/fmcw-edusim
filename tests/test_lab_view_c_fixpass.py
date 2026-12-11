"""A1c fix pass, view layer (fmcwsim/lab_view_c.py), driven through the REAL ipywidgets objects in-process (manual debouncer): a view change recomputes only the plots that depend on it, an
STFT made expensive by its options waits for its own Run button, the upstream root cause of a downstream refusal is named, the S9 time fields have a fixed unit, and the extremes the
validity predicate S8-C2 reads are those of the quantizer input. SYNTHETIC.

Findings closed here: ui-A1c-F04, ui-A1c-F09, ui-A1c-F07, ui-A1c-F10 (labels), sci-A1c-F1 (the S8-C2 predicate behind the DC bias of the headline examples).
Oracles: the compute layer called directly (`lab_compute_c.plot_data` on the same results), the table `lab_compute_c.VIEW_OPTION_PLOTS` verified bit-exactly in test_lab_compute_c_s7_fix.py /
test_lab_compute_c_s9_fix.py, and counts of the plots the panel recomputed (`ScopePanel.computed_plots`)."""
import pytest

import test_lab_view_c_common as H
from test_lab_view_c_common import C, K, L, T, U, V


def _set(p, lab, name, value):
    row = p.view_rows[name]
    if hasattr(row, "auto") and row.auto is not None and row.auto.value:
        row.auto.value = False
    row.widget.value = value
    lab.settle()


def test_a_view_change_recomputes_only_the_plots_that_depend_on_it():
    lab = H.make_lab("S7")
    p = lab.panel
    assert p.computed_plots == len(K.plot_ids("S7")) == 8                                   # a result arrives: every plot
    renders = sum(1 for e in p.events if e[0] == "render")
    base = {pid: s.plot for pid, s in p.slots.items()}
    _set(p, lab, "s7_spectrum_window", "rectangular")
    assert p.computed_plots == 1 and p.slots["s7_spectrum"].plot is not base["s7_spectrum"]
    for pid in ("s7_response", "s7_waveform", "s7_beat", "s7_spectrogram", "s7_iq", "s7_phase_delay", "s7_impulse_step"):
        assert p.slots[pid].plot is base[pid], pid                                           # the very same object: nothing was recomputed
    _set(p, lab, "s7_stft_window", "blackman")
    assert p.computed_plots == 2 and {pid for pid, s in p.slots.items() if s.plot is not base[pid]} == {"s7_spectrum", "s7_beat", "s7_spectrogram"}
    d_before = p.derived
    _set(p, lab, "max_points", 2000)                                                         # display only: nothing recomputed, the derived table is untouched
    assert p.computed_plots == 0 and p.derived is d_before and p.slots["s7_response"].plot is base["s7_response"]
    _set(p, lab, "s7_time_points", 200)
    assert p.computed_plots == 1 and p.slots["s7_impulse_step"].plot is not base["s7_impulse_step"]
    assert sum(1 for e in p.events if e[0] == "render") == renders and p.status() == "CURRENT"      # no engine recomputation, nothing stale
    p.holder.reset()                                                                         # a reset changes unknown / many options: everything is recomputed (never assumed harmless)
    lab.settle()
    assert p.computed_plots == 8
    for pid, s in p.slots.items():
        assert H.series_equal(s.plot, H.oracle_plot(pid, lab.store.state)), pid


def test_the_s7_stft_plots_wait_for_their_run_button_when_the_hop_makes_them_expensive():
    lab = H.make_lab("S7")                                                                   # 5000 samples: 392-sample segments, frames x segment at hop 2 = 9e5 > the cap 4.5e5
    p = lab.panel
    assert all(p.slots[x].run_box.layout.display == "none" and p.slots[x].plot.evaluated for x in K.CONDITIONAL_RUN_PLOTS)
    _set(p, lab, "s7_stft_hop", 2)
    for pid in K.CONDITIONAL_RUN_PLOTS:
        s = p.slots[pid]
        assert s.plot.status == "NEEDS_RUN" and s.plot.parameter == "options.s7_stft_hop" and s.run_box.layout.display == "" and not s.run_button.disabled
    assert p.slots["s7_spectrum"].plot.evaluated and p.computed_plots == 2                     # only the two STFT plots were touched, and they did not compute
    assert "STALE" in p.slots["s7_beat"].status_html.value or "run" in H.html_text(p.slots["s7_beat"].status_html.value).lower()
    p.slots["s7_beat"].run_button.click()                                                    # the Run button of ONE plot computes ONE plot
    assert p.slots["s7_beat"].plot.evaluated and p.slots["s7_beat"].plot.derived["stft_hop"].value == 2 and p.slots["s7_spectrogram"].plot.status == "NEEDS_RUN"
    ref = K.plot_data("s7_beat", p.effective_state(), p.results(), p.holder.options, explicit=True)
    assert H.series_equal(p.slots["s7_beat"].plot, ref)
    _set(p, lab, "s7_spectrum_window", "rectangular")                                        # an unrelated change keeps the figure that was run (it does not depend on the option)
    assert p.slots["s7_beat"].plot.evaluated and p.slots["s7_spectrogram"].plot.status == "NEEDS_RUN" and p.computed_plots == 1
    p.refresh()                                                                              # a FULL refresh at the new key: the run of the beat plot is still valid (its run key followed the unrelated change)
    assert p.computed_plots == 8 and p.slots["s7_beat"].plot.evaluated and p.slots["s7_spectrogram"].plot.status == "NEEDS_RUN"
    p.slots["s7_spectrogram"].run_button.click()
    assert p.slots["s7_spectrogram"].plot.evaluated
    _set(p, lab, "s7_stft_hop", 196)                                                         # back to a cheap hop: automatic again, the Run buttons hide
    assert all(p.slots[x].plot.evaluated and p.slots[x].run_box.layout.display == "none" for x in K.CONDITIONAL_RUN_PLOTS)
    with pytest.raises(L.LabRefusal) as e:
        p.run_plot("s7_response")
    assert e.value.parameter == "plot_id"


def test_the_upstream_root_cause_of_a_downstream_refusal_is_named_in_the_message_and_the_plot():
    st = L.set_fields(H.short_saw(), [("if_chain.output_tolerance_v", 1e-12)])               # the accepted propagator refuses: the bound exceeds the tolerance (engine parameter if_spec.output_tolerance_v)
    lab = H.make_lab("S8", st)
    p = lab.panel
    assert p.status() == "REFUSED"
    msg = H.html_text(p.block_message())
    assert "upstream block B7 is REFUSED" in msg and "root cause: B7 [if_spec.output_tolerance_v]" in msg
    assert "root cause: B7 [if_spec.output_tolerance_v]" in lab.ctrl.refused_runtime["B8"]                  # the refusal the controller records (from the panel's compute) carries it, not only the message
    assert "root cause: B7 [if_spec.output_tolerance_v]" in H.html_text(p.slots["s8_sampling"].status_html.value)
    run = C.ChainRunner().run(st, "B8", explicit=True)                                       # oracle: the engine's own refusal of B7
    assert run.blocks["B7"].status == "REFUSED" and run.blocks["B7"].reasons[0].parameter == "if_spec.output_tolerance_v"
    pd = K.plot_data("s8_sampling", st, run)
    assert pd.status == "NOT_EVALUATED" and "root cause: B7 [if_spec.output_tolerance_v]" in pd.reason


def test_the_time_fields_of_scope_9_have_a_fixed_unit_and_a_loaded_preset_shows_readable_numbers():
    lab = H.make_lab("S9", H.short_saw())
    lab.store.replace(H.preset(H.SFI)); lab.settle()                                         # the SFCW preset loaded into a lab built on the sawtooth (the case of the review)
    p = lab.panel
    row = p.control_rows["dsp.sfcw_settle_s"]
    assert row.spec.display_unit == "ms" and row.widget.value == pytest.approx(L.get_field(lab.store.state, "dsp.sfcw_settle_s") / 1e-3, rel=1e-12)
    assert 0.01 <= row.widget.value <= 1e4                                                   # not '2e-06 ks'
    for path in ("dsp.keep_start_s", "dsp.keep_stop_s", "dsp.record_start_s", "dsp.record_stop_s", "dsp.sfcw_settle_s"):
        assert p.control_rows[path].spec.display_unit == "ms" and p.control_rows[path].spec.scale == pytest.approx(1e-3), path
    # every label that was truncated has a wider label column
    for path, (px, text) in {"if_chain.e_n_v_per_sqrt_hz": (210, "amp. noise e_n"), "adc.v_ref_v": (150, "V_ref [V]")}.items():
        r = V.CONTROL_LOOK[path]
        assert text in r["label"] and r.get("label_px", 150) >= px, path
    for path, look in V.CONTROL_LOOK.items():
        assert len(look["label"]) * 6.5 <= look.get("label_px", 150) + 40, (path, look["label"])             # EMPIRICAL: about 6.5 px per character at the default font; the label fits its column


def test_the_saturation_predicate_reads_the_quantizer_input_not_the_sample_before_the_offset():
    st = K.apply_adc_example(H.short_saw(), "10 bit, 5 V reference, unipolar")
    lab = H.make_lab("S8", st)
    p = lab.panel
    c2 = [r for r in p.conditions if r.cid == "S8-C2"][0]
    assert c2.status == "SATISFIED" and c2.value > 0.0 and "headroom" in c2.message             # it was VIOLATED with -40 dB: the beat was judged against [0, 5] V without its 2.5 V bias
    assert [r.status for r in p.conditions if r.cid == "S8-C7"] == ["SATISFIED"]
    d = p.derived
    ex = V.scope_extras("S8", p.effective_state(), p.results(), p.holder.options, None, d)
    assert ex["range_v"] == (min(d["i_quantizer_input_min_v"].value, d["q_quantizer_input_min_v"].value), max(d["i_quantizer_input_max_v"].value, d["q_quantizer_input_max_v"].value))
    assert ex["range_v"][0] > 2.0 and ex["range_v"][1] < 3.0                                      # about the 2.5 V bias (the pre-offset extremes were -0.26 V ... +0.26 V)
    assert d["i_no_overload"].value is True and d["i_saturation_headroom_db"].value > 0
    assert H.series_equal(p.slots["s8_error"].plot, H.oracle_plot("s8_error", p.store.state))
    assert abs(float(max(abs(p.slots["s8_error"].plot.get("quantization error I").y))) - 0.0) <= 0.5 * 5.0 / 1024         # the error plot is the rounding error: +-LSB/2 (it showed +2.5 V)
