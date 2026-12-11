"""C2c (campaign C) -- the view layer of scopes 7-9 (fmcwsim/lab_view_c.py), in-process with the REAL ipywidgets objects and the 'manual' debouncer: the IF topology control of scope 7,
the scope-8 sliders (the SAME field as their numeric entries: one authoritative value), the one-click synthetic ADC examples and the I / Q channel option, the scope-9 acquisition editors
(they WRITE record.fs_hz / record.n_samples) and the five-group acquisition / resolution table. SYNTHETIC.

ORACLES: the LabState field read back from the store (the one authoritative value), an INDEPENDENT ChainRunner through lab_compute_c (test_lab_view_c_common.oracle_plot), the closed forms
of the ADC examples (unipolar FS = V_ref, LSB = FS / 2^N) and of lab_core.set_acquisition (n = K f_s T_chirp_period). No tolerance is used except where stated."""
import math

import ipywidgets as W
import pytest

import test_lab_view_c_common as H
from fmcwsim import lab_compute_c as K
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U
from fmcwsim import lab_view_c as V

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def lab8():
    return H.make_lab("S8")


@pytest.fixture(scope="module")
def lab9():
    return H.make_lab("S9")


def restore(lab, st):
    lab.store.replace(st)
    lab.settle()
    if lab.ctrl.block_status(lab.panel.block) in ("NOT_COMPUTED", "STALE"):
        lab.ctrl.run(lab.panel.block)
        lab.settle()


# ============================================================================================================ scope 7: the topology control
def test_scope_7_shows_the_post_section_control_in_the_if_filter_group_and_it_writes_the_field():
    lab = H.make_lab("S7", start=False)
    p = lab.panel
    row = p.control_rows["if_chain.post_sections"]
    assert isinstance(row.widget, W.IntText) and row.spec.lo == 0 and row.spec.hi == 3
    assert "if_chain.post_sections" in dict(V.CONTROL_GROUPS["S7"])["IF filter chain"] and "if_chain.post_sections" not in V.ESSENTIAL_CONTROLS["S7"]
    assert len([q for q in V.ESSENTIAL_CONTROLS["S7"] if q in p.control_rows]) <= U.ESSENTIAL_MAX
    row.widget.value = 2
    assert lab.store.state.if_chain.post_sections == 2 and row.error == ""
    row.widget.value = 4                                                                  # above the lab domain (0 ... 3): refused by name, not applied
    assert lab.store.state.if_chain.post_sections == 2 and "if_chain.post_sections" in row.chip.value
    lab.store.set("if_chain.enabled", False)
    assert row.hidden                                                                     # inactive without a chain: hidden with the reason (registry `when`)


def test_scope_7_response_with_post_sections_is_the_independent_evaluation():
    st = H.short_saw(("if_chain.post_sections", 2))
    lab = H.make_lab("S7", st)
    p = lab.panel
    assert p.status() == "CURRENT"
    assert H.series_equal(p.slots["s7_response"].plot, H.oracle_plot("s7_response", st))
    assert "2 post LP" in p.derived["topology"].value and "post low-pass 2" in p.derived["chain_description"].value


# ============================================================================================================ scope 8: sliders = the same field as the numeric entries
def test_every_slider_twins_a_numeric_entry_of_the_same_field(lab8):
    p = lab8.panel
    assert set(p.sliders) == set(V.S8_SLIDERS) == {"record.fs_hz", "adc.n_bits", "adc.v_ref_v"}
    for path, tw in p.sliders.items():
        row = p.control_rows[path]
        assert tw.path == path and tw.owner is lab8.ctrl.rows[path] and isinstance(row.widget, (W.FloatText, W.IntText))      # the numeric entry is KEPT (precise values)
        assert tw.widget.value == row.widget.value                                                                             # same display unit, same value
        gb = next(g for g, rows in p._group_boxes if any(r is row for r in rows))
        kids = list(gb.children)
        assert kids.index(tw.box) == kids.index(row.box) + 1                                                                   # drawn directly under its entry
    assert isinstance(p.sliders["adc.n_bits"].widget, W.IntSlider) and (p.sliders["adc.n_bits"].widget.min, p.sliders["adc.n_bits"].widget.max) == (1, 16)
    assert isinstance(p.sliders["record.fs_hz"].widget, W.FloatLogSlider) and isinstance(p.sliders["adc.v_ref_v"].widget, W.FloatLogSlider)
    assert set(p.control_rows) == {s.path for s in K.controls("S8", p.store.state)}                                           # a slider is not a control row: the essential count is unchanged


def test_a_slider_writes_the_authoritative_field_and_the_entry_follows_and_back(lab8):
    p, store = lab8.panel, lab8.store
    st0 = store.state
    nb, nb_row = p.sliders["adc.n_bits"], p.control_rows["adc.n_bits"]
    nb.widget.value = 10
    assert store.state.adc.n_bits == 10 and nb_row.widget.value == 10
    nb_row.widget.value = 20                                                             # typed above the rail: the entry rules, the rail widens (never clamps)
    assert store.state.adc.n_bits == 20 and nb.widget.value == 20 and nb.widget.max == 20
    nb_row.widget.value = 40                                                             # above the field's domain (1 ... 30): refused by name, the slider shows the state's value
    assert store.state.adc.n_bits == 20 and nb.widget.value == 20 and "REFUSED" in nb_row.chip.value
    fs, fs_row = p.sliders["record.fs_hz"], p.control_rows["record.fs_hz"]
    fs.widget.value = fs.widget.value * 2.0
    assert store.state.record.fs_hz == pytest.approx(2.0 * st0.record.fs_hz, rel=1e-15) and fs_row.widget.value == fs.widget.value
    fs_row.widget.value = 3.0                                                            # a precise value typed in the entry (display unit of the entry): the slider follows
    assert store.state.record.fs_hz == fs_row.to_state(3.0) and fs.widget.value == 3.0
    vr = p.sliders["adc.v_ref_v"]
    vr.widget.value = 1.1
    assert store.state.adc.v_ref_v == 1.1 and p.control_rows["adc.v_ref_v"].widget.value == 1.1
    restore(lab8, st0)
    assert all(tw.widget.value == p.control_rows[q].widget.value for q, tw in p.sliders.items())


def test_a_slider_hides_with_its_row_when_the_field_is_inactive(lab8):
    p = lab8.panel
    st0 = lab8.store.state
    lab8.store.set("adc.enabled", False)
    assert p.control_rows["adc.n_bits"].hidden and p.sliders["adc.n_bits"].box.layout.display == "none" and p.sliders["adc.v_ref_v"].box.layout.display == "none"
    assert p.sliders["record.fs_hz"].box.layout.display == ""                            # the time base is not an ADC field
    restore(lab8, st0)
    assert p.sliders["adc.n_bits"].box.layout.display == ""


def test_the_slider_works_through_another_panels_row_of_a_shared_field():
    """In the nine-scope composition scope 7 owns the row of record.fs_hz and scope 8 shows a MirrorRow: the scope-8 slider still writes through the OWNER row (one value)."""
    st = H.short_saw()
    store = L.LabStore(st)
    ctrl = U.LabController(store, backend="manual")
    p7 = V.make_panel("S7", ctrl, runner=H.SHARED)
    p8 = V.make_panel("S8", ctrl, runner=H.SHARED)
    assert isinstance(p8.control_rows["record.fs_hz"], V.MirrorRow) and p8.sliders["record.fs_hz"].owner is p7.control_rows["record.fs_hz"]
    p8.sliders["record.fs_hz"].widget.value = 4.0
    assert store.state.record.fs_hz == p7.control_rows["record.fs_hz"].to_state(4.0)
    assert p7.control_rows["record.fs_hz"].widget.value == 4.0 and p8.control_rows["record.fs_hz"].widget.value == 4.0


# ============================================================================================================ scope 8: one-click ADC examples
@pytest.mark.parametrize("name, vref", [("10 bit, 5 V reference, unipolar", 5.0), ("10 bit, 1.1 V reference, unipolar", 1.1)])
def test_one_click_applies_a_synthetic_adc_example_to_the_authoritative_fields(lab8, name, vref):
    p, store = lab8.panel, lab8.store
    st0 = store.state
    p.example_bias.value = True
    p.example_buttons[name].click()
    lab8.settle()
    a = store.state.adc
    assert (a.n_bits, a.v_ref_v, a.input_range, a.offset_v) == (10, vref, "unipolar", 0.5 * vref)
    assert p.sliders["adc.n_bits"].widget.value == 10 and p.sliders["adc.v_ref_v"].widget.value == vref and p.control_rows["adc.v_ref_v"].widget.value == vref
    assert "SYNTHETIC educational example" in p.example_msg.value and name in p.example_msg.value
    assert p.status() == "CURRENT"
    assert p.derived["lsb_v"].value == pytest.approx(vref / 1024.0, rel=1e-15) and p.derived["full_scale_v"].value == vref
    restore(lab8, st0)


# ============================================================================================================ scope 8: I / Q channel inspection
def test_the_channel_option_draws_one_converter_and_is_the_independent_evaluation(lab8):
    p = lab8.panel
    row = p.view_rows["s8_channel"]
    assert isinstance(row.widget, W.Dropdown) and tuple(row.widget.options) == K.S8_CHANNELS
    assert row.box.layout.display == "" and any(row.box is w for w in p.view_acc.children[0].children)
    row.widget.value = "Q"
    lab8.settle()
    st = p.effective_state()
    for pid in K.PLOT_IDS["S8"]:
        assert H.series_equal(p.slots[pid].plot, H.oracle_plot(pid, st, {"s8_channel": "Q"})), pid
    assert [s.name for s in p.slots["s8_sampling"].plot.series] == ["analog Q", "ideal sample Q"]
    row.widget.value = "both"
    lab8.settle()
    assert H.series_equal(p.slots["s8_sampling"].plot, H.oracle_plot("s8_sampling", st))


def test_the_channel_option_is_hidden_on_a_real_receiver_unless_it_must_be_corrected():
    lab = H.make_lab("S8", H.preset("ref_sawtooth_real_single_scaled_if", ("record.n_samples", 5000)))
    p = lab.panel
    row = p.view_rows["s8_channel"]
    assert row.box.layout.display == "none" and p.channel_hint.layout.display == "none"
    p.holder.set("s8_channel", "I")
    lab.settle()
    assert row.box.layout.display == "" and p.slots["s8_sampling"].plot.status == "NOT_APPLICABLE" and p.slots["s8_sampling"].plot.parameter == "options.s8_channel"


# ============================================================================================================ scope 9: acquisition editors and the table
def test_the_editors_show_the_derived_values_and_write_the_record_fields(lab9):
    p, store = lab9.panel, lab9.store
    st0 = store.state
    vals = K.acquisition_editor_values(p.effective_state())
    for name, (w, chip, box) in p.acq_rows.items():
        assert isinstance(w, W.FloatText) and w.value == float(vals[name][0]) and box.layout.display == ""
    w = p.acq_rows["n_chirps"][0]
    w.value = 100
    g = st0.generator
    assert store.state.record.n_samples == round(100 * st0.record.fs_hz * g.t_rep_s) and store.state.record.fs_hz == st0.record.fs_hz     # n = K f_s T_chirp_period (sawtooth: T_rep)
    assert [q for q in L.field_paths(st0) if L.get_field(store.state, q) != L.get_field(st0, q)] == ["record.n_samples"]
    assert p.control_rows["record.n_samples"].widget.value == store.state.record.n_samples                      # the authoritative entry follows the editor
    assert "record.n_samples" in p.acq_note.value
    p.acq_rows["samples_per_chirp"][0].value = 40
    assert store.state.record.fs_hz == 40 / g.chirp_s and p.acq_rows["duration_s"][0].value == store.state.record.n_samples / store.state.record.fs_hz
    restore(lab9, st0)


def test_an_editor_request_that_is_not_exact_is_refused_by_name_and_not_applied(lab9):
    p, store = lab9.panel, lab9.store
    st0 = store.state
    w, chip, _ = p.acq_rows["n_chirps"]
    w.value = 100.5
    assert store.state == st0 and "REFUSED" in chip.value and "n_chirps" in chip.value and "REFUSED" in lab9.ctrl.message.value
    assert w.value == K.acquisition_editor_values(p.effective_state())["n_chirps"][0]                           # the editor returns to the value the fields imply
    w.value = 50
    assert chip.value == "" and store.state.record.n_samples != st0.record.n_samples
    restore(lab9, st0)


def test_a_cw_record_hides_the_chirp_editors_with_the_reason():
    lab = H.make_lab("S9", H.preset(H.CWI), start=False)
    p = lab.panel
    assert p.acq_rows["samples_per_chirp"][2].layout.display == "none" and p.acq_rows["n_chirps"][2].layout.display == "none"
    assert p.acq_rows["duration_s"][2].layout.display == "" and "generator.kind" in p.acq_hidden_html.value


def test_the_five_group_table_is_shown_and_follows_the_current_result(lab9):
    p = lab9.panel
    assert p.status() == "CURRENT"
    txt = H.html_text(p.acq_table_html.value)
    for grp in K.ACQUISITION_GROUPS:
        assert grp in txt
    tab = K.acquisition_table(p.effective_state(), H.oracle_run(p.effective_state()))                       # the independent evaluation
    for grp, rows in tab.items():
        for name, d in rows.items():
            assert f'data-name="{name}"' in p.acq_table_html.value, name
            if d.status == "EVALUATED" and not isinstance(d.value, bool):
                assert V.format_value(d.value, d.unit) in txt, name
    assert "never" in txt and "Zero padding does not improve the physical resolution" in H.html_text(p.resolution_html.value)
    st0 = lab9.store.state
    lab9.store.set("dsp.window", "blackman")                                            # the B9 result is now obsolete: the analysed rows say so, no previous number is shown as current
    assert "needs a current B9 result" in H.html_text(p.acq_table_html.value)
    restore(lab9, st0)
